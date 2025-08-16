#!/usr/bin/env python3
"""
CWD30 GPU-Optimized Fine-tuning Script
Designed for Cloud GPU environments (Colab, Kaggle, AWS, etc.)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torch.cuda.amp import GradScaler, autocast
import argparse
import sys
import os
from pathlib import Path
from tqdm import tqdm
import json
import time
import warnings
from typing import Any, Tuple
warnings.filterwarnings('ignore')

# Ortama göre config seç
try:
    import config_gpu as config  # type: ignore
    print("🚀 GPU config loaded")
except ImportError:
    try:
        import config  # type: ignore
        print("⚠️ Fallback to CPU config")
    except ImportError:
        print("⚠️ No config found - creating default config")
        
        # Default config when no config is available
        class DefaultConfig:
            DATA_CONFIG = {
                'batch_size': 32,
                'num_workers': 4,
                'dataset_path': './data/cwd30'
            }
            DATA_SPLIT_CONFIG = {
                'train_ratio': 0.7,
                'val_ratio': 0.2, 
                'test_ratio': 0.1
            }
            OPTIMIZER_CONFIG = {
                'backbone_lr': 2e-5,
                'fc_lr': 1e-3,
                'weight_decay': 1e-4
            }
            def get(self, key, default=None):
                defaults = {'epochs': 20, 'patience': 7}
                return defaults.get(key, default)
        
        config = DefaultConfig()  # type: ignore

from models.resnet import create_model
from data.dataset import create_split_dataloaders, collect_dataset_files, CWD30Dataset, get_data_transforms
from utils.evaluation import evaluate_model, print_results, save_results
from utils.visualizer import create_comprehensive_report

class GPUTrainer:
    def __init__(self, model: torch.nn.Module, train_loader: DataLoader[Any], val_loader: DataLoader[Any], device: torch.device, config: Any):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        
        # Mixed precision training
        self.use_amp = device.type == 'cuda' and hasattr(config, 'TRAINING_CONFIG')
        if self.use_amp:
            self.scaler = GradScaler()
            print("🚀 Mixed precision (FP16) enabled")
        
        # Setup optimizer with GPU-optimized settings
        self.setup_optimizer()
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': [],
            'epochs': []
        }
        
    def setup_optimizer(self):
        """GPU-optimized optimizer setup"""
        
        # Get LR settings
        if hasattr(config, 'OPTIMIZER_CONFIG'):
            backbone_lr = config.OPTIMIZER_CONFIG['backbone_lr']  # type: ignore
            fc_lr = config.OPTIMIZER_CONFIG['fc_lr']  # type: ignore
            weight_decay = config.OPTIMIZER_CONFIG['weight_decay']  # type: ignore
        else:
            backbone_lr = 2e-5 if self.device.type == 'cuda' else 1e-5
            fc_lr = 1e-3 if self.device.type == 'cuda' else 5e-4
            weight_decay = 1e-4
        
        # Separate parameters
        backbone_params = []
        fc_params = []
        
        for name, param in self.model.named_parameters():
            if 'fc' in name:
                fc_params.append(param)
            else:
                backbone_params.append(param)
        
        # AdamW optimizer
        self.optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': backbone_lr, 'name': 'backbone'},
            {'params': fc_params, 'lr': fc_lr, 'name': 'fc'}
        ], weight_decay=weight_decay)
        
        # Learning rate scheduler
        epochs = self.config.get('epochs', 20)  # type: ignore
        total_steps = len(self.train_loader) * epochs  # type: ignore
        warmup_steps = len(self.train_loader) * 3  # type: ignore  # 3 epoch warmup
        
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=[backbone_lr * 10, fc_lr],  # Peak LR
            total_steps=total_steps,
            pct_start=warmup_steps / total_steps,
            anneal_strategy='cos'
        )
        
        print(f"🔧 GPU Optimizer:")
        print(f"   Backbone LR: {backbone_lr} ({len(backbone_params)} params)")
        print(f"   FC Layer LR: {fc_lr} ({len(fc_params)} params)")
        print(f"   Mixed Precision: {self.use_amp}")
    
    def train_epoch(self) -> Tuple[float, float, float]:
        """GPU-optimized training epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(self.train_loader, desc='Training', leave=False)
        
        for batch_idx, (images, labels, _) in enumerate(progress_bar):
            images, labels = images.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                # Mixed precision forward pass
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Mixed precision backward pass
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard precision
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            # Learning rate step
            self.scheduler.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Progress update
            current_lr = self.scheduler.get_last_lr()[0]
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.1f}%',
                'LR': f'{current_lr:.2e}'
            })
        
        epoch_loss = running_loss / len(self.train_loader)  # type: ignore
        epoch_acc = 100. * correct / total
        current_lr = self.scheduler.get_last_lr()[0]
        
        return epoch_loss, epoch_acc, current_lr
    
    def validate_epoch(self) -> Tuple[float, float]:
        """GPU-optimized validation"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels, _ in tqdm(self.val_loader, desc='Validation', leave=False):
                images, labels = images.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
                
                if self.use_amp:
                    with autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)  # type: ignore
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, epochs: int, save_dir: str = "checkpoints") -> Tuple[float, int]:
        """GPU-optimized training loop"""
        
        save_dir_path = Path(save_dir)
        save_dir_path.mkdir(exist_ok=True)
        
        best_val_acc = 0.0
        best_epoch = 0
        patience_counter = 0
        patience = self.config.get('patience', 7)  # type: ignore
        
        print(f"🚀 GPU Fine-tuning başlatılıyor...")
        print(f"📊 Train batches: {len(self.train_loader)}")  # type: ignore
        print(f"📊 Val batches: {len(self.val_loader)}")    # type: ignore
        print(f"🎯 Target epochs: {epochs}")
        print(f"⏰ Early stopping patience: {patience}")
        print()
        
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # Training
            train_loss, train_acc, current_lr = self.train_epoch()
            
            # Validation
            val_loss, val_acc = self.validate_epoch()
            
            # History
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            self.history['epochs'].append(epoch + 1)
            
            # Timing
            epoch_time = time.time() - epoch_start
            total_time = time.time() - start_time
            eta = (epochs - epoch - 1) * epoch_time
            
            # Epoch summary
            print(f"Epoch {epoch+1:2d}/{epochs} [{epoch_time:.1f}s, ETA: {eta/60:.1f}m] - "
                  f"Train: {train_loss:.4f} ({train_acc:.1f}%) - "
                  f"Val: {val_loss:.4f} ({val_acc:.1f}%) - "
                  f"LR: {current_lr:.2e}")
            
            # Best model tracking
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch + 1
                patience_counter = 0
                
                # Save best model
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'val_acc': val_acc,
                    'train_acc': train_acc,
                    'val_loss': val_loss,
                    'train_loss': train_loss,
                    'history': self.history,
                    'config': str(getattr(config, '__name__', 'DefaultConfig'))  # type: ignore
                }
                
                torch.save(checkpoint, save_dir_path / 'best_model.pth')
                print(f"  ✅ Best model saved! Val Acc: {val_acc:.2f}%")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  ⏰ Early stopping triggered (patience {patience})")
                    break
            
            # Regular checkpoint
            if (epoch + 1) % 5 == 0:
                torch.save(checkpoint, save_dir_path / f'checkpoint_epoch_{epoch+1}.pth')
        
        total_time = time.time() - start_time
        print(f"\n🎉 Training tamamlandı! ({total_time/60:.1f} dakika)")
        print(f"🏆 Best validation accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
        
        # Save training history
        with open(save_dir_path / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        return best_val_acc, best_epoch

def setup_cloud_environment():
    """Cloud ortamını setup et"""
    
    # Check if running in cloud
    if 'COLAB_GPU' in os.environ:
        print("🌩️ Google Colab detected")
        return 'colab'
    elif 'KAGGLE_KERNEL_RUN_TYPE' in os.environ:
        print("🌩️ Kaggle detected")
        return 'kaggle'
    elif 'AWS_EXECUTION_ENV' in os.environ:
        print("🌩️ AWS detected")
        return 'aws'
    else:
        print("💻 Local environment")
        return 'local'

def create_gpu_dataloaders(config: Any, train_ratio: float = 0.8, subset_size: Any = None) -> Tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any]]:
    """GPU-optimized DataLoader oluştur - Updated for train/val/test split"""
    
    # Use new split function
    train_loader, val_loader, test_loader = create_split_dataloaders(config, subset_size)
    
    print(f"📊 GPU DataLoaders created:")
    print(f"   Train: {len(train_loader.dataset):,} samples ({len(train_loader)} batches)")  # type: ignore
    print(f"   Val:   {len(val_loader.dataset):,} samples ({len(val_loader)} batches)")    # type: ignore
    print(f"   Test:  {len(test_loader.dataset):,} samples ({len(test_loader)} batches)")   # type: ignore
    
    return train_loader, val_loader, test_loader

def main():
    parser = argparse.ArgumentParser(description='CWD30 GPU Fine-tuning with Train/Val/Test Split')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=None, help='Override batch size')
    parser.add_argument('--subset_size', type=int, default=None, help='Use subset for quick training')
    parser.add_argument('--lr_backbone', type=float, default=None, help='Backbone learning rate')
    parser.add_argument('--lr_fc', type=float, default=None, help='FC layer learning rate')
    parser.add_argument('--create_plots', action='store_true', default=True, help='Create visualization plots')
    
    args = parser.parse_args()
    
    print("🚀 CWD30 GPU FINE-TUNING with TRAIN/VAL/TEST SPLIT")
    print("=" * 60)
    
    # Cloud environment detection
    cloud_env = setup_cloud_environment()
    
    # GPU info
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🚀 GPU: {gpu_name}")
        print(f"📊 VRAM: {gpu_memory:.1f} GB")
    else:
        print("⚠️ No GPU available!")
        return
    
    # Config overrides
    if args.batch_size:
        config.DATA_CONFIG['batch_size'] = args.batch_size  # type: ignore
    if hasattr(config, 'OPTIMIZER_CONFIG'):
        if args.lr_backbone:
            config.OPTIMIZER_CONFIG['backbone_lr'] = args.lr_backbone  # type: ignore
        if args.lr_fc:
            config.OPTIMIZER_CONFIG['fc_lr'] = args.lr_fc  # type: ignore
    
    device = torch.device('cuda')
    print(f"📦 Batch size: {config.DATA_CONFIG['batch_size']}")  # type: ignore
    print(f"🎯 Epochs: {args.epochs}")
    print(f"📊 Data split: Train {config.DATA_SPLIT_CONFIG['train_ratio']:.0%}, Val {config.DATA_SPLIT_CONFIG['val_ratio']:.0%}, Test {config.DATA_SPLIT_CONFIG['test_ratio']:.0%}")  # type: ignore
    print()
    
    try:
        # 1. Model oluştur
        print("🔄 Model oluşturuluyor...")
        model = create_model(config)
        model = model.to(device)
        
        # Model info
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"📊 Total params: {total_params:,}")
        print(f"📊 Trainable params: {trainable_params:,}")
        print()
        
        # 2. DataLoaders with Train/Val/Test split
        print("📂 GPU DataLoaders with Train/Val/Test split...")
        train_loader, val_loader, test_loader = create_gpu_dataloaders(config, subset_size=args.subset_size)
        print()
        
        # 3. Trainer
        trainer_config = {
            'epochs': args.epochs,
            'patience': 7
        }
        
        trainer = GPUTrainer(model, train_loader, val_loader, device, trainer_config)
        
        # 4. Training
        print("🚀 GPU Training başlatılıyor...")
        best_val_acc, best_epoch = trainer.train(args.epochs)
        
        # 5. Load best model
        print("\n📊 Loading best model for evaluation...")
        checkpoint = torch.load('checkpoints/best_model.pth', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # 6. Comprehensive evaluation on all splits
        print("\n📈 COMPREHENSIVE EVALUATION ON ALL SPLITS")
        print("=" * 60)
        
        # Train set evaluation
        print("🔵 Evaluating on TRAIN set...")
        train_results = evaluate_model(model, train_loader, device, config)
        print(f"   Train Accuracy: {train_results['accuracy']:.4f} ({train_results['accuracy']*100:.2f}%)")
        
        # Validation set evaluation  
        print("🟠 Evaluating on VALIDATION set...")
        val_results = evaluate_model(model, val_loader, device, config)
        print(f"   Val Accuracy: {val_results['accuracy']:.4f} ({val_results['accuracy']*100:.2f}%)")
        
        # Test set evaluation (never seen during training!)
        print("🟢 Evaluating on TEST set (unseen data)...")
        test_results = evaluate_model(model, test_loader, device, config)
        print(f"   Test Accuracy: {test_results['accuracy']:.4f} ({test_results['accuracy']*100:.2f}%)")
        
        # Save all results
        save_results(train_results, config, save_dir="train_results")
        save_results(val_results, config, save_dir="val_results") 
        save_results(test_results, config, save_dir="test_results")
        
        # Print detailed results
        print("\n📊 DETAILED TEST RESULTS (Unseen Data):")
        print_results(test_results, config)
        
        # 7. Create comprehensive visualizations
        if args.create_plots:
            print("\n📊 Creating comprehensive visualization report...")
            try:
                history = checkpoint.get('history', trainer.history)
                summary = create_comprehensive_report(
                    history, train_results, val_results, test_results, config, 
                    save_dir="visualizations"
                )
                
                print("✅ Visualization report created!")
                
            except Exception as e:
                print(f"⚠️ Visualization creation failed: {e}")
        
        # 8. Final summary
        print(f"\n🎉 GPU FINE-TUNING WITH SPLITS COMPLETE!")
        print("=" * 60)
        print(f"🏆 Best Val Accuracy: {best_val_acc:.2f}% (Epoch {best_epoch})")
        print(f"📊 Final Test Accuracy: {test_results['accuracy']*100:.2f}% (Unseen Data)")
        print(f"🌾 Test Crops Accuracy: {test_results['crop_metrics']['accuracy']*100:.2f}%")
        print(f"🌿 Test Weeds Accuracy: {test_results['weed_metrics']['accuracy']*100:.2f}%")
        print(f"🏆 Test Top-5 Accuracy: {test_results.get('top_5_accuracy', 0)*100:.2f}%")
        
        # Generalization analysis
        train_acc = train_results['accuracy']
        test_acc = test_results['accuracy']
        generalization_gap = (train_acc - test_acc) * 100
        
        print(f"\n🔬 GENERALIZATION ANALYSIS:")
        print(f"   Train-Test Gap: {generalization_gap:.2f} percentage points")
        
        if generalization_gap < 5:
            print("   ✅ EXCELLENT generalization!")
        elif generalization_gap < 10:
            print("   ✅ GOOD generalization")
        elif generalization_gap < 15:
            print("   ⚠️ MODERATE generalization")
        else:
            print("   ❌ POOR generalization - possible overfitting")
        
        print(f"\n📁 Generated outputs:")
        print(f"   📦 checkpoints/best_model.pth - Best model")
        print(f"   📊 train_results/ - Training set results")
        print(f"   📊 val_results/ - Validation set results")
        print(f"   📊 test_results/ - Test set results (UNSEEN)")
        if args.create_plots:
            print(f"   📈 visualizations/ - Comprehensive plots")
        
    except Exception as e:
        print(f"❌ GPU Training hatası: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main() 