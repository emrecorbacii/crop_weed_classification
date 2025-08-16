#!/usr/bin/env python3
"""
Lightning.ai Optimized Training Script for CWD30 with Enhanced Timing & Logging
"""

import os
import sys
import torch
import argparse
import time
import json
from datetime import datetime
from pathlib import Path

# Lightning.ai environment
print("⚡ LIGHTNING.AI CWD30 TRAINING with ENHANCED TIMING")
print("=" * 60)

# Timing setup
setup_start = time.time()
training_logs = {
    'platform': 'Lightning.ai',
    'session_start': datetime.now().isoformat(),
    'setup_start': setup_start,
    'phases': {}
}

# Use Lightning config
import config_lightning as config
from models.resnet import create_model
from train_gpu import GPUTrainer, create_gpu_dataloaders
from utils.evaluation import evaluate_model, print_results, save_results
from utils.visualizer import create_comprehensive_report

def main():
    parser = argparse.ArgumentParser(description='Lightning.ai CWD30 Training with Splits')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--subset_size', type=int, default=None, help='Subset size')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size override')
    parser.add_argument('--create_plots', action='store_true', default=True, help='Create visualization plots')
    
    args = parser.parse_args()
    
    # Lightning environment info + timing
    training_logs['args'] = vars(args)
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🚀 GPU: {gpu_name}")
        print(f"📊 VRAM: {gpu_memory:.1f} GB")
        training_logs['gpu'] = {'name': gpu_name, 'memory_gb': gpu_memory}
    
    print(f"📦 Batch size: {config.DATA_CONFIG['batch_size']}")
    print(f"🎯 Epochs: {args.epochs}")
    print(f"📁 Data path: {config.DATA_CONFIG['dataset_path']}")
    print(f"📊 Data split: Train {config.DATA_SPLIT_CONFIG['train_ratio']:.0%}, Val {config.DATA_SPLIT_CONFIG['val_ratio']:.0%}, Test {config.DATA_SPLIT_CONFIG['test_ratio']:.0%}")
    
    setup_end = time.time()
    training_logs['phases']['setup'] = setup_end - setup_start
    print(f"⏱️  Setup time: {training_logs['phases']['setup']:.1f}s")
    print()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Override config if needed
    if args.batch_size:
        config.DATA_CONFIG['batch_size'] = args.batch_size
    
    try:
        # Model
        model_start = time.time()
        print("🔄 Creating model...")
        model = create_model(config)
        training_logs['phases']['model_creation'] = time.time() - model_start
        model = model.to(device)
        print("✅ Model ready")
        
        # Data with Train/Val/Test split
        data_start = time.time()
        print("📂 Creating stratified train/val/test dataloaders...")
        train_loader, val_loader, test_loader = create_gpu_dataloaders(
            config, subset_size=args.subset_size
        )
        training_logs['phases']['data_loading'] = time.time() - data_start
        print("✅ Data ready with stratified split")
        
        # Trainer
        trainer_config = {'epochs': args.epochs, 'patience': 5}
        trainer = GPUTrainer(model, train_loader, val_loader, device, trainer_config)
        
        # Train
        train_start = time.time()
        print("🚀 Starting Lightning.ai training...")
        training_logs['training_start'] = datetime.now().isoformat()
        best_val_acc, best_epoch = trainer.train(args.epochs)
        training_logs['phases']['training'] = time.time() - train_start
        training_logs['training_end'] = datetime.now().isoformat()
        
        # Load best model for evaluation
        print("📊 Loading best model for comprehensive evaluation...")
        checkpoint = torch.load('checkpoints/best_model.pth', map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Comprehensive evaluation on all splits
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
        
        # Print detailed test results
        print("\n📊 DETAILED TEST RESULTS (Unseen Data):")
        print_results(test_results, config)
        
        # Create comprehensive visualizations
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
        
        # Final timing calculations
        session_end = time.time()
        total_session_time = session_end - setup_start
        training_logs['session_end'] = datetime.now().isoformat()
        training_logs['phases']['total_session'] = total_session_time
        training_logs['results'] = {
            'best_val_acc': best_val_acc,
            'best_epoch': best_epoch,
            'test_accuracy': test_results['accuracy'],
            'crop_accuracy': test_results['crop_metrics']['accuracy'],
            'weed_accuracy': test_results['weed_metrics']['accuracy']
        }
        
        # Save comprehensive timing log
        Path('logs').mkdir(exist_ok=True)
        with open('logs/lightning_timing_complete.json', 'w') as f:
            json.dump(training_logs, f, indent=2)
        
        # Final summary with timing
        print(f"\n🎉 LIGHTNING.AI TRAINING COMPLETE!")
        print("=" * 60)
        print(f"⏱️  TOTAL SESSION TIME: {total_session_time/60:.2f} dakika")
        print(f"   📋 Setup: {training_logs['phases']['setup']:.1f}s")
        print(f"   🤖 Model: {training_logs['phases']['model_creation']:.1f}s")
        print(f"   📂 Data: {training_logs['phases']['data_loading']:.1f}s")
        print(f"   🚀 Training: {training_logs['phases']['training']/60:.1f}m")
        print()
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
        
        # Lightning.ai specific outputs
        print(f"\n📁 Generated files:")
        print(f"   📦 checkpoints/best_model.pth - Fine-tuned model")
        print(f"   📊 train_results/ - Training set results")
        print(f"   📊 val_results/ - Validation set results")
        print(f"   📊 test_results/ - Test set results (UNSEEN)")
        print(f"   📈 visualizations/ - Comprehensive plots & analysis")
        print(f"   📋 checkpoints/training_history.json - Training curves")
        print(f"   ⏱️  logs/lightning_timing_complete.json - Session timing")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
