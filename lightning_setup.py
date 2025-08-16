#!/usr/bin/env python3
"""
Lightning.ai Setup Script for CWD30 Classification
Enhanced with timing and logging capabilities
"""

import os
import sys
import time
import json
from datetime import datetime
from pathlib import Path

def setup_lightning_environment():
    """Lightning.ai ortamını setup et"""
    
    print("⚡ LIGHTNING.AI SETUP")
    print("=" * 50)
    
    # Lightning.ai detection
    if 'LIGHTNING_CLOUD_PROJECT_ID' in os.environ:
        print("🌩️ Lightning.ai Cloud detected!")
        cloud_env = 'lightning'
    elif 'LIGHTNING_STUDIO_URL' in os.environ:
        print("🌩️ Lightning.ai Studio detected!")
        cloud_env = 'lightning_studio'
    else:
        print("💻 Local environment (test mode)")
        cloud_env = 'local'
    
    # GPU info
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"🚀 GPU: {gpu_name}")
            print(f"📊 VRAM: {gpu_memory:.1f} GB")
        else:
            print("⚠️ No GPU detected")
    except ImportError:
        print("⚠️ PyTorch not installed")
    
    # Lightning.ai data paths
    lightning_data_paths = [
        "/teamspace/studios/this_studio/data/cwd30",     # Lightning Studio
        "/content/data/cwd30",                           # Lightning Cloud
        "./data/cwd30",                                  # Local mount
        "../data/cwd30",                                 # Parent directory
    ]
    
    data_path = None
    for path in lightning_data_paths:
        if Path(path).exists():
            data_path = Path(path)
            print(f"📁 Data found: {path}")
            break
    
    if not data_path:
        print("❌ CWD30 data not found!")
        print("💡 Upload CWD30 to one of these paths:")
        for path in lightning_data_paths:
            print(f"   - {path}")
        print("\n📋 Upload instructions:")
        print("1. Create 'data' folder in your Lightning workspace")
        print("2. Upload cwd30.zip")
        print("3. Extract: unzip cwd30.zip -d data/")
        return False
    
    # Check project structure
    required_files = [
        'config_gpu.py',
        'train_gpu.py',
        'models/resnet.py',
        'data/dataset.py',
        'utils/evaluation.py'
    ]
    
    missing_files = []
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    
    print("✅ All required files present")
    
    # Create Lightning-specific config
    print("📝 Creating Lightning config...")
    
    # Update config paths
    lightning_config = f"""
# Lightning.ai Auto-Config
import os
os.environ['LIGHTNING_ENV'] = '{cloud_env}'

# Import base config
try:
    from config_gpu import *
    print("🚀 GPU config loaded for Lightning.ai")
except ImportError:
    from config import *
    print("⚠️ Fallback to CPU config")

# Override data path
DATA_CONFIG['dataset_path'] = Path('{data_path}')
DATA_CONFIG['num_workers'] = 4  # Lightning.ai optimized

print(f"📁 Lightning data path: {{DATA_CONFIG['dataset_path']}}")
"""
    
    with open('config_lightning.py', 'w') as f:
        f.write(lightning_config)
    
    print("✅ Lightning config created: config_lightning.py")
    
    # Test data loading
    print("\n🧪 Testing data loading...")
    try:
        # Import and test
        import config_lightning as config
        from data.dataset import collect_dataset_files
        
        files = collect_dataset_files(config.DATA_CONFIG['dataset_path'], config.CWD30_CLASSES)
        print(f"✅ Data test passed: {len(files):,} files found")
        
        # Show class distribution
        class_counts = {}
        for file_path in files[:1000]:  # Sample 1000 files
            class_name = file_path.parent.name
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        print(f"📊 Sample class distribution (top 5):")
        sorted_classes = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
        for class_name, count in sorted_classes[:5]:
            category = "🌾" if class_name in config.CROP_CLASSES else "🌿"
            print(f"   {category} {class_name}: {count} files")
        
        return True
        
    except Exception as e:
        print(f"❌ Data test failed: {e}")
        return False

def create_lightning_training_script():
    """Lightning.ai için optimize edilmiş training script"""
    
    lightning_train = '''#!/usr/bin/env python3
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
'''
    
    with open('train_lightning.py', 'w') as f:
        f.write(lightning_train)
    
    print("✅ Lightning training script created: train_lightning.py")

def main():
    """Ana setup fonksiyonu"""
    
    print("⚡ Lightning.ai CWD30 Setup Starting...")
    
    # 1. Environment setup
    if not setup_lightning_environment():
        print("❌ Environment setup failed")
        return False
    
    # 2. Training script
    create_lightning_training_script()
    
    # 3. Final instructions
    print("\n🎉 LIGHTNING.AI SETUP COMPLETE!")
    print("\n🚀 Next steps:")
    print("1. Upload CWD30 data to Lightning.ai")
    print("2. Run: python lightning_setup.py")
    print("3. Train: python train_lightning.py --epochs 15")
    print("\n💡 Quick training: python train_lightning.py --subset_size 5000 --epochs 10")
    print("\n⏱️  TIMING FEATURES:")
    print("   ✅ Detaylı phase timing")
    print("   ✅ Epoch-by-epoch süre tracking")
    print("   ✅ Otomatik timing log kaydetme")
    print("   ✅ H100 GPU performance metrics")
    
    return True

if __name__ == "__main__":
    main() 