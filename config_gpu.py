"""
CWD30 GPU-Optimized Configuration for Cloud Training
"""

import yaml
from pathlib import Path
import torch

def load_class_mapping():
    """CWD30 sınıf mappingini yükle"""
    # Cloud ortamda data_specs.yaml yoksa manuel liste
    try:
        data_specs_path = Path(__file__).parent.parent / "classification" / "data_specs.yaml"
        if data_specs_path.exists():
            with open(data_specs_path) as fh:
                data_specs = yaml.load(fh, Loader=yaml.FullLoader)
            classes = data_specs['sub_classes'][1:]  # Background hariç
        else:
            raise FileNotFoundError
    except:
        # Manuel CWD30 sınıfları (cloud backup)
        classes = [
            'asian-flatsedge', 'bean', 'bloodscale-sedge', 'cockspur-grass', 
            'cooper-leaf', 'corn', 'early-barnyard-grass', 'fall-panicum', 
            'finger-grass', 'foxtail-millet', 'goosefoot', 'great-millet',
            'green-foxtail', 'green-gram', 'henbit', 'indian-goosegrass',
            'livid-pigweed', 'nipponicus-sedge', 'peanut', 'perilla', 
            'poa-annua', 'proso-millet', 'purslane', 'red-bean',
            'redroot-pigweed', 'sesame', 'smooth-pigweed', 'white-goosefoot'
        ]
    
    return classes

# CWD30 sınıf bilgileri
CWD30_CLASSES = load_class_mapping()
NUM_CLASSES = len(CWD30_CLASSES)
CLASS_TO_IDX = {cls_name: idx for idx, cls_name in enumerate(CWD30_CLASSES)}
IDX_TO_CLASS = {idx: cls_name for idx, cls_name in enumerate(CWD30_CLASSES)}

# GPU detection
GPU_AVAILABLE = torch.cuda.is_available()
DEVICE = 'cuda' if GPU_AVAILABLE else 'cpu'

if GPU_AVAILABLE:
    GPU_COUNT = torch.cuda.device_count()
    GPU_MEMORY = torch.cuda.get_device_properties(0).total_memory / 1e9  # GB
    print(f"🚀 GPU Detected: {torch.cuda.get_device_name(0)}")
    print(f"📊 GPU Memory: {GPU_MEMORY:.1f} GB")
    print(f"📊 GPU Count: {GPU_COUNT}")
else:
    GPU_COUNT = 0
    GPU_MEMORY = 0
    print("⚠️ No GPU detected - CPU mode")

# GPU-optimized settings
if GPU_AVAILABLE:
    if GPU_MEMORY > 20:  # A100, V100
        BATCH_SIZE = 128
        NUM_WORKERS = 8
    elif GPU_MEMORY > 10:  # RTX 3090, RTX 4090, T4
        BATCH_SIZE = 64
        NUM_WORKERS = 4
    else:  # Older GPUs
        BATCH_SIZE = 32
        NUM_WORKERS = 2
else:
    BATCH_SIZE = 8
    NUM_WORKERS = 0

# Model konfigürasyonu
MODEL_CONFIG = {
    'name': 'resnet101',
    'num_classes': NUM_CLASSES,
    'input_size': (224, 224),
    'pretrained': True,
    'dropout': 0.2
}

# iNat21 pretrained model - Cloud için optimize
INAT21_WEIGHTS_URL = "https://o365jbnu-my.sharepoint.com/:u:/g/personal/talha_student_jbnu_ac_kr/Eej_bdo_W4VMjG6GHfr3YS8B3sIJKeN32xXGI5rr4O_ajg?e=0N96wn&download=1"
INAT21_WEIGHTS_PATH = Path(__file__).parent / "models" / "inat21_resnet101.pth"

# Cloud data paths - flexible
DATA_CONFIG = {
    'dataset_path': Path(__file__).parent.parent / "data" / "cwd30",  # Local
    'batch_size': BATCH_SIZE,
    'num_workers': NUM_WORKERS,
    'test_subset_size': 2000,  # GPU için daha büyük subset
    'pin_memory': GPU_AVAILABLE,
    'prefetch_factor': 2 if GPU_AVAILABLE else None,
}

# Cloud alternative data paths
CLOUD_DATA_PATHS = [
    "/content/drive/MyDrive/CWD30/data/cwd30",  # Google Colab
    "/kaggle/input/cwd30-dataset/data/cwd30",    # Kaggle
    "/workspace/data/cwd30",                     # Generic cloud
    "./data/cwd30",                              # Current dir
]

# Auto-detect data path
for path in CLOUD_DATA_PATHS:
    if Path(path).exists():
        DATA_CONFIG['dataset_path'] = Path(path)
        print(f"📁 Data found: {path}")
        break

# Normalizasyon (ImageNet standartları)
NORMALIZATION = {
    'mean': [0.485, 0.456, 0.406],
    'std': [0.229, 0.224, 0.225]
}

# GPU-optimized training config
TRAINING_CONFIG = {
    'device': DEVICE,
    'mixed_precision': GPU_AVAILABLE,  # FP16 training
    'gradient_accumulation': 1 if GPU_AVAILABLE else 2,
    'max_epochs': 30,
    'patience': 5,  # Early stopping
    'save_every_n_epochs': 5,
}

# GPU-optimized test config
TEST_CONFIG = {
    'device': DEVICE,
    'verbose': True,
    'save_predictions': True,
    'save_confusion_matrix': True,
    'top_k_accuracies': [1, 3, 5],
    'batch_size': BATCH_SIZE,
}

# Optimizer config - GPU optimized
OPTIMIZER_CONFIG = {
    'backbone_lr': 2e-5 if GPU_AVAILABLE else 1e-5,  # GPU ile biraz daha agresif
    'fc_lr': 1e-3 if GPU_AVAILABLE else 5e-4,
    'weight_decay': 1e-4,
    'betas': (0.9, 0.999),
    'eps': 1e-8,
}

# Scheduler config
SCHEDULER_CONFIG = {
    'type': 'cosine',
    'eta_min': 1e-6,
    'warmup_epochs': 3,
    'warmup_lr': 1e-5,
}

# Tarım ürünleri vs Yabani ot kategorileri
CROP_CLASSES = ['bean', 'corn', 'peanut', 'sesame', 'perilla', 'red-bean', 'green-gram']
WEED_CLASSES = [cls for cls in CWD30_CLASSES if cls not in CROP_CLASSES]

# Cloud-specific settings
CLOUD_CONFIG = {
    'wandb_logging': False,  # WandB entegrasyonu
    'checkpoint_to_drive': False,  # Google Drive save
    'auto_resume': True,  # Otomatik resume
    'save_final_model': True,
}

# Veri Split konfigürasyonu
DATA_SPLIT_CONFIG = {
    'train_ratio': 0.7,      # %70 training
    'val_ratio': 0.15,       # %15 validation  
    'test_ratio': 0.15,      # %15 test (hiç görülmeyen)
    'random_seed': 42,       # Reproducible split
    'stratified': True,      # Her sınıftan eşit oran
}

# Visualization config
VISUALIZATION_CONFIG = {
    'save_plots': True,
    'plot_format': 'png',
    'plot_dpi': 300,
    'plot_style': 'seaborn-v0_8',  # Modern görünüm
    'figsize': (12, 8),
    'save_dir': 'visualizations',
    'show_plots': False,  # Lightning.ai'da display etme
}

print(f"📊 CWD30 GPU Config Loaded:")
print(f"   🔧 Device: {DEVICE}")
print(f"   📦 Batch Size: {BATCH_SIZE}")
print(f"   🧵 Workers: {NUM_WORKERS}")
print(f"   📁 Data Path: {DATA_CONFIG['dataset_path']}")
print(f"   🌾 Classes: {NUM_CLASSES}")
print(f"   🌾 Crops: {len(CROP_CLASSES)}")
print(f"   🌿 Weeds: {len(WEED_CLASSES)}") 