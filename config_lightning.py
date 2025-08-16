
# Lightning.ai Auto-Config
import os
os.environ['LIGHTNING_ENV'] = 'lightning'

# Import base config
try:
    from config_gpu import *
    print("🚀 GPU config loaded for Lightning.ai")
except ImportError:
    from config import *
    print("⚠️ Fallback to CPU config")

# Override data path
DATA_CONFIG['dataset_path'] = Path('/teamspace/studios/this_studio/data/cwd30')
DATA_CONFIG['num_workers'] = 4  # Lightning.ai optimized

print(f"📁 Lightning data path: {DATA_CONFIG['dataset_path']}")
