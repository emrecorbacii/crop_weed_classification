"""
CWD30 Dataset for PyTorch
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import random
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict

class CWD30Dataset(Dataset):
    """CWD30 Crop-Weed Classification Dataset"""
    
    def __init__(self, file_paths: List[Path], class_to_idx: Dict[str, int], 
                 transform=None, subset_size=None):
        self.file_paths = file_paths
        self.class_to_idx = class_to_idx
        self.transform = transform
        
        # Subset için sampling
        if subset_size and subset_size < len(file_paths):
            self.file_paths = random.sample(file_paths, subset_size)
        
        print(f"📊 Dataset oluşturuldu: {len(self.file_paths)} dosya")
        
    def __len__(self):
        return len(self.file_paths)
    
    def __getitem__(self, idx):
        img_path = self.file_paths[idx]
        
        # Label'ı dosya yolundan çıkar
        class_name = img_path.parent.name
        label = self.class_to_idx.get(class_name, 0)
        
        try:
            # Resmi yükle
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
                
            return image, label, str(img_path)
            
        except Exception as e:
            print(f"❌ Dosya yükleme hatası: {img_path}, {e}")
            # Dummy resim döndür
            dummy_img = torch.zeros(3, 224, 224)
            return dummy_img, label, str(img_path)

def get_data_transforms(input_size=(224, 224), normalization=None):
    """Veri transformasyonlarını al"""
    if normalization is None:
        normalization = {
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225]
        }
    
    transform = transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=normalization['mean'],
            std=normalization['std']
        )
    ])
    
    return transform

def collect_dataset_files(dataset_path: Path, classes: List[str]) -> List[Path]:
    """Veri setindeki tüm dosyaları topla"""
    all_files = []
    
    print(f"📁 Veri seti taranıyor: {dataset_path}")
    
    for class_name in classes:
        class_path = dataset_path / class_name
        if class_path.exists():
            # JPG dosyalarını bul
            images = list(class_path.glob("*.jpg")) + list(class_path.glob("*.JPG"))
            all_files.extend(images)
            print(f"  📊 {class_name:20s}: {len(images):,} dosya")
        else:
            print(f"  ⚠️ {class_name:20s}: Klasör bulunamadı")
    
    print(f"📈 Toplam dosya sayısı: {len(all_files):,}")
    return all_files

def analyze_dataset(file_paths: List[Path], classes: List[str], 
                   class_to_idx: Dict[str, int]) -> Dict:
    """Veri seti analizini yap"""
    class_counts = {cls: 0 for cls in classes}
    
    for file_path in file_paths:
        class_name = file_path.parent.name
        if class_name in class_counts:
            class_counts[class_name] += 1
    
    # İstatistikler
    total_files = sum(class_counts.values())
    avg_per_class = total_files / len(classes)
    
    sorted_counts = sorted(class_counts.items(), key=lambda x: x[1], reverse=True)
    
    analysis = {
        'total_files': total_files,
        'avg_per_class': avg_per_class,
        'class_counts': class_counts,
        'sorted_counts': sorted_counts,
        'max_class': sorted_counts[0],
        'min_class': sorted_counts[-1]
    }
    
    return analysis

def create_stratified_split(file_paths: List[Path], class_to_idx: Dict[str, int], 
                           train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, 
                           random_seed=42):
    """
    Stratified train/val/test split - her sınıftan eşit oran
    """
    
    random.seed(random_seed)
    
    # Sınıflara göre dosyaları grupla
    class_files = defaultdict(list)
    for file_path in file_paths:
        class_name = file_path.parent.name
        if class_name in class_to_idx:
            class_files[class_name].append(file_path)
    
    train_files = []
    val_files = []
    test_files = []
    
    print(f"📊 STRATIFIED SPLIT (Train:{train_ratio:.0%}, Val:{val_ratio:.0%}, Test:{test_ratio:.0%}):")
    
    for class_name, files in class_files.items():
        # Dosyaları karıştır
        files = list(files)
        random.shuffle(files)
        
        n_total = len(files)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        n_test = n_total - n_train - n_val  # Kalan test için
        
        # Split yap
        train_files.extend(files[:n_train])
        val_files.extend(files[n_train:n_train + n_val])
        test_files.extend(files[n_train + n_val:])
        
        print(f"   {class_name:20s}: {n_total:4d} → Train:{n_train:3d}, Val:{n_val:3d}, Test:{n_test:3d}")
    
    # Karıştır
    random.shuffle(train_files)
    random.shuffle(val_files)
    random.shuffle(test_files)
    
    print(f"\n📈 FINAL SPLIT:")
    print(f"   Train: {len(train_files):,} files ({len(train_files)/len(file_paths):.1%})")
    print(f"   Val:   {len(val_files):,} files ({len(val_files)/len(file_paths):.1%})")
    print(f"   Test:  {len(test_files):,} files ({len(test_files)/len(file_paths):.1%})")
    
    return train_files, val_files, test_files

def create_split_dataloaders(config, subset_size=None):
    """Train/Val/Test split ile DataLoaders oluştur"""
    
    # Tüm dosyaları topla
    all_files = collect_dataset_files(config.DATA_CONFIG['dataset_path'], config.CWD30_CLASSES)
    
    if subset_size:
        # Subset kullan ama stratified şekilde
        class_files = defaultdict(list)
        for file_path in all_files:
            class_name = file_path.parent.name
            if class_name in config.CLASS_TO_IDX:
                class_files[class_name].append(file_path)
        
        # Her sınıftan eşit sayıda al
        files_per_class = subset_size // len(config.CWD30_CLASSES)
        subset_files = []
        for class_name, files in class_files.items():
            subset_files.extend(files[:files_per_class])
        
        all_files = subset_files
        print(f"⚡ Stratified subset: {len(all_files):,} files")
    
    # Stratified split
    split_config = config.DATA_SPLIT_CONFIG
    train_files, val_files, test_files = create_stratified_split(
        all_files, 
        config.CLASS_TO_IDX,
        split_config['train_ratio'],
        split_config['val_ratio'], 
        split_config['test_ratio'],
        split_config['random_seed']
    )
    
    # Transform
    transform = get_data_transforms(config.MODEL_CONFIG['input_size'], config.NORMALIZATION)
    
    # Datasets
    train_dataset = CWD30Dataset(train_files, config.CLASS_TO_IDX, transform)
    val_dataset = CWD30Dataset(val_files, config.CLASS_TO_IDX, transform)
    test_dataset = CWD30Dataset(test_files, config.CLASS_TO_IDX, transform)
    
    # DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.DATA_CONFIG['batch_size'],
        shuffle=True,
        num_workers=config.DATA_CONFIG['num_workers'],
        pin_memory=config.DATA_CONFIG.get('pin_memory', True),
        persistent_workers=config.DATA_CONFIG['num_workers'] > 0,
        prefetch_factor=config.DATA_CONFIG.get('prefetch_factor', 2)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.DATA_CONFIG['batch_size'],
        shuffle=False,
        num_workers=config.DATA_CONFIG['num_workers'],
        pin_memory=config.DATA_CONFIG.get('pin_memory', True),
        persistent_workers=config.DATA_CONFIG['num_workers'] > 0,
        prefetch_factor=config.DATA_CONFIG.get('prefetch_factor', 2)
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.DATA_CONFIG['batch_size'],
        shuffle=False,
        num_workers=config.DATA_CONFIG['num_workers'],
        pin_memory=config.DATA_CONFIG.get('pin_memory', True),
        persistent_workers=config.DATA_CONFIG['num_workers'] > 0,
        prefetch_factor=config.DATA_CONFIG.get('prefetch_factor', 2)
    )
    
    return train_loader, val_loader, test_loader 