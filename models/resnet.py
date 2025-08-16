"""
ResNet Model for CWD30 Classification
"""

import torch
import torch.nn as nn
from torchvision import models
from pathlib import Path
import requests
from tqdm import tqdm

class CWD30ResNet(nn.Module):
    """CWD30 için özelleştirilmiş ResNet modeli"""
    
    def __init__(self, num_classes=28, pretrained=True, dropout=0.2):
        super(CWD30ResNet, self).__init__()
        
        # ResNet101 backbone
        if pretrained:
            self.backbone = models.resnet101(weights='IMAGENET1K_V1')
        else:
            self.backbone = models.resnet101(weights=None)
        
        # Son katmanı değiştir
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(  # type: ignore
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )
        
        self.num_classes = num_classes
        
    def forward(self, x):
        return self.backbone(x)
    
    def load_inat21_weights(self, weights_path):
        """iNat21 pretrained weights yükle"""
        if Path(weights_path).exists():
            print(f"🔄 iNat21 weights yükleniyor: {weights_path}")
            try:
                # Model state dict yükle
                checkpoint = torch.load(weights_path, map_location='cpu', weights_only=False)
                
                # Checkpoint formatını kontrol et
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                
                # FC layer'ı güncelle (sınıf sayısı farklı olabilir)
                if 'fc.weight' in state_dict:
                    del state_dict['fc.weight']
                if 'fc.bias' in state_dict:
                    del state_dict['fc.bias']
                
                # Backbone'a weights yükle (strict=False çünkü fc layer farklı)
                missing_keys, unexpected_keys = self.backbone.load_state_dict(state_dict, strict=False)
                
                print(f"✅ iNat21 weights başarıyla yüklendi!")
                print(f"📊 Missing keys: {len(missing_keys)} (expected for FC layer)")
                print(f"📊 Unexpected keys: {len(unexpected_keys)}")
                
                return True
                
            except Exception as e:
                print(f"❌ iNat21 weights yükleme hatası: {e}")
                print("📋 ImageNet pretrained kullanılacak")
                return False
        else:
            print(f"⚠️ iNat21 weights bulunamadı: {weights_path}")
            return False

def download_inat21_weights(url, save_path):
    """iNat21 weights'i indir"""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    if save_path.exists():
        print(f"✅ iNat21 weights zaten mevcut: {save_path}")
        return True
    
    print(f"🔄 iNat21 weights indiriliyor...")
    print(f"📥 URL: {url}")
    print(f"💾 Kaydedilecek: {save_path}")
    
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        # Dosya boyutunu al
        total_size = int(response.headers.get('content-length', 0))
        
        with open(save_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc="Downloading") as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))
        
        print(f"✅ iNat21 weights başarıyla indirildi!")
        return True
        
    except Exception as e:
        print(f"❌ iNat21 weights indirme hatası: {e}")
        print("📋 ImageNet pretrained kullanılacak")
        if save_path.exists():
            save_path.unlink()  # Hatalı dosyayı sil
        return False

def create_model(config):
    """Model oluştur ve iNat21 weights yükle"""
    model = CWD30ResNet(
        num_classes=config.MODEL_CONFIG['num_classes'],
        pretrained=config.MODEL_CONFIG['pretrained'],
        dropout=config.MODEL_CONFIG['dropout']
    )
    
    # iNat21 weights'i indir ve yükle
    if not config.INAT21_WEIGHTS_PATH.exists():
        print("🔄 iNat21 weights indiriliyor...")
        download_success = download_inat21_weights(
            config.INAT21_WEIGHTS_URL, 
            config.INAT21_WEIGHTS_PATH
        )
        if not download_success:
            print("⚠️ iNat21 indirilemedi, ImageNet kullanılacak")
    
    # iNat21 weights yükle
    model.load_inat21_weights(config.INAT21_WEIGHTS_PATH)
    
    return model 