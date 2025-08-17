# Crop-Weed Classification (CWD30)

Bu proje, tarım alanlarında mahsul (crop) ve yabani ot (weed) sınıflandırması yapan bir derin öğrenme modelidir. **[CWD30 veri seti](https://github.com/Mr-TalhaIlyas/CWD30)** kullanılarak **28 farklı bitki türünü** (7 mahsul + 21 yabani ot) yüksek doğrulukla tanıyabilir.

> **Veri Seti Kaynağı**: Bu projede [CWD30 Dataset](https://github.com/Mr-TalhaIlyas/CWD30) kullanılmıştır.  
> **Makale**: [CWD30: A new benchmark dataset for crop weed recognition in precision agriculture](https://arxiv.org/abs/2305.10084)

## 🎯 Proje Özeti

- **Model**: ResNet101 (iNat21 pre-trained)
- **Sınıf Sayısı**: 28 (7 tarım ürünü + 21 yabani ot)
- **Test Doğruluğu**: **98.95%**
- **Top-3 Doğruluk**: **99.93%**
- **Top-5 Doğruluk**: **99.97%**

## 📊 Model Performansı

### Test Sonuçları
- **Genel Doğruluk**: 98.95%
- **Tarım Ürünleri Doğruluğu**: 97.95%
- **Yabani Otlar Doğruluğu**: 99.24%
- **F1-Score (Weighted)**: 98.95%

### Eğitim Detayları
- **Epoch Sayısı**: 5
- **En İyi Validation Doğruluğu**: 98.87% (5. epoch)
- **Final Eğitim Doğruluğu**: 99.78%
- **GPU**: NVIDIA H100 80GB HBM3 (lightning.ai Cloud Computing)
- **Eğitim Süresi**: ~22 dakika

## 🚀 Kullanım

### Gereksinimler
```bash
pip install -r requirements.txt
```

### Eğitim

lightning_setup.py çalıştırıldıktan sonra train_lightning.py oluşur.

```bash
python lightning_setup.py
```

ve sonrasında

```bash
python train_lightning.py
```

### Test
Model otomatik olarak test edilir ve sonuçlar `test_results/` klasörüne kaydedilir.

**Eğitilmiş Model**: [HuggingFace'te İndir](https://huggingface.co/emrecorbaci/cwd_best_model) 


## 🌱 Desteklenen Sınıflar

### Tarım Ürünleri (7)
- Bean (Fasulye)
- Corn (Mısır) 
- Peanut (Fıstık)
- Sesame (Susam)
- Perilla
- Red-bean (Kırmızı fasulye)
- Green-gram (Yeşil bezelye)

### Yabani Otlar (21)
- Asian-flatsedge, Bloodscale-sedge, Cockspur-grass
- Cooper-leaf, Early-barnyard-grass, Fall-panicum
- Finger-grass, Foxtail-millet, Goosefoot
- Great-millet, Green-foxtail, Henbit
- Indian-goosegrass, Livid-pigweed, Nipponicus-sedge
- Poa-annua, Proso-millet, Purslane
- Redroot-pigweed, Smooth-pigweed, White-goosefoot

## 📁 Proje Yapısı

```
crop_weed_classification/
├── models/              # Model tanımları ve ağırlıklar
├── data/               # Veri yükleme ve işleme
├── utils/              # Yardımcı fonksiyonlar
├── checkpoints/        # Eğitim checkpointleri
├── test_results/       # Test sonuçları
├── visualizations/     # Grafikler ve görselleştirmeler
├── config_gpu.py       # GPU konfigürasyonu
└── train_lightning.py        # Ana eğitim scripti
data/
├── cwd30/              # CWD30 Veriseti

```

## 📈 Sonuçlar

Proje şu çıktıları üretir:
- **Confusion Matrix**: Sınıf bazlı performans matrisi
- **ROC Curves**: Her sınıf için ROC eğrileri 
- **Precision-Recall**: Precision-Recall eğrileri
- **Training Curves**: Eğitim sürecinin grafiksel gösterimi
- **Metrics**: Detaylı performans metrikleri

Tüm sonuçlar `visualizations/` klasöründe görselleştirmeler ile birlikte saklanır.

## 🎯 Kullanım Alanları

- **Hassas Tarım**: Tarla üzerinde yabani ot tespiti
- **Otomatik İlaçlama**: Sadece yabani otlara müdahale
- **Tarım Robotları**: Otonom tarım araçları için görü sistemi
- **Mahsul Analizi**: Tarla verimi ve kalite değerlendirmesi

## 📚 Atıf / Citation

Bu projede [CWD30 veri seti](https://github.com/Mr-TalhaIlyas/CWD30) kullanılmıştır. Lütfen aşağıdaki makaleleri atıf gösterin:

```bibtex
@article{ilyas2025cwd30,
  title={CWD30: A new benchmark dataset for crop weed recognition in precision agriculture},
  author={Ilyas, Talha and Arsa, Dewa Made Sri and Ahmad, Khubaib and Lee, Jonghoon and Won, Okjae and Lee, Hyeonsu and Kim, Hyongsuk and Park, Dong Sun},
  journal={Computers and Electronics in Agriculture},
  volume={229},
  pages={109737},
  year={2025},
  publisher={Elsevier}
}
```

**Veri Seti**: [CWD30 Dataset Repository](https://github.com/Mr-TalhaIlyas/CWD30)  
**Makale**: [arXiv:2305.10084](https://arxiv.org/abs/2305.10084)

## 🙏 Teşekkürler

Bu projeyi mümkün kılan [CWD30 veri seti](https://github.com/Mr-TalhaIlyas/CWD30) geliştiricilerine teşekkürler. CWD30, **219,770+ yüksek çözünürlüklü görüntü** ile tarım alanında en kapsamlı veri setlerinden biridir. 