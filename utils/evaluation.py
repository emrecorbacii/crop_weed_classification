"""
Evaluation utilities for CWD30 Classification
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, top_k_accuracy_score
)
from tqdm import tqdm
import json
from pathlib import Path

def evaluate_model(model, dataloader, device, config):
    """Modeli değerlendir ve detaylı sonuçlar döndür"""
    
    print(f"🚀 Model değerlendirme başlatılıyor...")
    print(f"🔧 Device: {device}")
    print(f"📊 Test batch sayısı: {len(dataloader)}")
    
    model.eval()
    all_predictions = []
    all_labels = []
    all_scores = []
    all_paths = []
    
    with torch.no_grad():
        for batch_idx, (images, labels, paths) in enumerate(tqdm(dataloader, desc='Evaluating')):
            images = images.to(device)
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(images)
            predictions = outputs.argmax(1)
            scores = torch.softmax(outputs, dim=1)
            
            # Sonuçları topla
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_scores.extend(scores.cpu().numpy())
            all_paths.extend(paths)
    
    # Metrikleri hesapla
    results = calculate_metrics(
        all_labels, all_predictions, all_scores, 
        config.CWD30_CLASSES, config.TEST_CONFIG['top_k_accuracies']
    )
    
    # Kategori bazında analiz
    crop_results = calculate_category_metrics(
        all_labels, all_predictions, config.CWD30_CLASSES, 
        config.CROP_CLASSES, config.CLASS_TO_IDX, "Crops"
    )
    
    weed_results = calculate_category_metrics(
        all_labels, all_predictions, config.CWD30_CLASSES,
        config.WEED_CLASSES, config.CLASS_TO_IDX, "Weeds"
    )
    
    # Sonuçları birleştir
    results.update({
        'crop_metrics': crop_results,
        'weed_metrics': weed_results,
        'predictions': all_predictions,
        'labels': all_labels,
        'scores': all_scores,
        'paths': all_paths
    })
    
    return results

def calculate_metrics(labels, predictions, scores, classes, top_k_list=[1, 3, 5]):
    """Detaylı metrikler hesapla"""
    
    num_classes = len(classes)
    
    # Basic metrics
    accuracy = accuracy_score(labels, predictions)
    f1_weighted = f1_score(labels, predictions, average='weighted', zero_division='warn')  # type: ignore
    f1_macro = f1_score(labels, predictions, average='macro', zero_division='warn')      # type: ignore
    precision = precision_score(labels, predictions, average='weighted', zero_division='warn')  # type: ignore
    recall = recall_score(labels, predictions, average='weighted', zero_division='warn')        # type: ignore
    
    # Top-k accuracies
    top_k_accs = {}
    for k in top_k_list:
        if k <= num_classes:
            top_k_acc = top_k_accuracy_score(
                labels, scores, k=k, labels=np.arange(num_classes)
            )
            top_k_accs[f'top_{k}_accuracy'] = top_k_acc
    
    # Confusion matrix
    cm = confusion_matrix(labels, predictions, labels=np.arange(num_classes))
    
    # Per-class accuracy
    class_accuracies = cm.diagonal() / cm.sum(axis=1)
    class_accuracies = np.nan_to_num(class_accuracies)  # NaN'ları 0 yap
    
    # Classification report
    class_report = classification_report(
        labels, predictions, 
        target_names=classes,
        labels=np.arange(num_classes),
        output_dict=True,
        zero_division='warn'  # type: ignore
    )
    
    metrics = {
        'accuracy': accuracy,
        'f1_weighted': f1_weighted,
        'f1_macro': f1_macro,
        'precision': precision,
        'recall': recall,
        'confusion_matrix': cm,
        'class_accuracies': class_accuracies,
        'classification_report': class_report,
        **top_k_accs
    }
    
    return metrics

def calculate_category_metrics(labels, predictions, all_classes, category_classes, class_to_idx, category_name):
    """Kategori bazında (Crop/Weed) metrikler hesapla"""
    
    # Bu kategoriye ait indeksleri bul
    category_indices = [class_to_idx[cls] for cls in category_classes if cls in class_to_idx]
    
    # Bu kategoriye ait örnekleri filtrele
    category_mask = np.isin(labels, category_indices)
    
    if not np.any(category_mask):
        return {
            'count': 0,
            'accuracy': 0.0,
            'f1_score': 0.0
        }
    
    category_labels = np.array(labels)[category_mask]
    category_predictions = np.array(predictions)[category_mask]
    
    # Metrikler
    accuracy = accuracy_score(category_labels, category_predictions)
    f1 = f1_score(category_labels, category_predictions, average='weighted', zero_division='warn')  # type: ignore
    
    return {
        'count': len(category_labels),
        'accuracy': accuracy,
        'f1_score': f1,
        'classes': category_classes
    }

def print_results(results, config):
    """Sonuçları güzel formatta yazdır"""
    
    print(f"\n🎯 MODEL DEĞERLENDİRME SONUÇLARI")
    print("=" * 60)
    
    # Ana metrikler
    print(f"📊 Genel Metrikler:")
    print(f"   Accuracy      : {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"   F1 Weighted   : {results['f1_weighted']:.4f}")
    print(f"   F1 Macro      : {results['f1_macro']:.4f}")
    print(f"   Precision     : {results['precision']:.4f}")
    print(f"   Recall        : {results['recall']:.4f}")
    
    # Top-k accuracies
    for k in config.TEST_CONFIG['top_k_accuracies']:
        key = f'top_{k}_accuracy'
        if key in results:
            print(f"   Top-{k} Accuracy : {results[key]:.4f} ({results[key]*100:.2f}%)")
    
    # Kategori metrikleri
    print(f"\n🌾 Tarım Ürünleri ({results['crop_metrics']['count']} örnek):")
    print(f"   Accuracy: {results['crop_metrics']['accuracy']:.4f} ({results['crop_metrics']['accuracy']*100:.2f}%)")
    print(f"   F1 Score: {results['crop_metrics']['f1_score']:.4f}")
    
    print(f"\n🌿 Yabani Otlar ({results['weed_metrics']['count']} örnek):")
    print(f"   Accuracy: {results['weed_metrics']['accuracy']:.4f} ({results['weed_metrics']['accuracy']*100:.2f}%)")
    print(f"   F1 Score: {results['weed_metrics']['f1_score']:.4f}")
    
    # En iyi ve en kötü sınıflar
    class_accs = results['class_accuracies']
    sorted_indices = np.argsort(class_accs)[::-1]
    
    print(f"\n🏆 EN İYİ SINIFLAR (Top 10):")
    for i in range(min(10, len(sorted_indices))):
        idx = sorted_indices[i]
        if idx < len(config.CWD30_CLASSES) and not np.isnan(class_accs[idx]):
            class_name = config.CWD30_CLASSES[idx]
            category = "🌾" if class_name in config.CROP_CLASSES else "🌿"
            acc = class_accs[idx]
            print(f"   {i+1:2d}. {category} {class_name:20s}: {acc:.3f} ({acc*100:.1f}%)")
    
    print(f"\n⚠️ ZORLUKLI SINIFLAR (Bottom 5):")
    for i in range(min(5, len(sorted_indices))):
        idx = sorted_indices[-(i+1)]
        if idx < len(config.CWD30_CLASSES) and not np.isnan(class_accs[idx]):
            class_name = config.CWD30_CLASSES[idx]
            category = "🌾" if class_name in config.CROP_CLASSES else "🌿"
            acc = class_accs[idx]
            print(f"   {class_name:20s}: {acc:.3f} ({acc*100:.1f}%)")

def save_results(results, config, save_dir="results"):
    """Sonuçları dosyaya kaydet"""
    
    save_path = Path(save_dir)
    save_path.mkdir(exist_ok=True)
    
    # JSON formatında metrikler
    metrics_to_save = {
        'accuracy': float(results['accuracy']),
        'f1_weighted': float(results['f1_weighted']),
        'f1_macro': float(results['f1_macro']),
        'precision': float(results['precision']),
        'recall': float(results['recall']),
        'crop_metrics': {
            'count': int(results['crop_metrics']['count']),
            'accuracy': float(results['crop_metrics']['accuracy']),
            'f1_score': float(results['crop_metrics']['f1_score'])
        },
        'weed_metrics': {
            'count': int(results['weed_metrics']['count']),
            'accuracy': float(results['weed_metrics']['accuracy']),
            'f1_score': float(results['weed_metrics']['f1_score'])
        },
        'class_accuracies': [float(x) for x in results['class_accuracies']],
        'classes': config.CWD30_CLASSES
    }
    
    # Top-k accuracies ekle
    for k in config.TEST_CONFIG['top_k_accuracies']:
        key = f'top_{k}_accuracy'
        if key in results:
            metrics_to_save[key] = float(results[key])
    
    # JSON kaydet
    with open(save_path / "metrics.json", 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    
    # Confusion matrix kaydet
    if config.TEST_CONFIG.get('save_confusion_matrix', True):
        plot_confusion_matrix(
            results['confusion_matrix'], 
            config.CWD30_CLASSES,
            save_path / "confusion_matrix.png"
        )
    
    print(f"✅ Sonuçlar kaydedildi: {save_path}")

def plot_confusion_matrix(cm, classes, save_path=None, figsize=(12, 10)):
    """Confusion matrix'i görselleştir"""
    
    plt.figure(figsize=figsize)
    
    # Normalize confusion matrix
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)
    
    # Plot
    sns.heatmap(cm_norm, 
                annot=False,  # Çok fazla sınıf olduğu için rakamları gösterme
                cmap='Blues',
                xticklabels=classes,
                yticklabels=classes,
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title('CWD30 Classification Confusion Matrix')
    plt.xlabel('Predicted Class')
    plt.ylabel('True Class')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Confusion matrix kaydedildi: {save_path}")
    
    plt.show() 