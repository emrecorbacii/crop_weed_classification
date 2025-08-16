"""
Lightning.ai Visualization Utilities for CWD30 Training
"""

import matplotlib
matplotlib.use('Agg')  # Lightning.ai için non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.preprocessing import label_binarize
from itertools import cycle

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_training_plots(history, save_dir="visualizations"):
    """Training history görselleştirme"""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    epochs = history['epochs']
    train_loss = history['train_loss']
    val_loss = history['val_loss']
    train_acc = history['train_acc']
    val_acc = history['val_acc']
    lr_history = history.get('lr', [])
    
    # 1. Loss & Accuracy Plot
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Loss plot
    ax1.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2, marker='o')
    ax1.plot(epochs, val_loss, 'r-', label='Val Loss', linewidth=2, marker='s')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2.plot(epochs, train_acc, 'b-', label='Train Acc', linewidth=2, marker='o')
    ax2.plot(epochs, val_acc, 'r-', label='Val Acc', linewidth=2, marker='s')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training & Validation Accuracy')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Best accuracy marker
    best_val_idx = np.argmax(val_acc)
    ax2.plot(epochs[best_val_idx], val_acc[best_val_idx], 'go', markersize=12, 
             label=f'Best: {val_acc[best_val_idx]:.2f}% (Epoch {epochs[best_val_idx]})')
    ax2.legend()
    
    # Learning rate plot
    if lr_history:
        ax3.plot(epochs, lr_history, 'g-', linewidth=2, marker='^')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_title('Learning Rate Schedule')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No LR data', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Learning Rate Schedule')
    
    # Overfitting analysis
    train_val_gap = [t - v for t, v in zip(train_acc, val_acc)]
    ax4.plot(epochs, train_val_gap, 'purple', linewidth=2, marker='d')
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Train - Val Accuracy (%)')
    ax4.set_title('Overfitting Analysis (Train-Val Gap)')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Training curves saved: {save_dir}/training_curves.png")

def create_performance_plots(results, config, save_dir="visualizations"):
    """Performance analysis plots"""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    # 1. Confusion Matrix
    if 'confusion_matrix' in results:
        plt.figure(figsize=(14, 12))
        cm = results['confusion_matrix']
        cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        cm_norm = np.nan_to_num(cm_norm)
        
        sns.heatmap(cm_norm, 
                   annot=False, 
                   cmap='Blues', 
                   xticklabels=config.CWD30_CLASSES,
                   yticklabels=config.CWD30_CLASSES,
                   cbar_kws={'label': 'Normalized Count'})
        
        plt.title('CWD30 Classification Confusion Matrix', fontsize=16)
        plt.xlabel('Predicted Class', fontsize=12)
        plt.ylabel('True Class', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(save_dir / 'confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Confusion matrix saved: {save_dir}/confusion_matrix.png")
    
    # 2. Per-class accuracy chart
    if 'class_accuracies' in results:
        plt.figure(figsize=(16, 8))
        
        classes = config.CWD30_CLASSES
        accuracies = results['class_accuracies']
        
        # Color by category
        colors = ['green' if cls in config.CROP_CLASSES else 'orange' for cls in classes]
        
        bars = plt.bar(range(len(classes)), accuracies, color=colors, alpha=0.7)
        plt.xlabel('Classes')
        plt.ylabel('Accuracy')
        plt.title('Per-Class Accuracy Breakdown')
        plt.xticks(range(len(classes)), classes, rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for i, (bar, acc) in enumerate(zip(bars, accuracies)):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.2f}', ha='center', va='bottom', fontsize=8)
        
        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='green', alpha=0.7, label='Crops'),
            Patch(facecolor='orange', alpha=0.7, label='Weeds')
        ]
        plt.legend(handles=legend_elements)
        
        plt.tight_layout()
        plt.savefig(save_dir / 'per_class_accuracy.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📊 Per-class accuracy saved: {save_dir}/per_class_accuracy.png")
    
    # 3. Category comparison
    plt.figure(figsize=(10, 6))
    
    categories = ['Crops', 'Weeds', 'Overall']
    accuracies_cat = [
        results['crop_metrics']['accuracy'],
        results['weed_metrics']['accuracy'], 
        results['accuracy']
    ]
    colors_cat = ['green', 'orange', 'blue']
    
    bars = plt.bar(categories, accuracies_cat, color=colors_cat, alpha=0.7)
    plt.ylabel('Accuracy')
    plt.title('Category-wise Performance Comparison')
    plt.ylim(0, 1)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies_cat):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}\n({acc*100:.1f}%)', ha='center', va='bottom')
    
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(save_dir / 'category_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Category comparison saved: {save_dir}/category_comparison.png")

def create_metrics_summary_plot(train_results, val_results, test_results, save_dir="visualizations"):
    """Train/Val/Test metrics comparison"""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Overall metrics
    metrics = ['Accuracy', 'F1-Weighted', 'F1-Macro', 'Precision', 'Recall']
    train_vals = [train_results['accuracy'], train_results['f1_weighted'], 
                  train_results['f1_macro'], train_results['precision'], train_results['recall']]
    val_vals = [val_results['accuracy'], val_results['f1_weighted'], 
                val_results['f1_macro'], val_results['precision'], val_results['recall']]
    test_vals = [test_results['accuracy'], test_results['f1_weighted'], 
                 test_results['f1_macro'], test_results['precision'], test_results['recall']]
    
    x = np.arange(len(metrics))
    width = 0.25
    
    ax1.bar(x - width, train_vals, width, label='Train', alpha=0.8, color='blue')
    ax1.bar(x, val_vals, width, label='Validation', alpha=0.8, color='orange') 
    ax1.bar(x + width, test_vals, width, label='Test', alpha=0.8, color='green')
    
    ax1.set_xlabel('Metrics')
    ax1.set_ylabel('Score')
    ax1.set_title('Train/Val/Test Performance Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Top-k accuracies
    if all('top_3_accuracy' in r for r in [train_results, val_results, test_results]):
        top_k_metrics = ['Top-1', 'Top-3', 'Top-5']
        train_topk = [train_results['accuracy'], train_results['top_3_accuracy'], train_results['top_5_accuracy']]
        val_topk = [val_results['accuracy'], val_results['top_3_accuracy'], val_results['top_5_accuracy']]
        test_topk = [test_results['accuracy'], test_results['top_3_accuracy'], test_results['top_5_accuracy']]
        
        x2 = np.arange(len(top_k_metrics))
        
        ax2.bar(x2 - width, train_topk, width, label='Train', alpha=0.8, color='blue')
        ax2.bar(x2, val_topk, width, label='Validation', alpha=0.8, color='orange')
        ax2.bar(x2 + width, test_topk, width, label='Test', alpha=0.8, color='green')
        
        ax2.set_xlabel('Top-K Accuracy')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Top-K Accuracy Comparison')
        ax2.set_xticks(x2)
        ax2.set_xticklabels(top_k_metrics)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'metrics_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Metrics comparison saved: {save_dir}/metrics_comparison.png")

def create_roc_curves(results, config, save_dir="visualizations"):
    """ROC Curves için comprehensive visualization"""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    if 'scores' not in results or 'labels' not in results:
        print("⚠️ ROC curves için scores ve labels gerekli")
        return
    
    labels = np.array(results['labels'])
    scores = np.array(results['scores'])  # Softmax probabilities
    n_classes = len(config.CWD30_CLASSES)
    
    # 1. Multi-class ROC curves
    plt.figure(figsize=(16, 12))
    
    # Binarize labels for multi-class ROC
    y_test_bin = label_binarize(labels, classes=list(range(n_classes)))
    
    # Compute ROC curve and ROC area for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], scores[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    # Compute micro-average ROC curve
    fpr["micro"], tpr["micro"], _ = roc_curve(np.array(y_test_bin).ravel(), np.array(scores).ravel())  # type: ignore
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    
    # Compute macro-average ROC curve
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])
    
    # Plot all ROC curves
    plt.figure(figsize=(12, 10))
    
    # Plot micro and macro averages
    plt.plot(fpr["micro"], tpr["micro"],
             label=f'Micro-average ROC (AUC = {roc_auc["micro"]:.3f})',
             color='deeppink', linestyle=':', linewidth=4)
    
    plt.plot(fpr["macro"], tpr["macro"],
             label=f'Macro-average ROC (AUC = {roc_auc["macro"]:.3f})',
             color='navy', linestyle=':', linewidth=4)
    
    # Plot individual class ROC curves (only top 10 for readability)
    colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green', 
                   'purple', 'brown', 'pink', 'gray', 'olive'])
    
    # Sort classes by AUC for better visualization
    class_aucs = [(i, roc_auc[i]) for i in range(n_classes)]
    class_aucs.sort(key=lambda x: x[1], reverse=True)
    
    for i, (class_idx, auc_score) in enumerate(class_aucs[:10]):  # Top 10 classes
        color = next(colors)
        plt.plot(fpr[class_idx], tpr[class_idx], color=color, lw=2,
                label=f'{config.CWD30_CLASSES[class_idx]} (AUC = {auc_score:.3f})')
    
    # Plot random classifier line
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multi-Class ROC Curves (Top 10 Classes)')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'roc_curves_multiclass.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Multi-class ROC curves saved: {save_dir}/roc_curves_multiclass.png")
    
    # 2. Crop vs Weed Binary ROC
    plt.figure(figsize=(10, 8))
    
    # Create binary labels: 1 for crops, 0 for weeds
    crop_indices = [config.CLASS_TO_IDX[cls] for cls in config.CROP_CLASSES if cls in config.CLASS_TO_IDX]
    binary_labels = np.array([1 if label in crop_indices else 0 for label in labels])
    
    # Sum probabilities for crop vs weed
    crop_probs = scores[:, crop_indices].sum(axis=1)
    weed_probs = 1 - crop_probs
    
    # ROC for crop vs weed
    fpr_binary, tpr_binary, _ = roc_curve(binary_labels, crop_probs)
    roc_auc_binary = auc(fpr_binary, tpr_binary)
    
    plt.plot(fpr_binary, tpr_binary, color='green', lw=3,
             label=f'Crops vs Weeds (AUC = {roc_auc_binary:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve: Crops vs Weeds Classification')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    # Add performance text
    plt.text(0.6, 0.2, f'AUC = {roc_auc_binary:.3f}', fontsize=14, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(save_dir / 'roc_curve_crops_vs_weeds.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Crops vs Weeds ROC saved: {save_dir}/roc_curve_crops_vs_weeds.png")
    
    # 3. Per-class AUC summary chart
    plt.figure(figsize=(16, 8))
    
    class_names = [config.CWD30_CLASSES[i] for i in range(n_classes)]
    auc_values = [roc_auc[i] for i in range(n_classes)]
    
    # Color by category
    colors = ['green' if cls in config.CROP_CLASSES else 'orange' for cls in class_names]
    
    # Sort by AUC
    sorted_data = sorted(zip(class_names, auc_values, colors), key=lambda x: x[1], reverse=True)
    sorted_names, sorted_aucs, sorted_colors = zip(*sorted_data)
    
    bars = plt.bar(range(len(sorted_names)), sorted_aucs, color=sorted_colors, alpha=0.7)
    plt.xlabel('Classes')
    plt.ylabel('AUC Score')
    plt.title('Per-Class AUC Scores (Sorted)')
    plt.xticks(range(len(sorted_names)), sorted_names, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Random Baseline')
    
    # Add value labels on bars
    for i, (bar, auc_val) in enumerate(zip(bars, sorted_aucs)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{auc_val:.3f}', ha='center', va='bottom', fontsize=8)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='green', alpha=0.7, label='Crops'),
        Patch(facecolor='orange', alpha=0.7, label='Weeds'),
        plt.Line2D([0], [0], color='red', linestyle='--', label='Random Baseline')  # type: ignore
    ]
    plt.legend(handles=legend_elements)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'per_class_auc_scores.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Per-class AUC scores saved: {save_dir}/per_class_auc_scores.png")
    
    # 4. ROC statistics summary
    roc_stats = {
        'micro_average_auc': float(roc_auc["micro"]),
        'macro_average_auc': float(roc_auc["macro"]),
        'crops_vs_weeds_auc': float(roc_auc_binary),
        'per_class_auc': {config.CWD30_CLASSES[i]: float(roc_auc[i]) for i in range(n_classes)},
        'best_class': {
            'name': sorted_names[0],
            'auc': float(sorted_aucs[0])
        },
        'worst_class': {
            'name': sorted_names[-1],
            'auc': float(sorted_aucs[-1])
        }
    }
    
    with open(save_dir / 'roc_statistics.json', 'w') as f:
        json.dump(roc_stats, f, indent=2)
    
    print(f"📊 ROC statistics saved: {save_dir}/roc_statistics.json")
    
    return roc_stats

def create_precision_recall_curves(results, config, save_dir="visualizations"):
    """Precision-Recall curves visualization"""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    if 'scores' not in results or 'labels' not in results:
        print("⚠️ PR curves için scores ve labels gerekli")
        return
    
    from sklearn.metrics import precision_recall_curve, average_precision_score
    
    labels = np.array(results['labels'])
    scores = np.array(results['scores'])
    n_classes = len(config.CWD30_CLASSES)
    
    # Binarize labels
    y_test_bin = label_binarize(labels, classes=list(range(n_classes)))
    
    # Compute Precision-Recall curves
    precision = dict()
    recall = dict()
    average_precision = dict()
    
    for i in range(n_classes):
        precision[i], recall[i], _ = precision_recall_curve(y_test_bin[:, i], scores[:, i])
        average_precision[i] = average_precision_score(y_test_bin[:, i], scores[:, i])
    
    # Micro-average
    precision["micro"], recall["micro"], _ = precision_recall_curve(
        np.array(y_test_bin).ravel(), np.array(scores).ravel())  # type: ignore
    average_precision["micro"] = average_precision_score(y_test_bin, scores, average="micro")
    
    # Plot Precision-Recall curves
    plt.figure(figsize=(12, 10))
    
    # Plot micro-average
    plt.plot(recall["micro"], precision["micro"],
             label=f'Micro-average PR (AP = {average_precision["micro"]:.3f})',
             color='gold', linewidth=4)
    
    # Plot top 10 classes by AP score
    class_aps = [(i, average_precision[i]) for i in range(n_classes)]
    class_aps.sort(key=lambda x: x[1], reverse=True)
    
    colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green', 
                   'purple', 'brown', 'pink', 'gray', 'olive'])
    
    for i, (class_idx, ap_score) in enumerate(class_aps[:10]):
        color = next(colors)
        plt.plot(recall[class_idx], precision[class_idx], color=color, lw=2,
                label=f'{config.CWD30_CLASSES[class_idx]} (AP = {ap_score:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves (Top 10 Classes)')
    plt.legend(loc="lower left", fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'precision_recall_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Precision-Recall curves saved: {save_dir}/precision_recall_curves.png")
    
    return average_precision

def create_comprehensive_report(history, train_results, val_results, test_results, config, save_dir="visualizations"):
    """Comprehensive visualization report with ROC"""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)
    
    print(f"\n📊 CREATING COMPREHENSIVE VISUALIZATION REPORT WITH ROC")
    print("=" * 60)
    
    # 1. Training curves
    create_training_plots(history, str(save_dir))
    
    # 2. Performance plots (test results için)
    create_performance_plots(test_results, config, str(save_dir))
    
    # 3. Metrics comparison
    create_metrics_summary_plot(train_results, val_results, test_results, str(save_dir))
    
    # 4. ROC Curves (NEW!)
    roc_stats = create_roc_curves(test_results, config, str(save_dir))
    
    # 5. Precision-Recall Curves (NEW!)
    pr_stats = create_precision_recall_curves(test_results, config, str(save_dir))
    
    # 6. Summary statistics with ROC
    summary = {
        'training': {
            'total_epochs': len(history['epochs']),
            'best_val_acc': max(history['val_acc']),
            'best_epoch': history['val_acc'].index(max(history['val_acc'])) + 1,
            'final_train_acc': history['train_acc'][-1],
            'final_val_acc': history['val_acc'][-1]
        },
        'test_performance': {
            'accuracy': test_results['accuracy'],
            'f1_weighted': test_results['f1_weighted'],
            'top_3_accuracy': test_results.get('top_3_accuracy', 0),
            'top_5_accuracy': test_results.get('top_5_accuracy', 0),
            'crop_accuracy': test_results['crop_metrics']['accuracy'],
            'weed_accuracy': test_results['weed_metrics']['accuracy']
        },
        'roc_analysis': roc_stats if roc_stats else {},
        'precision_recall': {
            'micro_average_ap': float(pr_stats.get('micro', 0)) if pr_stats else 0
        }
    }
    
    with open(save_dir / 'summary_stats.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"✅ All visualizations with ROC saved to: {save_dir}/")
    print(f"📁 Generated files:")
    print(f"   - training_curves.png")
    print(f"   - confusion_matrix.png") 
    print(f"   - per_class_accuracy.png")
    print(f"   - category_comparison.png")
    print(f"   - metrics_comparison.png")
    print(f"   - roc_curves_multiclass.png      🆕 ROC!")
    print(f"   - roc_curve_crops_vs_weeds.png   🆕 Binary ROC!")
    print(f"   - per_class_auc_scores.png       🆕 AUC Summary!")
    print(f"   - precision_recall_curves.png    🆕 PR Curves!")
    print(f"   - roc_statistics.json            🆕 ROC Stats!")
    print(f"   - summary_stats.json")
    
    return summary 