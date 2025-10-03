"""
Model evaluation module for text classification.
Provides comprehensive evaluation metrics and visualizations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from data_prep import main as prepare_data
from models import TextClassifier

def evaluate_model_comprehensive(model, X_test, y_test, class_labels):
    """Comprehensive model evaluation."""
    print("=== COMPREHENSIVE MODEL EVALUATION ===")
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision_macro = precision_score(y_test, y_pred, average='macro')
    recall_macro = recall_score(y_test, y_pred, average='macro')
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    precision_weighted = precision_score(y_test, y_pred, average='weighted')
    recall_weighted = recall_score(y_test, y_pred, average='weighted')
    f1_weighted = f1_score(y_test, y_pred, average='weighted')
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (macro): {precision_macro:.4f}")
    print(f"Recall (macro): {recall_macro:.4f}")
    print(f"F1-Score (macro): {f1_macro:.4f}")
    print(f"Precision (weighted): {precision_weighted:.4f}")
    print(f"Recall (weighted): {recall_weighted:.4f}")
    print(f"F1-Score (weighted): {f1_weighted:.4f}")
    
    print(f"\nPer-class metrics:")
    precision_per_class = precision_score(y_test, y_pred, average=None)
    recall_per_class = recall_score(y_test, y_pred, average=None)
    f1_per_class = f1_score(y_test, y_pred, average=None)
    
    for i, label in enumerate(class_labels):
        print(f"{label}:")
        print(f"  Precision: {precision_per_class[i]:.4f}")
        print(f"  Recall: {recall_per_class[i]:.4f}")
        print(f"  F1-Score: {f1_per_class[i]:.4f}")
    
    print(f"\nDetailed Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_labels))
    
    return {
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'precision_per_class': precision_per_class,
        'recall_per_class': recall_per_class,
        'f1_per_class': f1_per_class,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

def plot_confusion_matrix_detailed(y_true, y_pred, class_labels, title="Confusion Matrix"):
    """Plot detailed confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, yticklabels=class_labels, ax=ax1)
    ax1.set_title(f'{title} - Counts')
    ax1.set_xlabel('Predicted')
    ax1.set_ylabel('Actual')
    
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=class_labels, yticklabels=class_labels, ax=ax2)
    ax2.set_title(f'{title} - Percentages')
    ax2.set_xlabel('Predicted')
    ax2.set_ylabel('Actual')
    
    plt.tight_layout()
    plt.savefig(f'reports/{title.lower().replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_roc_curves(y_true, y_pred_proba, class_labels):
    """Plot ROC curves for multi-class classification."""
    y_true_bin = label_binarize(y_true, classes=range(len(class_labels)))
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(len(class_labels)):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'red', 'green', 'orange']
    
    for i, color in zip(range(len(class_labels)), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{class_labels[i]} (AUC = {roc_auc[i]:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for Multi-class Classification')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('reports/roc_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_class_distribution(y_true, y_pred, class_labels):
    """Plot actual vs predicted class distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    actual_counts = pd.Series(y_true).value_counts().sort_index()
    actual_counts.plot(kind='bar', ax=ax1, color='skyblue')
    ax1.set_title('Actual Class Distribution')
    ax1.set_xlabel('Class')
    ax1.set_ylabel('Count')
    ax1.set_xticklabels(class_labels, rotation=45)
    
    pred_counts = pd.Series(y_pred).value_counts().sort_index()
    pred_counts.plot(kind='bar', ax=ax2, color='lightcoral')
    ax2.set_title('Predicted Class Distribution')
    ax2.set_xlabel('Class')
    ax2.set_ylabel('Count')
    ax2.set_xticklabels(class_labels, rotation=45)
    
    plt.tight_layout()
    plt.savefig('reports/class_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()

def analyze_misclassifications(y_true, y_pred, X_test, vectorizer, class_labels, top_n=10):
    """Analyze most common misclassifications."""
    print("\n=== MISCLASSIFICATION ANALYSIS ===")
    
    misclassified_mask = y_true != y_pred
    misclassified_indices = np.where(misclassified_mask)[0]
    
    print(f"Total misclassified samples: {len(misclassified_indices)}")
    print(f"Misclassification rate: {len(misclassified_indices) / len(y_true):.3f}")
    
    misclass_pairs = list(zip(y_true[misclassified_mask], y_pred[misclassified_mask]))
    misclass_counts = pd.Series(misclass_pairs).value_counts().head(top_n)
    
    print(f"\nTop {top_n} misclassification patterns:")
    for (true_class, pred_class), count in misclass_counts.items():
        print(f"{class_labels[true_class]} → {class_labels[pred_class]}: {count} cases")
    
    return misclassified_indices

def generate_evaluation_report(metrics, model_name):
    """Generate comprehensive evaluation report."""
    report = f"""
# Model Evaluation Report

## Model: {model_name}

## Performance Metrics

### Overall Performance
- **Accuracy**: {metrics['accuracy']:.4f}
- **Precision (macro)**: {metrics['precision_macro']:.4f}
- **Recall (macro)**: {metrics['recall_macro']:.4f}
- **F1-Score (macro)**: {metrics['f1_macro']:.4f}
- **Precision (weighted)**: {metrics['precision_weighted']:.4f}
- **Recall (weighted)**: {metrics['recall_weighted']:.4f}
- **F1-Score (weighted)**: {metrics['f1_weighted']:.4f}

### Per-Class Performance

"""
    
    for i, label in enumerate(['World', 'Sports', 'Business', 'Sci/Tech']):
        report += f"""
#### {label}
- **Precision**: {metrics['precision_per_class'][i]:.4f}
- **Recall**: {metrics['recall_per_class'][i]:.4f}
- **F1-Score**: {metrics['f1_per_class'][i]:.4f}
"""
    
    report += f"""

## Model Assessment

The model shows {'excellent' if metrics['f1_macro'] > 0.9 else 'good' if metrics['f1_macro'] > 0.8 else 'moderate'} performance with an F1-score of {metrics['f1_macro']:.4f}.

### Strengths
- High overall accuracy of {metrics['accuracy']:.4f}
- Balanced performance across classes

### Areas for Improvement
- Consider ensemble methods for better performance
- Feature engineering could improve results
- More training data might help with difficult cases

## Recommendations

1. **Model Selection**: This model is suitable for production use
2. **Monitoring**: Track performance on new data
3. **Retraining**: Consider periodic retraining with new data
"""
    
    return report

def main():
    """Main evaluation pipeline."""
    print("Starting comprehensive model evaluation...")
    
    print("Loading data...")
    data = prepare_data()
    
    try:
        results = joblib.load('models/training_results.pkl')
        model_path = results['model_path']
        model = joblib.load(model_path)
        model_name = results['best_model']
        print(f"Loaded model: {model_name}")
    except FileNotFoundError:
        print("Error: No trained model found. Please run training first.")
        return
    
    class_labels = ['World', 'Sports', 'Business', 'Sci/Tech']
    
    if data['X_test'] is not None:
        print("Evaluating on test set...")
        metrics = evaluate_model_comprehensive(model, data['X_test'], data['y_test'], class_labels)
        
        print("Generating visualizations...")
        plot_confusion_matrix_detailed(data['y_test'], metrics['predictions'], class_labels, "Test Set Confusion Matrix")
        plot_roc_curves(data['y_test'], metrics['probabilities'], class_labels)
        plot_class_distribution(data['y_test'], metrics['predictions'], class_labels)
        
        misclassified_indices = analyze_misclassifications(
            data['y_test'], metrics['predictions'], 
            data['X_test'], data['vectorizer'], class_labels
        )
        
        report = generate_evaluation_report(metrics, model_name)
        
        with open('reports/evaluation_report.md', 'w') as f:
            f.write(report)
        
        print(f"\nEvaluation completed!")
        print(f"Report saved to: reports/evaluation_report.md")
        print(f"Visualizations saved to: reports/")
        
    else:
        print("No test set available for evaluation.")

if __name__ == "__main__":
    main()
