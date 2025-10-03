"""
Model training module for text classification.
Trains multiple classifiers and compares their performance.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from data_prep import main as prepare_data
from models import TextClassifier

def evaluate_model(model, X_test, y_test, class_labels):
    """Evaluate model performance."""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"\n=== {model.model_name} Performance ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=class_labels))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'predictions': y_pred,
        'probabilities': y_pred_proba
    }

def plot_confusion_matrix(y_true, y_pred, class_labels, model_name):
    """Plot confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_labels, yticklabels=class_labels)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'reports/confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
    plt.close()

def compare_models(results):
    """Compare model performance."""
    print("\n=== MODEL COMPARISON ===")
    
    comparison_data = []
    for model_name, metrics in results.items():
        comparison_data.append({
            'Model': model_name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1-Score': metrics['f1_score']
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
    
    print(comparison_df.to_string(index=False, float_format='%.4f'))
    
    plt.figure(figsize=(12, 8))
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(comparison_df))
    width = 0.2
    
    for i, metric in enumerate(metrics):
        plt.bar(x + i*width, comparison_df[metric], width, label=metric)
    
    plt.xlabel('Models')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison')
    plt.xticks(x + width * 1.5, comparison_df['Model'], rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig('reports/model_comparison.png')
    plt.close()
    
    best_model = comparison_df.iloc[0]
    print(f"\nBest performing model: {best_model['Model']}")
    print(f"Best F1-Score: {best_model['F1-Score']:.4f}")
    
    return comparison_df

def train_models():
    """Train multiple models and compare performance."""
    print("Starting model training pipeline...")
    
    print("Preparing data...")
    data = prepare_data()
    
    class_labels = ['World', 'Sports', 'Business', 'Sci/Tech']
    
    models = {
        'Logistic Regression': TextClassifier('Logistic Regression', 
                                            LogisticRegression(random_state=42, max_iter=1000)),
        'Naive Bayes': TextClassifier('Naive Bayes', 
                                    MultinomialNB()),
        'Neural Network': TextClassifier('Neural Network', 
                                        MLPClassifier(hidden_layer_sizes=(100, 50), 
                                                    random_state=42, max_iter=500))
    }
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n{'='*50}")
        print(f"Training and evaluating {model_name}")
        print(f"{'='*50}")
        
        model.train(data['X_train'], data['y_train'])
        
        metrics = evaluate_model(model, data['X_val'], data['y_val'], class_labels)
        results[model_name] = metrics
        
        plot_confusion_matrix(data['y_val'], metrics['predictions'], class_labels, model_name)
        
        model_path = f"models/{model_name.lower().replace(' ', '_')}_model.pkl"
        joblib.dump(model, model_path)
        print(f"Model saved to {model_path}")
    
    comparison_df = compare_models(results)
    
    best_model_name = comparison_df.iloc[0]['Model']
    best_model_path = f"models/{best_model_name.lower().replace(' ', '_')}_model.pkl"
    
    print(f"\nBest model: {best_model_name}")
    print(f"Best model saved to: {best_model_path}")
    
    if data['X_test'] is not None:
        print(f"\n{'='*50}")
        print("Final evaluation on test set with best model")
        print(f"{'='*50}")
        
        best_model = joblib.load(best_model_path)
        test_metrics = evaluate_model(best_model, data['X_test'], data['y_test'], class_labels)
        plot_confusion_matrix(data['y_test'], test_metrics['predictions'], class_labels, f"{best_model_name} (Test Set)")
        
        final_results = {
            'best_model': best_model_name,
            'test_accuracy': test_metrics['accuracy'],
            'test_f1_score': test_metrics['f1_score'],
            'model_path': best_model_path,
            'vectorizer_path': 'models/tfidf_vectorizer.pkl',
            'preprocessor_path': 'models/text_preprocessor.pkl'
        }
        
        joblib.dump(data['vectorizer'], 'models/tfidf_vectorizer.pkl')
        joblib.dump(data['preprocessor'], 'models/text_preprocessor.pkl')
        
        joblib.dump(final_results, 'models/training_results.pkl')
        
        print(f"\nTraining completed successfully!")
        print(f"Best model: {best_model_name}")
        print(f"Test accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test F1-score: {test_metrics['f1_score']:.4f}")
    
    return results, comparison_df

if __name__ == "__main__":
    results, comparison = train_models()
