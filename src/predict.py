"""
Prediction module for text classification.
Provides functions to predict text categories using trained models.
"""

import joblib
import numpy as np
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_prep import TextPreprocessor

class TextPredictor:
    """Text classification predictor."""
    
    def __init__(self, model_path, vectorizer_path, preprocessor_path):
        """Initialize predictor with trained components."""
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.class_labels = ['World', 'Sports', 'Business', 'Sci/Tech']
        
    def predict(self, text):
        """Predict category for a single text."""
        processed_text = self.preprocessor.preprocess_text(text)
        
        text_features = self.vectorizer.transform([processed_text])
        
        prediction = self.model.predict(text_features)[0]
        probability = self.model.predict_proba(text_features)[0]
        
        return {
            'predicted_class': prediction,
            'predicted_label': self.class_labels[prediction],
            'confidence': probability[prediction],
            'all_probabilities': {
                label: prob for label, prob in zip(self.class_labels, probability)
            }
        }
    
    def predict_batch(self, texts):
        """Predict categories for multiple texts."""
        results = []
        for text in texts:
            result = self.predict(text)
            results.append(result)
        return results
    
    def get_tfidf_features(self, text, top_n=20):
        """Get TF-IDF features for a text as a DataFrame."""
        processed_text = self.preprocessor.preprocess_text(text)
        
        text_features = self.vectorizer.transform([processed_text])
        
        feature_names = self.vectorizer.get_feature_names_out()
        
        tfidf_values = text_features.toarray()[0]
        
        tfidf_df = pd.DataFrame({
            'feature': feature_names,
            'tfidf_score': tfidf_values
        })
        
        tfidf_df = tfidf_df[tfidf_df['tfidf_score'] > 0].sort_values('tfidf_score', ascending=False)
        
        return tfidf_df.head(top_n)
    
    def get_tfidf_matrix(self, texts, max_features=50):
        """Get TF-IDF matrix for multiple texts as a DataFrame."""
        processed_texts = [self.preprocessor.preprocess_text(text) for text in texts]
        
        text_features = self.vectorizer.transform(processed_texts)
        
        feature_names = self.vectorizer.get_feature_names_out()
        
        tfidf_matrix = pd.DataFrame(
            text_features.toarray(),
            columns=feature_names,
            index=[f"Text_{i+1}" for i in range(len(texts))]
        )
        
        non_zero_features = tfidf_matrix.columns[tfidf_matrix.sum() > 0]
        tfidf_matrix = tfidf_matrix[non_zero_features]
        
        feature_scores = tfidf_matrix.sum().sort_values(ascending=False)
        top_features = feature_scores.head(max_features).index
        
        return tfidf_matrix[top_features]

def load_predictor():
    """Load the trained predictor."""
    try:
        results = joblib.load('models/training_results.pkl')
        model_path = results['model_path']
        vectorizer_path = results['vectorizer_path']
        preprocessor_path = results['preprocessor_path']
        
        predictor = TextPredictor(model_path, vectorizer_path, preprocessor_path)
        print(f"Loaded predictor with model: {results['best_model']}")
        return predictor
        
    except FileNotFoundError:
        print("Error: Trained models not found. Please run training first.")
        return None

def predict_text(text):
    """Predict category for a single text (convenience function)."""
    predictor = load_predictor()
    if predictor is None:
        return None
    
    return predictor.predict(text)

def interactive_prediction():
    """Interactive prediction interface."""
    print("=== Text Classification Predictor ===")
    print("Enter text to classify (type 'quit' to exit)")
    print("Classes: World, Sports, Business, Sci/Tech")
    print("-" * 50)
    
    predictor = load_predictor()
    if predictor is None:
        return
    
    while True:
        text = input("\nEnter text: ").strip()
        
        if text.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
            
        if not text:
            print("Please enter some text.")
            continue
            
        try:
            result = predictor.predict(text)
            
            print(f"\nPrediction: {result['predicted_label']}")
            print(f"Confidence: {result['confidence']:.3f}")
            print("\nAll class probabilities:")
            for label, prob in result['all_probabilities'].items():
                print(f"  {label}: {prob:.3f}")
                
        except Exception as e:
            print(f"Error making prediction: {e}")

def demo_predictions():
    """Run demo predictions on sample texts."""
    print("=== Demo Predictions ===")
    
    predictor = load_predictor()
    if predictor is None:
        return
    
    sample_texts = [
        "The stock market reached new highs today as investors showed confidence in the economy.",
        "The team won the championship after an exciting game that went into overtime.",
        "Scientists discovered a new planet that could potentially support life.",
        "The president met with world leaders to discuss global trade agreements."
    ]
    
    print("Running predictions on sample texts...\n")
    
    for i, text in enumerate(sample_texts, 1):
        print(f"Sample {i}: {text[:100]}...")
        result = predictor.predict(text)
        print(f"Predicted: {result['predicted_label']} (confidence: {result['confidence']:.3f})")
        print("-" * 50)

def demo_tfidf_features():
    """Demonstrate TF-IDF features for sample texts."""
    print("=== TF-IDF Features Demo ===")
    
    predictor = load_predictor()
    if predictor is None:
        return
    
   
    sample_texts = [
        "The stock market reached new highs today as investors showed confidence in the economy.",
        "The team won the championship after an exciting game that went into overtime.",
        "Scientists discovered a new planet that could potentially support life.",
        "The president met with world leaders to discuss global trade agreements."
    ]
    
    print("TF-IDF Features for individual texts:\n")
    
    for i, text in enumerate(sample_texts, 1):
        print(f"Text {i}: {text}")
        print(f"Predicted: {predictor.predict(text)['predicted_label']}")
        
        tfidf_features = predictor.get_tfidf_features(text, top_n=10)
        print(f"Top 10 TF-IDF features:")
        print(tfidf_features.to_string(index=False))
        print("-" * 80)
    
    print("\nTF-IDF Matrix for all texts (top 20 features):")
    tfidf_matrix = predictor.get_tfidf_matrix(sample_texts, max_features=20)
    print(tfidf_matrix.round(4))

def main():
    """Main prediction interface."""
    import sys
    
    if len(sys.argv) > 1:
        text = ' '.join(sys.argv[1:])
        result = predict_text(text)
        if result:
            print(f"Text: {text}")
            print(f"Predicted: {result['predicted_label']}")
            print(f"Confidence: {result['confidence']:.3f}")
    else:
        print("Choose mode:")
        print("1. Interactive prediction")
        print("2. Demo predictions")
        print("3. TF-IDF features demo")
        
        choice = input("Enter choice (1, 2, or 3): ").strip()
        
        if choice == '1':
            interactive_prediction()
        elif choice == '2':
            demo_predictions()
        elif choice == '3':
            demo_tfidf_features()
        else:
            print("Invalid choice. Running interactive mode...")
            interactive_prediction()

if __name__ == "__main__":
    main()
