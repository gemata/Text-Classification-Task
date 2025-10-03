"""
Shared model classes for text classification.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier

class TextClassifier:
    """Text classification model wrapper."""
    
    def __init__(self, model_name, model):
        self.model_name = model_name
        self.model = model
        self.is_trained = False
        
    def train(self, X_train, y_train):
        """Train the model."""
        print(f"Training {self.model_name}...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print(f"{self.model_name} training completed!")
        
    def predict(self, X):
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
        
    def predict_proba(self, X):
        """Get prediction probabilities."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict_proba(X)
