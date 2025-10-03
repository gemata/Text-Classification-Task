"""
Data preparation module for text classification project.
Handles loading, cleaning, and preprocessing of text data.
"""

import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.util import ngrams
from datasets import load_dataset

import ssl
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    try:
        nltk.download('punkt')
    except Exception as e:
        print(f"Warning: Could not download punkt tokenizer: {e}")

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    try:
        nltk.download('stopwords')
    except Exception as e:
        print(f"Warning: Could not download stopwords: {e}")

class TextPreprocessor:
    """Text preprocessing pipeline for classification."""
    
    def __init__(self, use_stemming=True, remove_stopwords=True):
        self.use_stemming = use_stemming
        self.remove_stopwords = remove_stopwords
        self.stemmer = PorterStemmer() if use_stemming else None
        
        try:
            self.stop_words = set(stopwords.words('english')) if remove_stopwords else set()
        except:
            self.stop_words = {
                'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours',
                'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers',
                'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves',
                'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are',
                'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does',
                'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
                'while', 'of', 'at', 'by', 'for', 'with', 'through', 'during', 'before', 'after',
                'above', 'below', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
                'further', 'then', 'once'
            } if remove_stopwords else set()
        
    def clean_text(self, text):
        """Clean and preprocess text."""
        if pd.isna(text):
            return ""
        
        text = text.lower()
        
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        text = re.sub(r'\S+@\S+', '', text)
        
        text = re.sub(r'[^\w\s]', '', text)
        
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_and_stem(self, text):
        """Tokenize and optionally stem text."""
        if not text:
            return []
        
        try:
            tokens = word_tokenize(text)
        except:
            import re
            tokens = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        
        if self.remove_stopwords:
            tokens = [token for token in tokens if token not in self.stop_words]
        
        if self.use_stemming and self.stemmer:
            try:
                tokens = [self.stemmer.stem(token) for token in tokens]
            except:
                pass
        
        return tokens
    
    def preprocess_text(self, text):
        """Complete preprocessing pipeline."""
        cleaned = self.clean_text(text)
        
        tokens = self.tokenize_and_stem(cleaned)
        
        return ' '.join(tokens)
    
    def create_ngrams(self, text, ngram_range=(1, 2)):
        """Create ngrams using NLTK's ngrams package."""
        if not text:
            return []
        
        tokens = self.tokenize_and_stem(text)
        
        if not tokens:
            return []
        
        ngram_list = []
        
        for n in range(ngram_range[0], ngram_range[1] + 1):
            if n <= len(tokens):
                text_ngrams = ngrams(tokens, n)
                ngram_list.extend([' '.join(ngram) for ngram in text_ngrams])
        
        return ngram_list

def load_data():
    """Load training and test data from Hugging Face datasets."""
    print("Loading AG News dataset from Hugging Face...")
    
    dataset = load_dataset("fancyzhx/ag_news")
    
    train_df = pd.DataFrame(dataset['train'])
    test_df = pd.DataFrame(dataset['test'])
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    print("\nClass distribution in training set:")
    class_labels = ['World', 'Sports', 'Business', 'Sci/Tech']
    for i, label in enumerate(class_labels):
        count = (train_df['label'] == i).sum()
        print(f"  {label} (class {i}): {count:,} samples")
    
    return train_df, test_df

def prepare_data(train_df, test_df=None, text_column='text', label_column='label'):
    """Prepare data for training."""
    print("Preparing data...")
    
    preprocessor = TextPreprocessor(use_stemming=True, remove_stopwords=True)
    
    print("Preprocessing training data...")
    train_df['processed_text'] = train_df[text_column].apply(preprocessor.preprocess_text)
    
    if test_df is not None:
        print("Preprocessing test data...")
        test_df['processed_text'] = test_df[text_column].apply(preprocessor.preprocess_text)
    
    train_df = train_df[train_df['processed_text'].str.len() > 0]
    if test_df is not None:
        test_df = test_df[test_df['processed_text'].str.len() > 0]
    
    print(f"Training samples after preprocessing: {len(train_df)}")
    if test_df is not None:
        print(f"Test samples after preprocessing: {len(test_df)}")
    
    return train_df, test_df, preprocessor

def create_tfidf_features(train_texts, test_texts=None, max_features=10000, ngram_range=(1, 2), preprocessor=None):
    """Create TF-IDF features using NLTK ngrams."""
    print("Creating TF-IDF features with NLTK ngrams...")
    
    if preprocessor is None:
        preprocessor = TextPreprocessor(use_stemming=True, remove_stopwords=True)
    
    print("Generating ngrams for training data...")
    train_ngrams = []
    for text in train_texts:
        ngrams_list = preprocessor.create_ngrams(text, ngram_range)
        train_ngrams.append(' '.join(ngrams_list))
    
    test_ngrams = None
    if test_texts is not None:
        print("Generating ngrams for test data...")
        test_ngrams = []
        for text in test_texts:
            ngrams_list = preprocessor.create_ngrams(text, ngram_range)
            test_ngrams.append(' '.join(ngrams_list))
    
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=2,
        max_df=0.95
    )
    
    X_train = vectorizer.fit_transform(train_ngrams)
    
    X_test = None
    if test_ngrams is not None:
        X_test = vectorizer.transform(test_ngrams)
    
    print(f"TF-IDF features shape: {X_train.shape}")
    
    return X_train, X_test, vectorizer

def split_data(X, y, test_size=0.2, random_state=42):
    """Split data into train and validation sets."""
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Validation set size: {X_val.shape[0]}")
    
    return X_train, X_val, y_train, y_val

def main():
    """Main data preparation pipeline."""
    train_df, test_df = load_data()
    
    train_df, test_df, preprocessor = prepare_data(train_df, test_df)
    
    X_train, X_test, vectorizer = create_tfidf_features(
        train_df['processed_text'],
        test_df['processed_text'] if test_df is not None else None,
        preprocessor=preprocessor
    )
    
    y_train = train_df['label'].values
    y_test = test_df['label'].values if test_df is not None else None
    
    X_train_split, X_val, y_train_split, y_val = split_data(X_train, y_train)
    
    print("Data preparation completed!")
    print(f"Training samples: {X_train_split.shape[0]}")
    print(f"Validation samples: {X_val.shape[0]}")
    if X_test is not None:
        print(f"Test samples: {X_test.shape[0]}")
    
    return {
        'X_train': X_train_split,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train_split,
        'y_val': y_val,
        'y_test': y_test,
        'vectorizer': vectorizer,
        'preprocessor': preprocessor
    }

if __name__ == "__main__":
    data = main()