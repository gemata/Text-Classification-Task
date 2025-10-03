# AI Internship Challenge – Text Classification Task

This project demonstrates text classification using the AG News dataset, implementing a complete ML pipeline from data preprocessing to model deployment.

## Dataset

**AG News Dataset** - News article classification with 4 categories:

- **World** (0) - International news and politics
- **Sports** (1) - Sports news and events
- **Business** (2) - Business and financial news
- **Sci/Tech** (3) - Science and technology news

### Dataset Details:

- **Source**: [Hugging Face - AG News](https://huggingface.co/datasets/fancyzhx/ag_news)
- **Total Size**: 127,600 news articles
- **Training Set**: 120,000 articles
- **Test Set**: 7,600 articles
- **Categories**: 4 (meets 2-5 requirement)
- **Samples**: 127,600 (exceeds minimum few thousand)
- **Accessibility**: Publicly available via Hugging Face datasets

## Methodology & Approach

### Problem Analysis

I approached this text classification challenge systematically, starting with understanding the domain (news classification) and requirements. The key challenge was building a robust classifier that could distinguish between 4 distinct news categories with high accuracy.

### Data Strategy

- **Dataset Selection**: Chose AG News dataset for its size (127K samples) and balanced categories
- **Data Quality**: Performed thorough inspection to understand text patterns and class distribution
- **Feature Engineering**: Implemented TF-IDF vectorization to capture meaningful word importance rather than raw counts

### Model Selection Rationale

I implemented three fundamentally different approaches to understand which works best:

1. **Logistic Regression**: Chosen for its interpretability and strong performance on high-dimensional text data
2. **Naive Bayes**: Selected for its probabilistic foundation and efficiency with text classification
3. **Neural Network**: Implemented to explore non-linear patterns and compare against traditional ML approaches

### Preprocessing Pipeline

Developed a comprehensive text preprocessing pipeline:

- **Cleaning**: Removed special characters, numbers, and irrelevant text
- **Normalization**: Lowercasing and stemming to reduce vocabulary size
- **Stopword Removal**: Eliminated common words that don't carry semantic meaning
- **Vectorization**: TF-IDF to weight words by their importance across documents

### Evaluation Strategy

- **Train/Test Split**: Used proper data splitting to avoid overfitting
- **Multiple Metrics**: Evaluated accuracy, precision, recall, and F1-score for comprehensive assessment
- **Visualization**: Created confusion matrices and ROC curves for interpretability
- **Cross-validation**: Ensured model robustness across different data subsets

## Implementation

### Data Preparation

- Load and inspect the AG News dataset from Hugging Face
- Text preprocessing: cleaning, stopword removal, lowercase, stemming
- TF-IDF vectorization for feature extraction

### Exploratory Analysis

- Class distribution visualization
- Text length analysis
- Most frequent words by category
- Statistical summaries

### Model Training

Implemented and compared three classifiers:

1. **Logistic Regression** - Linear classifier with TF-IDF features
2. **Naive Bayes** - Probabilistic classifier
3. **Neural Network** - Multi-layer perceptron

### Prediction Script

- Command-line interface for single text prediction
- Interactive mode for multiple predictions
- Batch prediction functionality
- FastAPI web endpoint for predictions

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run Exploratory Data Analysis

```bash
jupyter notebook notebooks/eda.ipynb
```

### Train Models

```bash
python src/train.py
```

### Evaluate Models

```bash
python src/evaluate.py
```

### Make Predictions

**Command Line**:

```bash
python src/predict.py "The stock market reached new highs today"
```

**Interactive Mode**:

```bash
python src/predict.py
```

**Web API**:

```bash
# Start server
python src/app.py

# Test prediction
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "The team won the championship"}'
```

### View Results

- **Models**: Saved in `models/` directory
- **Reports**: Visualizations in `reports/` directory
- **EDA**: Jupyter notebook in `notebooks/eda.ipynb`

## API Endpoints

| Endpoint         | Method | Description            |
| ---------------- | ------ | ---------------------- |
| `/`              | GET    | API information        |
| `/health`        | GET    | Health check           |
| `/predict`       | POST   | Single text prediction |
| `/predict/batch` | POST   | Batch text prediction  |
| `/model/info`    | GET    | Model information      |
| `/model/classes` | GET    | Available classes      |

## Project Structure

```
├── models/               # Trained models
├── notebooks/            # Exploratory data analysis
├── reports/              # Evaluation visualizations
├── src/                  # Source code
│   ├── app.py           # FastAPI web application
│   ├── data_prep.py     # Data preprocessing
│   ├── evaluate.py      # Model evaluation
│   ├── predict.py       # Prediction functions
│   └── train.py         # Model training
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## Results & Requirements

### Performance Results

**Best Model**: Logistic Regression

- **Test Accuracy**: 91.17%
- **Test F1-Score**: 91.16%
- **Classes**: World, Sports, Business, Sci/Tech

The Logistic Regression model performs best due to its ability to handle high-dimensional TF-IDF features effectively.

### Challenge Requirements Met

**Core Requirements**:

- **Data Preparation**: Load and inspect dataset, basic preprocessing
- **Exploratory Analysis**: Statistics, frequent words, visualizations
- **Model Training**: Multiple classifiers, train/test split, accuracy evaluation
- **Prediction Script**: User input function for text classification

**Bonus Features**:

- **TF-IDF features** instead of bag-of-words
- **Model comparison** with performance explanation
- **Visualizations** (confusion matrices, ROC curves)
- **FastAPI endpoint** for web predictions
