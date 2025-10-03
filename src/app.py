"""
FastAPI web application for text classification.
Provides REST API endpoints for text classification predictions.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import joblib
import uvicorn
from predict import TextPredictor

app = FastAPI(
    title="Text Classification API",
    description="AI-powered text classification for news articles",
    version="1.0.0"
)

predictor = None

class TextInput(BaseModel):
    """Input model for single text prediction."""
    text: str

class BatchTextInput(BaseModel):
    """Input model for batch text prediction."""
    texts: List[str]

class PredictionResponse(BaseModel):
    """Response model for predictions."""
    predicted_class: int
    predicted_label: str
    confidence: float
    all_probabilities: dict

class BatchPredictionResponse(BaseModel):
    """Response model for batch predictions."""
    predictions: List[PredictionResponse]

@app.on_event("startup")
async def startup_event():
    """Load the trained model on startup."""
    global predictor
    try:
        results = joblib.load('models/training_results.pkl')
        model_path = results['model_path']
        vectorizer_path = results['vectorizer_path']
        preprocessor_path = results['preprocessor_path']
        
        predictor = TextPredictor(model_path, vectorizer_path, preprocessor_path)
        print(f"✅ Model loaded successfully: {results['best_model']}")
        
    except FileNotFoundError:
        print("❌ Error: Trained models not found. Please run training first.")
        predictor = None
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        predictor = None

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Text Classification API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "predict_batch": "/predict/batch",
            "health": "/health",
            "docs": "/docs"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "status": "healthy",
        "model_loaded": True,
        "message": "API is ready to serve predictions"
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_single_text(input_data: TextInput):
    """Predict category for a single text."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        result = predictor.predict(input_data.text)
        return PredictionResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch_texts(input_data: BatchTextInput):
    """Predict categories for multiple texts."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        results = predictor.predict_batch(input_data.texts)
        predictions = [PredictionResponse(**result) for result in results]
        return BatchPredictionResponse(predictions=predictions)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/model/info")
async def model_info():
    """Get information about the loaded model."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "model_type": predictor.model.__class__.__name__,
        "class_labels": predictor.class_labels,
        "num_classes": len(predictor.class_labels)
    }

@app.get("/model/classes")
async def get_classes():
    """Get available class labels."""
    return {
        "classes": [
            {"id": 0, "label": "World"},
            {"id": 1, "label": "Sports"},
            {"id": 2, "label": "Business"},
            {"id": 3, "label": "Sci/Tech"}
        ]
    }

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
