"""
Fixed FastAPI application for Spotify churn prediction.
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any
import joblib
import logging
import time
from datetime import datetime
import uvicorn
import pandas as pd
from data_preprocessor import SpotifyDataPreprocessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Spotify Churn Prediction API",
    description="API for predicting Spotify user churn based on user behavior and demographics",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for model and preprocessor
model_data = None
preprocessor_data = None

class UserData(BaseModel):
    """Pydantic model for user input data."""
    gender: str = Field(..., description="User gender: Male, Female, or Other")
    age: int = Field(..., ge=0, le=120, description="User age")
    country: str = Field(..., description="User country code (e.g., US, CA, UK)")
    subscription_type: str = Field(..., description="Subscription type: Free, Premium, Family, or Student")
    listening_time: float = Field(..., ge=0, description="Daily listening time in minutes")
    songs_played_per_day: int = Field(..., ge=0, description="Number of songs played per day")
    skip_rate: float = Field(..., ge=0, le=1, description="Skip rate (0-1)")
    device_type: str = Field(..., description="Device type: Mobile, Desktop, or Web")
    ads_listened_per_week: int = Field(..., ge=0, description="Number of ads listened per week")
    offline_listening: int = Field(..., ge=0, le=1, description="Offline listening (0 or 1)")

class PredictionResponse(BaseModel):
    """Response model for churn prediction."""
    prediction: int = Field(..., description="Prediction: 0 (Not Churned) or 1 (Churned)")
    probability: float = Field(..., description="Probability of churn (0-1)")
    confidence: str = Field(..., description="Confidence level: Low, Medium, or High")
    model_used: str = Field(..., description="Name of the model used for prediction")

class HealthResponse(BaseModel):
    """Health check response model."""
    status: str
    timestamp: str
    model_loaded: bool

def load_model():
    """Load the trained model and preprocessor."""
    global model_data, preprocessor_data
    
    try:
        logger.info("Loading trained model and preprocessor")
        
        # Load model
        model_data = joblib.load('spotify_churn_model.pkl')
        logger.info(f"Model loaded: {model_data['model_name']}")
        
        # Load preprocessor
        preprocessor_data = joblib.load('spotify_preprocessor.pkl')
        logger.info("Preprocessor loaded successfully")
        
        return True
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        return False

@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    logger.info("Starting up Spotify Churn Prediction API")
    success = load_model()
    if not success:
        logger.error("Failed to load model on startup")

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Spotify Churn Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if model_data is not None else "unhealthy",
        timestamp=datetime.now().isoformat(),
        model_loaded=model_data is not None
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_churn(user_data: UserData, request: Request):
    """
    Predict whether a user will churn based on their data.
    """
    start_time = time.time()
    client_ip = request.client.host
    
    try:
        # Check if model is loaded
        if model_data is None or preprocessor_data is None:
            logger.error("Model not loaded")
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        # Convert user data to dictionary
        user_dict = user_data.dict()
        
        # Create preprocessor instance
        temp_preprocessor = SpotifyDataPreprocessor()
        temp_preprocessor.label_encoders = preprocessor_data['label_encoders']
        temp_preprocessor.scaler = preprocessor_data['scaler']
        temp_preprocessor.feature_columns = preprocessor_data['feature_columns']
        temp_preprocessor.categorical_columns = preprocessor_data['categorical_columns']
        temp_preprocessor.numerical_columns = preprocessor_data['numerical_columns']
        
        # Convert to DataFrame and transform
        df = pd.DataFrame([user_dict])
        X_transformed = temp_preprocessor.transform_new_data(df)
        
        # Make prediction
        prediction = int(model_data['model'].predict(X_transformed)[0])
        probability = float(model_data['model'].predict_proba(X_transformed)[0][1])
        
        # Determine confidence level
        if probability < 0.3 or probability > 0.7:
            confidence = "High"
        elif probability < 0.4 or probability > 0.6:
            confidence = "Medium"
        else:
            confidence = "Low"
        
        # Calculate response time
        response_time = (time.time() - start_time) * 1000
        
        # Log prediction request
        logger.info(f"Prediction request - IP: {client_ip}, "
                   f"Prediction: {prediction}, Probability: {probability:.3f}, "
                   f"Response time: {response_time:.2f}ms")
        
        return PredictionResponse(
            prediction=prediction,
            probability=probability,
            confidence=confidence,
            model_used=model_data['model_name']
        )
        
    except Exception as e:
        logger.error(f"Prediction error - IP: {client_ip}, Error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/model_info")
async def get_model_info():
    """Get information about the loaded model."""
    if model_data is None:
        raise HTTPException(status_code=404, detail="Model not loaded")
    
    return {
        "model_name": model_data['model_name'],
        "model_type": type(model_data['model']).__name__,
        "preprocessor_loaded": preprocessor_data is not None,
        "features": preprocessor_data['feature_columns'] if preprocessor_data else None
    }

if __name__ == "__main__":
    uvicorn.run(
        "api_fixed:app",
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )
