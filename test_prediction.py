#!/usr/bin/env python3
"""
Test script for the churn prediction model.
This tests the model directly without needing the API server.
"""

import joblib
import pandas as pd
import numpy as np

def test_model_directly():
    """Test the model directly without API."""
    print("🧪 Testing Spotify Churn Prediction Model")
    print("=" * 50)
    
    try:
        # Load the model and preprocessor
        print("📥 Loading model and preprocessor...")
        model_data = joblib.load('spotify_churn_model.pkl')
        preprocessor_data = joblib.load('spotify_preprocessor.pkl')
        
        print(f"✅ Model loaded: {model_data['model_name']}")
        print(f"✅ Preprocessor loaded with {len(preprocessor_data['feature_columns'])} features")
        
        # Test data
        test_cases = [
            {
                "name": "High-risk user (Free plan, high skip rate)",
                "data": {
                    "gender": "Male",
                    "age": 25,
                    "country": "US",
                    "subscription_type": "Free",
                    "listening_time": 50.0,
                    "songs_played_per_day": 20,
                    "skip_rate": 0.8,
                    "device_type": "Mobile",
                    "ads_listened_per_week": 15,
                    "offline_listening": 0
                }
            },
            {
                "name": "Low-risk user (Premium plan, low skip rate)",
                "data": {
                    "gender": "Female",
                    "age": 30,
                    "country": "CA",
                    "subscription_type": "Premium",
                    "listening_time": 180.0,
                    "songs_played_per_day": 60,
                    "skip_rate": 0.1,
                    "device_type": "Desktop",
                    "ads_listened_per_week": 0,
                    "offline_listening": 1
                }
            },
            {
                "name": "Medium-risk user (Family plan, moderate behavior)",
                "data": {
                    "gender": "Other",
                    "age": 35,
                    "country": "UK",
                    "subscription_type": "Family",
                    "listening_time": 120.0,
                    "songs_played_per_day": 40,
                    "skip_rate": 0.3,
                    "device_type": "Web",
                    "ads_listened_per_week": 5,
                    "offline_listening": 1
                }
            }
        ]
        
        print("\n🔮 Making predictions...")
        print("-" * 50)
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n{i}. {test_case['name']}")
            
            # Transform the data using the preprocessor components
            from data_preprocessor import SpotifyDataPreprocessor
            temp_preprocessor = SpotifyDataPreprocessor()
            temp_preprocessor.label_encoders = preprocessor_data['label_encoders']
            temp_preprocessor.scaler = preprocessor_data['scaler']
            temp_preprocessor.feature_columns = preprocessor_data['feature_columns']
            temp_preprocessor.categorical_columns = preprocessor_data['categorical_columns']
            temp_preprocessor.numerical_columns = preprocessor_data['numerical_columns']
            
            X_transformed = temp_preprocessor.transform_new_data(test_case['data'])
            
            # Make prediction
            prediction = model_data['model'].predict(X_transformed)[0]
            probability = model_data['model'].predict_proba(X_transformed)[0][1]
            
            # Determine confidence
            if probability < 0.3 or probability > 0.7:
                confidence = "High"
            elif probability < 0.4 or probability > 0.6:
                confidence = "Medium"
            else:
                confidence = "Low"
            
            result = "CHURNED" if prediction == 1 else "NOT CHURNED"
            
            print(f"   Prediction: {result}")
            print(f"   Probability: {probability:.3f}")
            print(f"   Confidence: {confidence}")
            
            # Show input data
            print("   Input data:")
            for key, value in test_case['data'].items():
                print(f"     {key}: {value}")
        
        print("\n" + "=" * 50)
        print("✅ Model testing completed successfully!")
        print("\n📊 Model Performance Summary:")
        print("   - Model Type: Random Forest (Tuned)")
        print("   - Features: 15 (including engineered features)")
        print("   - Categorical encoding: Label encoding")
        print("   - Feature scaling: Standard scaling")
        
        return True
        
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("Please run 'python run_training.py' first to train the model.")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

if __name__ == "__main__":
    success = test_model_directly()
    if not success:
        exit(1)
