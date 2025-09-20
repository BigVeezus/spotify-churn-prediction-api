"""
Data preprocessing module for Spotify churn prediction.
Handles categorical data encoding and feature engineering.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SpotifyDataPreprocessor:
    """Handles data preprocessing for Spotify churn prediction."""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.categorical_columns = ['gender', 'country', 'subscription_type', 'device_type']
        self.numerical_columns = ['age', 'listening_time', 'songs_played_per_day', 
                                'skip_rate', 'ads_listened_per_week', 'offline_listening']
        
    def load_data(self, file_path):
        """Load the dataset from CSV file."""
        try:
            logger.info(f"Loading data from {file_path}")
            df = pd.read_csv(file_path)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def preprocess_data(self, df):
        """Preprocess the dataset for training."""
        logger.info("Starting data preprocessing")
        
        # Create a copy to avoid modifying original data
        df_processed = df.copy()
        
        # Handle missing values
        df_processed = self._handle_missing_values(df_processed)
        
        # Encode categorical variables
        df_processed = self._encode_categorical_variables(df_processed)
        
        # Feature engineering
        df_processed = self._create_features(df_processed)
        
        # Prepare features and target
        X = df_processed.drop(['user_id', 'is_churned'], axis=1)
        y = df_processed['is_churned']
        
        # Store feature columns for later use
        self.feature_columns = X.columns.tolist()
        
        logger.info(f"Preprocessing completed. Features: {len(self.feature_columns)}")
        return X, y
    
    def _handle_missing_values(self, df):
        """Handle missing values in the dataset."""
        logger.info("Handling missing values")
        
        # Check for missing values
        missing_values = df.isnull().sum()
        if missing_values.any():
            logger.warning(f"Missing values found: {missing_values[missing_values > 0]}")
            # Fill missing values
            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col].fillna(df[col].mode()[0], inplace=True)
                else:
                    df[col].fillna(df[col].median(), inplace=True)
        else:
            logger.info("No missing values found")
        
        return df
    
    def _encode_categorical_variables(self, df):
        """Encode categorical variables using LabelEncoder."""
        logger.info("Encoding categorical variables")
        
        for col in self.categorical_columns:
            if col in df.columns:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
                logger.info(f"Encoded {col}: {len(le.classes_)} unique values")
        
        return df
    
    def _create_features(self, df):
        """Create additional features for better prediction."""
        logger.info("Creating additional features")
        
        # Create interaction features
        df['listening_efficiency'] = df['songs_played_per_day'] / (df['listening_time'] + 1)
        df['ad_tolerance'] = df['ads_listened_per_week'] / (df['listening_time'] + 1)
        df['skip_behavior'] = df['skip_rate'] * df['songs_played_per_day']
        
        # Age groups
        df['age_group'] = pd.cut(df['age'], bins=[0, 25, 35, 50, 100], 
                                labels=['young', 'adult', 'middle_aged', 'senior'])
        df['age_group'] = LabelEncoder().fit_transform(df['age_group'])
        
        # Listening intensity
        df['listening_intensity'] = pd.cut(df['listening_time'], bins=5, labels=False)
        
        logger.info("Feature engineering completed")
        return df
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into training and testing sets."""
        logger.info(f"Splitting data with test_size={test_size}")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        logger.info(f"Training set: {X_train.shape}, Test set: {X_test.shape}")
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
        """Scale numerical features."""
        logger.info("Scaling numerical features")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        logger.info("Feature scaling completed")
        return X_train_scaled, X_test_scaled
    
    def save_preprocessor(self, file_path):
        """Save the preprocessor for later use."""
        logger.info(f"Saving preprocessor to {file_path}")
        
        preprocessor_data = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'categorical_columns': self.categorical_columns,
            'numerical_columns': self.numerical_columns
        }
        
        joblib.dump(preprocessor_data, file_path)
        logger.info("Preprocessor saved successfully")
    
    def load_preprocessor(self, file_path):
        """Load a saved preprocessor."""
        logger.info(f"Loading preprocessor from {file_path}")
        
        preprocessor_data = joblib.load(file_path)
        self.label_encoders = preprocessor_data['label_encoders']
        self.scaler = preprocessor_data['scaler']
        self.feature_columns = preprocessor_data['feature_columns']
        self.categorical_columns = preprocessor_data['categorical_columns']
        self.numerical_columns = preprocessor_data['numerical_columns']
        
        logger.info("Preprocessor loaded successfully")
    
    def transform_new_data(self, data):
        """Transform new data using the fitted preprocessor."""
        logger.info("Transforming new data")
        
        # Convert to DataFrame if it's a dict
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()
        
        # Handle missing values
        df = self._handle_missing_values(df)
        
        # Encode categorical variables
        for col in self.categorical_columns:
            if col in df.columns and col in self.label_encoders:
                le = self.label_encoders[col]
                # Handle unseen categories
                df[col] = df[col].astype(str)
                df[col] = df[col].map(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
        
        # Create features
        df = self._create_features(df)
        
        # Select and scale features
        X = df[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        
        logger.info("New data transformation completed")
        return X_scaled

