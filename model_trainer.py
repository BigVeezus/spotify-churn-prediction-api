"""
Machine learning model training module for Spotify churn prediction.
Handles model training, evaluation, and persistence.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from sklearn.model_selection import cross_val_score, GridSearchCV
import joblib
import logging
from data_preprocessor import SpotifyDataPreprocessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SpotifyChurnModelTrainer:
    """Handles model training and evaluation for Spotify churn prediction."""
    
    def __init__(self):
        self.preprocessor = SpotifyDataPreprocessor()
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        
    def train_models(self, X_train, y_train, X_test, y_test):
        """Train multiple models and select the best one."""
        logger.info("Starting model training")
        
        # Define models to train
        models = {
            'RandomForest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2
            ),
            'GradientBoosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=42,
                learning_rate=0.1,
                max_depth=6
            ),
            'LogisticRegression': LogisticRegression(
                random_state=42,
                max_iter=1000,
                C=1.0
            ),
            'SVM': SVC(
                random_state=42,
                probability=True,
                C=1.0,
                kernel='rbf'
            )
        }
        
        best_score = 0
        
        for name, model in models.items():
            logger.info(f"Training {name} model")
            
            # Train the model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            auc_score = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else 0
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
            
            # Store model and metrics
            self.models[name] = {
                'model': model,
                'accuracy': accuracy,
                'auc_score': auc_score,
                'cv_mean': cv_mean,
                'cv_std': cv_std,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            logger.info(f"{name} - Accuracy: {accuracy:.4f}, AUC: {auc_score:.4f}, CV: {cv_mean:.4f} (+/- {cv_std*2:.4f})")
            
            # Select best model based on AUC score
            if auc_score > best_score:
                best_score = auc_score
                self.best_model = model
                self.best_model_name = name
        
        logger.info(f"Best model: {self.best_model_name} with AUC: {best_score:.4f}")
        return self.models
    
    def evaluate_model(self, model_name, y_test):
        """Evaluate a specific model with detailed metrics."""
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model_data = self.models[model_name]
        y_pred = model_data['predictions']
        y_pred_proba = model_data['probabilities']
        
        logger.info(f"Evaluating {model_name} model")
        
        # Classification report
        report = classification_report(y_test, y_pred, target_names=['Not Churned', 'Churned'])
        logger.info(f"Classification Report for {model_name}:\n{report}")
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        logger.info(f"Confusion Matrix for {model_name}:\n{cm}")
        
        # ROC AUC Score
        if y_pred_proba is not None:
            auc_score = roc_auc_score(y_test, y_pred_proba)
            logger.info(f"ROC AUC Score for {model_name}: {auc_score:.4f}")
        
        return {
            'classification_report': report,
            'confusion_matrix': cm,
            'auc_score': auc_score if y_pred_proba is not None else None
        }
    
    def hyperparameter_tuning(self, X_train, y_train, model_name='RandomForest'):
        """Perform hyperparameter tuning for the best model."""
        logger.info(f"Performing hyperparameter tuning for {model_name}")
        
        if model_name == 'RandomForest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [5, 10, 15, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            base_model = RandomForestClassifier(random_state=42)
            
        elif model_name == 'GradientBoosting':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 6, 10]
            }
            base_model = GradientBoostingClassifier(random_state=42)
            
        else:
            logger.warning(f"Hyperparameter tuning not implemented for {model_name}")
            return self.best_model
        
        # Grid search with cross-validation
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=5,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        logger.info(f"Best parameters for {model_name}: {grid_search.best_params_}")
        logger.info(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        # Update best model
        self.best_model = grid_search.best_estimator_
        self.best_model_name = f"{model_name}_tuned"
        
        return self.best_model
    
    def save_model(self, file_path):
        """Save the best model and preprocessor."""
        if self.best_model is None:
            raise ValueError("No model has been trained yet")
        
        logger.info(f"Saving best model ({self.best_model_name}) to {file_path}")
        
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'preprocessor': self.preprocessor
        }
        
        joblib.dump(model_data, file_path)
        logger.info("Model saved successfully")
    
    def load_model(self, file_path):
        """Load a saved model and preprocessor."""
        logger.info(f"Loading model from {file_path}")
        
        model_data = joblib.load(file_path)
        self.best_model = model_data['model']
        self.best_model_name = model_data['model_name']
        self.preprocessor = model_data['preprocessor']
        
        logger.info(f"Model loaded successfully: {self.best_model_name}")
    
    def predict(self, data):
        """Make predictions on new data."""
        if self.best_model is None:
            raise ValueError("No model has been loaded")
        
        # Transform the data
        X_transformed = self.preprocessor.transform_new_data(data)
        
        # Make predictions
        predictions = self.best_model.predict(X_transformed)
        probabilities = self.best_model.predict_proba(X_transformed)[:, 1] if hasattr(self.best_model, 'predict_proba') else None
        
        return predictions, probabilities

def main():
    """Main function to train the model."""
    logger.info("Starting Spotify churn prediction model training")
    
    # Initialize trainer
    trainer = SpotifyChurnModelTrainer()
    
    # Load and preprocess data
    df = trainer.preprocessor.load_data('spotify_churn_dataset.csv')
    X, y = trainer.preprocessor.preprocess_data(df)
    
    # Split data
    X_train, X_test, y_train, y_test = trainer.preprocessor.split_data(X, y)
    
    # Scale features
    X_train_scaled, X_test_scaled = trainer.preprocessor.scale_features(X_train, X_test)
    
    # Train models
    models = trainer.train_models(X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Evaluate best model
    trainer.evaluate_model(trainer.best_model_name, y_test)
    
    # Perform hyperparameter tuning
    trainer.hyperparameter_tuning(X_train_scaled, y_train, trainer.best_model_name)
    
    # Save the model
    trainer.save_model('spotify_churn_model.pkl')
    
    # Save preprocessor separately
    trainer.preprocessor.save_preprocessor('spotify_preprocessor.pkl')
    
    logger.info("Model training completed successfully")

if __name__ == "__main__":
    main()

