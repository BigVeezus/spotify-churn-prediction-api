#!/usr/bin/env python3
"""
Script to run the complete training pipeline for Spotify churn prediction.
"""

import logging
import sys
from model_trainer import SpotifyChurnModelTrainer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Main function to run the training pipeline."""
    try:
        logger.info("Starting Spotify churn prediction training pipeline")
        
        # Initialize trainer
        trainer = SpotifyChurnModelTrainer()
        
        # Load and preprocess data
        logger.info("Loading dataset...")
        df = trainer.preprocessor.load_data('spotify_churn_dataset.csv')
        
        logger.info("Preprocessing data...")
        X, y = trainer.preprocessor.preprocess_data(df)
        
        # Split data
        logger.info("Splitting data...")
        X_train, X_test, y_train, y_test = trainer.preprocessor.split_data(X, y)
        
        # Scale features
        logger.info("Scaling features...")
        X_train_scaled, X_test_scaled = trainer.preprocessor.scale_features(X_train, X_test)
        
        # Train models
        logger.info("Training models...")
        models = trainer.train_models(X_train_scaled, y_train, X_test_scaled, y_test)
        
        # Evaluate best model
        logger.info("Evaluating best model...")
        trainer.evaluate_model(trainer.best_model_name, y_test)
        
        # Perform hyperparameter tuning
        logger.info("Performing hyperparameter tuning...")
        trainer.hyperparameter_tuning(X_train_scaled, y_train, trainer.best_model_name)
        
        # Save the model
        logger.info("Saving model...")
        trainer.save_model('spotify_churn_model.pkl')
        
        # Save preprocessor separately
        logger.info("Saving preprocessor...")
        trainer.preprocessor.save_preprocessor('spotify_preprocessor.pkl')
        
        logger.info("Training pipeline completed successfully!")
        logger.info(f"Best model: {trainer.best_model_name}")
        logger.info("Model and preprocessor saved to disk")
        logger.info("You can now start the API server with: python api.py")
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()

