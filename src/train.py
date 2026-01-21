"""
Training Pipeline for Fake News Detection

This module handles the complete training pipeline:
- Data loading and preprocessing
- Feature extraction
- Model training
- Model evaluation and selection
- Model saving
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
import json
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import DataLoader, TextPreprocessor, create_sample_dataset
from src.feature_extraction import FeatureExtractor, TFIDFFeatureExtractor
from src.models.traditional_models import TraditionalModels, PARAM_GRIDS

import warnings
warnings.filterwarnings('ignore')


class TrainingPipeline:
    """
    Complete training pipeline for fake news detection.
    """
    
    def __init__(self, data_path: str = None, output_dir: str = 'models'):
        """
        Initialize the training pipeline.
        
        Args:
            data_path: Path to the dataset
            output_dir: Directory to save trained models
        """
        self.data_path = data_path
        self.output_dir = output_dir
        self.data_loader = DataLoader()
        self.feature_extractor = None
        self.models = TraditionalModels()
        self.results = {}
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
    
    def load_data(self, fake_path: str = None, real_path: str = None,
                  use_sample: bool = False):
        """
        Load the dataset.
        
        Args:
            fake_path: Path to fake news CSV
            real_path: Path to real news CSV
            use_sample: Use built-in sample data for testing
            
        Returns:
            Loaded DataFrame
        """
        if use_sample:
            print("Loading sample dataset...")
            df = create_sample_dataset()
            df['full_text'] = df['text']
        elif fake_path and real_path:
            print(f"Loading dataset from {fake_path} and {real_path}...")
            df = self.data_loader.load_kaggle_dataset(fake_path, real_path)
        elif self.data_path:
            print(f"Loading dataset from {self.data_path}...")
            df = self.data_loader.load_single_dataset(self.data_path)
            # Determine text column
            if 'text' in df.columns:
                df['full_text'] = df['text']
            elif 'content' in df.columns:
                df['full_text'] = df['content']
        else:
            print("No data path provided. Using sample dataset...")
            df = create_sample_dataset()
            df['full_text'] = df['text']
        
        return df
    
    def preprocess_data(self, df: pd.DataFrame, text_column: str = 'full_text',
                        label_column: str = 'label'):
        """
        Preprocess the dataset.
        
        Args:
            df: Input DataFrame
            text_column: Column containing text
            label_column: Column containing labels
            
        Returns:
            Preprocessed DataFrame
        """
        print("\nPreprocessing data...")
        df = self.data_loader.prepare_data(df, text_column, label_column)
        return df
    
    def extract_features(self, X_train, X_val=None, X_test=None,
                        tfidf_max_features: int = 5000):
        """
        Extract features from text data.
        
        Args:
            X_train: Training texts
            X_val: Validation texts
            X_test: Test texts
            tfidf_max_features: Maximum TF-IDF features
            
        Returns:
            Tuple of feature matrices
        """
        print("\nExtracting features...")
        self.feature_extractor = FeatureExtractor(
            tfidf_max_features=tfidf_max_features,
            use_text_stats=True,
            use_sentiment=True
        )
        
        # Fit and transform training data
        X_train_features = self.feature_extractor.fit_transform(X_train)
        print(f"Training features shape: {X_train_features.shape}")
        
        # Transform validation and test data
        X_val_features = None
        X_test_features = None
        
        if X_val is not None:
            X_val_features = self.feature_extractor.transform(X_val)
            print(f"Validation features shape: {X_val_features.shape}")
        
        if X_test is not None:
            X_test_features = self.feature_extractor.transform(X_test)
            print(f"Test features shape: {X_test_features.shape}")
        
        return X_train_features, X_val_features, X_test_features
    
    def train_models(self, X_train, y_train, X_val=None, y_val=None,
                    use_svm: bool = False, tune_hyperparameters: bool = False):
        """
        Train all models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            use_svm: Whether to include SVM
            tune_hyperparameters: Whether to perform hyperparameter tuning
            
        Returns:
            Dictionary of results
        """
        print("\nTraining models...")
        
        # Initialize models
        self.models.initialize_models(use_svm=use_svm)
        
        # Optionally tune hyperparameters
        if tune_hyperparameters:
            print("\nTuning hyperparameters...")
            for name in ['logistic_regression', 'random_forest']:
                if name in self.models.models and name in PARAM_GRIDS:
                    self.models.hyperparameter_tuning(
                        name, X_train, y_train, PARAM_GRIDS[name], cv=3
                    )
        
        # Train all models
        self.results = self.models.train_all_models(X_train, y_train, X_val, y_val)
        
        return self.results
    
    def evaluate_models(self, X_test, y_test):
        """
        Evaluate all trained models on test set.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation results
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, 
            f1_score, roc_auc_score, confusion_matrix, classification_report
        )
        
        print("\nEvaluating models on test set...")
        evaluation_results = {}
        
        for name in self.models.models.keys():
            y_pred = self.models.predict(name, X_test)
            y_proba = self.models.predict_proba(name, X_test)[:, 1]
            
            evaluation_results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1_score': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_proba),
                'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
                'classification_report': classification_report(y_test, y_pred)
            }
            
            print(f"\n{name}:")
            print(f"  Accuracy: {evaluation_results[name]['accuracy']:.4f}")
            print(f"  Precision: {evaluation_results[name]['precision']:.4f}")
            print(f"  Recall: {evaluation_results[name]['recall']:.4f}")
            print(f"  F1 Score: {evaluation_results[name]['f1_score']:.4f}")
            print(f"  ROC-AUC: {evaluation_results[name]['roc_auc']:.4f}")
        
        return evaluation_results
    
    def save_best_model(self, filename: str = 'best_model.pkl'):
        """
        Save the best performing model.
        
        Args:
            filename: Name for the saved model file
        """
        best_name, best_model, best_score = self.models.get_best_model()
        
        if best_model is None:
            print("No trained models found.")
            return
        
        # Save model
        model_path = os.path.join(self.output_dir, filename)
        joblib.dump(best_model, model_path)
        print(f"\nBest model ({best_name}) saved to {model_path}")
        
        # Save feature extractor
        extractor_path = os.path.join(self.output_dir, 'feature_extractor.pkl')
        joblib.dump(self.feature_extractor, extractor_path)
        print(f"Feature extractor saved to {extractor_path}")
        
        # Save model info
        info = {
            'model_name': best_name,
            'best_f1_score': best_score,
            'trained_at': datetime.now().isoformat(),
            'feature_info': self.feature_extractor.get_feature_info()
        }
        info_path = os.path.join(self.output_dir, 'model_info.json')
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        print(f"Model info saved to {info_path}")
    
    def save_all_models(self):
        """Save all trained models."""
        for name in self.models.models.keys():
            model_path = os.path.join(self.output_dir, f'{name}.pkl')
            self.models.save_model(name, model_path)
    
    def run(self, fake_path: str = None, real_path: str = None,
            use_sample: bool = False, tune_hyperparameters: bool = False):
        """
        Run the complete training pipeline.
        
        Args:
            fake_path: Path to fake news CSV
            real_path: Path to real news CSV
            use_sample: Use sample data
            tune_hyperparameters: Tune hyperparameters
            
        Returns:
            Evaluation results
        """
        print("=" * 60)
        print("FAKE NEWS DETECTION - TRAINING PIPELINE")
        print("=" * 60)
        
        # Load data
        df = self.load_data(fake_path, real_path, use_sample)
        
        # Preprocess
        df = self.preprocess_data(df)
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.data_loader.split_data(df)
        
        # Extract features
        X_train_feat, X_val_feat, X_test_feat = self.extract_features(
            X_train, X_val, X_test
        )
        
        # Train models
        self.train_models(
            X_train_feat, y_train, X_val_feat, y_val,
            tune_hyperparameters=tune_hyperparameters
        )
        
        # Evaluate on test set
        evaluation_results = self.evaluate_models(X_test_feat, y_test)
        
        # Save best model
        self.save_best_model()
        
        print("\n" + "=" * 60)
        print("TRAINING COMPLETE")
        print("=" * 60)
        
        return evaluation_results


def main():
    """Main function to run training from command line."""
    parser = argparse.ArgumentParser(description='Train Fake News Detection Model')
    parser.add_argument('--fake-path', type=str, help='Path to fake news CSV')
    parser.add_argument('--real-path', type=str, help='Path to real news CSV')
    parser.add_argument('--data-path', type=str, help='Path to single CSV file')
    parser.add_argument('--output-dir', type=str, default='models', help='Output directory')
    parser.add_argument('--use-sample', action='store_true', help='Use sample data')
    parser.add_argument('--tune', action='store_true', help='Tune hyperparameters')
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = TrainingPipeline(
        data_path=args.data_path,
        output_dir=args.output_dir
    )
    
    # Run training
    if args.fake_path and args.real_path:
        pipeline.run(
            fake_path=args.fake_path,
            real_path=args.real_path,
            tune_hyperparameters=args.tune
        )
    else:
        pipeline.run(
            use_sample=args.use_sample or True,
            tune_hyperparameters=args.tune
        )


if __name__ == "__main__":
    main()
