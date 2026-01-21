"""
Traditional Machine Learning Models for Fake News Detection

This module implements traditional ML models:
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest
- Naive Bayes
- Ensemble methods
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')


class TraditionalModels:
    """
    Class containing traditional ML models for fake news classification.
    """
    
    def __init__(self):
        """Initialize models dictionary."""
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
    
    def get_logistic_regression(self, C: float = 1.0, max_iter: int = 1000):
        """
        Get Logistic Regression model.
        
        Args:
            C: Regularization parameter
            max_iter: Maximum iterations
            
        Returns:
            LogisticRegression model
        """
        return LogisticRegression(
            C=C,
            max_iter=max_iter,
            random_state=42,
            solver='lbfgs',
            n_jobs=-1
        )
    
    def get_svm(self, C: float = 1.0, kernel: str = 'rbf'):
        """
        Get Support Vector Machine model.
        
        Args:
            C: Regularization parameter
            kernel: Kernel type
            
        Returns:
            SVC model
        """
        return SVC(
            C=C,
            kernel=kernel,
            probability=True,
            random_state=42
        )
    
    def get_random_forest(self, n_estimators: int = 100, max_depth: int = None):
        """
        Get Random Forest model.
        
        Args:
            n_estimators: Number of trees
            max_depth: Maximum depth of trees
            
        Returns:
            RandomForestClassifier model
        """
        return RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42,
            n_jobs=-1
        )
    
    def get_naive_bayes(self, alpha: float = 1.0):
        """
        Get Multinomial Naive Bayes model.
        
        Args:
            alpha: Smoothing parameter
            
        Returns:
            MultinomialNB model
        """
        return MultinomialNB(alpha=alpha)
    
    def get_gradient_boosting(self, n_estimators: int = 100, learning_rate: float = 0.1):
        """
        Get Gradient Boosting model.
        
        Args:
            n_estimators: Number of boosting stages
            learning_rate: Learning rate
            
        Returns:
            GradientBoostingClassifier model
        """
        return GradientBoostingClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=42
        )
    
    def initialize_models(self, use_svm: bool = True):
        """
        Initialize all models.
        
        Args:
            use_svm: Whether to include SVM (can be slow on large datasets)
        """
        self.models = {
            'logistic_regression': self.get_logistic_regression(),
            'random_forest': self.get_random_forest(n_estimators=100),
            'gradient_boosting': self.get_gradient_boosting(n_estimators=50)
        }
        
        if use_svm:
            self.models['svm'] = self.get_svm(kernel='linear')
    
    def train_model(self, model_name: str, X_train, y_train):
        """
        Train a specific model.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained model
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found.")
        
        print(f"Training {model_name}...")
        self.models[model_name].fit(X_train, y_train)
        return self.models[model_name]
    
    def train_all_models(self, X_train, y_train, X_val=None, y_val=None):
        """
        Train all initialized models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            
        Returns:
            Dictionary of trained models and their scores
        """
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            
            # Evaluate on validation set if provided
            if X_val is not None and y_val is not None:
                y_pred = model.predict(X_val)
                score = f1_score(y_val, y_pred)
                results[name] = {
                    'model': model,
                    'accuracy': accuracy_score(y_val, y_pred),
                    'precision': precision_score(y_val, y_pred),
                    'recall': recall_score(y_val, y_pred),
                    'f1_score': score
                }
                print(f"  F1 Score: {score:.4f}")
                
                if score > self.best_score:
                    self.best_score = score
                    self.best_model = model
                    self.best_model_name = name
        
        return results
    
    def cross_validate(self, model_name: str, X, y, cv: int = 5):
        """
        Perform cross-validation on a model.
        
        Args:
            model_name: Name of the model
            X: Features
            y: Labels
            cv: Number of folds
            
        Returns:
            Cross-validation scores
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found.")
        
        scores = cross_val_score(self.models[model_name], X, y, cv=cv, scoring='f1')
        print(f"{model_name} CV F1 Scores: {scores}")
        print(f"Mean F1: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
        
        return scores
    
    def hyperparameter_tuning(self, model_name: str, X_train, y_train, param_grid: dict, cv: int = 3):
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            model_name: Name of the model
            X_train: Training features
            y_train: Training labels
            param_grid: Parameter grid for search
            cv: Number of folds
            
        Returns:
            Best model after tuning
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found.")
        
        print(f"Tuning hyperparameters for {model_name}...")
        grid_search = GridSearchCV(
            self.models[model_name],
            param_grid,
            cv=cv,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )
        grid_search.fit(X_train, y_train)
        
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best F1 score: {grid_search.best_score_:.4f}")
        
        self.models[model_name] = grid_search.best_estimator_
        return grid_search.best_estimator_
    
    def create_ensemble(self, model_names: list = None, voting: str = 'soft'):
        """
        Create a voting ensemble of models.
        
        Args:
            model_names: List of model names to include
            voting: Voting type ('hard' or 'soft')
            
        Returns:
            VotingClassifier
        """
        if model_names is None:
            model_names = list(self.models.keys())
        
        estimators = [(name, self.models[name]) for name in model_names if name in self.models]
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting=voting,
            n_jobs=-1
        )
        
        self.models['ensemble'] = ensemble
        return ensemble
    
    def predict(self, model_name: str, X):
        """
        Make predictions with a specific model.
        
        Args:
            model_name: Name of the model
            X: Features to predict
            
        Returns:
            Predictions
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found.")
        
        return self.models[model_name].predict(X)
    
    def predict_proba(self, model_name: str, X):
        """
        Get prediction probabilities.
        
        Args:
            model_name: Name of the model
            X: Features to predict
            
        Returns:
            Prediction probabilities
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found.")
        
        if hasattr(self.models[model_name], 'predict_proba'):
            return self.models[model_name].predict_proba(X)
        else:
            # For models without predict_proba
            predictions = self.predict(model_name, X)
            return np.column_stack([1 - predictions, predictions])
    
    def save_model(self, model_name: str, filepath: str):
        """
        Save a trained model to disk.
        
        Args:
            model_name: Name of the model to save
            filepath: Path to save the model
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found.")
        
        joblib.dump(self.models[model_name], filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, model_name: str, filepath: str):
        """
        Load a model from disk.
        
        Args:
            model_name: Name to assign to the loaded model
            filepath: Path to the model file
        """
        self.models[model_name] = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return self.models[model_name]
    
    def get_best_model(self):
        """
        Get the best performing model.
        
        Returns:
            Tuple of (model_name, model, score)
        """
        return self.best_model_name, self.best_model, self.best_score


# Default hyperparameter grids for tuning
PARAM_GRIDS = {
    'logistic_regression': {
        'C': [0.1, 1.0, 10.0],
        'max_iter': [500, 1000]
    },
    'random_forest': {
        'n_estimators': [50, 100, 200],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    },
    'svm': {
        'C': [0.1, 1.0, 10.0],
        'kernel': ['linear', 'rbf']
    },
    'gradient_boosting': {
        'n_estimators': [50, 100],
        'learning_rate': [0.05, 0.1, 0.2],
        'max_depth': [3, 5]
    }
}


if __name__ == "__main__":
    # Test the models module
    print("Testing Traditional Models Module...")
    
    # Create sample data
    from sklearn.datasets import make_classification
    X, y = make_classification(n_samples=1000, n_features=100, n_classes=2, random_state=42)
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize and train models
    models = TraditionalModels()
    models.initialize_models(use_svm=False)  # Skip SVM for speed
    
    # Train all models
    results = models.train_all_models(X_train, y_train, X_test, y_test)
    
    # Print results
    print("\n=== Model Results ===")
    for name, metrics in results.items():
        print(f"\n{name}:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1 Score: {metrics['f1_score']:.4f}")
    
    # Get best model
    best_name, best_model, best_score = models.get_best_model()
    print(f"\nBest Model: {best_name} (F1: {best_score:.4f})")
