"""
Model Evaluation Module for Fake News Detection

This module provides comprehensive evaluation metrics:
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC and ROC curves
- Confusion matrix visualization
- Cross-validation results
- Classification reports
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, auc, confusion_matrix,
    classification_report, precision_recall_curve
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import joblib
import json
from datetime import datetime

import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    Comprehensive model evaluation class.
    """
    
    def __init__(self, output_dir: str = 'outputs/figures'):
        """
        Initialize the evaluator.
        
        Args:
            output_dir: Directory to save figures
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results = {}
    
    def evaluate(self, model, X_test, y_test, model_name: str = 'model'):
        """
        Perform comprehensive evaluation of a model.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: True labels
            model_name: Name of the model
            
        Returns:
            Dictionary of evaluation metrics
        """
        # Get predictions
        y_pred = model.predict(X_test)
        
        # Get probabilities if available
        if hasattr(model, 'predict_proba'):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_proba = y_pred
        
        # Calculate metrics
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_proba),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'classification_report': classification_report(y_test, y_pred, 
                                                          target_names=['Fake', 'Real'])
        }
        
        self.results[model_name] = metrics
        return metrics
    
    def cross_validate(self, model, X, y, cv: int = 5, model_name: str = 'model'):
        """
        Perform k-fold cross-validation.
        
        Args:
            model: Model to evaluate
            X: Features
            y: Labels
            cv: Number of folds
            model_name: Name of the model
            
        Returns:
            Cross-validation results
        """
        print(f"\nPerforming {cv}-fold cross-validation for {model_name}...")
        
        # Use stratified k-fold
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
        
        # Calculate scores for different metrics
        accuracy_scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy')
        precision_scores = cross_val_score(model, X, y, cv=skf, scoring='precision')
        recall_scores = cross_val_score(model, X, y, cv=skf, scoring='recall')
        f1_scores = cross_val_score(model, X, y, cv=skf, scoring='f1')
        
        cv_results = {
            'model_name': model_name,
            'cv_folds': cv,
            'accuracy': {
                'mean': accuracy_scores.mean(),
                'std': accuracy_scores.std(),
                'scores': accuracy_scores.tolist()
            },
            'precision': {
                'mean': precision_scores.mean(),
                'std': precision_scores.std(),
                'scores': precision_scores.tolist()
            },
            'recall': {
                'mean': recall_scores.mean(),
                'std': recall_scores.std(),
                'scores': recall_scores.tolist()
            },
            'f1_score': {
                'mean': f1_scores.mean(),
                'std': f1_scores.std(),
                'scores': f1_scores.tolist()
            }
        }
        
        print(f"  Accuracy: {accuracy_scores.mean():.4f} (+/- {accuracy_scores.std() * 2:.4f})")
        print(f"  Precision: {precision_scores.mean():.4f} (+/- {precision_scores.std() * 2:.4f})")
        print(f"  Recall: {recall_scores.mean():.4f} (+/- {recall_scores.std() * 2:.4f})")
        print(f"  F1 Score: {f1_scores.mean():.4f} (+/- {f1_scores.std() * 2:.4f})")
        
        return cv_results
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name: str = 'model',
                             save: bool = True):
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            model_name: Name of the model
            save: Whether to save the figure
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Fake', 'Real'],
                   yticklabels=['Fake', 'Real'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, f'confusion_matrix_{model_name}.png')
            plt.savefig(filepath, dpi=150)
            print(f"Confusion matrix saved to {filepath}")
        
        plt.close()
    
    def plot_roc_curve(self, y_true, y_proba, model_name: str = 'model',
                      save: bool = True):
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            model_name: Name of the model
            save: Whether to save the figure
        """
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}')
        plt.legend(loc='lower right')
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, f'roc_curve_{model_name}.png')
            plt.savefig(filepath, dpi=150)
            print(f"ROC curve saved to {filepath}")
        
        plt.close()
    
    def plot_precision_recall_curve(self, y_true, y_proba, model_name: str = 'model',
                                   save: bool = True):
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            model_name: Name of the model
            save: Whether to save the figure
        """
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2)
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(f'Precision-Recall Curve - {model_name}')
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, f'pr_curve_{model_name}.png')
            plt.savefig(filepath, dpi=150)
            print(f"Precision-Recall curve saved to {filepath}")
        
        plt.close()
    
    def plot_model_comparison(self, results: dict, save: bool = True):
        """
        Plot comparison of multiple models.
        
        Args:
            results: Dictionary of model results
            save: Whether to save the figure
        """
        models = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        # Create comparison dataframe
        data = []
        for model in models:
            for metric in metrics:
                data.append({
                    'Model': model,
                    'Metric': metric.replace('_', ' ').title(),
                    'Score': results[model][metric]
                })
        
        df = pd.DataFrame(data)
        
        plt.figure(figsize=(12, 6))
        sns.barplot(x='Model', y='Score', hue='Metric', data=df)
        plt.title('Model Comparison')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        plt.legend(loc='lower right')
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'model_comparison.png')
            plt.savefig(filepath, dpi=150)
            print(f"Model comparison saved to {filepath}")
        
        plt.close()
    
    def generate_report(self, save_path: str = None):
        """
        Generate a comprehensive evaluation report.
        
        Args:
            save_path: Path to save the report
            
        Returns:
            Report as string
        """
        report = []
        report.append("=" * 70)
        report.append("FAKE NEWS DETECTION - MODEL EVALUATION REPORT")
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 70)
        
        for model_name, metrics in self.results.items():
            report.append(f"\n{'='*50}")
            report.append(f"MODEL: {model_name}")
            report.append("=" * 50)
            report.append(f"\nPerformance Metrics:")
            report.append(f"  Accuracy:  {metrics['accuracy']:.4f}")
            report.append(f"  Precision: {metrics['precision']:.4f}")
            report.append(f"  Recall:    {metrics['recall']:.4f}")
            report.append(f"  F1 Score:  {metrics['f1_score']:.4f}")
            report.append(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
            report.append(f"\nConfusion Matrix:")
            report.append(str(metrics['confusion_matrix']))
            report.append(f"\nClassification Report:")
            report.append(metrics['classification_report'])
        
        report_text = '\n'.join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Report saved to {save_path}")
        
        return report_text
    
    def save_results_json(self, filepath: str):
        """
        Save results to JSON file.
        
        Args:
            filepath: Path to save JSON
        """
        # Convert numpy arrays to lists for JSON serialization
        results_json = {}
        for model_name, metrics in self.results.items():
            results_json[model_name] = {
                'accuracy': float(metrics['accuracy']),
                'precision': float(metrics['precision']),
                'recall': float(metrics['recall']),
                'f1_score': float(metrics['f1_score']),
                'roc_auc': float(metrics['roc_auc']),
                'confusion_matrix': metrics['confusion_matrix'].tolist()
            }
        
        with open(filepath, 'w') as f:
            json.dump(results_json, f, indent=2)
        
        print(f"Results saved to {filepath}")


def evaluate_saved_model(model_path: str, extractor_path: str, 
                        test_data_path: str):
    """
    Evaluate a saved model on test data.
    
    Args:
        model_path: Path to saved model
        extractor_path: Path to saved feature extractor
        test_data_path: Path to test data CSV
    """
    # Load model and extractor
    model = joblib.load(model_path)
    extractor = joblib.load(extractor_path)
    
    # Load test data
    test_df = pd.read_csv(test_data_path)
    
    # Preprocess and extract features
    from src.data_preprocessing import TextPreprocessor
    preprocessor = TextPreprocessor()
    
    text_col = 'text' if 'text' in test_df.columns else 'content'
    test_df['cleaned_text'] = test_df[text_col].apply(preprocessor.preprocess_text)
    
    X_test = extractor.transform(test_df['cleaned_text'])
    y_test = test_df['label'].values
    
    # Evaluate
    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(model, X_test, y_test, 'loaded_model')
    
    print("\nEvaluation Results:")
    print(evaluator.generate_report())
    
    return metrics


if __name__ == "__main__":
    # Test the evaluation module
    print("Testing Model Evaluation Module...")
    
    # Create sample predictions
    np.random.seed(42)
    y_true = np.random.randint(0, 2, 100)
    y_pred = np.random.randint(0, 2, 100)
    y_proba = np.random.rand(100)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Create a dummy model class for testing
    class DummyModel:
        def predict(self, X):
            return y_pred
        def predict_proba(self, X):
            return np.column_stack([1 - y_proba, y_proba])
    
    # Evaluate
    metrics = evaluator.evaluate(DummyModel(), None, y_true, 'test_model')
    
    # Print results
    print("\nEvaluation Metrics:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1 Score: {metrics['f1_score']:.4f}")
    
    # Generate visualizations
    evaluator.plot_confusion_matrix(y_true, y_pred, 'test_model')
    evaluator.plot_roc_curve(y_true, y_proba, 'test_model')
    
    # Generate report
    report = evaluator.generate_report()
    print(report)
