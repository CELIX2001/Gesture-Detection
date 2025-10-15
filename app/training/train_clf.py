"""Train classifier for hand gesture recognition."""

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler

from ..core import LoggerMixin, settings, get_class_names, get_class_id_to_name
from ..inference import ClassifierFactory


class GestureTrainer(LoggerMixin):
    """Trainer for hand gesture recognition models."""
    
    def __init__(self, data_dir: str = "data/processed", model_dir: str = "models"):
        """Initialize the trainer.
        
        Args:
            data_dir: Directory containing processed dataset
            model_dir: Directory to save trained models
        """
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        self.class_names = get_class_names()
        self.class_id_to_name = get_class_id_to_name()
        
        self.logger.info("Gesture trainer initialized")
    
    def train_classifier(
        self,
        classifier_type: str,
        use_grid_search: bool = True,
        cv_folds: int = 5,
        random_state: int = 42
    ) -> Dict:
        """Train a classifier.
        
        Args:
            classifier_type: Type of classifier ('svm', 'lgbm', 'mlp', 'rf', 'lr')
            use_grid_search: Whether to use grid search for hyperparameter tuning
            cv_folds: Number of cross-validation folds
            random_state: Random state for reproducibility
            
        Returns:
            Dictionary with training results
        """
        self.logger.info(f"Training {classifier_type} classifier")
        
        # Load dataset
        X_train, X_test, y_train, y_test = self._load_dataset()
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Create classifier
        if use_grid_search:
            classifier = self._create_classifier_with_grid_search(
                classifier_type, X_train_scaled, y_train, cv_folds, random_state
            )
        else:
            classifier = ClassifierFactory.create_classifier(classifier_type, random_state)
            classifier.fit(X_train_scaled, y_train)
        
        # Evaluate model
        train_start = time.time()
        train_accuracy = classifier.score(X_train_scaled, y_train)
        test_accuracy = classifier.score(X_test_scaled, y_test)
        training_time = time.time() - train_start
        
        # Get predictions
        y_pred = classifier.predict(X_test_scaled)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred)
        
        # Save model
        model_path = self._save_model(classifier, scaler, metrics)
        
        # Create training results
        results = {
            "classifier_type": classifier_type,
            "model_path": str(model_path),
            "training_time_seconds": training_time,
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
            "metrics": metrics,
            "dataset_info": self._get_dataset_info(),
            "feature_dimension": X_train.shape[1],
            "num_classes": len(self.class_names)
        }
        
        # Save training results
        self._save_training_results(results)
        
        self.logger.info(
            "Training completed",
            classifier_type=classifier_type,
            test_accuracy=test_accuracy,
            training_time=training_time
        )
        
        return results
    
    def _load_dataset(self) -> tuple:
        """Load the processed dataset.
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X_train = np.load(self.data_dir / "X_train.npy")
        X_test = np.load(self.data_dir / "X_test.npy")
        y_train = np.load(self.data_dir / "y_train.npy")
        y_test = np.load(self.data_dir / "y_test.npy")
        
        self.logger.info(
            "Dataset loaded",
            train_samples=len(X_train),
            test_samples=len(X_test),
            feature_dimension=X_train.shape[1]
        )
        
        return X_train, X_test, y_train, y_test
    
    def _create_classifier_with_grid_search(
        self,
        classifier_type: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        cv_folds: int,
        random_state: int
    ):
        """Create classifier with grid search.
        
        Args:
            classifier_type: Type of classifier
            X_train: Training features
            y_train: Training labels
            cv_folds: Number of CV folds
            random_state: Random state
            
        Returns:
            Best classifier from grid search
        """
        # Get grid search parameters
        param_grid = ClassifierFactory.get_grid_search_params(classifier_type)
        
        # Create base classifier
        base_classifier = ClassifierFactory.create_classifier(classifier_type, random_state)
        
        # Perform grid search
        grid_search = GridSearchCV(
            base_classifier,
            param_grid,
            cv=cv_folds,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        self.logger.info(f"Starting grid search for {classifier_type}")
        grid_search.fit(X_train, y_train)
        
        self.logger.info(
            "Grid search completed",
            best_score=grid_search.best_score_,
            best_params=grid_search.best_params_
        )
        
        return grid_search.best_estimator_
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """Calculate classification metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary with metrics
        """
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        # Classification report
        report = classification_report(
            y_true, y_pred, 
            target_names=self.class_names,
            output_dict=True
        )
        
        # Calculate macro and weighted F1 scores
        macro_f1 = report['macro avg']['f1-score']
        weighted_f1 = report['weighted avg']['f1-score']
        
        metrics = {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "per_class_metrics": {
                class_name: report[class_name] 
                for class_name in self.class_names 
                if class_name in report
            }
        }
        
        return metrics
    
    def _save_model(self, classifier, scaler: StandardScaler, metrics: Dict) -> Path:
        """Save trained model and scaler.
        
        Args:
            classifier: Trained classifier
            scaler: Fitted scaler
            metrics: Training metrics
            
        Returns:
            Path to saved model
        """
        model_data = {
            'model': classifier,
            'scaler': scaler,
            'class_names': self.class_names,
            'class_id_to_name': self.class_id_to_name,
            'metrics': metrics,
            'feature_dimension': classifier.n_features_in_ if hasattr(classifier, 'n_features_in_') else None
        }
        
        model_path = self.model_dir / "gesture_classifier.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        self.logger.info(f"Model saved to {model_path}")
        return model_path
    
    def _save_training_results(self, results: Dict) -> None:
        """Save training results.
        
        Args:
            results: Training results dictionary
        """
        results_path = self.model_dir / "training_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        self.logger.info(f"Training results saved to {results_path}")
    
    def _get_dataset_info(self) -> Dict:
        """Get dataset information.
        
        Returns:
            Dictionary with dataset information
        """
        info_path = self.data_dir / "dataset_info.json"
        if info_path.exists():
            with open(info_path, 'r') as f:
                return json.load(f)
        return {}
    
    def evaluate_model(self, model_path: Optional[str] = None) -> Dict:
        """Evaluate a trained model.
        
        Args:
            model_path: Path to model file
            
        Returns:
            Dictionary with evaluation results
        """
        if model_path is None:
            model_path = self.model_dir / "gesture_classifier.pkl"
        
        # Load model
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        classifier = model_data['model']
        scaler = model_data['scaler']
        
        # Load test data
        X_test = np.load(self.data_dir / "X_test.npy")
        y_test = np.load(self.data_dir / "y_test.npy")
        
        # Scale features
        X_test_scaled = scaler.transform(X_test)
        
        # Get predictions
        y_pred = classifier.predict(X_test_scaled)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred)
        
        return metrics


def main():
    """Main function for training classifier."""
    parser = argparse.ArgumentParser(description="Train hand gesture classifier")
    parser.add_argument(
        "--clf",
        choices=['svm', 'lgbm', 'mlp', 'rf', 'lr'],
        required=True,
        help="Type of classifier to train"
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Directory containing processed dataset"
    )
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory to save trained model"
    )
    parser.add_argument(
        "--no-grid-search",
        action="store_true",
        help="Skip grid search for hyperparameter tuning"
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds"
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for reproducibility"
    )
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = GestureTrainer(args.data_dir, args.model_dir)
    
    # Train classifier
    try:
        results = trainer.train_classifier(
            args.clf,
            use_grid_search=not args.no_grid_search,
            cv_folds=args.cv_folds,
            random_state=args.random_state
        )
        
        print("\n=== Training Results ===")
        print(f"Classifier: {results['classifier_type']}")
        print(f"Test Accuracy: {results['test_accuracy']:.4f}")
        print(f"Training Time: {results['training_time_seconds']:.2f} seconds")
        print(f"Model saved to: {results['model_path']}")
        
    except Exception as e:
        print(f"Training failed: {e}")


if __name__ == "__main__":
    main()


