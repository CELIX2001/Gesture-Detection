"""Classifier for hand gesture recognition."""

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import lightgbm as lgb

from ..core import LoggerMixin, settings, get_class_names, get_class_id_to_name


class GestureClassifier(LoggerMixin):
    """Main classifier for hand gesture recognition."""
    
    def __init__(self, model_path: Optional[str] = None):
        """Initialize the classifier.
        
        Args:
            model_path: Path to saved model file
        """
        self.model_path = model_path or settings.model_path
        self.model: Optional[BaseEstimator] = None
        self.scaler: Optional[StandardScaler] = None
        self.class_names = get_class_names()
        self.class_id_to_name = get_class_id_to_name()
        self.is_loaded = False
        
        self.logger.info("Gesture classifier initialized", model_path=self.model_path)
    
    def load_model(self) -> bool:
        """Load the trained model and scaler.
        
        Returns:
            True if model loaded successfully
        """
        try:
            model_path = Path(self.model_path)
            if not model_path.exists():
                self.logger.error(f"Model file not found: {model_path}")
                return False
            
            # Load model and scaler
            with open(model_path, 'rb') as f:
                model_data = pickle.load(f)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.class_names = model_data.get('class_names', self.class_names)
            self.class_id_to_name = model_data.get('class_id_to_name', self.class_id_to_name)
            
            self.is_loaded = True
            self.logger.info(
                "Model loaded successfully",
                model_type=type(self.model).__name__,
                num_classes=len(self.class_names)
            )
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            return False
    
    def predict(self, features: np.ndarray) -> Tuple[str, np.ndarray]:
        """Predict gesture class from features.
        
        Args:
            features: Feature vector
            
        Returns:
            Tuple of (predicted_class, class_probabilities)
        """
        if not self.is_loaded:
            if not self.load_model():
                return "none", np.array([1.0] + [0.0] * (len(self.class_names) - 1))
        
        try:
            # Scale features
            if self.scaler is not None:
                features_scaled = self.scaler.transform(features.reshape(1, -1))
            else:
                features_scaled = features.reshape(1, -1)
            
            # Get prediction and probabilities
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features_scaled)[0]
            else:
                # For models without predict_proba, create one-hot encoding
                prediction = self.model.predict(features_scaled)[0]
                probabilities = np.zeros(len(self.class_names))
                probabilities[prediction] = 1.0
            
            # Get predicted class
            predicted_class_id = np.argmax(probabilities)
            predicted_class = self.class_id_to_name.get(predicted_class_id, "none")
            
            return predicted_class, probabilities
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return "none", np.array([1.0] + [0.0] * (len(self.class_names) - 1))
    
    def predict_batch(self, features_batch: np.ndarray) -> Tuple[List[str], np.ndarray]:
        """Predict gesture classes for a batch of features.
        
        Args:
            features_batch: Batch of feature vectors
            
        Returns:
            Tuple of (predicted_classes, class_probabilities)
        """
        if not self.is_loaded:
            if not self.load_model():
                return ["none"] * len(features_batch), np.ones((len(features_batch), len(self.class_names)))
        
        try:
            # Scale features
            if self.scaler is not None:
                features_scaled = self.scaler.transform(features_batch)
            else:
                features_scaled = features_batch
            
            # Get predictions and probabilities
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(features_scaled)
            else:
                predictions = self.model.predict(features_scaled)
                probabilities = np.zeros((len(features_batch), len(self.class_names)))
                for i, pred in enumerate(predictions):
                    probabilities[i, pred] = 1.0
            
            # Get predicted classes
            predicted_class_ids = np.argmax(probabilities, axis=1)
            predicted_classes = [self.class_id_to_name.get(cid, "none") for cid in predicted_class_ids]
            
            return predicted_classes, probabilities
            
        except Exception as e:
            self.logger.error(f"Batch prediction failed: {e}")
            return ["none"] * len(features_batch), np.ones((len(features_batch), len(self.class_names)))
    
    def get_class_probability(self, features: np.ndarray, class_name: str) -> float:
        """Get probability for a specific class.
        
        Args:
            features: Feature vector
            class_name: Name of the class
            
        Returns:
            Probability for the specified class
        """
        _, probabilities = self.predict(features)
        
        if class_name not in self.class_names:
            return 0.0
        
        class_index = self.class_names.index(class_name)
        return probabilities[class_index]
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        if not self.is_loaded:
            return {"loaded": False}
        
        info = {
            "loaded": True,
            "model_type": type(self.model).__name__,
            "num_classes": len(self.class_names),
            "class_names": self.class_names,
            "has_scaler": self.scaler is not None,
        }
        
        # Add model-specific information
        if hasattr(self.model, 'n_features_in_'):
            info["n_features"] = self.model.n_features_in_
        
        if hasattr(self.model, 'classes_'):
            info["model_classes"] = self.model.classes_.tolist()
        
        return info


class ClassifierFactory:
    """Factory for creating different types of classifiers."""
    
    @staticmethod
    def create_classifier(
        classifier_type: str,
        random_state: int = 42,
        **kwargs
    ) -> BaseEstimator:
        """Create a classifier of the specified type.
        
        Args:
            classifier_type: Type of classifier ('svm', 'lgbm', 'mlp', 'rf', 'lr')
            random_state: Random state for reproducibility
            **kwargs: Additional parameters for the classifier
            
        Returns:
            Classifier instance
        """
        if classifier_type.lower() == 'svm':
            return SVC(
                probability=True,
                random_state=random_state,
                **kwargs
            )
        elif classifier_type.lower() == 'lgbm':
            return lgb.LGBMClassifier(
                random_state=random_state,
                verbose=-1,
                **kwargs
            )
        elif classifier_type.lower() == 'mlp':
            return MLPClassifier(
                random_state=random_state,
                max_iter=1000,
                **kwargs
            )
        elif classifier_type.lower() == 'rf':
            return RandomForestClassifier(
                random_state=random_state,
                **kwargs
            )
        elif classifier_type.lower() == 'lr':
            return LogisticRegression(
                random_state=random_state,
                max_iter=1000,
                **kwargs
            )
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")
    
    @staticmethod
    def get_default_params(classifier_type: str) -> Dict:
        """Get default parameters for a classifier type.
        
        Args:
            classifier_type: Type of classifier
            
        Returns:
            Dictionary of default parameters
        """
        defaults = {
            'svm': {
                'C': 1.0,
                'kernel': 'rbf',
                'gamma': 'scale'
            },
            'lgbm': {
                'n_estimators': 100,
                'learning_rate': 0.1,
                'max_depth': 6,
                'num_leaves': 31
            },
            'mlp': {
                'hidden_layer_sizes': (100, 50),
                'activation': 'relu',
                'solver': 'adam',
                'alpha': 0.0001
            },
            'rf': {
                'n_estimators': 100,
                'max_depth': None,
                'min_samples_split': 2,
                'min_samples_leaf': 1
            },
            'lr': {
                'C': 1.0,
                'penalty': 'l2',
                'solver': 'lbfgs'
            }
        }
        
        return defaults.get(classifier_type.lower(), {})
    
    @staticmethod
    def get_grid_search_params(classifier_type: str) -> Dict:
        """Get parameters for grid search.
        
        Args:
            classifier_type: Type of classifier
            
        Returns:
            Dictionary of parameters for grid search
        """
        grid_params = {
            'svm': {
                'C': [0.1, 1, 10, 100],
                'kernel': ['rbf', 'linear', 'poly'],
                'gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1]
            },
            'lgbm': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 6, 9],
                'num_leaves': [15, 31, 63]
            },
            'mlp': {
                'hidden_layer_sizes': [(50,), (100,), (100, 50), (100, 50, 25)],
                'activation': ['relu', 'tanh'],
                'solver': ['adam', 'lbfgs'],
                'alpha': [0.0001, 0.001, 0.01]
            },
            'rf': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'lr': {
                'C': [0.1, 1, 10, 100],
                'penalty': ['l1', 'l2'],
                'solver': ['liblinear', 'lbfgs']
            }
        }
        
        return grid_params.get(classifier_type.lower(), {})


