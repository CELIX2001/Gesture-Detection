"""End-to-end inference pipeline for hand gesture recognition."""

import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
from mediapipe.framework.formats import landmark_pb2

from .classifier import GestureClassifier
from .features import HandFeatureExtractor
from .mediapipe_wrapper import MediaPipeHandDetector
from ..core import LoggerMixin, settings


class GestureInferencePipeline(LoggerMixin):
    """End-to-end pipeline for hand gesture recognition."""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        feature_config_path: Optional[str] = None,
        smoothing_window: int = 5,
        confidence_threshold: float = 0.5
    ):
        """Initialize the inference pipeline.
        
        Args:
            model_path: Path to trained model
            feature_config_path: Path to feature configuration
            smoothing_window: Window size for prediction smoothing
            confidence_threshold: Minimum confidence for predictions
        """
        self.smoothing_window = smoothing_window
        self.confidence_threshold = confidence_threshold
        
        # Initialize components
        self.hand_detector = MediaPipeHandDetector(
            min_detection_confidence=settings.landmark_confidence_threshold,
            min_tracking_confidence=settings.landmark_confidence_threshold
        )
        
        self.feature_extractor = HandFeatureExtractor()
        if feature_config_path:
            self.feature_extractor = HandFeatureExtractor.load_config(feature_config_path)
        
        self.classifier = GestureClassifier(model_path)
        
        # Prediction smoothing
        self.prediction_history = deque(maxlen=smoothing_window)
        self.probability_history = deque(maxlen=smoothing_window)
        
        # Performance tracking
        self.inference_times = []
        self.max_tracking_samples = 100
        
        self.logger.info(
            "Gesture inference pipeline initialized",
            smoothing_window=smoothing_window,
            confidence_threshold=confidence_threshold
        )
    
    def predict(self, image: np.ndarray) -> Dict:
        """Predict gesture from image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with prediction results
        """
        start_time = time.time()
        
        try:
            # Detect hands
            landmarks_list, detection_time = self.hand_detector.detect_hands(image)
            
            if not landmarks_list:
                result = {
                    "label": "none",
                    "confidence": 0.0,
                    "probabilities": self._get_none_probabilities(),
                    "landmarks": None,
                    "processing_time_ms": (time.time() - start_time) * 1000,
                    "detection_time_ms": detection_time,
                    "feature_extraction_time_ms": 0,
                    "classification_time_ms": 0
                }
                return result
            
            # Use the first detected hand
            landmarks = landmarks_list[0]
            
            # Check hand confidence
            if not self.hand_detector.is_hand_confidence_sufficient(landmarks):
                result = {
                    "label": "none",
                    "confidence": 0.0,
                    "probabilities": self._get_none_probabilities(),
                    "landmarks": self.hand_detector.get_landmarks_array(landmarks),
                    "processing_time_ms": (time.time() - start_time) * 1000,
                    "detection_time_ms": detection_time,
                    "feature_extraction_time_ms": 0,
                    "classification_time_ms": 0
                }
                return result
            
            # Extract features
            feature_start = time.time()
            landmarks_array = self.hand_detector.get_landmarks_array(landmarks)
            
            if not self.feature_extractor.validate_landmarks(landmarks_array):
                result = {
                    "label": "none",
                    "confidence": 0.0,
                    "probabilities": self._get_none_probabilities(),
                    "landmarks": landmarks_array,
                    "processing_time_ms": (time.time() - start_time) * 1000,
                    "detection_time_ms": detection_time,
                    "feature_extraction_time_ms": 0,
                    "classification_time_ms": 0
                }
                return result
            
            features = self.feature_extractor.extract_features(landmarks_array)
            feature_time = (time.time() - feature_start) * 1000
            
            # Classify
            classification_start = time.time()
            predicted_class, probabilities = self.classifier.predict(features)
            classification_time = (time.time() - classification_start) * 1000
            
            # Apply smoothing
            smoothed_prediction = self._apply_smoothing(predicted_class, probabilities)
            
            # Calculate confidence
            confidence = np.max(probabilities)
            
            # Apply confidence threshold
            if confidence < self.confidence_threshold:
                predicted_class = "none"
                confidence = 0.0
            
            total_time = (time.time() - start_time) * 1000
            
            # Track performance
            self.inference_times.append(total_time)
            if len(self.inference_times) > self.max_tracking_samples:
                self.inference_times.pop(0)
            
            result = {
                "label": predicted_class,
                "confidence": confidence,
                "probabilities": probabilities.tolist(),
                "landmarks": landmarks_array.tolist(),
                "processing_time_ms": total_time,
                "detection_time_ms": detection_time,
                "feature_extraction_time_ms": feature_time,
                "classification_time_ms": classification_time,
                "smoothed": smoothed_prediction != predicted_class
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Inference failed: {e}")
            return {
                "label": "none",
                "confidence": 0.0,
                "probabilities": self._get_none_probabilities(),
                "landmarks": None,
                "processing_time_ms": (time.time() - start_time) * 1000,
                "error": str(e)
            }
    
    def predict_batch(self, images: List[np.ndarray]) -> List[Dict]:
        """Predict gestures for a batch of images.
        
        Args:
            images: List of input images
            
        Returns:
            List of prediction results
        """
        results = []
        for image in images:
            result = self.predict(image)
            results.append(result)
        return results
    
    def _apply_smoothing(self, predicted_class: str, probabilities: np.ndarray) -> str:
        """Apply temporal smoothing to predictions.
        
        Args:
            predicted_class: Current prediction
            probabilities: Current probabilities
            
        Returns:
            Smoothed prediction
        """
        # Add to history
        self.prediction_history.append(predicted_class)
        self.probability_history.append(probabilities)
        
        if len(self.prediction_history) < self.smoothing_window:
            return predicted_class
        
        # Calculate smoothed probabilities
        avg_probabilities = np.mean(list(self.probability_history), axis=0)
        smoothed_class_id = np.argmax(avg_probabilities)
        
        # Get class name from ID
        class_names = self.classifier.class_names
        if smoothed_class_id < len(class_names):
            return class_names[smoothed_class_id]
        
        return predicted_class
    
    def _get_none_probabilities(self) -> List[float]:
        """Get probability vector for 'none' class.
        
        Returns:
            Probability vector with 'none' class set to 1.0
        """
        num_classes = len(self.classifier.class_names)
        probabilities = [0.0] * num_classes
        if "none" in self.classifier.class_names:
            none_index = self.classifier.class_names.index("none")
            probabilities[none_index] = 1.0
        else:
            probabilities[0] = 1.0  # First class as fallback
        return probabilities
    
    def get_performance_stats(self) -> Dict:
        """Get performance statistics.
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.inference_times:
            return {"avg_processing_time_ms": 0, "fps": 0, "samples": 0}
        
        avg_time = np.mean(self.inference_times)
        fps = 1000 / avg_time if avg_time > 0 else 0
        
        return {
            "avg_processing_time_ms": avg_time,
            "fps": fps,
            "samples": len(self.inference_times),
            "min_time_ms": np.min(self.inference_times),
            "max_time_ms": np.max(self.inference_times),
            "hand_detection_stats": self.hand_detector.get_performance_stats()
        }
    
    def reset_performance_tracking(self) -> None:
        """Reset performance tracking statistics."""
        self.inference_times.clear()
        self.hand_detector.reset_performance_tracking()
        self.logger.info("Performance tracking reset")
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model.
        
        Returns:
            Dictionary with model information
        """
        return self.classifier.get_model_info()
    
    def is_model_loaded(self) -> bool:
        """Check if the model is loaded.
        
        Returns:
            True if model is loaded
        """
        return self.classifier.is_loaded
    
    def load_model(self) -> bool:
        """Load the model.
        
        Returns:
            True if model loaded successfully
        """
        return self.classifier.load_model()
    
    def get_feature_info(self) -> Dict:
        """Get information about feature extraction.
        
        Returns:
            Dictionary with feature information
        """
        return {
            "feature_dimension": self.feature_extractor.get_feature_dimension(),
            "feature_names": self.feature_extractor.get_feature_names(),
            "config": self.feature_extractor.feature_config
        }


