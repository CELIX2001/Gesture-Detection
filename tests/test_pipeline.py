"""Tests for inference pipeline."""

import numpy as np
import pytest
from unittest.mock import Mock, patch

from app.inference.pipeline import GestureInferencePipeline


class TestGestureInferencePipeline:
    """Test cases for GestureInferencePipeline."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.pipeline = GestureInferencePipeline()
    
    def test_initialization(self):
        """Test pipeline initialization."""
        assert self.pipeline.smoothing_window > 0
        assert 0 <= self.pipeline.confidence_threshold <= 1
        assert self.pipeline.hand_detector is not None
        assert self.pipeline.feature_extractor is not None
        assert self.pipeline.classifier is not None
    
    def test_predict_no_hand(self):
        """Test prediction with no hand detected."""
        # Create a blank image
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        
        result = self.pipeline.predict(image)
        
        assert result["label"] == "none"
        assert result["confidence"] == 0.0
        assert result["landmarks"] is None
        assert "processing_time_ms" in result
    
    def test_predict_with_mock_hand(self):
        """Test prediction with mocked hand detection."""
        # Create a test image
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Mock hand detection
        with patch.object(self.pipeline.hand_detector, 'detect_hands') as mock_detect:
            # Create mock landmarks
            mock_landmarks = Mock()
            mock_landmarks.landmark = [Mock() for _ in range(21)]
            for i, landmark in enumerate(mock_landmarks.landmark):
                landmark.x = np.random.random()
                landmark.y = np.random.random()
                landmark.z = np.random.random()
                landmark.visibility = 1.0
            
            mock_detect.return_value = ([mock_landmarks], 10.0)
            
            # Mock feature extraction
            with patch.object(self.pipeline.feature_extractor, 'extract_features') as mock_extract:
                mock_extract.return_value = np.random.rand(100).astype(np.float32)
                
                # Mock classifier
                with patch.object(self.pipeline.classifier, 'predict') as mock_predict:
                    mock_predict.return_value = ("open_palm", np.array([0.1, 0.8, 0.1]))
                    
                    result = self.pipeline.predict(image)
                    
                    assert result["label"] == "open_palm"
                    assert result["confidence"] == 0.8
                    assert result["landmarks"] is not None
                    assert "processing_time_ms" in result
    
    def test_predict_batch(self):
        """Test batch prediction."""
        images = [np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(3)]
        
        results = self.pipeline.predict_batch(images)
        
        assert len(results) == 3
        assert all("label" in result for result in results)
        assert all("confidence" in result for result in results)
    
    def test_apply_smoothing(self):
        """Test prediction smoothing."""
        # Add some predictions to history
        self.pipeline.prediction_history.extend(["open_palm", "open_palm", "fist"])
        self.pipeline.probability_history.extend([
            np.array([0.1, 0.8, 0.1]),
            np.array([0.1, 0.8, 0.1]),
            np.array([0.1, 0.1, 0.8])
        ])
        
        smoothed = self.pipeline._apply_smoothing("fist", np.array([0.1, 0.1, 0.8]))
        
        # Should return the most common prediction
        assert smoothed in ["open_palm", "fist"]
    
    def test_get_none_probabilities(self):
        """Test getting 'none' class probabilities."""
        probs = self.pipeline._get_none_probabilities()
        
        assert isinstance(probs, list)
        assert len(probs) > 0
        assert sum(probs) == 1.0  # Should sum to 1
    
    def test_performance_stats(self):
        """Test performance statistics."""
        # Add some fake processing times
        self.pipeline.inference_times = [10.0, 20.0, 30.0, 40.0, 50.0]
        
        stats = self.pipeline.get_performance_stats()
        
        assert "avg_processing_time_ms" in stats
        assert "fps" in stats
        assert "samples" in stats
        assert stats["samples"] == 5
    
    def test_reset_performance_tracking(self):
        """Test performance tracking reset."""
        # Add some fake data
        self.pipeline.inference_times = [10.0, 20.0, 30.0]
        
        self.pipeline.reset_performance_tracking()
        
        assert len(self.pipeline.inference_times) == 0
    
    def test_model_info(self):
        """Test model information."""
        info = self.pipeline.get_model_info()
        
        assert isinstance(info, dict)
        assert "loaded" in info
    
    def test_feature_info(self):
        """Test feature information."""
        info = self.pipeline.get_feature_info()
        
        assert isinstance(info, dict)
        assert "feature_dimension" in info
        assert "feature_names" in info
        assert "config" in info
    
    def test_is_model_loaded(self):
        """Test model loaded status."""
        loaded = self.pipeline.is_model_loaded()
        
        assert isinstance(loaded, bool)
    
    def test_load_model(self):
        """Test model loading."""
        # This will fail if no model is available, which is expected
        loaded = self.pipeline.load_model()
        
        assert isinstance(loaded, bool)
    
    def test_error_handling(self):
        """Test error handling in prediction."""
        # Create an invalid image
        image = np.array([])
        
        result = self.pipeline.predict(image)
        
        assert result["label"] == "none"
        assert result["confidence"] == 0.0
        assert "error" in result or "processing_time_ms" in result


