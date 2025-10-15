"""Tests for feature extraction."""

import numpy as np
import pytest

from app.inference.features import HandFeatureExtractor


class TestHandFeatureExtractor:
    """Test cases for HandFeatureExtractor."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.extractor = HandFeatureExtractor()
        self.sample_landmarks = np.random.rand(21, 3).astype(np.float32)
    
    def test_extract_features(self):
        """Test feature extraction."""
        features = self.extractor.extract_features(self.sample_landmarks)
        
        assert isinstance(features, np.ndarray)
        assert features.dtype == np.float32
        assert len(features) > 0
    
    def test_feature_dimension(self):
        """Test feature dimension calculation."""
        expected_dim = self.extractor.get_feature_dimension()
        features = self.extractor.extract_features(self.sample_landmarks)
        
        assert len(features) == expected_dim
    
    def test_feature_names(self):
        """Test feature names."""
        names = self.extractor.get_feature_names()
        
        assert isinstance(names, list)
        assert len(names) > 0
        assert all(isinstance(name, str) for name in names)
    
    def test_validate_landmarks_valid(self):
        """Test landmark validation with valid landmarks."""
        valid_landmarks = np.random.rand(21, 3).astype(np.float32)
        assert self.extractor.validate_landmarks(valid_landmarks)
    
    def test_validate_landmarks_invalid_shape(self):
        """Test landmark validation with invalid shape."""
        invalid_landmarks = np.random.rand(20, 3).astype(np.float32)
        assert not self.extractor.validate_landmarks(invalid_landmarks)
    
    def test_validate_landmarks_nan(self):
        """Test landmark validation with NaN values."""
        invalid_landmarks = np.random.rand(21, 3).astype(np.float32)
        invalid_landmarks[0, 0] = np.nan
        assert not self.extractor.validate_landmarks(invalid_landmarks)
    
    def test_validate_landmarks_infinite(self):
        """Test landmark validation with infinite values."""
        invalid_landmarks = np.random.rand(21, 3).astype(np.float32)
        invalid_landmarks[0, 0] = np.inf
        assert not self.extractor.validate_landmarks(invalid_landmarks)
    
    def test_normalize_landmarks(self):
        """Test landmark normalization."""
        normalized = self.extractor._normalize_landmarks(self.sample_landmarks)
        
        assert normalized.shape == self.sample_landmarks.shape
        assert np.isfinite(normalized).all()
    
    def test_compute_distances(self):
        """Test distance computation."""
        distances = self.extractor._compute_distances(self.sample_landmarks)
        
        assert isinstance(distances, list)
        assert len(distances) > 0
        assert all(isinstance(d, float) for d in distances)
    
    def test_compute_angles(self):
        """Test angle computation."""
        angles = self.extractor._compute_angles(self.sample_landmarks)
        
        assert isinstance(angles, list)
        assert len(angles) > 0
        assert all(isinstance(a, float) for a in angles)
        assert all(0 <= a <= np.pi for a in angles)
    
    def test_compute_finger_tip_distances(self):
        """Test finger tip distance computation."""
        distances = self.extractor._compute_finger_tip_distances(self.sample_landmarks)
        
        assert isinstance(distances, list)
        assert len(distances) == 10  # C(5,2) = 10 combinations
        assert all(isinstance(d, float) for d in distances)
    
    def test_compute_palm_center_distances(self):
        """Test palm center distance computation."""
        distances = self.extractor._compute_palm_center_distances(self.sample_landmarks)
        
        assert isinstance(distances, list)
        assert len(distances) == 5  # 5 finger tips
        assert all(isinstance(d, float) for d in distances)
    
    def test_save_and_load_config(self, tmp_path):
        """Test configuration saving and loading."""
        config_path = tmp_path / "test_config.json"
        
        # Save configuration
        self.extractor.save_config(str(config_path))
        assert config_path.exists()
        
        # Load configuration
        loaded_extractor = HandFeatureExtractor.load_config(str(config_path))
        assert loaded_extractor.feature_config == self.extractor.feature_config
    
    def test_default_config(self):
        """Test default configuration."""
        config = self.extractor._get_default_config()
        
        assert isinstance(config, dict)
        assert "normalize_by_hand_size" in config
        assert "use_wrist_reference" in config
        assert "compute_distances" in config
        assert "compute_angles" in config


