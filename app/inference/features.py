"""Feature engineering for hand gesture recognition."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import pdist, squareform

from ..core import LoggerMixin, settings


class HandFeatureExtractor(LoggerMixin):
    """Feature extractor for hand landmarks."""
    
    def __init__(self, feature_config: Optional[Dict] = None):
        """Initialize the feature extractor.
        
        Args:
            feature_config: Configuration for feature extraction
        """
        self.feature_config = feature_config or self._get_default_config()
        self.logger.info("Hand feature extractor initialized", config=self.feature_config)
    
    def _get_default_config(self) -> Dict:
        """Get default feature extraction configuration."""
        return {
            "normalize_by_hand_size": True,
            "use_wrist_reference": True,
            "compute_distances": True,
            "compute_angles": True,
            "distance_pairs": [
                (0, 4),   # wrist to thumb tip
                (0, 8),   # wrist to index tip
                (0, 12),  # wrist to middle tip
                (0, 16),  # wrist to ring tip
                (0, 20),  # wrist to pinky tip
                (4, 8),   # thumb to index
                (8, 12),  # index to middle
                (12, 16), # middle to ring
                (16, 20), # ring to pinky
            ],
            "angle_joints": [
                (0, 1, 2),   # wrist, thumb cmc, thumb mcp
                (0, 5, 6),   # wrist, index mcp, index pip
                (0, 9, 10),  # wrist, middle mcp, middle pip
                (0, 13, 14), # wrist, ring mcp, ring pip
                (0, 17, 18), # wrist, pinky mcp, pinky pip
            ],
            "finger_tip_distances": True,
            "palm_center_distances": True,
        }
    
    def extract_features(self, landmarks: np.ndarray) -> np.ndarray:
        """Extract features from hand landmarks.
        
        Args:
            landmarks: Hand landmarks array of shape (21, 3)
            
        Returns:
            Feature vector
        """
        if landmarks.shape != (21, 3):
            raise ValueError(f"Expected landmarks shape (21, 3), got {landmarks.shape}")
        
        features = []
        
        # Normalize landmarks
        normalized_landmarks = self._normalize_landmarks(landmarks)
        features.extend(normalized_landmarks.flatten())
        
        # Add engineered features
        if self.feature_config["compute_distances"]:
            distances = self._compute_distances(normalized_landmarks)
            features.extend(distances)
        
        if self.feature_config["compute_angles"]:
            angles = self._compute_angles(normalized_landmarks)
            features.extend(angles)
        
        if self.feature_config["finger_tip_distances"]:
            tip_distances = self._compute_finger_tip_distances(normalized_landmarks)
            features.extend(tip_distances)
        
        if self.feature_config["palm_center_distances"]:
            palm_distances = self._compute_palm_center_distances(normalized_landmarks)
            features.extend(palm_distances)
        
        return np.array(features, dtype=np.float32)
    
    def _normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """Normalize landmarks by hand size and wrist reference.
        
        Args:
            landmarks: Raw landmarks array
            
        Returns:
            Normalized landmarks array
        """
        normalized = landmarks.copy()
        
        if self.feature_config["use_wrist_reference"]:
            # Use wrist (landmark 0) as reference point
            wrist = landmarks[0]
            normalized = normalized - wrist
        
        if self.feature_config["normalize_by_hand_size"]:
            # Normalize by hand size (distance from wrist to middle finger tip)
            hand_size = np.linalg.norm(landmarks[0] - landmarks[12])  # wrist to middle tip
            if hand_size > 0:
                normalized = normalized / hand_size
        
        return normalized
    
    def _compute_distances(self, landmarks: np.ndarray) -> List[float]:
        """Compute pairwise distances between key landmarks.
        
        Args:
            landmarks: Normalized landmarks array
            
        Returns:
            List of distances
        """
        distances = []
        
        for pair in self.feature_config["distance_pairs"]:
            point1, point2 = pair
            distance = np.linalg.norm(landmarks[point1] - landmarks[point2])
            distances.append(distance)
        
        return distances
    
    def _compute_angles(self, landmarks: np.ndarray) -> List[float]:
        """Compute angles between joint points.
        
        Args:
            landmarks: Normalized landmarks array
            
        Returns:
            List of angles in radians
        """
        angles = []
        
        for joint_triple in self.feature_config["angle_joints"]:
            p1, p2, p3 = joint_triple
            
            # Vectors from p2 to p1 and p2 to p3
            v1 = landmarks[p1] - landmarks[p2]
            v2 = landmarks[p3] - landmarks[p2]
            
            # Compute angle using dot product
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)  # Avoid numerical errors
            angle = np.arccos(cos_angle)
            angles.append(angle)
        
        return angles
    
    def _compute_finger_tip_distances(self, landmarks: np.ndarray) -> List[float]:
        """Compute distances between finger tips.
        
        Args:
            landmarks: Normalized landmarks array
            
        Returns:
            List of finger tip distances
        """
        finger_tips = [4, 8, 12, 16, 20]  # Thumb, index, middle, ring, pinky tips
        distances = []
        
        for i in range(len(finger_tips)):
            for j in range(i + 1, len(finger_tips)):
                tip1, tip2 = finger_tips[i], finger_tips[j]
                distance = np.linalg.norm(landmarks[tip1] - landmarks[tip2])
                distances.append(distance)
        
        return distances
    
    def _compute_palm_center_distances(self, landmarks: np.ndarray) -> List[float]:
        """Compute distances from palm center to key points.
        
        Args:
            landmarks: Normalized landmarks array
            
        Returns:
            List of palm center distances
        """
        # Palm center is approximated as the center of palm landmarks
        palm_landmarks = [0, 1, 5, 9, 13, 17]  # Wrist and MCP joints
        palm_center = np.mean(landmarks[palm_landmarks], axis=0)
        
        # Compute distances to finger tips
        finger_tips = [4, 8, 12, 16, 20]
        distances = []
        
        for tip in finger_tips:
            distance = np.linalg.norm(landmarks[tip] - palm_center)
            distances.append(distance)
        
        return distances
    
    def get_feature_names(self) -> List[str]:
        """Get names of all features.
        
        Returns:
            List of feature names
        """
        names = []
        
        # Landmark coordinates
        for i in range(21):
            for coord in ['x', 'y', 'z']:
                names.append(f"landmark_{i}_{coord}")
        
        # Distances
        if self.feature_config["compute_distances"]:
            for pair in self.feature_config["distance_pairs"]:
                names.append(f"distance_{pair[0]}_{pair[1]}")
        
        # Angles
        if self.feature_config["compute_angles"]:
            for i, joint_triple in enumerate(self.feature_config["angle_joints"]):
                names.append(f"angle_{i}")
        
        # Finger tip distances
        if self.feature_config["finger_tip_distances"]:
            finger_tips = [4, 8, 12, 16, 20]
            for i in range(len(finger_tips)):
                for j in range(i + 1, len(finger_tips)):
                    names.append(f"tip_distance_{finger_tips[i]}_{finger_tips[j]}")
        
        # Palm center distances
        if self.feature_config["palm_center_distances"]:
            finger_tips = [4, 8, 12, 16, 20]
            for tip in finger_tips:
                names.append(f"palm_distance_{tip}")
        
        return names
    
    def get_feature_dimension(self) -> int:
        """Get the dimension of the feature vector.
        
        Returns:
            Feature vector dimension
        """
        # Landmark coordinates: 21 * 3 = 63
        dim = 63
        
        if self.feature_config["compute_distances"]:
            dim += len(self.feature_config["distance_pairs"])
        
        if self.feature_config["compute_angles"]:
            dim += len(self.feature_config["angle_joints"])
        
        if self.feature_config["finger_tip_distances"]:
            # C(5,2) = 10 combinations
            dim += 10
        
        if self.feature_config["palm_center_distances"]:
            dim += 5  # 5 finger tips
        
        return dim
    
    def save_config(self, path: str) -> None:
        """Save feature configuration to file.
        
        Args:
            path: Path to save configuration
        """
        config_path = Path(path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            json.dump(self.feature_config, f, indent=2)
        
        self.logger.info(f"Feature configuration saved to {path}")
    
    @classmethod
    def load_config(cls, path: str) -> 'HandFeatureExtractor':
        """Load feature extractor from configuration file.
        
        Args:
            path: Path to configuration file
            
        Returns:
            HandFeatureExtractor instance
        """
        with open(path, 'r') as f:
            config = json.load(f)
        
        return cls(feature_config=config)
    
    def validate_landmarks(self, landmarks: np.ndarray) -> bool:
        """Validate that landmarks are valid for feature extraction.
        
        Args:
            landmarks: Landmarks array
            
        Returns:
            True if landmarks are valid
        """
        if landmarks.shape != (21, 3):
            return False
        
        # Check for NaN or infinite values
        if not np.isfinite(landmarks).all():
            return False
        
        # Check if landmarks are within reasonable bounds (normalized coordinates)
        if np.any(landmarks < -2) or np.any(landmarks > 2):
            return False
        
        return True


