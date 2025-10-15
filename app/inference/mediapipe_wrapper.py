"""MediaPipe wrapper for hand landmark detection."""

import time
from typing import List, Optional, Tuple, Union

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.framework.formats import landmark_pb2

from ..core import LoggerMixin, settings


class MediaPipeHandDetector(LoggerMixin):
    """MediaPipe-based hand landmark detector with performance monitoring."""
    
    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ):
        """Initialize the MediaPipe hand detector.
        
        Args:
            static_image_mode: Whether to treat input as static images or video stream
            max_num_hands: Maximum number of hands to detect
            min_detection_confidence: Minimum confidence for hand detection
            min_tracking_confidence: Minimum confidence for hand tracking
        """
        self.static_image_mode = static_image_mode
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        # Initialize MediaPipe hands
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        
        # Performance tracking
        self.detection_times: List[float] = []
        self.max_tracking_samples = 100
        
        self.logger.info(
            "MediaPipe hand detector initialized",
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
    
    def detect_hands(self, image: np.ndarray) -> Tuple[List[landmark_pb2.NormalizedLandmarkList], float]:
        """Detect hands in an image and return landmarks.
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            Tuple of (landmarks_list, processing_time_ms)
        """
        start_time = time.time()
        
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.hands.process(rgb_image)
        
        processing_time = (time.time() - start_time) * 1000  # Convert to milliseconds
        
        # Track performance
        self.detection_times.append(processing_time)
        if len(self.detection_times) > self.max_tracking_samples:
            self.detection_times.pop(0)
        
        landmarks_list = []
        if results.multi_hand_landmarks:
            landmarks_list = results.multi_hand_landmarks
        
        # Log performance if needed
        if len(self.detection_times) % 10 == 0:  # Log every 10 detections
            avg_time = np.mean(self.detection_times)
            self.logger.debug(
                "Hand detection performance",
                avg_processing_time_ms=avg_time,
                hands_detected=len(landmarks_list)
            )
        
        return landmarks_list, processing_time
    
    def get_landmarks_array(self, landmarks: landmark_pb2.NormalizedLandmarkList) -> np.ndarray:
        """Convert MediaPipe landmarks to numpy array.
        
        Args:
            landmarks: MediaPipe landmark list
            
        Returns:
            Numpy array of shape (21, 3) with x, y, z coordinates
        """
        landmarks_array = np.zeros((21, 3), dtype=np.float32)
        
        for idx, landmark in enumerate(landmarks.landmark):
            landmarks_array[idx] = [landmark.x, landmark.y, landmark.z]
        
        return landmarks_array
    
    def get_landmarks_with_confidence(self, landmarks: landmark_pb2.NormalizedLandmarkList) -> Tuple[np.ndarray, np.ndarray]:
        """Get landmarks array with confidence scores.
        
        Args:
            landmarks: MediaPipe landmark list
            
        Returns:
            Tuple of (landmarks_array, confidence_scores)
        """
        landmarks_array = np.zeros((21, 3), dtype=np.float32)
        confidence_scores = np.zeros(21, dtype=np.float32)
        
        for idx, landmark in enumerate(landmarks.landmark):
            landmarks_array[idx] = [landmark.x, landmark.y, landmark.z]
            confidence_scores[idx] = landmark.visibility
        
        return landmarks_array, confidence_scores
    
    def draw_landmarks(
        self,
        image: np.ndarray,
        landmarks_list: List[landmark_pb2.NormalizedLandmarkList],
        draw_connections: bool = True
    ) -> np.ndarray:
        """Draw hand landmarks on the image.
        
        Args:
            image: Input image
            landmarks_list: List of landmark lists to draw
            draw_connections: Whether to draw connections between landmarks
            
        Returns:
            Image with landmarks drawn
        """
        annotated_image = image.copy()
        
        for landmarks in landmarks_list:
            if draw_connections:
                self.mp_drawing.draw_landmarks(
                    annotated_image,
                    landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style(),
                )
            else:
                # Draw only landmarks without connections
                for landmark in landmarks.landmark:
                    h, w, _ = image.shape
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    cv2.circle(annotated_image, (x, y), 3, (0, 255, 0), -1)
        
        return annotated_image
    
    def get_hand_bounding_box(self, landmarks: landmark_pb2.NormalizedLandmarkList, image_shape: Tuple[int, int, int]) -> Tuple[int, int, int, int]:
        """Get bounding box for a hand.
        
        Args:
            landmarks: MediaPipe landmark list
            image_shape: Shape of the image (height, width, channels)
            
        Returns:
            Tuple of (x_min, y_min, x_max, y_max) in pixel coordinates
        """
        h, w, _ = image_shape
        
        x_coords = [landmark.x for landmark in landmarks.landmark]
        y_coords = [landmark.y for landmark in landmarks.landmark]
        
        x_min = int(min(x_coords) * w)
        y_min = int(min(y_coords) * h)
        x_max = int(max(x_coords) * w)
        y_max = int(max(y_coords) * h)
        
        # Add some padding
        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        return x_min, y_min, x_max, y_max
    
    def get_average_confidence(self, landmarks: landmark_pb2.NormalizedLandmarkList) -> float:
        """Get average confidence score for a hand.
        
        Args:
            landmarks: MediaPipe landmark list
            
        Returns:
            Average confidence score
        """
        confidences = [landmark.visibility for landmark in landmarks.landmark]
        return np.mean(confidences)
    
    def is_hand_confidence_sufficient(self, landmarks: landmark_pb2.NormalizedLandmarkList) -> bool:
        """Check if hand detection confidence is sufficient.
        
        Args:
            landmarks: MediaPipe landmark list
            
        Returns:
            True if confidence is above threshold
        """
        avg_confidence = self.get_average_confidence(landmarks)
        return avg_confidence >= settings.landmark_confidence_threshold
    
    def get_performance_stats(self) -> dict:
        """Get performance statistics.
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.detection_times:
            return {"avg_processing_time_ms": 0, "fps": 0, "samples": 0}
        
        avg_time = np.mean(self.detection_times)
        fps = 1000 / avg_time if avg_time > 0 else 0
        
        return {
            "avg_processing_time_ms": avg_time,
            "fps": fps,
            "samples": len(self.detection_times),
            "min_time_ms": np.min(self.detection_times),
            "max_time_ms": np.max(self.detection_times),
        }
    
    def reset_performance_tracking(self) -> None:
        """Reset performance tracking statistics."""
        self.detection_times.clear()
        self.logger.info("Performance tracking reset")
    
    def __del__(self):
        """Clean up resources."""
        if hasattr(self, 'hands'):
            self.hands.close()


