"""OpenCV demo with real-time gesture recognition overlay."""

import argparse
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..core import configure_logging, get_logger, settings
from ..inference import GestureInferencePipeline


class GestureDemo:
    """OpenCV demo for real-time gesture recognition."""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        feature_config_path: Optional[str] = None,
        smoothing_window: int = 5,
        confidence_threshold: float = 0.5,
        show_landmarks: bool = True,
        show_bbox: bool = True,
        show_fps: bool = True
    ):
        """Initialize the gesture demo.
        
        Args:
            model_path: Path to trained model
            feature_config_path: Path to feature configuration
            smoothing_window: Window size for prediction smoothing
            confidence_threshold: Minimum confidence for predictions
            show_landmarks: Whether to show hand landmarks
            show_bbox: Whether to show bounding box
            show_fps: Whether to show FPS counter
        """
        self.smoothing_window = smoothing_window
        self.confidence_threshold = confidence_threshold
        self.show_landmarks = show_landmarks
        self.show_bbox = show_bbox
        self.show_fps = show_fps
        
        # Initialize pipeline
        self.pipeline = GestureInferencePipeline(
            model_path=model_path,
            feature_config_path=feature_config_path,
            smoothing_window=smoothing_window,
            confidence_threshold=confidence_threshold
        )
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0
        
        # Prediction history for smoothing
        self.prediction_history = []
        
        self.logger = get_logger("demo")
        self.logger.info("Gesture demo initialized")
    
    def run_demo(self, camera_id: int = 0, window_name: str = "Gesture Recognition Demo") -> None:
        """Run the gesture recognition demo.
        
        Args:
            camera_id: Camera device ID
            window_name: Name of the display window
        """
        # Initialize camera
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            self.logger.error(f"Failed to open camera {camera_id}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Load model
        if not self.pipeline.load_model():
            self.logger.error("Failed to load model")
            cap.release()
            return
        
        self.logger.info("Starting gesture recognition demo")
        print("Press 'q' to quit, 'r' to reset performance stats, 'h' for help")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    self.logger.error("Failed to read frame from camera")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process frame
                processed_frame = self._process_frame(frame)
                
                # Display frame
                cv2.imshow(window_name, processed_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    self.pipeline.reset_performance_tracking()
                    self.prediction_history.clear()
                    print("Performance stats reset")
                elif key == ord('h'):
                    self._print_help()
        
        except KeyboardInterrupt:
            print("\nDemo interrupted by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.logger.info("Demo ended")
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Processed frame with overlays
        """
        start_time = time.time()
        
        # Run inference
        result = self.pipeline.predict(frame)
        
        # Update FPS counter
        self._update_fps()
        
        # Create overlay
        overlay_frame = self._create_overlay(frame, result)
        
        # Add FPS counter
        if self.show_fps:
            overlay_frame = self._add_fps_counter(overlay_frame)
        
        # Add performance info
        overlay_frame = self._add_performance_info(overlay_frame, result)
        
        return overlay_frame
    
    def _create_overlay(self, frame: np.ndarray, result: Dict) -> np.ndarray:
        """Create overlay on frame.
        
        Args:
            frame: Input frame
            result: Prediction result
            
        Returns:
            Frame with overlay
        """
        overlay_frame = frame.copy()
        
        # Get prediction info
        label = result.get("label", "none")
        confidence = result.get("confidence", 0.0)
        landmarks = result.get("landmarks")
        
        # Draw bounding box if hand detected
        if landmarks is not None and self.show_bbox:
            bbox = self._get_hand_bbox(landmarks, frame.shape)
            if bbox:
                x1, y1, x2, y2 = bbox
                cv2.rectangle(overlay_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Draw landmarks
        if landmarks is not None and self.show_landmarks:
            overlay_frame = self._draw_landmarks(overlay_frame, landmarks)
        
        # Draw prediction text
        self._draw_prediction_text(overlay_frame, label, confidence)
        
        # Draw confidence bar
        self._draw_confidence_bar(overlay_frame, confidence)
        
        return overlay_frame
    
    def _get_hand_bbox(self, landmarks: List[List[float]], frame_shape: Tuple[int, int, int]) -> Optional[Tuple[int, int, int, int]]:
        """Get bounding box for hand landmarks.
        
        Args:
            landmarks: Hand landmarks
            frame_shape: Frame shape (height, width, channels)
            
        Returns:
            Bounding box coordinates (x1, y1, x2, y2) or None
        """
        if not landmarks:
            return None
        
        h, w, _ = frame_shape
        
        # Convert normalized coordinates to pixel coordinates
        x_coords = [lm[0] * w for lm in landmarks]
        y_coords = [lm[1] * h for lm in landmarks]
        
        x_min = int(min(x_coords))
        y_min = int(min(y_coords))
        x_max = int(max(x_coords))
        y_max = int(max(y_coords))
        
        # Add padding
        padding = 20
        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)
        x_max = min(w, x_max + padding)
        y_max = min(h, y_max + padding)
        
        return (x_min, y_min, x_max, y_max)
    
    def _draw_landmarks(self, frame: np.ndarray, landmarks: List[List[float]]) -> np.ndarray:
        """Draw hand landmarks on frame.
        
        Args:
            frame: Input frame
            landmarks: Hand landmarks
            
        Returns:
            Frame with landmarks drawn
        """
        h, w, _ = frame.shape
        
        # Draw landmarks
        for i, landmark in enumerate(landmarks):
            x = int(landmark[0] * w)
            y = int(landmark[1] * h)
            
            # Different colors for different landmark types
            if i == 0:  # Wrist
                color = (255, 0, 0)  # Red
                radius = 5
            elif i in [4, 8, 12, 16, 20]:  # Finger tips
                color = (0, 255, 0)  # Green
                radius = 4
            else:  # Other landmarks
                color = (0, 0, 255)  # Blue
                radius = 3
            
            cv2.circle(frame, (x, y), radius, color, -1)
            cv2.circle(frame, (x, y), radius + 1, (255, 255, 255), 1)
        
        # Draw connections
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
            (0, 5), (5, 6), (6, 7), (7, 8),  # Index
            (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
            (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
            (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
        ]
        
        for start_idx, end_idx in connections:
            start_point = (int(landmarks[start_idx][0] * w), int(landmarks[start_idx][1] * h))
            end_point = (int(landmarks[end_idx][0] * w), int(landmarks[end_idx][1] * h))
            cv2.line(frame, start_point, end_point, (255, 255, 255), 2)
        
        return frame
    
    def _draw_prediction_text(self, frame: np.ndarray, label: str, confidence: float) -> None:
        """Draw prediction text on frame.
        
        Args:
            frame: Input frame
            label: Predicted label
            confidence: Prediction confidence
        """
        # Main prediction text
        text = f"{label.upper()}"
        font_scale = 1.5
        thickness = 3
        
        # Get text size
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        # Position text at top center
        frame_height, frame_width = frame.shape[:2]
        x = (frame_width - text_width) // 2
        y = 50
        
        # Draw background rectangle
        cv2.rectangle(frame, (x - 10, y - text_height - 10), (x + text_width + 10, y + 10), (0, 0, 0), -1)
        
        # Draw text
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
        
        # Confidence text
        conf_text = f"Confidence: {confidence:.2f}"
        conf_font_scale = 0.8
        conf_thickness = 2
        
        (conf_width, conf_height), _ = cv2.getTextSize(conf_text, cv2.FONT_HERSHEY_SIMPLEX, conf_font_scale, conf_thickness)
        conf_x = (frame_width - conf_width) // 2
        conf_y = y + 40
        
        # Draw confidence background
        cv2.rectangle(frame, (conf_x - 5, conf_y - conf_height - 5), (conf_x + conf_width + 5, conf_y + 5), (0, 0, 0), -1)
        
        # Draw confidence text
        cv2.putText(frame, conf_text, (conf_x, conf_y), cv2.FONT_HERSHEY_SIMPLEX, conf_font_scale, (255, 255, 255), conf_thickness)
    
    def _draw_confidence_bar(self, frame: np.ndarray, confidence: float) -> None:
        """Draw confidence bar on frame.
        
        Args:
            frame: Input frame
            confidence: Prediction confidence
        """
        frame_height, frame_width = frame.shape[:2]
        
        # Bar dimensions
        bar_width = 200
        bar_height = 20
        bar_x = (frame_width - bar_width) // 2
        bar_y = frame_height - 50
        
        # Draw background bar
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
        
        # Draw confidence bar
        fill_width = int(bar_width * confidence)
        color = (0, 255, 0) if confidence > 0.7 else (0, 255, 255) if confidence > 0.4 else (0, 0, 255)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height), color, -1)
        
        # Draw border
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (255, 255, 255), 2)
    
    def _add_fps_counter(self, frame: np.ndarray) -> np.ndarray:
        """Add FPS counter to frame.
        
        Args:
            frame: Input frame
            
        Returns:
            Frame with FPS counter
        """
        fps_text = f"FPS: {self.current_fps:.1f}"
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        return frame
    
    def _add_performance_info(self, frame: np.ndarray, result: Dict) -> np.ndarray:
        """Add performance information to frame.
        
        Args:
            frame: Input frame
            result: Prediction result
            
        Returns:
            Frame with performance info
        """
        # Performance text
        perf_text = f"Processing: {result.get('processing_time_ms', 0):.1f}ms"
        cv2.putText(frame, perf_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Detection time
        det_text = f"Detection: {result.get('detection_time_ms', 0):.1f}ms"
        cv2.putText(frame, det_text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def _update_fps(self) -> None:
        """Update FPS counter."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def _print_help(self) -> None:
        """Print help information."""
        help_text = """
Gesture Recognition Demo Help:
- Press 'q' to quit
- Press 'r' to reset performance statistics
- Press 'h' to show this help
- Press 'ESC' to quit

Controls:
- The demo will automatically detect hand gestures
- Green landmarks indicate finger tips
- Blue landmarks indicate joints
- Red landmark indicates wrist
- Confidence bar shows prediction confidence
- FPS counter shows current frame rate
        """
        print(help_text)


def main():
    """Main function for the demo."""
    parser = argparse.ArgumentParser(description="Gesture Recognition Demo")
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device ID"
    )
    parser.add_argument(
        "--model-path",
        default=settings.model_path,
        help="Path to trained model"
    )
    parser.add_argument(
        "--feature-config",
        default=settings.feature_config_path,
        help="Path to feature configuration"
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for predictions"
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=5,
        help="Window size for prediction smoothing"
    )
    parser.add_argument(
        "--no-landmarks",
        action="store_true",
        help="Don't show hand landmarks"
    )
    parser.add_argument(
        "--no-bbox",
        action="store_true",
        help="Don't show bounding box"
    )
    parser.add_argument(
        "--no-fps",
        action="store_true",
        help="Don't show FPS counter"
    )
    
    args = parser.parse_args()
    
    # Configure logging
    configure_logging()
    
    # Create and run demo
    demo = GestureDemo(
        model_path=args.model_path,
        feature_config_path=args.feature_config,
        smoothing_window=args.smoothing_window,
        confidence_threshold=args.confidence_threshold,
        show_landmarks=not args.no_landmarks,
        show_bbox=not args.no_bbox,
        show_fps=not args.no_fps
    )
    
    demo.run_demo(camera_id=args.camera)


if __name__ == "__main__":
    main()


