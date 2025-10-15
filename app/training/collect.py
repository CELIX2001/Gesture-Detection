"""Data collection script for hand gesture recognition."""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from ..core import LoggerMixin, settings, get_class_names
from ..inference import MediaPipeHandDetector


class DataCollector(LoggerMixin):
    """Data collector for hand gesture recognition."""
    
    def __init__(self, output_dir: str = "data/raw"):
        """Initialize the data collector.
        
        Args:
            output_dir: Directory to save collected data
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.hand_detector = MediaPipeHandDetector(
            static_image_mode=True,
            min_detection_confidence=0.7
        )
        
        self.class_names = get_class_names()
        self.collection_stats = {name: 0 for name in self.class_names}
        
        self.logger.info("Data collector initialized", output_dir=str(self.output_dir))
    
    def collect_data(self, target_samples_per_class: int = 100) -> None:
        """Collect data for all gesture classes.
        
        Args:
            target_samples_per_class: Target number of samples per class
        """
        self.logger.info(
            "Starting data collection",
            target_samples=target_samples_per_class,
            classes=self.class_names
        )
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.logger.error("Failed to open camera")
            return
        
        try:
            for class_name in self.class_names:
                if class_name == "none":
                    continue  # Skip 'none' class for now
                
                self.logger.info(f"Collecting data for class: {class_name}")
                self._collect_class_data(cap, class_name, target_samples_per_class)
                
                # Save progress
                self._save_collection_stats()
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
        
        self.logger.info("Data collection completed", stats=self.collection_stats)
    
    def _collect_class_data(self, cap: cv2.VideoCapture, class_name: str, target_samples: int) -> None:
        """Collect data for a specific class.
        
        Args:
            cap: Video capture object
            class_name: Name of the class to collect
            target_samples: Number of samples to collect
        """
        collected = 0
        session_id = int(time.time())
        
        self.logger.info(f"Press 'c' to capture, 'q' to quit, 'n' for next class")
        self.logger.info(f"Collecting {target_samples} samples for {class_name}")
        
        while collected < target_samples:
            ret, frame = cap.read()
            if not ret:
                self.logger.error("Failed to read frame")
                break
            
            # Detect hands
            landmarks_list, _ = self.hand_detector.detect_hands(frame)
            
            # Draw instructions
            display_frame = self._draw_instructions(frame, class_name, collected, target_samples)
            
            # Draw hand landmarks if detected
            if landmarks_list:
                display_frame = self.hand_detector.draw_landmarks(display_frame, landmarks_list)
            
            cv2.imshow('Data Collection', display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                self.logger.info("Collection stopped by user")
                break
            elif key == ord('n'):
                self.logger.info("Skipping to next class")
                break
            elif key == ord('c'):
                if landmarks_list:
                    # Save frame and landmarks
                    success = self._save_sample(frame, landmarks_list[0], class_name, session_id, collected)
                    if success:
                        collected += 1
                        self.collection_stats[class_name] += 1
                        self.logger.info(f"Sample {collected}/{target_samples} saved for {class_name}")
                else:
                    self.logger.warning("No hand detected, cannot save sample")
    
    def _draw_instructions(self, frame: np.ndarray, class_name: str, collected: int, target: int) -> np.ndarray:
        """Draw collection instructions on frame.
        
        Args:
            frame: Input frame
            class_name: Current class being collected
            collected: Number of samples collected
            target: Target number of samples
            
        Returns:
            Frame with instructions drawn
        """
        display_frame = frame.copy()
        
        # Draw class name and progress
        cv2.putText(display_frame, f"Class: {class_name}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Progress: {collected}/{target}", (10, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Draw instructions
        cv2.putText(display_frame, "Press 'c' to capture", (10, 110), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, "Press 'n' for next class", (10, 140), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display_frame, "Press 'q' to quit", (10, 170), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return display_frame
    
    def _save_sample(self, frame: np.ndarray, landmarks, class_name: str, session_id: int, sample_id: int) -> bool:
        """Save a collected sample.
        
        Args:
            frame: Image frame
            landmarks: Hand landmarks
            class_name: Class name
            session_id: Session ID
            sample_id: Sample ID within session
            
        Returns:
            True if sample saved successfully
        """
        try:
            # Create class directory
            class_dir = self.output_dir / class_name
            class_dir.mkdir(exist_ok=True)
            
            # Save image
            image_filename = f"{session_id}_{sample_id:04d}.jpg"
            image_path = class_dir / image_filename
            cv2.imwrite(str(image_path), frame)
            
            # Save landmarks
            landmarks_filename = f"{session_id}_{sample_id:04d}.json"
            landmarks_path = class_dir / landmarks_filename
            
            landmarks_data = {
                "class_name": class_name,
                "session_id": session_id,
                "sample_id": sample_id,
                "image_filename": image_filename,
                "landmarks": []
            }
            
            for landmark in landmarks.landmark:
                landmarks_data["landmarks"].append({
                    "x": landmark.x,
                    "y": landmark.y,
                    "z": landmark.z,
                    "visibility": landmark.visibility
                })
            
            with open(landmarks_path, 'w') as f:
                json.dump(landmarks_data, f, indent=2)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save sample: {e}")
            return False
    
    def _save_collection_stats(self) -> None:
        """Save collection statistics."""
        stats_path = self.output_dir / "collection_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(self.collection_stats, f, indent=2)
    
    def load_collection_stats(self) -> Dict[str, int]:
        """Load collection statistics.
        
        Returns:
            Dictionary with collection statistics
        """
        stats_path = self.output_dir / "collection_stats.json"
        if stats_path.exists():
            with open(stats_path, 'r') as f:
                return json.load(f)
        return {name: 0 for name in self.class_names}
    
    def get_collection_summary(self) -> Dict:
        """Get summary of collected data.
        
        Returns:
            Dictionary with collection summary
        """
        stats = self.load_collection_stats()
        total_samples = sum(stats.values())
        
        summary = {
            "total_samples": total_samples,
            "class_distribution": stats,
            "classes_with_data": [name for name, count in stats.items() if count > 0],
            "output_directory": str(self.output_dir)
        }
        
        return summary


def main():
    """Main function for data collection."""
    parser = argparse.ArgumentParser(description="Collect hand gesture data")
    parser.add_argument(
        "--output-dir", 
        default="data/raw",
        help="Output directory for collected data"
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=100,
        help="Number of samples to collect per class"
    )
    parser.add_argument(
        "--show-stats",
        action="store_true",
        help="Show collection statistics and exit"
    )
    
    args = parser.parse_args()
    
    # Initialize collector
    collector = DataCollector(args.output_dir)
    
    if args.show_stats:
        # Show statistics
        summary = collector.get_collection_summary()
        print("\n=== Collection Summary ===")
        print(f"Total samples: {summary['total_samples']}")
        print(f"Output directory: {summary['output_directory']}")
        print("\nClass distribution:")
        for class_name, count in summary['class_distribution'].items():
            print(f"  {class_name}: {count}")
        return
    
    # Start collection
    try:
        collector.collect_data(args.samples_per_class)
    except KeyboardInterrupt:
        print("\nCollection interrupted by user")
    except Exception as e:
        print(f"Collection failed: {e}")


if __name__ == "__main__":
    main()


