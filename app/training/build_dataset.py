"""Build dataset from collected frames and landmarks."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from ..core import LoggerMixin, settings, get_class_names, get_class_name_to_id
from ..inference import HandFeatureExtractor


class DatasetBuilder(LoggerMixin):
    """Builder for creating training datasets from collected data."""
    
    def __init__(self, raw_data_dir: str = "data/raw", processed_data_dir: str = "data/processed"):
        """Initialize the dataset builder.
        
        Args:
            raw_data_dir: Directory containing raw collected data
            processed_data_dir: Directory to save processed dataset
        """
        self.raw_data_dir = Path(raw_data_dir)
        self.processed_data_dir = Path(processed_data_dir)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        
        self.feature_extractor = HandFeatureExtractor()
        self.class_names = get_class_names()
        self.class_name_to_id = get_class_name_to_id()
        
        self.logger.info("Dataset builder initialized")
    
    def build_dataset(self, test_size: float = 0.2, random_state: int = 42) -> Dict:
        """Build dataset from collected data.
        
        Args:
            test_size: Fraction of data to use for testing
            random_state: Random state for reproducibility
            
        Returns:
            Dictionary with dataset information
        """
        self.logger.info("Building dataset from collected data")
        
        # Load and process data
        features_list = []
        labels_list = []
        valid_samples = 0
        invalid_samples = 0
        
        for class_name in self.class_names:
            if class_name == "none":
                continue  # Skip 'none' class for now
            
            class_dir = self.raw_data_dir / class_name
            if not class_dir.exists():
                self.logger.warning(f"No data found for class: {class_name}")
                continue
            
            self.logger.info(f"Processing class: {class_name}")
            class_features, class_labels, class_valid, class_invalid = self._process_class_data(class_dir, class_name)
            
            features_list.extend(class_features)
            labels_list.extend(class_labels)
            valid_samples += class_valid
            invalid_samples += class_invalid
            
            self.logger.info(
                f"Processed {class_name}",
                valid_samples=class_valid,
                invalid_samples=class_invalid
            )
        
        if not features_list:
            self.logger.error("No valid data found")
            return {"error": "No valid data found"}
        
        # Convert to numpy arrays
        X = np.array(features_list)
        y = np.array(labels_list)
        
        self.logger.info(
            "Dataset created",
            total_samples=len(X),
            feature_dimension=X.shape[1],
            classes=np.unique(y)
        )
        
        # Split dataset
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Save dataset
        self._save_dataset(X_train, X_test, y_train, y_test)
        
        # Save feature configuration
        self.feature_extractor.save_config(str(self.processed_data_dir / "feature_config.json"))
        
        # Create dataset info
        dataset_info = {
            "total_samples": len(X),
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "feature_dimension": X.shape[1],
            "classes": self.class_names,
            "class_distribution": self._get_class_distribution(y),
            "train_class_distribution": self._get_class_distribution(y_train),
            "test_class_distribution": self._get_class_distribution(y_test),
            "valid_samples": valid_samples,
            "invalid_samples": invalid_samples
        }
        
        # Save dataset info
        with open(self.processed_data_dir / "dataset_info.json", 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        self.logger.info("Dataset built successfully", **dataset_info)
        return dataset_info
    
    def _process_class_data(self, class_dir: Path, class_name: str) -> Tuple[List, List, int, int]:
        """Process data for a specific class.
        
        Args:
            class_dir: Directory containing class data
            class_name: Name of the class
            
        Returns:
            Tuple of (features, labels, valid_count, invalid_count)
        """
        features = []
        labels = []
        valid_count = 0
        invalid_count = 0
        
        class_id = self.class_name_to_id[class_name]
        
        # Get all JSON files (landmarks)
        json_files = list(class_dir.glob("*.json"))
        
        for json_file in json_files:
            try:
                # Load landmarks data
                with open(json_file, 'r') as f:
                    landmarks_data = json.load(f)
                
                # Convert landmarks to numpy array
                landmarks_array = np.zeros((21, 3), dtype=np.float32)
                for i, landmark in enumerate(landmarks_data["landmarks"]):
                    landmarks_array[i] = [landmark["x"], landmark["y"], landmark["z"]]
                
                # Validate landmarks
                if not self.feature_extractor.validate_landmarks(landmarks_array):
                    invalid_count += 1
                    continue
                
                # Extract features
                feature_vector = self.feature_extractor.extract_features(landmarks_array)
                features.append(feature_vector)
                labels.append(class_id)
                valid_count += 1
                
            except Exception as e:
                self.logger.warning(f"Failed to process {json_file}: {e}")
                invalid_count += 1
                continue
        
        return features, labels, valid_count, invalid_count
    
    def _save_dataset(self, X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> None:
        """Save dataset to files.
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training labels
            y_test: Test labels
        """
        # Save features
        np.save(self.processed_data_dir / "X_train.npy", X_train)
        np.save(self.processed_data_dir / "X_test.npy", X_test)
        
        # Save labels
        np.save(self.processed_data_dir / "y_train.npy", y_train)
        np.save(self.processed_data_dir / "y_test.npy", y_test)
        
        self.logger.info("Dataset saved to files")
    
    def _get_class_distribution(self, labels: np.ndarray) -> Dict[str, int]:
        """Get class distribution from labels.
        
        Args:
            labels: Array of class labels
            
        Returns:
            Dictionary with class distribution
        """
        unique, counts = np.unique(labels, return_counts=True)
        distribution = {}
        
        for class_id, count in zip(unique, counts):
            class_name = self.class_names[class_id]
            distribution[class_name] = int(count)
        
        return distribution
    
    def load_dataset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load processed dataset.
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        X_train = np.load(self.processed_data_dir / "X_train.npy")
        X_test = np.load(self.processed_data_dir / "X_test.npy")
        y_train = np.load(self.processed_data_dir / "y_train.npy")
        y_test = np.load(self.processed_data_dir / "y_test.npy")
        
        return X_train, X_test, y_train, y_test
    
    def get_dataset_info(self) -> Dict:
        """Get information about the processed dataset.
        
        Returns:
            Dictionary with dataset information
        """
        info_path = self.processed_data_dir / "dataset_info.json"
        if info_path.exists():
            with open(info_path, 'r') as f:
                return json.load(f)
        return {}


def main():
    """Main function for building dataset."""
    parser = argparse.ArgumentParser(description="Build dataset from collected data")
    parser.add_argument(
        "--raw-data-dir",
        default="data/raw",
        help="Directory containing raw collected data"
    )
    parser.add_argument(
        "--processed-data-dir",
        default="data/processed",
        help="Directory to save processed dataset"
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to use for testing"
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random state for reproducibility"
    )
    
    args = parser.parse_args()
    
    # Initialize builder
    builder = DatasetBuilder(args.raw_data_dir, args.processed_data_dir)
    
    # Build dataset
    try:
        dataset_info = builder.build_dataset(args.test_size, args.random_state)
        print("\n=== Dataset Built Successfully ===")
        print(f"Total samples: {dataset_info['total_samples']}")
        print(f"Train samples: {dataset_info['train_samples']}")
        print(f"Test samples: {dataset_info['test_samples']}")
        print(f"Feature dimension: {dataset_info['feature_dimension']}")
        print(f"Valid samples: {dataset_info['valid_samples']}")
        print(f"Invalid samples: {dataset_info['invalid_samples']}")
        
    except Exception as e:
        print(f"Dataset building failed: {e}")


if __name__ == "__main__":
    main()


