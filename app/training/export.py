"""Export trained models and configurations."""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional

from ..core import LoggerMixin, settings


class ModelExporter(LoggerMixin):
    """Exporter for trained models and configurations."""
    
    def __init__(self, model_dir: str = "models", export_dir: str = "models/export"):
        """Initialize the model exporter.
        
        Args:
            model_dir: Directory containing trained models
            export_dir: Directory to save exported models
        """
        self.model_dir = Path(model_dir)
        self.export_dir = Path(export_dir)
        self.export_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("Model exporter initialized")
    
    def export_model(self, model_name: str = "gesture_classifier") -> Dict:
        """Export trained model and all necessary files.
        
        Args:
            model_name: Name for the exported model
            
        Returns:
            Dictionary with export information
        """
        self.logger.info(f"Exporting model: {model_name}")
        
        # Create export directory
        model_export_dir = self.export_dir / model_name
        model_export_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy model files
        model_files = self._copy_model_files(model_export_dir)
        
        # Copy configuration files
        config_files = self._copy_config_files(model_export_dir)
        
        # Copy feature configuration
        feature_config = self._copy_feature_config(model_export_dir)
        
        # Copy classes configuration
        classes_config = self._copy_classes_config(model_export_dir)
        
        # Create model metadata
        metadata = self._create_model_metadata(model_name, model_files, config_files)
        self._save_model_metadata(model_export_dir, metadata)
        
        # Create export summary
        export_info = {
            "model_name": model_name,
            "export_directory": str(model_export_dir),
            "model_files": model_files,
            "config_files": config_files,
            "feature_config": feature_config,
            "classes_config": classes_config,
            "metadata": metadata
        }
        
        self.logger.info("Model export completed", **export_info)
        return export_info
    
    def _copy_model_files(self, export_dir: Path) -> List[str]:
        """Copy model files to export directory.
        
        Args:
            export_dir: Export directory
            
        Returns:
            List of copied model files
        """
        model_files = []
        
        # Copy main model file
        model_path = self.model_dir / "gesture_classifier.pkl"
        if model_path.exists():
            dest_path = export_dir / "gesture_classifier.pkl"
            shutil.copy2(model_path, dest_path)
            model_files.append(str(dest_path))
        
        # Copy training results
        results_path = self.model_dir / "training_results.json"
        if results_path.exists():
            dest_path = export_dir / "training_results.json"
            shutil.copy2(results_path, dest_path)
            model_files.append(str(dest_path))
        
        # Copy metrics if they exist
        metrics_dir = self.model_dir / "metrics"
        if metrics_dir.exists():
            dest_metrics_dir = export_dir / "metrics"
            shutil.copytree(metrics_dir, dest_metrics_dir, dirs_exist_ok=True)
            model_files.append(str(dest_metrics_dir))
        
        return model_files
    
    def _copy_config_files(self, export_dir: Path) -> List[str]:
        """Copy configuration files to export directory.
        
        Args:
            export_dir: Export directory
            
        Returns:
            List of copied config files
        """
        config_files = []
        
        # Copy feature configuration
        feature_config_path = self.model_dir / "feature_config.json"
        if feature_config_path.exists():
            dest_path = export_dir / "feature_config.json"
            shutil.copy2(feature_config_path, dest_path)
            config_files.append(str(dest_path))
        
        # Copy classes configuration
        classes_config_path = self.model_dir / "classes_config.json"
        if classes_config_path.exists():
            dest_path = export_dir / "classes_config.json"
            shutil.copy2(classes_config_path, dest_path)
            config_files.append(str(dest_path))
        
        return config_files
    
    def _copy_feature_config(self, export_dir: Path) -> Optional[str]:
        """Copy feature configuration file.
        
        Args:
            export_dir: Export directory
            
        Returns:
            Path to copied feature config file
        """
        # Try to find feature config in various locations
        possible_paths = [
            self.model_dir / "feature_config.json",
            Path("data/processed/feature_config.json"),
            Path("models/feature_config.json")
        ]
        
        for config_path in possible_paths:
            if config_path.exists():
                dest_path = export_dir / "feature_config.json"
                shutil.copy2(config_path, dest_path)
                return str(dest_path)
        
        # Create default feature config if not found
        default_config = {
            "normalize_by_hand_size": True,
            "use_wrist_reference": True,
            "compute_distances": True,
            "compute_angles": True,
            "distance_pairs": [
                [0, 4], [0, 8], [0, 12], [0, 16], [0, 20],
                [4, 8], [8, 12], [12, 16], [16, 20]
            ],
            "angle_joints": [
                [0, 1, 2], [0, 5, 6], [0, 9, 10], [0, 13, 14], [0, 17, 18]
            ],
            "finger_tip_distances": True,
            "palm_center_distances": True
        }
        
        dest_path = export_dir / "feature_config.json"
        with open(dest_path, 'w') as f:
            json.dump(default_config, f, indent=2)
        
        return str(dest_path)
    
    def _copy_classes_config(self, export_dir: Path) -> Optional[str]:
        """Copy classes configuration file.
        
        Args:
            export_dir: Export directory
            
        Returns:
            Path to copied classes config file
        """
        # Try to find classes config in various locations
        possible_paths = [
            self.model_dir / "classes_config.json",
            Path("models/classes_config.json")
        ]
        
        for config_path in possible_paths:
            if config_path.exists():
                dest_path = export_dir / "classes_config.json"
                shutil.copy2(config_path, dest_path)
                return str(dest_path)
        
        # Create default classes config if not found
        default_config = {
            "classes": [
                {"id": 0, "name": "none", "description": "No hand detected"},
                {"id": 1, "name": "open_palm", "description": "Open palm gesture"},
                {"id": 2, "name": "fist", "description": "Closed fist"},
                {"id": 3, "name": "thumbs_up", "description": "Thumbs up gesture"},
                {"id": 4, "name": "peace", "description": "Peace sign (V)"},
                {"id": 5, "name": "okay", "description": "OK sign"}
            ],
            "num_classes": 6,
            "class_names": ["none", "open_palm", "fist", "thumbs_up", "peace", "okay"]
        }
        
        dest_path = export_dir / "classes_config.json"
        with open(dest_path, 'w') as f:
            json.dump(default_config, f, indent=2)
        
        return str(dest_path)
    
    def _create_model_metadata(self, model_name: str, model_files: List[str], config_files: List[str]) -> Dict:
        """Create model metadata.
        
        Args:
            model_name: Name of the model
            model_files: List of model files
            config_files: List of config files
            
        Returns:
            Dictionary with model metadata
        """
        # Load training results if available
        training_results = {}
        results_path = self.model_dir / "training_results.json"
        if results_path.exists():
            with open(results_path, 'r') as f:
                training_results = json.load(f)
        
        metadata = {
            "model_name": model_name,
            "version": "1.0.0",
            "description": "Hand gesture recognition model",
            "model_type": training_results.get("classifier_type", "unknown"),
            "performance": {
                "test_accuracy": training_results.get("test_accuracy", 0),
                "train_accuracy": training_results.get("train_accuracy", 0),
                "macro_f1": training_results.get("metrics", {}).get("macro_f1", 0),
                "training_time": training_results.get("training_time_seconds", 0)
            },
            "files": {
                "model_files": model_files,
                "config_files": config_files
            },
            "requirements": {
                "python_version": ">=3.11",
                "dependencies": [
                    "opencv-python>=4.8.0",
                    "mediapipe>=0.10.0",
                    "numpy>=1.24.0",
                    "scikit-learn>=1.3.0",
                    "lightgbm>=4.0.0"
                ]
            },
            "usage": {
                "inference_api": "app.inference.pipeline.GestureInferencePipeline",
                "model_file": "gesture_classifier.pkl",
                "feature_config": "feature_config.json",
                "classes_config": "classes_config.json"
            }
        }
        
        return metadata
    
    def _save_model_metadata(self, export_dir: Path, metadata: Dict) -> None:
        """Save model metadata to file.
        
        Args:
            export_dir: Export directory
            metadata: Model metadata
        """
        metadata_path = export_dir / "model_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Model metadata saved to {metadata_path}")
    
    def list_exported_models(self) -> List[Dict]:
        """List all exported models.
        
        Returns:
            List of exported model information
        """
        exported_models = []
        
        for model_dir in self.export_dir.iterdir():
            if model_dir.is_dir():
                metadata_path = model_dir / "model_metadata.json"
                if metadata_path.exists():
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    exported_models.append(metadata)
        
        return exported_models
    
    def clean_export_directory(self) -> None:
        """Clean the export directory."""
        if self.export_dir.exists():
            shutil.rmtree(self.export_dir)
            self.export_dir.mkdir(parents=True, exist_ok=True)
            self.logger.info("Export directory cleaned")


def main():
    """Main function for exporting models."""
    parser = argparse.ArgumentParser(description="Export trained models and configurations")
    parser.add_argument(
        "--model-dir",
        default="models",
        help="Directory containing trained models"
    )
    parser.add_argument(
        "--export-dir",
        default="models/export",
        help="Directory to save exported models"
    )
    parser.add_argument(
        "--model-name",
        default="gesture_classifier",
        help="Name for the exported model"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all exported models"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Clean export directory"
    )
    
    args = parser.parse_args()
    
    # Initialize exporter
    exporter = ModelExporter(args.model_dir, args.export_dir)
    
    if args.list_models:
        # List exported models
        models = exporter.list_exported_models()
        print("\n=== Exported Models ===")
        for model in models:
            print(f"Name: {model['model_name']}")
            print(f"Type: {model['model_type']}")
            print(f"Test Accuracy: {model['performance']['test_accuracy']:.4f}")
            print(f"Directory: {model.get('export_directory', 'N/A')}")
            print("-" * 40)
        return
    
    if args.clean:
        # Clean export directory
        exporter.clean_export_directory()
        print("Export directory cleaned")
        return
    
    # Export model
    try:
        export_info = exporter.export_model(args.model_name)
        
        print("\n=== Model Export Completed ===")
        print(f"Model Name: {export_info['model_name']}")
        print(f"Export Directory: {export_info['export_directory']}")
        print(f"Model Files: {len(export_info['model_files'])}")
        print(f"Config Files: {len(export_info['config_files'])}")
        
    except Exception as e:
        print(f"Model export failed: {e}")


if __name__ == "__main__":
    main()


