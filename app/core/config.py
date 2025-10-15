"""Configuration management for the gesture recognition application."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Environment
    environment: str = Field(default="development", env="ENVIRONMENT")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    
    # Model paths
    model_path: str = Field(default="models/gesture_classifier.pkl", env="MODEL_PATH")
    feature_config_path: str = Field(default="models/feature_config.json", env="FEATURE_CONFIG_PATH")
    classes_config_path: str = Field(default="models/classes_config.json", env="CLASSES_CONFIG_PATH")
    
    # API configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    api_workers: int = Field(default=1, env="API_WORKERS")
    
    # UI configuration
    ui_host: str = Field(default="0.0.0.0", env="UI_HOST")
    ui_port: int = Field(default=8501, env="UI_PORT")
    
    # Data paths
    data_raw_path: str = Field(default="data/raw", env="DATA_RAW_PATH")
    data_processed_path: str = Field(default="data/processed", env="DATA_PROCESSED_PATH")
    
    # Inference configuration
    confidence_threshold: float = Field(default=0.5, env="CONFIDENCE_THRESHOLD")
    smoothing_window: int = Field(default=5, env="SMOOTHING_WINDOW")
    landmark_confidence_threshold: float = Field(default=0.5, env="LANDMARK_CONFIDENCE_THRESHOLD")
    
    # Training configuration
    train_test_split: float = Field(default=0.2, env="TRAIN_TEST_SPLIT")
    random_state: int = Field(default=42, env="RANDOM_STATE")
    grid_search_cv: int = Field(default=5, env="GRID_SEARCH_CV")
    
    class Config:
        """Pydantic configuration."""
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


# Global settings instance
settings = Settings()


def get_project_root() -> Path:
    """Get the project root directory."""
    return Path(__file__).parent.parent.parent


def ensure_directories() -> None:
    """Ensure all required directories exist."""
    directories = [
        settings.data_raw_path,
        settings.data_processed_path,
        "models",
        "logs",
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def get_model_path(model_name: str) -> Path:
    """Get the full path to a model file."""
    return get_project_root() / settings.model_path.replace("gesture_classifier.pkl", model_name)


def get_data_path(data_type: str, filename: Optional[str] = None) -> Path:
    """Get the full path to a data file or directory."""
    base_path = get_project_root() / settings.data_raw_path if data_type == "raw" else get_project_root() / settings.data_processed_path
    
    if filename:
        return base_path / filename
    return base_path


def load_classes_config() -> Dict[str, Any]:
    """Load the classes configuration."""
    import json
    
    config_path = get_project_root() / settings.classes_config_path
    if config_path.exists():
        with open(config_path, 'r') as f:
            return json.load(f)
    
    # Default classes configuration
    return {
        "classes": [
            {"id": 0, "name": "none", "description": "No hand detected"},
            {"id": 1, "name": "open_palm", "description": "Open palm gesture"},
            {"id": 2, "name": "fist", "description": "Closed fist"},
            {"id": 3, "name": "thumbs_up", "description": "Thumbs up gesture"},
            {"id": 4, "name": "peace", "description": "Peace sign (V)"},
            {"id": 5, "name": "okay", "description": "OK sign"},
        ],
        "num_classes": 6,
        "class_names": ["none", "open_palm", "fist", "thumbs_up", "peace", "okay"]
    }


def get_class_names() -> List[str]:
    """Get the list of class names."""
    config = load_classes_config()
    return config["class_names"]


def get_class_id_to_name() -> Dict[int, str]:
    """Get mapping from class ID to class name."""
    config = load_classes_config()
    return {cls["id"]: cls["name"] for cls in config["classes"]}


def get_class_name_to_id() -> Dict[str, int]:
    """Get mapping from class name to class ID."""
    config = load_classes_config()
    return {cls["name"]: cls["id"] for cls in config["classes"]}


