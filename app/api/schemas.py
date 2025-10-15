"""Pydantic schemas for the API."""

from typing import Dict, List, Optional, Union

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response schema."""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    timestamp: str = Field(..., description="Response timestamp")


class ClassInfo(BaseModel):
    """Class information schema."""
    id: int = Field(..., description="Class ID")
    name: str = Field(..., description="Class name")
    description: str = Field(..., description="Class description")


class ClassesResponse(BaseModel):
    """Classes response schema."""
    classes: List[ClassInfo] = Field(..., description="List of available classes")
    num_classes: int = Field(..., description="Number of classes")


class PredictionRequest(BaseModel):
    """Prediction request schema."""
    image_data: str = Field(..., description="Base64 encoded image data")
    confidence_threshold: Optional[float] = Field(0.5, description="Confidence threshold for predictions")
    return_landmarks: Optional[bool] = Field(True, description="Whether to return hand landmarks")


class LandmarkInfo(BaseModel):
    """Hand landmark information schema."""
    x: float = Field(..., description="X coordinate (normalized)")
    y: float = Field(..., description="Y coordinate (normalized)")
    z: float = Field(..., description="Z coordinate (normalized)")
    visibility: float = Field(..., description="Landmark visibility score")


class PredictionResponse(BaseModel):
    """Prediction response schema."""
    label: str = Field(..., description="Predicted gesture class")
    confidence: float = Field(..., description="Prediction confidence")
    probabilities: List[float] = Field(..., description="Class probabilities")
    landmarks: Optional[List[LandmarkInfo]] = Field(None, description="Hand landmarks")
    processing_time_ms: float = Field(..., description="Processing time in milliseconds")
    detection_time_ms: float = Field(..., description="Hand detection time in milliseconds")
    feature_extraction_time_ms: float = Field(..., description="Feature extraction time in milliseconds")
    classification_time_ms: float = Field(..., description="Classification time in milliseconds")
    smoothed: bool = Field(False, description="Whether prediction was smoothed")


class BatchPredictionRequest(BaseModel):
    """Batch prediction request schema."""
    images: List[str] = Field(..., description="List of base64 encoded images")
    confidence_threshold: Optional[float] = Field(0.5, description="Confidence threshold for predictions")
    return_landmarks: Optional[bool] = Field(True, description="Whether to return hand landmarks")


class BatchPredictionResponse(BaseModel):
    """Batch prediction response schema."""
    predictions: List[PredictionResponse] = Field(..., description="List of predictions")
    total_processing_time_ms: float = Field(..., description="Total processing time in milliseconds")
    batch_size: int = Field(..., description="Number of images processed")


class ModelInfoResponse(BaseModel):
    """Model information response schema."""
    loaded: bool = Field(..., description="Whether model is loaded")
    model_type: Optional[str] = Field(None, description="Type of the loaded model")
    num_classes: Optional[int] = Field(None, description="Number of classes")
    class_names: Optional[List[str]] = Field(None, description="List of class names")
    has_scaler: Optional[bool] = Field(None, description="Whether model has a scaler")
    n_features: Optional[int] = Field(None, description="Number of input features")


class PerformanceStatsResponse(BaseModel):
    """Performance statistics response schema."""
    avg_processing_time_ms: float = Field(..., description="Average processing time in milliseconds")
    fps: float = Field(..., description="Frames per second")
    samples: int = Field(..., description="Number of samples tracked")
    min_time_ms: float = Field(..., description="Minimum processing time in milliseconds")
    max_time_ms: float = Field(..., description="Maximum processing time in milliseconds")
    hand_detection_stats: Dict = Field(..., description="Hand detection performance statistics")


class FeatureInfoResponse(BaseModel):
    """Feature information response schema."""
    feature_dimension: int = Field(..., description="Feature vector dimension")
    feature_names: List[str] = Field(..., description="List of feature names")
    config: Dict = Field(..., description="Feature extraction configuration")


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: str = Field(..., description="Error timestamp")


class ValidationErrorResponse(BaseModel):
    """Validation error response schema."""
    error: str = Field(..., description="Validation error message")
    field: str = Field(..., description="Field that failed validation")
    value: Union[str, int, float, bool, None] = Field(..., description="Invalid value")
    timestamp: str = Field(..., description="Error timestamp")


