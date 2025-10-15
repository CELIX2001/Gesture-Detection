"""FastAPI application for hand gesture recognition."""

import base64
import io
import time
from datetime import datetime
from typing import List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

from ..core import configure_logging, get_logger, settings, get_class_names, get_class_id_to_name
from ..inference import GestureInferencePipeline
from .schemas import (
    HealthResponse, ClassesResponse, ClassInfo, PredictionRequest, PredictionResponse,
    BatchPredictionRequest, BatchPredictionResponse, ModelInfoResponse,
    PerformanceStatsResponse, FeatureInfoResponse, ErrorResponse, ValidationErrorResponse,
    LandmarkInfo
)

# Configure logging
configure_logging()
logger = get_logger("api")

# Initialize FastAPI app
app = FastAPI(
    title="Gesture AI API",
    description="Production-quality Hand Gesture Recognition API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline: Optional[GestureInferencePipeline] = None


@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    global pipeline
    
    logger.info("Starting Gesture AI API")
    
    try:
        # Initialize inference pipeline
        pipeline = GestureInferencePipeline(
            model_path=settings.model_path,
            feature_config_path=settings.feature_config_path,
            smoothing_window=settings.smoothing_window,
            confidence_threshold=settings.confidence_threshold
        )
        
        # Load model
        if pipeline.load_model():
            logger.info("Model loaded successfully")
        else:
            logger.warning("Failed to load model - API will return errors for predictions")
        
        logger.info("API startup completed")
        
    except Exception as e:
        logger.error(f"API startup failed: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on application shutdown."""
    logger.info("Shutting down Gesture AI API")


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        version="1.0.0",
        timestamp=datetime.utcnow().isoformat()
    )


@app.get("/classes", response_model=ClassesResponse)
async def get_classes():
    """Get available gesture classes."""
    class_names = get_class_names()
    class_id_to_name = get_class_id_to_name()
    
    classes = []
    for class_id, class_name in class_id_to_name.items():
        classes.append(ClassInfo(
            id=class_id,
            name=class_name,
            description=f"Gesture class: {class_name}"
        ))
    
    return ClassesResponse(
        classes=classes,
        num_classes=len(class_names)
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_gesture(request: PredictionRequest):
    """Predict gesture from image data."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Decode base64 image
        image_data = base64.b64decode(request.image_data)
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to OpenCV format
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Run inference
        result = pipeline.predict(image_cv)
        
        # Convert landmarks if requested
        landmarks = None
        if request.return_landmarks and result.get("landmarks"):
            landmarks = [
                LandmarkInfo(x=lm[0], y=lm[1], z=lm[2], visibility=1.0)
                for lm in result["landmarks"]
            ]
        
        return PredictionResponse(
            label=result["label"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            landmarks=landmarks,
            processing_time_ms=result["processing_time_ms"],
            detection_time_ms=result["detection_time_ms"],
            feature_extraction_time_ms=result["feature_extraction_time_ms"],
            classification_time_ms=result["classification_time_ms"],
            smoothed=result.get("smoothed", False)
        )
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_gestures_batch(request: BatchPredictionRequest):
    """Predict gestures for multiple images."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        start_time = time.time()
        predictions = []
        
        for image_data in request.images:
            # Decode base64 image
            image_bytes = base64.b64decode(image_data)
            image = Image.open(io.BytesIO(image_bytes))
            
            # Convert to OpenCV format
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Run inference
            result = pipeline.predict(image_cv)
            
            # Convert landmarks if requested
            landmarks = None
            if request.return_landmarks and result.get("landmarks"):
                landmarks = [
                    LandmarkInfo(x=lm[0], y=lm[1], z=lm[2], visibility=1.0)
                    for lm in result["landmarks"]
                ]
            
            predictions.append(PredictionResponse(
                label=result["label"],
                confidence=result["confidence"],
                probabilities=result["probabilities"],
                landmarks=landmarks,
                processing_time_ms=result["processing_time_ms"],
                detection_time_ms=result["detection_time_ms"],
                feature_extraction_time_ms=result["feature_extraction_time_ms"],
                classification_time_ms=result["classification_time_ms"],
                smoothed=result.get("smoothed", False)
            ))
        
        total_time = (time.time() - start_time) * 1000
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_processing_time_ms=total_time,
            batch_size=len(predictions)
        )
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@app.post("/predict/upload", response_model=PredictionResponse)
async def predict_gesture_upload(file: UploadFile = File(...)):
    """Predict gesture from uploaded image file."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Read uploaded file
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data))
        
        # Convert to OpenCV format
        image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Run inference
        result = pipeline.predict(image_cv)
        
        # Convert landmarks
        landmarks = None
        if result.get("landmarks"):
            landmarks = [
                LandmarkInfo(x=lm[0], y=lm[1], z=lm[2], visibility=1.0)
                for lm in result["landmarks"]
            ]
        
        return PredictionResponse(
            label=result["label"],
            confidence=result["confidence"],
            probabilities=result["probabilities"],
            landmarks=landmarks,
            processing_time_ms=result["processing_time_ms"],
            detection_time_ms=result["detection_time_ms"],
            feature_extraction_time_ms=result["feature_extraction_time_ms"],
            classification_time_ms=result["classification_time_ms"],
            smoothed=result.get("smoothed", False)
        )
        
    except Exception as e:
        logger.error(f"Upload prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload prediction failed: {str(e)}")


@app.get("/model/info", response_model=ModelInfoResponse)
async def get_model_info():
    """Get information about the loaded model."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    model_info = pipeline.get_model_info()
    return ModelInfoResponse(**model_info)


@app.get("/model/performance", response_model=PerformanceStatsResponse)
async def get_performance_stats():
    """Get performance statistics."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    stats = pipeline.get_performance_stats()
    return PerformanceStatsResponse(**stats)


@app.post("/model/performance/reset")
async def reset_performance_stats():
    """Reset performance statistics."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    pipeline.reset_performance_tracking()
    return {"message": "Performance statistics reset"}


@app.get("/features/info", response_model=FeatureInfoResponse)
async def get_feature_info():
    """Get feature extraction information."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    feature_info = pipeline.get_feature_info()
    return FeatureInfoResponse(**feature_info)


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.detail,
            timestamp=datetime.utcnow().isoformat()
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="Internal server error",
            detail=str(exc),
            timestamp=datetime.utcnow().isoformat()
        ).dict()
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )


