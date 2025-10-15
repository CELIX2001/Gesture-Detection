"""Logging configuration for the gesture recognition application."""

import logging
import sys
from typing import Any, Dict, Optional

import structlog
from structlog.stdlib import LoggerFactory

from .config import settings


def configure_logging() -> None:
    """Configure structured logging for the application."""
    
    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            structlog.stdlib.add_logger_name,
            structlog.stdlib.add_log_level,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer()
        ],
        context_class=dict,
        logger_factory=LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    
    # Configure standard library logging
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level.upper()),
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Get a structured logger instance."""
    return structlog.get_logger(name)


class LoggerMixin:
    """Mixin class to add logging capabilities to any class."""
    
    @property
    def logger(self) -> structlog.stdlib.BoundLogger:
        """Get a logger instance for this class."""
        return get_logger(self.__class__.__name__)


def log_function_call(func_name: str, **kwargs: Any) -> None:
    """Log a function call with parameters."""
    logger = get_logger("function_calls")
    logger.info(f"Calling {func_name}", **kwargs)


def log_performance(operation: str, duration_ms: float, **context: Any) -> None:
    """Log performance metrics."""
    logger = get_logger("performance")
    logger.info(
        f"Performance: {operation}",
        operation=operation,
        duration_ms=duration_ms,
        **context
    )


def log_inference_result(
    predicted_class: str,
    confidence: float,
    processing_time_ms: float,
    landmarks_detected: bool = True
) -> None:
    """Log inference results for monitoring."""
    logger = get_logger("inference")
    logger.info(
        "Inference completed",
        predicted_class=predicted_class,
        confidence=confidence,
        processing_time_ms=processing_time_ms,
        landmarks_detected=landmarks_detected
    )


def log_training_metrics(
    model_type: str,
    accuracy: float,
    f1_score: float,
    training_time_seconds: float,
    **additional_metrics: Any
) -> None:
    """Log training metrics."""
    logger = get_logger("training")
    logger.info(
        "Training completed",
        model_type=model_type,
        accuracy=accuracy,
        f1_score=f1_score,
        training_time_seconds=training_time_seconds,
        **additional_metrics
    )


def log_data_collection(
    gesture_class: str,
    frames_collected: int,
    total_frames: int,
    collection_session_id: Optional[str] = None
) -> None:
    """Log data collection progress."""
    logger = get_logger("data_collection")
    logger.info(
        "Data collection progress",
        gesture_class=gesture_class,
        frames_collected=frames_collected,
        total_frames=total_frames,
        session_id=collection_session_id
    )


