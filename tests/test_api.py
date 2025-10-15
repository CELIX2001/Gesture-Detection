"""Tests for FastAPI endpoints."""

import json
import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch

from app.api.main import app


@pytest.fixture
def client():
    """Create test client."""
    return TestClient(app)


@pytest.fixture
def mock_pipeline():
    """Mock inference pipeline."""
    with patch('app.api.main.pipeline') as mock:
        mock.is_model_loaded.return_value = True
        mock.get_model_info.return_value = {
            "loaded": True,
            "model_type": "SVC",
            "num_classes": 6,
            "class_names": ["none", "open_palm", "fist", "thumbs_up", "peace", "okay"]
        }
        mock.get_performance_stats.return_value = {
            "avg_processing_time_ms": 50.0,
            "fps": 20.0,
            "samples": 100,
            "min_time_ms": 30.0,
            "max_time_ms": 80.0,
            "hand_detection_stats": {}
        }
        mock.get_feature_info.return_value = {
            "feature_dimension": 100,
            "feature_names": ["feature_1", "feature_2"],
            "config": {}
        }
        mock.predict.return_value = {
            "label": "open_palm",
            "confidence": 0.85,
            "probabilities": [0.1, 0.8, 0.05, 0.03, 0.01, 0.01],
            "landmarks": [[0.5, 0.5, 0.0], [0.6, 0.6, 0.0]],
            "processing_time_ms": 50.0,
            "detection_time_ms": 20.0,
            "feature_extraction_time_ms": 15.0,
            "classification_time_ms": 15.0,
            "smoothed": False
        }
        yield mock


class TestHealthEndpoint:
    """Test health check endpoint."""
    
    def test_health_check(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "version" in data
        assert "timestamp" in data


class TestClassesEndpoint:
    """Test classes endpoint."""
    
    def test_get_classes(self, client):
        """Test getting available classes."""
        response = client.get("/classes")
        
        assert response.status_code == 200
        data = response.json()
        assert "classes" in data
        assert "num_classes" in data
        assert len(data["classes"]) > 0


class TestPredictionEndpoints:
    """Test prediction endpoints."""
    
    def test_predict_gesture_success(self, client, mock_pipeline):
        """Test successful gesture prediction."""
        # Create a test image (base64 encoded)
        import base64
        import io
        from PIL import Image
        
        # Create a simple test image
        image = Image.new('RGB', (100, 100), color='red')
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG')
        image_data = base64.b64encode(buffer.getvalue()).decode()
        
        response = client.post(
            "/predict",
            json={
                "image_data": image_data,
                "confidence_threshold": 0.5,
                "return_landmarks": True
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "label" in data
        assert "confidence" in data
        assert "probabilities" in data
        assert "processing_time_ms" in data
    
    def test_predict_gesture_invalid_image(self, client, mock_pipeline):
        """Test prediction with invalid image data."""
        response = client.post(
            "/predict",
            json={
                "image_data": "invalid_base64_data",
                "confidence_threshold": 0.5,
                "return_landmarks": True
            }
        )
        
        assert response.status_code == 500
    
    def test_predict_gesture_model_not_loaded(self, client):
        """Test prediction when model is not loaded."""
        with patch('app.api.main.pipeline', None):
            response = client.post(
                "/predict",
                json={
                    "image_data": "dGVzdA==",  # "test" in base64
                    "confidence_threshold": 0.5,
                    "return_landmarks": True
                }
            )
            
            assert response.status_code == 503
    
    def test_predict_batch_success(self, client, mock_pipeline):
        """Test successful batch prediction."""
        # Create test images
        import base64
        import io
        from PIL import Image
        
        images = []
        for _ in range(3):
            image = Image.new('RGB', (100, 100), color='red')
            buffer = io.BytesIO()
            image.save(buffer, format='JPEG')
            image_data = base64.b64encode(buffer.getvalue()).decode()
            images.append(image_data)
        
        response = client.post(
            "/predict/batch",
            json={
                "images": images,
                "confidence_threshold": 0.5,
                "return_landmarks": True
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "predictions" in data
        assert "total_processing_time_ms" in data
        assert "batch_size" in data
        assert len(data["predictions"]) == 3
    
    def test_predict_upload_success(self, client, mock_pipeline):
        """Test successful file upload prediction."""
        # Create a test image file
        import io
        from PIL import Image
        
        image = Image.new('RGB', (100, 100), color='red')
        buffer = io.BytesIO()
        image.save(buffer, format='JPEG')
        buffer.seek(0)
        
        response = client.post(
            "/predict/upload",
            files={"file": ("test.jpg", buffer, "image/jpeg")}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "label" in data
        assert "confidence" in data
        assert "probabilities" in data


class TestModelEndpoints:
    """Test model information endpoints."""
    
    def test_get_model_info(self, client, mock_pipeline):
        """Test getting model information."""
        response = client.get("/model/info")
        
        assert response.status_code == 200
        data = response.json()
        assert "loaded" in data
        assert "model_type" in data
        assert "num_classes" in data
    
    def test_get_model_info_not_loaded(self, client):
        """Test getting model info when model is not loaded."""
        with patch('app.api.main.pipeline', None):
            response = client.get("/model/info")
            assert response.status_code == 503
    
    def test_get_performance_stats(self, client, mock_pipeline):
        """Test getting performance statistics."""
        response = client.get("/model/performance")
        
        assert response.status_code == 200
        data = response.json()
        assert "avg_processing_time_ms" in data
        assert "fps" in data
        assert "samples" in data
    
    def test_reset_performance_stats(self, client, mock_pipeline):
        """Test resetting performance statistics."""
        response = client.post("/model/performance/reset")
        
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
    
    def test_get_feature_info(self, client, mock_pipeline):
        """Test getting feature information."""
        response = client.get("/features/info")
        
        assert response.status_code == 200
        data = response.json()
        assert "feature_dimension" in data
        assert "feature_names" in data
        assert "config" in data


class TestErrorHandling:
    """Test error handling."""
    
    def test_http_exception_handler(self, client):
        """Test HTTP exception handling."""
        # This should trigger a 404
        response = client.get("/nonexistent-endpoint")
        assert response.status_code == 404
    
    def test_general_exception_handler(self, client):
        """Test general exception handling."""
        # Mock a general exception
        with patch('app.api.main.pipeline') as mock:
            mock.is_model_loaded.side_effect = Exception("Test exception")
            
            response = client.get("/model/info")
            assert response.status_code == 500
            data = response.json()
            assert "error" in data


class TestCORS:
    """Test CORS functionality."""
    
    def test_cors_headers(self, client):
        """Test CORS headers are present."""
        response = client.options("/health")
        assert "access-control-allow-origin" in response.headers


