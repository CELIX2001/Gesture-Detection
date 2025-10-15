"""Streamlit UI for hand gesture recognition."""

import base64
import io
import time
from typing import Dict, List, Optional

import cv2
import numpy as np
import requests
import streamlit as st
from PIL import Image

from ..core import configure_logging, get_logger, settings

# Configure logging
configure_logging()
logger = get_logger("ui")

# Page configuration
st.set_page_config(
    page_title="Gesture AI",
    page_icon="🤚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API configuration
API_BASE_URL = "http://localhost:8000"


class GestureUI:
    """Streamlit UI for gesture recognition."""
    
    def __init__(self):
        """Initialize the UI."""
        self.api_url = API_BASE_URL
        self.session_state = st.session_state
        
        # Initialize session state
        if "predictions_history" not in self.session_state:
            self.session_state.predictions_history = []
        if "smoothing_enabled" not in self.session_state:
            self.session_state.smoothing_enabled = True
        if "confidence_threshold" not in self.session_state:
            self.session_state.confidence_threshold = 0.5
    
    def check_api_health(self) -> bool:
        """Check if API is healthy."""
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def get_classes(self) -> List[Dict]:
        """Get available classes from API."""
        try:
            response = requests.get(f"{self.api_url}/classes", timeout=5)
            if response.status_code == 200:
                return response.json()["classes"]
        except:
            pass
        return []
    
    def predict_gesture(self, image: np.ndarray, confidence_threshold: float = 0.5) -> Optional[Dict]:
        """Predict gesture from image."""
        try:
            # Convert image to base64
            _, buffer = cv2.imencode('.jpg', image)
            image_base64 = base64.b64encode(buffer).decode()
            
            # Make prediction request
            response = requests.post(
                f"{self.api_url}/predict",
                json={
                    "image_data": image_base64,
                    "confidence_threshold": confidence_threshold,
                    "return_landmarks": True
                },
                timeout=10
            )
            
            if response.status_code == 200:
                return response.json()
        except Exception as e:
            st.error(f"Prediction failed: {e}")
        
        return None
    
    def render_sidebar(self):
        """Render the sidebar."""
        st.sidebar.title("🤚 Gesture AI")
        st.sidebar.markdown("---")
        
        # API Status
        if self.check_api_health():
            st.sidebar.success("✅ API Connected")
        else:
            st.sidebar.error("❌ API Disconnected")
            st.sidebar.info("Make sure the API is running on port 8000")
        
        st.sidebar.markdown("---")
        
        # Settings
        st.sidebar.subheader("Settings")
        
        self.session_state.confidence_threshold = st.sidebar.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=self.session_state.confidence_threshold,
            step=0.05,
            help="Minimum confidence for predictions"
        )
        
        self.session_state.smoothing_enabled = st.sidebar.checkbox(
            "Enable Smoothing",
            value=self.session_state.smoothing_enabled,
            help="Apply temporal smoothing to predictions"
        )
        
        # Available Classes
        classes = self.get_classes()
        if classes:
            st.sidebar.subheader("Available Classes")
            for cls in classes:
                st.sidebar.text(f"• {cls['name']}")
        
        st.sidebar.markdown("---")
        
        # Performance Stats
        if st.sidebar.button("Get Performance Stats"):
            try:
                response = requests.get(f"{self.api_url}/model/performance", timeout=5)
                if response.status_code == 200:
                    stats = response.json()
                    st.sidebar.subheader("Performance")
                    st.sidebar.metric("Avg Processing Time", f"{stats['avg_processing_time_ms']:.1f} ms")
                    st.sidebar.metric("FPS", f"{stats['fps']:.1f}")
                    st.sidebar.metric("Samples", stats['samples'])
            except:
                st.sidebar.error("Failed to get performance stats")
    
    def render_live_camera_tab(self):
        """Render the live camera tab."""
        st.header("📹 Live Camera")
        
        # Camera controls
        col1, col2, col3 = st.columns(3)
        
        with col1:
            start_camera = st.button("🎥 Start Camera", type="primary")
        
        with col2:
            stop_camera = st.button("⏹️ Stop Camera")
        
        with col3:
            clear_history = st.button("🗑️ Clear History")
        
        if clear_history:
            self.session_state.predictions_history = []
            st.success("History cleared!")
        
        # Camera placeholder
        camera_placeholder = st.empty()
        info_placeholder = st.empty()
        
        # Start camera if requested
        if start_camera:
            self.session_state.camera_running = True
        
        if stop_camera:
            self.session_state.camera_running = False
        
        # Camera loop
        if self.session_state.get("camera_running", False):
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Failed to open camera")
                return
            
            try:
                while self.session_state.get("camera_running", False):
                    ret, frame = cap.read()
                    if not ret:
                        st.error("Failed to read from camera")
                        break
                    
                    # Flip frame horizontally for mirror effect
                    frame = cv2.flip(frame, 1)
                    
                    # Make prediction
                    result = self.predict_gesture(frame, self.session_state.confidence_threshold)
                    
                    if result:
                        # Draw prediction on frame
                        label = result["label"]
                        confidence = result["confidence"]
                        
                        # Draw text
                        cv2.putText(
                            frame, 
                            f"{label}: {confidence:.2f}", 
                            (10, 30), 
                            cv2.FONT_HERSHEY_SIMPLEX, 
                            1, 
                            (0, 255, 0), 
                            2
                        )
                        
                        # Add to history
                        self.session_state.predictions_history.append({
                            "label": label,
                            "confidence": confidence,
                            "timestamp": time.time()
                        })
                        
                        # Keep only last 50 predictions
                        if len(self.session_state.predictions_history) > 50:
                            self.session_state.predictions_history.pop(0)
                    
                    # Convert to RGB for Streamlit
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Display frame
                    camera_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
                    
                    # Display info
                    if result:
                        info_placeholder.success(f"Prediction: {result['label']} (Confidence: {result['confidence']:.2f})")
                    else:
                        info_placeholder.warning("No prediction available")
                    
                    time.sleep(0.1)  # Small delay to prevent overwhelming
            
            finally:
                cap.release()
    
    def render_image_upload_tab(self):
        """Render the image upload tab."""
        st.header("📁 Image Upload")
        
        # File upload
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg'],
            help="Upload an image containing a hand gesture"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            # Convert to OpenCV format
            image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            # Predict button
            if st.button("🔍 Predict Gesture", type="primary"):
                with st.spinner("Analyzing image..."):
                    result = self.predict_gesture(image_cv, self.session_state.confidence_threshold)
                
                if result:
                    # Display results
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("Prediction Results")
                        st.metric("Predicted Class", result["label"])
                        st.metric("Confidence", f"{result['confidence']:.3f}")
                        
                        # Class probabilities
                        st.subheader("Class Probabilities")
                        for i, prob in enumerate(result["probabilities"]):
                            class_name = result.get("class_names", [f"Class {i}"])[i] if "class_names" in result else f"Class {i}"
                            st.progress(prob, text=f"{class_name}: {prob:.3f}")
                    
                    with col2:
                        st.subheader("Processing Info")
                        st.metric("Processing Time", f"{result['processing_time_ms']:.1f} ms")
                        st.metric("Detection Time", f"{result['detection_time_ms']:.1f} ms")
                        st.metric("Feature Extraction Time", f"{result['feature_extraction_time_ms']:.1f} ms")
                        st.metric("Classification Time", f"{result['classification_time_ms']:.1f} ms")
                    
                    # Landmarks visualization
                    if result.get("landmarks"):
                        st.subheader("Hand Landmarks")
                        landmarks = result["landmarks"]
                        
                        # Create a simple visualization
                        fig_data = {
                            "x": [lm["x"] for lm in landmarks],
                            "y": [lm["y"] for lm in landmarks],
                            "z": [lm["z"] for lm in landmarks]
                        }
                        
                        st.json(fig_data)
                else:
                    st.error("Failed to make prediction")
    
    def render_metrics_tab(self):
        """Render the metrics tab."""
        st.header("📊 Metrics & Analytics")
        
        # Prediction history
        if self.session_state.predictions_history:
            st.subheader("Prediction History")
            
            # Convert to DataFrame for better visualization
            import pandas as pd
            
            df = pd.DataFrame(self.session_state.predictions_history)
            
            # Show recent predictions
            st.dataframe(df.tail(20), use_container_width=True)
            
            # Class distribution
            if len(df) > 0:
                st.subheader("Class Distribution")
                class_counts = df["label"].value_counts()
                st.bar_chart(class_counts)
                
                # Confidence statistics
                st.subheader("Confidence Statistics")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Average Confidence", f"{df['confidence'].mean():.3f}")
                
                with col2:
                    st.metric("Max Confidence", f"{df['confidence'].max():.3f}")
                
                with col3:
                    st.metric("Min Confidence", f"{df['confidence'].min():.3f}")
        else:
            st.info("No prediction history available. Start the camera to see metrics.")
        
        # API Performance
        if st.button("📈 Get API Performance"):
            try:
                response = requests.get(f"{self.api_url}/model/performance", timeout=5)
                if response.status_code == 200:
                    stats = response.json()
                    
                    st.subheader("API Performance")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Avg Processing Time", f"{stats['avg_processing_time_ms']:.1f} ms")
                    
                    with col2:
                        st.metric("FPS", f"{stats['fps']:.1f}")
                    
                    with col3:
                        st.metric("Samples", stats['samples'])
                    
                    # Performance details
                    st.subheader("Performance Details")
                    st.json(stats)
                else:
                    st.error("Failed to get performance stats")
            except Exception as e:
                st.error(f"Error: {e}")
    
    def render_main(self):
        """Render the main UI."""
        # Title
        st.title("🤚 Gesture AI")
        st.markdown("Production-quality Hand Gesture Recognition")
        
        # Render sidebar
        self.render_sidebar()
        
        # Main tabs
        tab1, tab2, tab3 = st.tabs(["📹 Live Camera", "📁 Image Upload", "📊 Metrics"])
        
        with tab1:
            self.render_live_camera_tab()
        
        with tab2:
            self.render_image_upload_tab()
        
        with tab3:
            self.render_metrics_tab()
        
        # Footer
        st.markdown("---")
        st.markdown(
            "Built with ❤️ using FastAPI, Streamlit, and MediaPipe | "
            "[GitHub](https://github.com/your-repo/gesture-ai) | "
            "[Documentation](https://your-docs.com)"
        )


def main():
    """Main function to run the Streamlit app."""
    ui = GestureUI()
    ui.render_main()


if __name__ == "__main__":
    main()


