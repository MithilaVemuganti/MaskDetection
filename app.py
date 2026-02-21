import streamlit as st
import cv2
from ultralytics import YOLO

st.set_page_config(page_title="Mask Detection App", layout="centered")
st.title("😷 Real-Time Face Mask Detection")

st.write("Press start and show your face to the camera.")

# Load model once
@st.cache_resource
def load_model():
    return YOLO("runs/detect/train/weights/best.pt")

model = load_model()

run = st.checkbox("Start Camera")
frame_placeholder = st.empty()
status_placeholder = st.empty()

cap = cv2.VideoCapture(0)

while run:
    ret, frame = cap.read()
    if not ret:
        st.error("Camera not working")
        break

    # Run detection
    results = model(frame, conf=0.25)

    annotated_frame = results[0].plot()

    # Check predictions
    labels = results[0].boxes.cls.tolist() if results[0].boxes else []

    status_text = "No face detected"
    if labels:
        if 1 in labels:
            status_text = "❌ No Mask Detected"
        elif 0 in labels:
            status_text = "✅ Mask Detected"

    frame_placeholder.image(annotated_frame, channels="BGR")
    status_placeholder.markdown(f"### Status: {status_text}")

cap.release()
