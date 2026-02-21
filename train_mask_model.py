from ultralytics import YOLO

# Load small YOLOv8 model
model = YOLO("yolov8n.pt")

# Train on your dataset
model.train(
    data="mask.yaml",
    epochs=40,
    imgsz=640
)
