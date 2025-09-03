from ultralytics import YOLO

# Path to your YOLOv8 model (can be yolov8n.pt, yolov8s.pt, etc.)
MODEL_PATH = 'yolov8n.pt'

# Initialize YOLO model
model = YOLO(MODEL_PATH)

# Train the model
model.train(
    data='data/data.yaml',  # Path to your dataset YAML
    epochs=1,              # Adjust as needed
    imgsz=640,              # Image size
    batch=16,               # Batch size
    name='yolov8_custom'    # Folder to save weights/results
)
