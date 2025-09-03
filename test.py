from ultralytics import YOLO
import os

# Path to the trained weights
WEIGHTS_PATH = '/Users/garv/Desktop/SC2078/runs/detect/yolov8_custom/weights/best.pt'

# Load the trained model
model = YOLO(WEIGHTS_PATH)

# Directory containing test images
TEST_DIR = 'data/test/images'

# Run inference on each image
for img_file in os.listdir(TEST_DIR):
    if img_file.lower().endswith(('.jpg', '.png', '.jpeg')):
        img_path = os.path.join(TEST_DIR, img_file)
        results = model.predict(img_path, conf=0.25, save=True)

        res = results[0]
        boxes = res.boxes

        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.tolist() if hasattr(boxes.xyxy, 'tolist') else boxes.xyxy
            confs = boxes.conf.tolist() if hasattr(boxes.conf, 'tolist') else boxes.conf
            cls_ids = boxes.cls.tolist() if hasattr(boxes.cls, 'tolist') else boxes.cls

            print(f"{img_file} predictions:")
            for b, c, cl in zip(xyxy, confs, cls_ids):
                print(f"  Box: {b}, Conf: {c:.2f}, Class: {cl}")
        else:
            print(f"{img_file} predictions: None")
