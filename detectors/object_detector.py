from ultralytics import YOLO

model = YOLO("yolov8m.pt")

def detect(frame):
    results = model(frame, conf=0.55)