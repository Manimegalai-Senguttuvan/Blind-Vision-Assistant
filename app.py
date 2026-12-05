import cv2
import time
from ultralytics import YOLO

# Fast model
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

# Low resolution for speed
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_count = 0
results = None

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    # Run detection every 5 frames
    if frame_count % 5 == 0:
        results = model(frame, conf=0.4)

    display = frame.copy()

    if results is not None:
        display = results[0].plot()

    cv2.imshow("AI Blind Assistant", display)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()