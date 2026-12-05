import cv2
import pyttsx3
import time
from ultralytics import YOLO

# ==================================
# YOLO MODEL
# ==================================

model = YOLO("yolov8n.pt")

# ==================================
# VOICE ENGINE
# ==================================

engine = pyttsx3.init()

engine.setProperty("rate", 170)

# ==================================
# CAMERA
# ==================================

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ==================================
# SPEAK FUNCTION
# ==================================

last_speech_time = 0

def speak(text):

    global last_speech_time

    current_time = time.time()

    # Speak only every 4 seconds
    if current_time - last_speech_time > 4:

        print("\nGUIDE:", text)

        engine.say(text)
        engine.runAndWait()

        last_speech_time = current_time

# ==================================
# MAIN LOOP
# ==================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, conf=0.4)

    display = results[0].plot()

    left_objects = []
    center_objects = []
    right_objects = []

    frame_width = frame.shape[1]

    for box in results[0].boxes:

        cls_id = int(box.cls[0])

        label = model.names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        center_x = (x1 + x2) // 2

        if center_x < frame_width * 0.33:

            left_objects.append(label)

        elif center_x < frame_width * 0.66:

            center_objects.append(label)

        else:

            right_objects.append(label)

    # ==================================
    # BUILD GUIDANCE
    # ==================================

    guidance = ""

    if len(center_objects) > 0:

        guidance += (
            "Obstacle ahead: "
            + ", ".join(set(center_objects))
            + ". "
        )

    if len(left_objects) > 0:

        guidance += (
            "Left side: "
            + ", ".join(set(left_objects))
            + ". "
        )

    if len(right_objects) > 0:

        guidance += (
            "Right side: "
            + ", ".join(set(right_objects))
            + ". "
        )

    # Navigation suggestion

    if len(center_objects) == 0:

        guidance += "Path ahead is clear. Move forward."

    elif len(left_objects) == 0:

        guidance += "Move slightly left."

    elif len(right_objects) == 0:

        guidance += "Move slightly right."

    else:

        guidance += "Obstacle ahead. Proceed carefully."

    speak(guidance)

    cv2.imshow(
        "Offline Smart Glasses",
        display
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()