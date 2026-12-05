import cv2
import pyttsx3
from ultralytics import YOLO
import google.generativeai as genai

from config import GEMINI_API_KEY

# Gemini
genai.configure(api_key=GEMINI_API_KEY)

gemini = genai.GenerativeModel("gemini-2.5-flash")

# YOLO
model = YOLO("yolov8n.pt")

# Voice
engine = pyttsx3.init()
engine.setProperty("rate", 170)

# Camera
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

frame_count = 0
results = None

print("Press T for AI Guidance")
print("Press ESC to Exit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    if frame_count % 5 == 0:
        results = model(frame, conf=0.4)

    display = frame.copy()

    detected_objects = []

    if results is not None:

        display = results[0].plot()

        for box in results[0].boxes:

            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            center_x = (x1 + x2) // 2

            if center_x < frame.shape[1] * 0.33:
                pos = "left"
            elif center_x < frame.shape[1] * 0.66:
                pos = "center"
            else:
                pos = "right"

            detected_objects.append(
                f"{label} on {pos}"
            )

    cv2.imshow("AI Smart Glasses", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("t"):

        if len(detected_objects) == 0:

            guidance = "No important objects detected."

        else:

            prompt = f"""
You are an AI smart glasses assistant.

Detected objects:
{', '.join(detected_objects)}

Give guidance for a visually impaired person.

Mention:
1. Obstacles
2. Safe direction
3. Important nearby objects
4. Left, center and right positions

Maximum 40 words.
"""

            try:

                response = gemini.generate_content(prompt)

                guidance = response.text

            except Exception as e:

                guidance = f"Gemini Error: {e}"

        print("\n" + guidance + "\n")

        try:
            engine.say(guidance)
            engine.runAndWait()
        except:
            pass

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()