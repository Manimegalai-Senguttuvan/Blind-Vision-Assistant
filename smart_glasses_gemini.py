import cv2
import google.generativeai as genai
from PIL import Image
import pyttsx3
import time

from config import GEMINI_API_KEY

# =====================================
# GEMINI API KEY
# =====================================
genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-1.5-flash")

# =====================================
# TEXT TO SPEECH
# =====================================
engine = pyttsx3.init()
engine.setProperty("rate", 170)

# =====================================
# CAMERA
# =====================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not found")
    exit()

print("Press T to describe scene")
print("Press ESC to exit")

last_response = ""

while True:

    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("AI Smart Glasses", frame)

    key = cv2.waitKey(1) & 0xFF

    # Press T for description
    if key == ord('t'):

        try:

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb)

            prompt = """
You are an AI assistant helping a blind person.

Analyze this camera image.

Tell:
1. What is directly ahead.
2. Important objects.
3. Obstacles.
4. Safe walking direction.
5. Approximate positions (left, center, right).

Keep answer under 60 words.
Speak naturally.
"""

            response = model.generate_content(
                [prompt, image]
            )

            text = response.text

            print("\n-------------------")
            print(text)
            print("-------------------\n")

            engine.say(text)
            engine.runAndWait()

        except Exception as e:
            print("Gemini Error:", e)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()