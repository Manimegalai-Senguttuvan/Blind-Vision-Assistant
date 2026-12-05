import cv2
import threading
import speech_recognition as sr
import pyttsx3
import google.generativeai as genai
from PIL import Image
import time

from config import GEMINI_API_KEY

# ==========================
# GEMINI API KEY
# ==========================
genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-flash-latest")

# ==========================
# TEXT TO SPEECH
# ==========================
engine = pyttsx3.init()
engine.setProperty("rate", 170)

# ==========================
# CAMERA
# ==========================
cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

latest_frame = None

# ==========================
# SPEAK FUNCTION
# ==========================
def speak(text):
    print("\nAI:", text)
    engine.say(text)
    engine.runAndWait()

# ==========================
# ANALYZE SCENE
# ==========================
def analyze_scene(frame):

    try:

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(rgb)

        prompt = """
You are an AI smart glasses assistant for a visually impaired person.

Analyze this image carefully.

Describe:
1. What is directly ahead.
2. Important objects.
3. People if visible.
4. Obstacles.
5. Free walking path.
6. Safe direction to move.
7. Room layout.

Respond naturally in under 80 words.
"""

        response = model.generate_content(
            [prompt, image]
        )

        speak(response.text)

    except Exception as e:
        print("Gemini Error:", e)

# ==========================
# VOICE COMMAND LISTENER
# ==========================
def listen_loop():

    global latest_frame

    recognizer = sr.Recognizer()

    while True:

        try:

            with sr.Microphone() as source:

                print("Listening...")

                recognizer.adjust_for_ambient_noise(
                    source,
                    duration=1
                )

                audio = recognizer.listen(
                    source,
                    timeout=5,
                    phrase_time_limit=5
                )

                text = recognizer.recognize_google(audio)

                text = text.lower()

                print("You:", text)

                commands = [
                    "tell",
                    "describe",
                    "guide me",
                    "what is ahead",
                    "view"
                ]
            
            last_request = 0

            if any(cmd in text for cmd in commands):

                    current = time.time()

                    if current - last_request < 30:
                        print("Please wait...")
                        continue

                    last_request = current

        except sr.UnknownValueError:
            pass

        except Exception as e:
            print("Mic Error:", e)

# ==========================
# START LISTENER THREAD
# ==========================
threading.Thread(
    target=listen_loop,
    daemon=True
).start()

# ==========================
# CAMERA LOOP
# ==========================
print("Say: tell, describe, guide me, or view")
print("Press ESC to exit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    latest_frame = frame

    cv2.imshow(
        "Smart Glasses Gemini Vision",
        frame
    )

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()