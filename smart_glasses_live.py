import cv2
import speech_recognition as sr
import pyttsx3
from PIL import Image
import google.generativeai as genai
import threading

from config import GEMINI_API_KEY

# ==========================
# GEMINI
# ==========================

genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")

# ==========================
# VOICE
# ==========================

engine = pyttsx3.init()
engine.setProperty("rate", 170)

# ==========================
# CAMERA
# ==========================

cap = cv2.VideoCapture(0)

latest_frame = None

# ==========================
# SPEAK
# ==========================

def speak(text):
    print("\nAI:", text)
    engine.say(text)
    engine.runAndWait()

# ==========================
# GEMINI ANALYSIS
# ==========================

def analyze_scene(frame):

    try:

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(rgb)

        prompt = """
You are an AI smart glasses assistant helping a blind person.

Describe:

1. What is directly ahead.
2. Obstacles.
3. Free walking path.
4. Important objects.
5. Safe direction to move.

Keep response under 50 words.
"""

        response = model.generate_content(
            [prompt, image]
        )

        speak(response.text)

    except Exception as e:

        print("Gemini Error:", e)

# ==========================
# LISTEN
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
                    timeout=5
                )

                text = recognizer.recognize_google(audio)

                text = text.lower()

                print("You:", text)

                if (
                    "tell me" in text
                    or "guide me" in text
                    or "what is ahead" in text
                    or "describe" in text
                ):

                    if latest_frame is not None:

                        analyze_scene(
                            latest_frame.copy()
                        )

        except:
            pass

# ==========================
# START MIC THREAD
# ==========================

threading.Thread(
    target=listen_loop,
    daemon=True
).start()

# ==========================
# MAIN LOOP
# ==========================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    latest_frame = frame

    cv2.imshow(
        "AI Smart Glasses Live",
        frame
    )

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()