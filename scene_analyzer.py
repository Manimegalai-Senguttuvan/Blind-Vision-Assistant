import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    import google.generativeai as genai
except Exception:
    genai = None
from PIL import Image
import os
from config import GEMINI_API_KEY

try:
    genai.configure(api_key=GEMINI_API_KEY)
    # Available model
    model = genai.GenerativeModel("gemini-2.5-flash")
except Exception:
    model = None


def describe_scene(image_path):
    """
    Analyzes scene using Gemini Vision. Falls back gracefully if offline.
    """
    if not os.path.exists(image_path):
        return "Unable to capture image for scene analysis."

    if model is None:
        return "AI Vision model is currently offline. Relying on real-time CNN detectors."

    try:
        image = Image.open(image_path)
        prompt = """
        You are an AI assistant helping a blind person.
        Look at this image and describe:
        1. People and their activities
        2. Obstacles and nearby objects
        3. Safe walking direction
        Keep response concise under 40 words.
        """
        response = model.generate_content([prompt, image])
        return response.text.strip()
    except Exception as e:
        return f"AI scene analysis temporarily unavailable. Continue using real-time CNN vision."