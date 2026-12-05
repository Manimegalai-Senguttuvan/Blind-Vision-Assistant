import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import GEMINI_API_KEY
import google.generativeai as genai
from PIL import Image

genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")

def describe_scene(image_path):

    image = Image.open(image_path)

    response = model.generate_content([
        """
        You are helping a blind person.

        Describe:
        - important objects
        - people
        - possible obstacles
        - text if visible

        Keep answer short.
        """,
        image
    ])

    return response.text