import sys
import speech_recognition as sr

# Ensure safe console encoding on Windows
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass


def listen(timeout=3, phrase_time_limit=4):
    """
    Listens for voice commands from the microphone.
    Returns lowercase string command or empty string if no speech detected.
    """
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 400
    recognizer.dynamic_energy_threshold = True

    try:
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.3)
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)

        command = recognizer.recognize_google(audio)
        clean_cmd = command.lower().strip()
        print(f"\n[MIC RECOGNIZED]: '{clean_cmd}'")
        return clean_cmd
    except sr.WaitTimeoutError:
        return ""
    except Exception:
        return ""