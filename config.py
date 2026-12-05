import os


def _load_env_file(path=".env"):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
        except Exception:
            pass


_load_env_file()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Continuous real-time guidance interval (2 seconds for full-time blind assistance)
SPEAK_INTERVAL = 2.0

# Detection confidence threshold
CONFIDENCE_THRESHOLD = 0.25