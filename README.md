# Blind Vision Assistant

A real-time, AI-powered computer vision and concurrent audio navigation assistant designed to help visually impaired users detect obstacles, identify people and actions, and find safe walking paths.

Supports **two modes**:
1. **Cloud / Browser Web App (`server.py` + `static/index.html`):** Deployable via Docker to Render, Railway, or Hugging Face Spaces; uses the user's laptop/phone camera and browser Web Speech API for concurrent voice guidance.
2. **Local Windows Desktop Mode (`main.py`):** High-speed local CUDA (40+ FPS) pipeline using OpenCV DirectShow (`CAP_DSHOW`) and Windows SAPI (`SpVoice`).

## Key Features
- **Real-Time Edge/Cloud Inference (`detector.py`):** YOLOv8 object detection (`imgsz=480`, `conf >= 0.25`) on CUDA GPU (when available) or CPU, with startup warm-up.
- **Spatial & Action Guidance (`action_detector.py`):**
  - Maps objects to clock-face directions (`10 o'clock` left, `12 o'clock` center, `2 o'clock` right).
  - Estimates step proximity tiers (`1 step`, `2-3 steps`, `further away`) from bounding-box area.
  - Detects human-object interactions (e.g., `using a phone`, `drinking water`) using Intersection-over-Area (`IoA > 0.25`).
  - Evaluates Left/Center/Right path clearance (`analyze_safe_path`).
- **Anti-Repetition State Tracker (`active_tracker.py`):** Announces new objects and action changes immediately, enforces a `4.5s` cooldown on repeated hazard alerts, and delivers periodic reminders every `1.8s`.
- **Voice Commands & Dense Scene Analysis (`scene_analyzer.py`):** Push-to-talk queries (`what do you see`, `safe path`, `describe scene`) and Gemini 2.5 Flash scene description.

## Project Structure
- `server.py` — FastAPI + WebSocket backend (`/`, `/health`, `/api/analyze`, `/api/describe-scene`, `/ws/vision`).
- `static/index.html` — Accessible live camera & Web Speech web interface.
- `Dockerfile`, `requirements-deploy.txt`, `render.yaml`, `.dockerignore` — Container & cloud deployment configuration.
- `main.py` — Local Windows desktop entry point (`ThreadedCamera`, `poll_user_input`, OpenCV HUD).
- `detector.py` — YOLO model loader, CUDA/CPU selection, warm-up, and inference.
- `action_detector.py` — Clock-face mapping, distance estimation, IoA overlap, and safe-path analysis.
- `active_tracker.py` — `ActiveSceneTracker` temporal state filter.
- `speech/voice.py` & `voice.py` — Local Windows SAPI / `pyttsx3` concurrent TTS engine.
- `speech_listener.py` — Local microphone speech-to-text listener.
- `scene_analyzer.py` — Gemini Vision integration (`describe_scene`, `describe_pil_image`) with offline fallback.
- `config.py` — Configuration and `.env` loader.

---

## Option 1: Run & Deploy as a Web App (Cloud / Browser)

### Run Web App Locally
```bash
pip install -r requirements.txt
py -3.11 server.py
```
Then open `http://localhost:8000` in Chrome or Edge.

### Deploy with Docker (Render / Railway / Hugging Face Spaces)
- **Render:** Push this repo to GitHub, select **New -> Blueprint** (uses `render.yaml`) or **New -> Web Service (Docker)**, and add `GEMINI_API_KEY` in Environment Variables.
- **Hugging Face Spaces:** Create a new **Docker** Space on port `7860` (matches the `Dockerfile` default) and add `GEMINI_API_KEY` in Space Secrets.
- **Local Docker:**
  ```bash
  docker build -t blind-vision-assistant .
  docker run -p 7860:7860 -e GEMINI_API_KEY=your_key_here blind-vision-assistant
  ```

> **Note:** Browser camera (`getUserMedia`) and microphone (`SpeechRecognition`) require **HTTPS** (provided automatically by Render, Railway, and Hugging Face Spaces) or `localhost`.

---

## Option 2: Run Local Windows Desktop App
```bash
pip install -r requirements.txt
py -3.11 main.py
```

## Controls (Both Web & Desktop)
- **`c`** — Speak full narration of the current view.
- **`s`** — Pause / Resume voice guidance.
- **`v`** — Push-to-talk voice command (`what do you see`, `safe path`, `describe scene`, `stop`, `start`).
- **`q`** — Quit desktop app (or click **Stop** in web UI).
