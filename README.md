# Blind Vision Assistant

A real-time, GPU-accelerated computer vision and concurrent audio navigation assistant designed to help visually impaired users detect obstacles, identify people and actions, and find safe walking paths.

## Key Features
- **Real-Time Edge Inference (`detector.py`):** CUDA-accelerated YOLOv8 object detection (`imgsz=480`, `conf >= 0.25`) with startup warm-up to eliminate cold-start stalls.
- **Non-Blocking Threaded Camera (`main.py`):** `ThreadedCamera` captures `640x480` frames via OpenCV DirectShow (`CAP_DSHOW`) in a background daemon thread for zero buffer lag.
- **Spatial & Action Guidance (`action_detector.py`):**
  - Maps objects to clock-face directions (`10 o'clock` left, `12 o'clock` center, `2 o'clock` right).
  - Estimates step proximity tiers (`1 step`, `2-3 steps`, `further away`) from bounding-box area.
  - Detects human-object interactions (e.g., `using a phone`, `drinking water`) using Intersection-over-Area (`IoA > 0.25`).
  - Evaluates Left/Center/Right path clearance (`analyze_safe_path`).
- **Anti-Repetition State Tracker (`active_tracker.py`):** Announces new objects and action changes immediately, enforces a `4.5s` cooldown on repeated hazard alerts, and delivers periodic reminders every `1.8s`.
- **Concurrent Voice Engine (`speech/voice.py`):** Thread-safe Windows SAPI (`SpVoice`) with `pyttsx3` fallback and `_is_speaking` locking so sentences finish cleanly without mid-word cutoffs.
- **Voice Commands & Dense Scene Analysis (`speech_listener.py`, `scene_analyzer.py`):** Press `v` for push-to-talk speech recognition and optional Gemini 2.5 Flash scene description.

## Project Structure
- `main.py` — Main entry point, `ThreadedCamera`, multi-channel hotkey polling (`poll_user_input`), OpenCV HUD.
- `detector.py` — YOLO model loader, CUDA/CPU selection, warm-up, and inference.
- `action_detector.py` — Clock-face mapping, distance estimation, IoA overlap, and safe-path analysis.
- `active_tracker.py` — `ActiveSceneTracker` temporal state filter.
- `speech/voice.py` & `voice.py` — Concurrent TTS audio dispatcher.
- `speech_listener.py` — Microphone speech-to-text command listener.
- `scene_analyzer.py` — Gemini Vision integration with offline fallback.
- `config.py` — Configuration and environment variable loader.
- `evaluate.py` — Validation benchmark on `coco128.yaml` (Precision, Recall, F1, mAP).
- `cnn_detector.py` — Auxiliary PyTorch `CustomCNNClassifier` and `CNNDetector` class.

## Setup & Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Optional (for `v` Gemini scene descriptions): set `GEMINI_API_KEY` in a `.env` file or environment variable:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
3. Run the assistant:
   ```bash
   py -3.11 main.py
   ```
   *(YOLO weights such as `yolov8n.pt` are downloaded automatically by Ultralytics on first run.)*

## Controls
- **`c`** — Speak full narration of the current view.
- **`s`** — Pause / Resume voice guidance.
- **`v`** — Push-to-talk voice command (`what do you see`, `safe path`, `describe scene`, `stop`, `start`).
- **`q`** — Quit safely.
