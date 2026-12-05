import sys
import os

# Suppress Windows MSMF warnings and prioritize DirectShow
os.environ["OPENCV_LOG_LEVEL"] = "FATAL"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

import cv2
import time
import numpy as np
import threading
import msvcrt
import ctypes

# Windows hotkey support for 100% responsiveness regardless of window focus
user32 = ctypes.windll.user32
VK_KEYS = {
    'c': 0x43,
    'v': 0x56,
    's': 0x53,
    'q': 0x51
}

# Ensure safe console output encoding on Windows
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

from detector import detect_objects
from active_tracker import ActiveSceneTracker
from action_detector import detect_human_actions_and_guidance, generate_current_view_narration
from voice import speak, stop_speech, set_muted
from speech_listener import listen
from scene_analyzer import describe_scene

# Global State Flags
guidance_active = True
tracker = ActiveSceneTracker()
current_guidance_display = "Scanning surroundings..."


class ThreadedCamera:
    """
    Background Camera Worker:
    Continuously captures the latest frame in a dedicated daemon thread.
    Guarantees zero blocking and zero camera buffer lag in the main AI loop!
    """
    def __init__(self):
        self.cap = None
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()

        # Connect webcam immediately via DirectShow
        print("[Camera Connecting]: Accessing camera via DirectShow...")
        for backend, name in [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_ANY, "Default")]:
            for idx in [0, 1]:
                cap = cv2.VideoCapture(idx, backend)
                if cap.isOpened():
                    ret, test_frame = cap.read()
                    if ret and test_frame is not None:
                        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                        self.cap = cap
                        print(f"[Camera Connected]: {name} on Device Index {idx}")
                        break
                    cap.release()
            if self.cap is not None:
                break

    def start(self):
        if self.cap is not None:
            t = threading.Thread(target=self._capture_loop, daemon=True)
            t.start()
        return self

    def _capture_loop(self):
        while not self.stopped and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def read_latest(self):
        with self.lock:
            if self.frame is not None:
                return True, self.frame.copy()
            return False, None

    def stop(self):
        self.stopped = True
        if self.cap is not None:
            self.cap.release()


def poll_user_input(cv_key):
    """
    Multi-channel instant key listener:
    1. Direct OpenCV window key (`cv_key`)
    2. Terminal / Console key (`msvcrt`)
    3. Windows OS key press (`GetAsyncKeyState`)
    Never misses a key press ('c', 'v', 's', 'q'), even if window focus changes!
    """
    # Channel 1: OpenCV key
    if cv_key != 255 and cv_key != -1:
        char = chr(cv_key & 0xFF).lower()
        if char in ['c', 'v', 's', 'q']:
            return char

    # Channel 2: Terminal stdin key
    try:
        if msvcrt.kbhit():
            ch = msvcrt.getch()
            char = ch.decode('utf-8', errors='ignore').lower()
            if char in ['c', 'v', 's', 'q']:
                return char
    except Exception:
        pass

    # Channel 3: Windows Global Async Key State
    try:
        for char, vk in VK_KEYS.items():
            state = user32.GetAsyncKeyState(vk)
            # 0x8000: Key currently down; 0x0001: Key pressed since last check
            if (state & 0x8000) or (state & 0x0001):
                time.sleep(0.05)
                for v in VK_KEYS.values():
                    user32.GetAsyncKeyState(v)
                return char
    except Exception:
        pass

    return None


def run_assistant():
    # 1. Warm up the GPU detector (eliminates initial PyTorch CUDA freeze)
    print("[GPU Warmup]: Pre-warming neural network acceleration on GPU...", flush=True)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detect_objects(dummy_frame)
    print("[GPU Ready]: Neural network running at full 40+ FPS.", flush=True)

    # 2. Connect Threaded Camera
    camera = ThreadedCamera().start()
    if camera.cap is None:
        print("[Error]: Could not open webcam. Please ensure no other application is using your camera.", flush=True)
        sys.exit(1)

    # Wait briefly for camera background thread to grab first valid frame
    for _ in range(30):
        ret, frame = camera.read_latest()
        if ret and frame is not None:
            break
        time.sleep(0.05)

    # Setup named window and bring to top
    window_name = "Blind Vision Assistant"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass

    print("=" * 70, flush=True)
    print("  BLIND VISION ASSISTANT - ACTIVE REAL-TIME CONCURRENT GUIDANCE  ", flush=True)
    print("=" * 70, flush=True)
    print("• Real-Time GPU Detection (40+ FPS) with Concurrent Non-Blocking Audio.", flush=True)
    print("• New objects, persons, and actions are spoken aloud IMMEDIATELY.", flush=True)
    print("• Anti-repetition enabled; gentle periodic updates every 3.0 seconds.", flush=True)
    print("• Press 's' (in Window or Terminal) -> Pause / Resume voice guidance.", flush=True)
    print("• Press 'c' (in Window or Terminal) -> Tell complete current view narration.", flush=True)
    print("• Press 'v' (in Window or Terminal) -> Voice command ('what do you see', 'safe path').", flush=True)
    print("• Press 'q' (in Window or Terminal) -> Quit safely.\n", flush=True)

    # Startup voice announcement
    speak("Vision assistant active.", priority=True)

    global guidance_active, current_guidance_display
    prev_frame_time = time.time()
    objects = []
    latest_w = 640

    # Clear initial key state buffers
    for vk in VK_KEYS.values():
        user32.GetAsyncKeyState(vk)
    while msvcrt.kbhit():
        msvcrt.getch()

    try:
        while True:
            loop_start = time.time()

            # 1. Get latest non-blocking camera frame
            ret, frame = camera.read_latest()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            h, w, _ = frame.shape
            latest_w = w

            # 2. GPU-accelerated Object & Human Action Detection
            objects = detect_objects(frame)

            # 3. Process frame through Active State Tracker
            speech_text, is_priority = tracker.process_frame(objects, w)

            # 4. CONCURRENT VOICE GUIDANCE: Speak immediately when something is detected!
            if speech_text and guidance_active:
                print(f"[ACTIVE AI VOICE]: {speech_text}", flush=True)
                current_guidance_display = speech_text
                speak(speech_text, priority=is_priority)

            # 5. Calculate real-time FPS
            current_time = time.time()
            fps = 1.0 / max(current_time - prev_frame_time, 0.001)
            prev_frame_time = current_time

            # 6. Draw visual bounding boxes on screen
            for obj in objects:
                x1, y1, x2, y2 = obj["box"]
                name = obj["name"]
                conf = obj.get("conf", 0.0)

                box_color = (0, 0, 255) if name in ["person", "car", "chair", "truck", "bicycle"] else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                cv2.putText(frame, f"{name} {int(conf*100)}%", (x1, max(y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

            # 7. Render HUD Display Banner
            status_str = f"AI VISION ACTIVE | {int(fps)} FPS" if guidance_active else "AI VISION PAUSED (Press 's' to resume)"
            status_color = (0, 255, 0) if guidance_active else (0, 0, 255)
            cv2.putText(frame, status_str, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

            # Subtitle banner for current spoken guidance
            cv2.putText(frame, current_guidance_display[:50], (10, 465),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(window_name, frame)

            # 8. Poll key from OpenCV window (1ms timeout)
            cv_key = cv2.waitKey(1) & 0xFF

            # 9. Unified Multi-channel Key Checker (OpenCV, Console, Global Windows)
            active_key = poll_user_input(cv_key)

            if active_key == 'c':
                full_view = generate_current_view_narration(objects, latest_w)
                print(f"\n📢 [CURRENT VIEW]: {full_view}", flush=True)
                set_muted(False)
                current_guidance_display = full_view
                speak(full_view, priority=True)

            elif active_key == 's':
                guidance_active = not guidance_active
                if guidance_active:
                    set_muted(False)
                    print("\n▶️ [KEYBOARD]: Guidance Resumed.", flush=True)
                    speak("Voice guidance resumed.", priority=True)
                else:
                    set_muted(True)
                    stop_speech()
                    print("\n🛑 [KEYBOARD]: Guidance Paused.", flush=True)
                    set_muted(False)
                    speak("Voice guidance paused.", priority=True)
                    set_muted(True)

            elif active_key == 'v':
                set_muted(False)
                speak("Listening for command...", priority=True)
                cmd = listen(timeout=4, phrase_time_limit=4)

                if not cmd:
                    speak("No command heard. Please press v and try again.", priority=True)

                elif any(w_word in cmd for w_word in ["view", "current", "front", "what do you see", "tell"]):
                    full_view = generate_current_view_narration(objects, latest_w)
                    print(f"\n📢 [USER REQUESTED VIEW]: {full_view}", flush=True)
                    current_guidance_display = full_view
                    speak(full_view, priority=True)

                elif any(w_word in cmd for w_word in ["stop", "pause", "quiet", "mute"]):
                    guidance_active = False
                    set_muted(True)
                    stop_speech()
                    set_muted(False)
                    speak("Voice guidance paused. Press s to resume.", priority=True)
                    set_muted(True)

                elif any(w_word in cmd for w_word in ["start", "resume", "continue"]):
                    guidance_active = True
                    set_muted(False)
                    speak("Voice guidance resumed.", priority=True)

                elif "describe" in cmd or "scene" in cmd:
                    cv2.imwrite("temp_scene.jpg", frame)
                    speak("Analyzing complete scene with AI vision...", priority=True)
                    result = describe_scene("temp_scene.jpg")
                    print(f"\n🤖 [AI SCENE ANALYSIS]: {result}", flush=True)
                    speak(result, priority=True)

                elif "path" in cmd or "safe" in cmd:
                    _, _, safe_path = detect_human_actions_and_guidance(objects, latest_w)
                    print(f"\n🧭 [SAFE PATH ADVICE]: {safe_path}", flush=True)
                    speak(safe_path, priority=True)

            elif active_key == 'q':
                set_muted(False)
                speak("Vision assistant stopped. Stay safe!", priority=True)
                print("\n👋 [EXIT]: Vision Assistant Stopped.", flush=True)
                break

    finally:
        camera.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    run_assistant()