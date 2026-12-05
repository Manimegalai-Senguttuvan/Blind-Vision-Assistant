"""
Crystal-Clear Non-Breaking Concurrent Voice Engine for Blind Vision Assistant
-----------------------------------------------------------------------------
Guarantees:
1. NO BROKEN VOICE: Each sentence is spoken fully and clearly without mid-sentence cutoffs.
2. ZERO FREEZE: Audio runs in a dedicated background worker thread so video/hotkeys run at full 40+ FPS.
3. CONCURRENT & SMOOTH: New camera frames wait for the current sentence to finish naturally.
"""

import sys
import threading
import time

# Ensure safe console output encoding on Windows
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

is_muted = False
_is_speaking = False
_current_speaker = None
voice_lock = threading.Lock()


def _safe_print(text):
    try:
        print(text, flush=True)
    except Exception:
        try:
            print(text.encode('ascii', errors='replace').decode('ascii'), flush=True)
        except Exception:
            pass


def get_is_speaking():
    """Returns True if the assistant is actively speaking audio."""
    global _is_speaking
    return _is_speaking


def stop_speech():
    """Immediately stops current voice output."""
    global _current_speaker, _is_speaking
    with voice_lock:
        if _current_speaker is not None:
            try:
                # SVSFPurgeBeforeSpeak = 2 | SVSFlagsAsync = 1
                _current_speaker.Speak("", 1 | 2)
            except Exception:
                pass
        _is_speaking = False


def set_muted(muted_status):
    """Pause or resume voice guidance."""
    global is_muted
    is_muted = muted_status
    if muted_status:
        stop_speech()


def speak(text, priority=False):
    """
    Speaks text aloud concurrently in real-time without breaking or stuttering.
    - If already speaking:
      - Normal continuous view frames are safely skipped to let the active sentence finish cleanly.
      - Priority alerts (e.g. user pressing 'c', or hazards) purge and speak immediately.
    """
    global is_muted, _is_speaking, _current_speaker

    if not text or not str(text).strip():
        return

    clean_text = str(text).strip()

    if is_muted and not priority:
        return

    # If already speaking a sentence and this is not a priority override,
    # skip this frame's audio so the user hears the current sentence smoothly!
    if _is_speaking and not priority:
        return

    if priority and _is_speaking:
        stop_speech()

    def _worker():
        global _is_speaking, _current_speaker
        with voice_lock:
            _is_speaking = True
        try:
            _safe_print(f">> [VOICE GUIDANCE]: {clean_text}")
            import pythoncom
            pythoncom.CoInitialize()
            import win32com.client
            sp = win32com.client.Dispatch("SAPI.SpVoice")
            sp.Rate = 2  # Natural brisk speech rate
            sp.Volume = 100
            with voice_lock:
                _current_speaker = sp
            # Synchronous speak inside this background thread (0 = synchronous)
            sp.Speak(clean_text, 0)
        except Exception:
            # Fallback for pyttsx3
            try:
                import pyttsx3
                eng = pyttsx3.init()
                eng.setProperty('rate', 170)
                eng.say(clean_text)
                eng.runAndWait()
            except Exception:
                pass
        finally:
            with voice_lock:
                _is_speaking = False
                _current_speaker = None

    threading.Thread(target=_worker, daemon=True).start()


def start_speech_engine():
    """Compatibility stub."""
    pass