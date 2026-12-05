"""
Active Scene State Tracker for Blind Vision Assistant
------------------------------------------------------
Provides real-time, concurrent vision guidance for blind users:
1. Announces NEW objects, people, and human actions IMMEDIATELY.
2. SUPPRESSES REPETITION: Does not repeat the same sentence every millisecond.
3. PERIODIC REASSURANCE: Reminds gently after 4-5 seconds if obstacles remain.
4. ACTION & HAZARD UPDATES: Speaks instantly if someone starts drinking, uses a phone,
   or moves into a close danger zone.
"""

import time
from action_detector import detect_human_actions_and_guidance, HAZARD_CLASSES


class ActiveSceneTracker:
    def __init__(self):
        # State tracking: {item_name: {'position': pos, 'action': act, 'distance': dist, 'last_seen': time}}
        self.active_entities = {}
        self.last_announced_speech = ""
        self.last_speech_time = 0
        self.was_scene_empty = True
        self.last_reminder_time = 0

    def process_frame(self, objects, frame_width=640):
        """
        Processes current frame objects and returns:
        - speech_text: Text to speak aloud (None if nothing needs to be spoken)
        - is_priority: True if emergency warning
        """
        current_time = time.time()

        # Handle completely empty scene
        if not objects:
            if not self.was_scene_empty:
                self.was_scene_empty = True
                self.active_entities.clear()
                self.last_announced_speech = ""
                self.last_speech_time = current_time
                return "The path ahead is now completely clear.", False
            return None, False

        self.was_scene_empty = False

        # Run action detection and spatial analysis
        descriptions, emergency_warnings, safe_path_advice = detect_human_actions_and_guidance(objects, frame_width)

        # 1. EMERGENCY HAZARD OVERRIDE (Immediate Priority)
        if emergency_warnings:
            hazard_text = " ".join(emergency_warnings)
            # Only trigger priority voice if the hazard text changed or at least 4.5 seconds passed
            if hazard_text != self.last_announced_speech or (current_time - self.last_speech_time > 4.5):
                self.last_announced_speech = hazard_text
                self.last_speech_time = current_time
                return hazard_text, True

        # Build current frame signatures
        current_frame_entities = {}
        for desc in descriptions:
            words = desc.split()
            if not words:
                continue

            # Identify entity name
            if words[0].lower() == "a" and len(words) > 1:
                name = words[1].lower()
            else:
                name = words[0].lower()

            # Identify position zone
            if "10 o'clock" in desc or "left" in desc:
                pos = "left"
            elif "2 o'clock" in desc or "right" in desc:
                pos = "right"
            else:
                pos = "center"

            # Identify human action
            action = "none"
            for act_keyword in ["drinking", "drink", "phone", "laptop", "reading", "umbrella", "backpack", "sitting"]:
                if act_keyword in desc:
                    action = act_keyword
                    break

            # Identify distance level
            if "1 step" in desc:
                dist = "very near"
            elif "2 to 3 steps" in desc:
                dist = "near"
            else:
                dist = "far"

            key = (name, pos)
            current_frame_entities[key] = {
                'desc': desc,
                'action': action,
                'distance': dist,
                'last_seen': current_time
            }

        # Check for NEW entities or CHANGED actions
        new_items = []
        changed_items = []

        for key, info in current_frame_entities.items():
            prev_info = self.active_entities.get(key)
            if prev_info is None:
                new_items.append(info['desc'])
            else:
                # Check if human action started or changed (e.g. from standing to drinking water)
                if info['action'] != 'none' and info['action'] != prev_info.get('action'):
                    changed_items.append(info['desc'])
                # Check if distance shifted significantly closer
                elif info['distance'] == 'very near' and prev_info.get('distance') != 'very near':
                    changed_items.append(info['desc'])

        # Update active entities dictionary
        self.active_entities = current_frame_entities

        time_since_speech = current_time - self.last_speech_time

        # CASE 1: Brand New Objects or Persons Detected -> SPEAK IMMEDIATELY!
        if new_items:
            self.last_speech_time = current_time
            self.last_reminder_time = current_time

            if len(new_items) == 1:
                speech_text = f"I see {new_items[0]}. {safe_path_advice}"
            elif len(new_items) == 2:
                speech_text = f"I see {new_items[0]}, and {new_items[1]}. {safe_path_advice}"
            else:
                speech_text = f"I see {', '.join(new_items[:3])}. {safe_path_advice}"

            self.last_announced_speech = speech_text
            return speech_text, False

        # CASE 2: Action or Movement Changed -> SPEAK IMMEDIATELY!
        if changed_items:
            self.last_speech_time = current_time
            self.last_reminder_time = current_time
            speech_text = f"Update: {changed_items[0]}."
            self.last_announced_speech = speech_text
            return speech_text, False

        # CASE 3: Same Objects Remain in Scene (Continuous Concurrent Voice Guidance)
        # Re-guides every 1.8s so the blind person receives unbroken, live direction
        if time_since_speech > 1.8:
            self.last_speech_time = current_time
            self.last_reminder_time = current_time

            primary_item = descriptions[0] if descriptions else "objects"
            speech_text = f"{primary_item}. {safe_path_advice}"
            self.last_announced_speech = speech_text
            return speech_text, False

        # CASE 4: Within 1.8s and scene is unchanged -> SILENT (prevents stuttering)
        return None, False

