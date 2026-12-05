"""
Action & Safety Guidance Module for Blind Vision Assistant
-----------------------------------------------------------
Analyzes object bounding boxes, spatial zones, distances, and human actions
to provide safe, precise, and actionable navigation guidance for blind users.
"""

ACTION_MAPPINGS = {
    "bottle": "drinking water",
    "cup": "holding a drink",
    "cell phone": "using a phone",
    "laptop": "working on a laptop",
    "keyboard": "typing on a keyboard",
    "book": "reading a book",
    "backpack": "carrying a backpack",
    "handbag": "carrying a handbag",
    "suitcase": "with a luggage",
    "umbrella": "holding an umbrella",
    "chair": "sitting on a chair",
    "couch": "sitting on a sofa",
    "bench": "sitting on a bench",
    "bicycle": "riding a bicycle",
    "motorcycle": "riding a motorcycle",
    "sports ball": "playing with a ball",
    "apple": "eating an apple",
    "sandwich": "eating a sandwich",
    "banana": "eating a banana",
    "scissors": "holding scissors",
}

HAZARD_CLASSES = {
    "car", "truck", "bus", "motorcycle", "bicycle", 
    "person", "chair", "bench", "potted plant"
}


def box_overlap(box1, box2):
    """
    Computes Intersection area over Box2 (object) area to check if object is held/near person.
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    inter_width = max(0, xi2 - xi1)
    inter_height = max(0, yi2 - yi1)
    inter_area = inter_width * inter_height

    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    if box2_area == 0:
        return 0.0

    return inter_area / box2_area


def analyze_safe_path(objects, frame_width):
    """
    Evaluates Left (0-33%), Center (33-66%), and Right (66-100%) sectors of the frame
    to find the safest walking direction for a blind user.
    """
    left_blocked = False
    center_blocked = False
    right_blocked = False

    for obj in objects:
        if obj["name"] in HAZARD_CLASSES:
            x1, y1, x2, y2 = obj["box"]
            area = (x2 - x1) * (y2 - y1)
            center_x = (x1 + x2) // 2

            # Consider object a path obstacle if it is close or large
            if area > 40000:
                if center_x < frame_width / 3:
                    left_blocked = True
                elif center_x < 2 * frame_width / 3:
                    center_blocked = True
                else:
                    right_blocked = True

    if not center_blocked:
        return "Path directly ahead is clear. Safe to walk forward."
    elif not left_blocked:
        return "Obstacle ahead. Safe walking path available on your left."
    elif not right_blocked:
        return "Obstacle ahead. Safe walking path available on your right."
    else:
        return "Caution. Path is blocked on all sides. Please stop and proceed carefully."


def detect_human_actions_and_guidance(objects, frame_width):
    """
    Generates detailed, safe, and precise directional guidance for blind users.
    Returns: (descriptions, emergency_warnings, safe_path_recommendation)
    """
    persons = [obj for obj in objects if obj["name"] == "person"]
    items = [obj for obj in objects if obj["name"] != "person"]

    descriptions = []
    emergency_warnings = []
    used_item_indices = set()

    for p in persons:
        px1, py1, px2, py2 = p["box"]
        p_center_x = (px1 + px2) // 2
        p_area = (px2 - px1) * (py2 - py1)

        # Clock-face spatial orientation
        if p_center_x < frame_width / 3:
            position = "at your 10 o'clock on the left"
        elif p_center_x < 2 * frame_width / 3:
            position = "directly at 12 o'clock in front of you"
        else:
            position = "at your 2 o'clock on the right"

        # Step-based distance estimation
        if p_area > 120000:
            distance = "1 step away (very near)"
            emergency_warnings.append(f"Emergency Warning! Person 1 step away {position}.")
        elif p_area > 60000:
            distance = "2 to 3 steps away (near)"
        else:
            distance = "further away"

        # Check for interacting objects (e.g. drinking water, using phone)
        associated_actions = []

        for idx, item in enumerate(items):
            if idx in used_item_indices:
                continue

            overlap_ratio = box_overlap(p["box"], item["box"])
            if overlap_ratio > 0.25 or (px1 <= item["box"][0] <= px2 and py1 <= item["box"][1] <= py2):
                item_name = item["name"]
                action_phrase = ACTION_MAPPINGS.get(item_name, f"holding a {item_name}")
                associated_actions.append(action_phrase)
                used_item_indices.add(idx)

        if associated_actions:
            actions_str = " and ".join(associated_actions)
            desc = f"A person {actions_str}, {distance} {position}"
        else:
            desc = f"A person {distance} {position}"

        descriptions.append(desc)

    # Process remaining standalone objects
    for idx, item in enumerate(items):
        if idx not in used_item_indices:
            ix1, iy1, ix2, iy2 = item["box"]
            i_center_x = (ix1 + ix2) // 2
            i_area = (ix2 - ix1) * (iy2 - iy1)
            name = item["name"]

            if i_center_x < frame_width / 3:
                pos = "at your 10 o'clock on the left"
            elif i_center_x < 2 * frame_width / 3:
                pos = "directly at 12 o'clock in front of you"
            else:
                pos = "at your 2 o'clock on the right"

            if i_area > 120000:
                dist = "1 step away (very near)"
                if name in HAZARD_CLASSES:
                    emergency_warnings.append(f"Hazard Warning! {name.capitalize()} 1 step away {pos}. Stop!")
            elif i_area > 60000:
                dist = "2 to 3 steps away (near)"
                if name in HAZARD_CLASSES and "12 o'clock" in pos:
                    emergency_warnings.append(f"Caution! {name.capitalize()} ahead {pos}.")
            else:
                dist = "further away"

            descriptions.append(f"{name.capitalize()} {dist} {pos}")

    safe_path_advice = analyze_safe_path(objects, frame_width)

    return descriptions, emergency_warnings, safe_path_advice


def generate_current_view_narration(objects, frame_width):
    """
    Produces a natural spoken sentence describing the complete current view for the blind user.
    """
    if not objects:
        return "In your current view, the scene is completely clear. No obstacles, objects, or persons detected."

    descriptions, emergency_warnings, safe_path_advice = detect_human_actions_and_guidance(objects, frame_width)

    narration_parts = []
    if emergency_warnings:
        narration_parts.append("Caution: " + " ".join(emergency_warnings))

    if descriptions:
        if len(descriptions) == 1:
            items_str = descriptions[0]
        elif len(descriptions) == 2:
            items_str = f"{descriptions[0]}, and {descriptions[1]}"
        else:
            items_str = ", ".join(descriptions[:3])
        narration_parts.append(f"In your current view, there is {items_str}")

    if safe_path_advice:
        narration_parts.append(safe_path_advice)

    return ". ".join(narration_parts)

