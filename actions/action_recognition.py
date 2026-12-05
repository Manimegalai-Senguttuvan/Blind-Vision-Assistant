def detect_action(landmarks):

    nose = landmarks[0]

    left_wrist = landmarks[15]
    right_wrist = landmarks[16]

    if (
        left_wrist.y < nose.y and
        right_wrist.y < nose.y
    ):
        return "Hands Raised"

    return "Standing"