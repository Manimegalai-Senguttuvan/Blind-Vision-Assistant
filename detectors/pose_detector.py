import mediapipe as mp

mp_pose = mp.solutions.pose

pose = mp_pose.Pose()

def detect_pose(rgb_frame):
    return pose.process(rgb_frame)