import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

BASE = r"C:\Users\Raman\Downloads\archive (4)\DATASET\TRAIN\warrior2"

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True)

def angle(a,b,c):
    a,b,c = np.array(a),np.array(b),np.array(c)
    ba = a-b
    bc = c-b
    return np.degrees(np.arccos(np.dot(ba,bc)/(np.linalg.norm(ba)*np.linalg.norm(bc))))

data = []

for img_name in os.listdir(BASE):
    path = os.path.join(BASE, img_name)
    img = cv2.imread(path)
    if img is None:
        continue

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)
    if not res.pose_landmarks:
        continue

    lm = res.pose_landmarks.landmark

    shoulder = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x, lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
    elbow = [lm[mp_pose.PoseLandmark.LEFT_ELBOW].x, lm[mp_pose.PoseLandmark.LEFT_ELBOW].y]
    wrist = [lm[mp_pose.PoseLandmark.LEFT_WRIST].x, lm[mp_pose.PoseLandmark.LEFT_WRIST].y]

    hip = [lm[mp_pose.PoseLandmark.LEFT_HIP].x, lm[mp_pose.PoseLandmark.LEFT_HIP].y]
    knee = [lm[mp_pose.PoseLandmark.LEFT_KNEE].x, lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
    ankle = [lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]

    arm_angle = angle(shoulder, elbow, wrist)
    knee_angle = angle(hip, knee, ankle)
    torso = angle(shoulder, hip, knee)

    # Auto label
    if arm_angle < 150:
        label = 1  # Arms not straight
    elif knee_angle > 160:
        label = 2  # Knee not bent
    elif torso < 160:
        label = 3  # Leaning
    else:
        label = 0  # Perfect

    data.append([arm_angle, knee_angle, torso, label])

df = pd.DataFrame(data, columns=["arm","knee","torso","label"])
df.to_csv("warrior_dataset.csv", index=False)
print("Saved warrior_dataset.csv with", len(df), "rows")
