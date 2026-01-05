import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

BASE = r"C:\Users\Raman\Downloads\archive (4)\DATASET\TRAIN\tree"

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

    hip = [lm[mp_pose.PoseLandmark.LEFT_HIP].x, lm[mp_pose.PoseLandmark.LEFT_HIP].y]
    knee = [lm[mp_pose.PoseLandmark.LEFT_KNEE].x, lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
    ankle = [lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]
    shoulder = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x, lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
    wrist = [lm[mp_pose.PoseLandmark.LEFT_WRIST].x, lm[mp_pose.PoseLandmark.LEFT_WRIST].y]

    knee_angle = angle(hip, knee, ankle)
    hip_height = hip[1]
    arm_height = wrist[1]
    torso_tilt = angle(shoulder, hip, knee)

    # Auto-label
    if knee_angle > 160:
        label = 1   # Knee too low
    elif abs(hip[0] - shoulder[0]) > 0.1:
        label = 2   # Hip misaligned
    elif torso_tilt < 160:
        label = 3   # Leaning
    elif arm_height > shoulder[1]:
        label = 4   # Arms not raised
    else:
        label = 0   # Perfect

    data.append([knee_angle, hip_height, arm_height, torso_tilt, label])

df = pd.DataFrame(data, columns=["knee","hip_height","arm_height","torso","label"])
df.to_csv("tree_dataset.csv", index=False)
print("Saved tree_dataset.csv with", len(df), "rows")
