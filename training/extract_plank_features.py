import os
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

# Path to your Plank images
BASE = r"C:\Users\Raman\Downloads\archive (4)\DATASET\TRAIN\plank"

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

    shoulder = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
                lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
    hip = [lm[mp_pose.PoseLandmark.LEFT_HIP].x,
           lm[mp_pose.PoseLandmark.LEFT_HIP].y]
    knee = [lm[mp_pose.PoseLandmark.LEFT_KNEE].x,
            lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
    ankle = [lm[mp_pose.PoseLandmark.LEFT_ANKLE].x,
             lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]
    nose = [lm[mp_pose.PoseLandmark.NOSE].x,
            lm[mp_pose.PoseLandmark.NOSE].y]

    back_angle = angle(shoulder, hip, knee)
    hip_angle = angle(shoulder, hip, knee)
    knee_angle = angle(hip, knee, ankle)
    neck_angle = angle(nose, shoulder, hip)
    hip_height = hip[1]

    # Auto-label
    if back_angle < 150:
        label = 3  # Back bent
    elif hip_height > 0.6:
        label = 1  # Hips too low
    elif hip_height < 0.3:
        label = 2  # Hips too high
    elif neck_angle < 150:
        label = 4  # Head not aligned
    else:
        label = 0  # Perfect plank

    data.append([back_angle, hip_angle, knee_angle, neck_angle, hip_height, label])

df = pd.DataFrame(data, columns=["back","hip","knee","neck","hip_height","label"])
df.to_csv("plank_dataset.csv", index=False)
print("Saved plank_dataset.csv with", len(df), "rows")
