import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pyttsx3
import time

# Load trained AI model
model = tf.keras.models.load_model("plank_model.h5")

# Text to speech
engine = pyttsx3.init()
engine.setProperty("rate", 160)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

def angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    return np.degrees(np.arccos(np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))))

labels = {
    0: "Perfect plank",
    1: "Raise your hips",
    2: "Lower your hips",
    3: "Keep your back straight",
    4: "Align your head"
}

last_feedback = ""
last_spoken = 0

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = pose.process(rgb)

    if res.pose_landmarks:
        lm = res.pose_landmarks.landmark
        mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        shoulder = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x, lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
        hip = [lm[mp_pose.PoseLandmark.LEFT_HIP].x, lm[mp_pose.PoseLandmark.LEFT_HIP].y]
        knee = [lm[mp_pose.PoseLandmark.LEFT_KNEE].x, lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
        ankle = [lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]
        nose = [lm[mp_pose.PoseLandmark.NOSE].x, lm[mp_pose.PoseLandmark.NOSE].y]

        back = angle(shoulder, hip, knee)
        hip_angle = angle(shoulder, hip, knee)
        knee_angle = angle(hip, knee, ankle)
        neck = angle(nose, shoulder, hip)
        hip_height = hip[1]

        X = np.array([[back, hip_angle, knee_angle, neck, hip_height]])
        pred = model.predict(X, verbose=0)
        cls = np.argmax(pred)
        feedback = labels[cls]

        cv2.putText(frame, feedback, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

        # Speak feedback every 3 seconds only if changed
        if feedback != last_feedback and time.time() - last_spoken > 3:
            engine.stop()
            engine.say(feedback)
            engine.runAndWait()
            last_feedback = feedback
            last_spoken = time.time()

    cv2.imshow("AI Plank Coach", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
