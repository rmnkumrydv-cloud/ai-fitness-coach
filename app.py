import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time
import tempfile
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av
from voice import speak

# Load models
plank_model   = tf.keras.models.load_model("models/plank_model.h5")
tree_model    = tf.keras.models.load_model("models/tree_model.h5")
warrior_model = tf.keras.models.load_model("models/warrior_model.h5")
goddess_model = tf.keras.models.load_model("models/goddess_model.h5")
downdog_model = tf.keras.models.load_model("models/downdog_model.h5")

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

st.title("AI Fitness Coach 🧠💪")
exercise = st.selectbox("Select Exercise", ["Plank", "Tree Pose", "Warrior2", "Goddess", "DownDog"])
mode = st.radio("Choose Input", ["Live Camera", "Upload Image", "Upload Video"])

def angle(a,b,c):
    a,b,c = np.array(a),np.array(b),np.array(c)
    ba = a-b
    bc = c-b
    return np.degrees(np.arccos(np.dot(ba,bc)/(np.linalg.norm(ba)*np.linalg.norm(bc))))

# ---------------- LIVE CAMERA ------------------
class VideoProcessor(VideoProcessorBase):
    last_spoken = 0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            mp_draw.draw_landmarks(img, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            shoulder=[lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x,lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
            elbow=[lm[mp_pose.PoseLandmark.LEFT_ELBOW].x,lm[mp_pose.PoseLandmark.LEFT_ELBOW].y]
            wrist=[lm[mp_pose.PoseLandmark.LEFT_WRIST].x,lm[mp_pose.PoseLandmark.LEFT_WRIST].y]
            hip=[lm[mp_pose.PoseLandmark.LEFT_HIP].x,lm[mp_pose.PoseLandmark.LEFT_HIP].y]
            knee=[lm[mp_pose.PoseLandmark.LEFT_KNEE].x,lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
            ankle=[lm[mp_pose.PoseLandmark.LEFT_ANKLE].x,lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]
            nose=[lm[mp_pose.PoseLandmark.NOSE].x,lm[mp_pose.PoseLandmark.NOSE].y]

            if exercise == "Plank":
                back = angle(shoulder, hip, knee)
                knee_angle = angle(hip, knee, ankle)
                neck = angle(nose, shoulder, hip)
                hip_height = hip[1]
                X = np.array([[back, back, knee_angle, neck, hip_height]])
                pred = plank_model.predict(X, verbose=0)
                labels = {0:"Perfect plank",1:"Raise hips",2:"Lower hips",3:"Straighten back",4:"Align head"}

            elif exercise == "Tree Pose":
                knee_angle = angle(hip, knee, ankle)
                hip_height = hip[1]
                arm_height = wrist[1]
                torso = angle(shoulder, hip, knee)
                X = np.array([[knee_angle, hip_height, arm_height, torso]])
                pred = tree_model.predict(X, verbose=0)
                labels = {0:"Perfect tree",1:"Lift knee",2:"Align hips",3:"Stand straighter",4:"Raise arms"}

            elif exercise == "Warrior2":
                arm = angle(shoulder, elbow, wrist)
                knee_angle = angle(hip, knee, ankle)
                torso = angle(shoulder, hip, knee)
                X = np.array([[arm, knee_angle, torso]])
                pred = warrior_model.predict(X, verbose=0)
                labels = {0:"Perfect warrior",1:"Straighten arms",2:"Bend knee",3:"Stand straighter"}

            elif exercise == "Goddess":
                knee_angle = angle(hip, knee, ankle)
                arm_height = wrist[1]
                torso = angle(shoulder, hip, knee)
                X = np.array([[knee_angle, arm_height, torso]])
                pred = goddess_model.predict(X, verbose=0)
                labels = {0:"Perfect goddess",1:"Go lower",2:"Raise arms",3:"Stand straighter"}

            else:
                back = angle(shoulder, hip, knee)
                leg = angle(hip, knee, ankle)
                arm = wrist[1]
                X = np.array([[back, leg, arm]])
                pred = downdog_model.predict(X, verbose=0)
                labels = {0:"Perfect DownDog",1:"Straighten back",2:"Straighten legs",3:"Hands on ground"}

            cls = np.argmax(pred)
            feedback = labels[cls]
            cv2.putText(img, feedback, (20,40), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),3)

            if time.time() - self.last_spoken > 3:
                speak(feedback)
                self.last_spoken = time.time()

        return av.VideoFrame.from_ndarray(img, format="bgr24")

if mode == "Live Camera":
    webrtc_streamer(key="ai_fitness", video_processor_factory=VideoProcessor)
