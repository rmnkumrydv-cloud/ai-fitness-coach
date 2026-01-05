import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()
mp_draw = mp.solutions.drawing_utils

def angle(a,b,c):
    a,b,c = np.array(a),np.array(b),np.array(c)
    ba = a-b
    bc = c-b
    return np.degrees(np.arccos(np.dot(ba,bc)/(np.linalg.norm(ba)*np.linalg.norm(bc))))

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(rgb)

    if result.pose_landmarks:
        lm = result.pose_landmarks.landmark
        mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        shoulder = [lm[mp_pose.PoseLandmark.LEFT_SHOULDER].x,
                    lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y]
        hip = [lm[mp_pose.PoseLandmark.LEFT_HIP].x,
               lm[mp_pose.PoseLandmark.LEFT_HIP].y]
        knee = [lm[mp_pose.PoseLandmark.LEFT_KNEE].x,
                lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
        ankle = [lm[mp_pose.PoseLandmark.LEFT_ANKLE].x,
                 lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]

        knee_angle = angle(hip,knee,ankle)
        hip_angle = angle(shoulder,hip,knee)

        cv2.putText(frame,f"Knee:{int(knee_angle)}",(20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.putText(frame,f"Hip:{int(hip_angle)}",(20,80),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)

    cv2.imshow("AI Fitness Camera",frame)
    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()
