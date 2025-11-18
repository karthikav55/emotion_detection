import cv2
from deepface import DeepFace
import pyttsx3
import mediapipe as mp

# Load video from webcam
cap = cv2.VideoCapture(0)

# Setup MediaPipe FaceMesh for landmarks
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False,
                                  max_num_faces=1,
                                  refine_landmarks=True,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)

CLUSTER_RADIUS = 1   # reduced density (3x3 cluster)

while True:
    key, img = cap.read()
    if not key:
        break

    # ---------- FACE LANDMARKS (RED + LESS DENSE) ----------
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results_lm = face_mesh.process(rgb)

    if results_lm.multi_face_landmarks:
        h, w, _ = img.shape
        lm0 = results_lm.multi_face_landmarks[0]
        for lm in lm0.landmark:
            x = int(lm.x * w)
            y = int(lm.y * h)
            # draw less dense red cluster (3x3)
            for dx in range(-CLUSTER_RADIUS, CLUSTER_RADIUS + 1):
                for dy in range(-CLUSTER_RADIUS, CLUSTER_RADIUS + 1):
                    cx = x + dx
                    cy = y + dy
                    if 0 <= cx < w and 0 <= cy < h:
                        cv2.circle(img, (cx, cy), 1, (0, 0, 255), -1)

    # Analyze emotion
    results = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)

    # Display emotion on frame
    emotion = results[0]['dominant_emotion']
    cv2.putText(img, f'Emotion: {emotion}', (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 0, 0), 2)
    pyttsx3.speak(emotion)

    cv2.imshow("Emotion Recognition", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
face_mesh.close()
