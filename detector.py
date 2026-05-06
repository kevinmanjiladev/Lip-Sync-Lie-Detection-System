import cv2
import mediapipe as mp

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=True)

def get_lip_openness(frame):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if not result.multi_face_landmarks:
        return None  # None = no face, excluded from average

    lm = result.multi_face_landmarks[0].landmark

    upper_lip = (lm[13].y + lm[312].y + lm[311].y + lm[310].y) / 4
    lower_lip = (lm[14].y + lm[82].y  + lm[81].y  + lm[80].y)  / 4

    raw = abs(lower_lip - upper_lip)

    # Calibrated to YOUR values:
    # closed = ~0.0001 to 0.001, speaking = 0.007 to 0.019
    closed_val = 0.001
    open_val   = 0.018

    openness = (raw - closed_val) / (open_val - closed_val)
    return max(0.0, min(openness, 1.0))