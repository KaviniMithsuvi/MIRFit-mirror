import cv2
import mediapipe as mp
import math

# ---------- THRESHOLDS ----------
SMALL_MAX_PIXELS = 150
MEDIUM_MAX_PIXELS = 180

def get_tshirt_size(shoulder_width_pixels):
    if shoulder_width_pixels < SMALL_MAX_PIXELS:
        return "Size: S"
    elif shoulder_width_pixels < MEDIUM_MAX_PIXELS:
        return "Size: M"
    else:
        return "Size: L"

# ---------- MediaPipe Pose ----------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ---------- Webcam ----------
cap = cv2.VideoCapture(0)

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process frame
    results = pose.process(rgb)

    if results.pose_landmarks:

        h, w, _ = frame.shape

        landmarks = results.pose_landmarks.landmark

        left = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]

        x1 = int(left.x * w)
        y1 = int(left.y * h)

        x2 = int(right.x * w)
        y2 = int(right.y * h)

        shoulder_width = math.hypot(x2 - x1, y2 - y1)

        size_text = get_tshirt_size(shoulder_width)

        # Draw shoulders
        cv2.line(frame, (x1, y1), (x2, y2), (0,255,0), 3)
        cv2.circle(frame, (x1, y1), 8, (255,0,0), -1)
        cv2.circle(frame, (x2, y2), 8, (255,0,0), -1)

        # Draw full pose (optional)
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        cv2.putText(frame,
                    size_text,
                    (50,100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0,255,255),
                    3)

        cv2.putText(frame,
                    "Width: {} px".format(int(shoulder_width)),
                    (50,150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255,255,255),
                    2)

    cv2.imshow("Smart Mirror - T-Shirt Sizing", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
pose.close()
cv2.destroyAllWindows()