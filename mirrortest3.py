import cv2
import mediapipe as mp
import math
from collections import deque

# ---------- CALIBRATION CONSTANTS ----------
# Instead of hardcoded pixels, we use real-world centimeters (CM).
# Standard shoulder widths (biacromial diameter) thresholds:
SMALL_MAX_CM = 38.0
MEDIUM_MAX_CM = 42.0

def get_tshirt_size(shoulder_cm):
    if shoulder_cm < SMALL_MAX_CM:
        return "Size: S"
    elif shoulder_cm < MEDIUM_MAX_CM:
        return "Size: M"
    else:
        return "Size: L"

# ---------- SMOOTHING FILTER ----------
# Store the last 15 frames to calculate a moving average (stops screen flickering)
width_history = deque(maxlen=15)

# ---------- MediaPipe Pose ----------
mp_pose = mp.solutions.pose
# Optimizing performance: Removed mp_drawing to save Jetson CPU cycles

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,       # Lower complexity (0) is CRUCIAL for smooth frames on Jetson Nano
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ---------- Webcam ----------
cap = cv2.VideoCapture(0)

# Configure resolution explicitly to keep image matrix processing predictable
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Smart Mirror Pipeline Initialized. Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror effect for natural reflection look
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # Convert BGR to RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process frame
    results = pose.process(rgb)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark

        # Extract Keypoints
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        left_eye = landmarks[mp_pose.PoseLandmark.LEFT_EYE]
        right_eye = landmarks[mp_pose.PoseLandmark.RIGHT_EYE]

        # Convert to absolute pixel integers
        x1, y1 = int(left_shoulder.x * w), int(left_shoulder.y * h)
        x2, y2 = int(right_shoulder.x * w), int(right_shoulder.y * h)
        
        ex1, ey1 = int(left_eye.x * w), int(left_eye.y * h)
        ex2, ey2 = int(right_eye.x * w), int(right_eye.y * h)

        # 1. Calculate raw shoulder pixel distance
        shoulder_pixel_width = math.hypot(x2 - x1, y2 - y1)

        # 2. DEPTH COMPENSATION (The Smart Engineering Trick)
        # Calculate eye-to-eye pixel distance. As a user steps closer, eyes get wider at the exact 
        # same ratio as their shoulders. Average adult eye distance (interpupillary) is roughly 6.3 cm.
        eye_pixel_dist = math.hypot(ex2 - ex1, ey2 - ey1)
        
        if eye_pixel_dist > 0:
            # Calculate dynamic Pixels-per-CM ratio for the user's current distance
            px_per_cm = eye_pixel_dist / 6.3
            
            # Convert shoulder pixels to real world centimeters
            calculated_shoulder_cm = shoulder_pixel_width / px_per_cm
            
            # Append to smoothing filter
            width_history.append(calculated_shoulder_cm)
            smoothed_shoulder_cm = sum(width_history) / len(width_history)

            # Get size classification
            size_text = get_tshirt_size(smoothed_shoulder_cm)

            # ---------- DRAW UI GRAPHICS ----------
            # Draw shoulder tracking line (Clean minimalist aesthetic for smart mirrors)
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)
            cv2.circle(frame, (x1, y1), 5, (0, 255, 0), -1)
            cv2.circle(frame, (x2, y2), 5, (0, 255, 0), -1)

            # Pure high-contrast overlay text (designed to display cleanly behind two-way mirror glass)
            cv2.putText(frame, size_text, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
            cv2.putText(frame, "Est. Width: {:.1f} cm".format(smoothed_shoulder_cm), (40, 130), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Render Frame
    cv2.imshow("Smart Mirror UI Frame", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
pose.close()
cv2.destroyAllWindows()