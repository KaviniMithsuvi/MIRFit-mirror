import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import time

# --- THRESHOLDS ---
SMALL_MAX_PIXELS = 150
MEDIUM_MAX_PIXELS = 180

def get_tshirt_size(shoulder_width_pixels):
    if shoulder_width_pixels < SMALL_MAX_PIXELS:
        return "Size: S"
    elif shoulder_width_pixels < MEDIUM_MAX_PIXELS:
        return "Size: M"
    else:
        return "Size: L"

# 1. Setup the new MediaPipe Tasks API Model
# Note: This requires the 'pose_landmarker_lite.task' file in the same folder!
base_options = python.BaseOptions(model_asset_path='pose_landmarker_lite.task')
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO # Video mode is best for webcams
)

# 2. Create the landmarker and open the webcam
with vision.PoseLandmarker.create_from_options(options) as landmarker:
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Flip horizontally for a mirror effect
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # The new API requires a specific MediaPipe Image object and a timestamp
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_timestamp_ms = int(time.time() * 1000)

        # Process the frame
        result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

        # Check if any poses were detected
        if result.pose_landmarks:
            # Get the landmarks for the first person detected
            landmarks = result.pose_landmarks[0]
            
            # Landmark 11 is Left Shoulder, 12 is Right Shoulder
            l_shoulder = landmarks[11]
            r_shoulder = landmarks[12]

            # Convert normalized coordinates back to pixel coordinates
            h, w, _ = frame.shape
            x1, y1 = int(l_shoulder.x * w), int(l_shoulder.y * h)
            x2, y2 = int(r_shoulder.x * w), int(r_shoulder.y * h)

            # Calculate distance
            shoulder_width = math.hypot(x2 - x1, y2 - y1)
            size_text = get_tshirt_size(shoulder_width)

            # --- VISUALS ---
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.circle(frame, (x1, y1), 8, (255, 0, 0), -1)
            cv2.circle(frame, (x2, y2), 8, (255, 0, 0), -1)
            
            cv2.putText(frame, size_text, (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 
                        2, (0, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(frame, f"Width: {int(shoulder_width)}px", (50, 150), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow('Smart Mirror - T-Shirt Sizing', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()