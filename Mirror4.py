import cv2
import mediapipe as mp
import math
from collections import deque

# ============================================================
# T-SHIRT SIZE THRESHOLDS
# ============================================================

SMALL_MAX_PIXELS = 150
MEDIUM_MAX_PIXELS = 180


def get_tshirt_size(shoulder_width_pixels):
    if shoulder_width_pixels < SMALL_MAX_PIXELS:
        return "Size: S"
    elif shoulder_width_pixels < MEDIUM_MAX_PIXELS:
        return "Size: M"
    else:
        return "Size: L"


# ============================================================
# POSTURE / POSITION THRESHOLDS
# ============================================================

MIN_VISIBILITY = 0.70

MAX_SHOULDER_TILT = 0.08

MAX_SHOULDER_DEPTH_DIFF = 0.15

MEASUREMENT_FRAMES = 30


# ============================================================
# MEDIAPIPE POSE
# ============================================================

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

# Create camera window
window_name = "Smart Mirror - T-Shirt Sizing"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

# Make the window fullscreen
cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# Store valid shoulder-width measurements
measurements = deque(maxlen=MEASUREMENT_FRAMES)

final_size = None


# ============================================================
# MAIN LOOP
# ============================================================

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        print("Camera frame could not be read.")
        break

    # Mirror effect
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    # --------------------------------------------------------
    # Convert BGR → RGB
    # --------------------------------------------------------

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # --------------------------------------------------------
    # MediaPipe Pose Processing
    # --------------------------------------------------------

    results = pose.process(rgb)

    status_text = "Detecting person..."

    if results.pose_landmarks:

        landmarks = results.pose_landmarks.landmark

        # ----------------------------------------------------
        # Get shoulder landmarks
        # ----------------------------------------------------

        left = landmarks[
            mp_pose.PoseLandmark.LEFT_SHOULDER
        ]

        right = landmarks[
            mp_pose.PoseLandmark.RIGHT_SHOULDER
        ]

        # ----------------------------------------------------
        # CHECK 1: SHOULDER VISIBILITY
        # ----------------------------------------------------

        shoulders_visible = (
            left.visibility >= MIN_VISIBILITY and
            right.visibility >= MIN_VISIBILITY
        )

        # ----------------------------------------------------
        # CHECK 2: SHOULDER ALIGNMENT
        # ----------------------------------------------------

        shoulder_tilt = abs(left.y - right.y)

        shoulders_level = (
            shoulder_tilt <= MAX_SHOULDER_TILT
        )

        # ----------------------------------------------------
        # CHECK 3: BODY ORIENTATION
        # ----------------------------------------------------

        shoulder_depth_difference = abs(
            left.z - right.z
        )

        facing_camera = (
            shoulder_depth_difference
            <= MAX_SHOULDER_DEPTH_DIFF
        )

        # ----------------------------------------------------
        # Convert normalized coordinates to pixels
        # ----------------------------------------------------

        x1 = int(left.x * w)
        y1 = int(left.y * h)

        x2 = int(right.x * w)
        y2 = int(right.y * h)

        # ----------------------------------------------------
        # Calculate shoulder width
        # ----------------------------------------------------

        shoulder_width = math.hypot(
            x2 - x1,
            y2 - y1
        )

        # ----------------------------------------------------
        # CHECK WHETHER POSTURE IS VALID
        # ----------------------------------------------------

        if not shoulders_visible:

            status_text = (
                "Please face the mirror clearly."
            )

            measurements.clear()

        elif not shoulders_level:

            status_text = (
                "Please stand straight."
            )

            measurements.clear()

        elif not facing_camera:

            status_text = (
                "Please face the mirror directly."
            )

            measurements.clear()

        else:

            # ------------------------------------------------
            # VALID FRAME
            # ------------------------------------------------

            status_text = (
                "Good position - measuring..."
            )

            measurements.append(
                shoulder_width
            )

            # ------------------------------------------------
            # Draw shoulder line
            # ------------------------------------------------

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

            cv2.circle(
                frame,
                (x1, y1),
                8,
                (255, 0, 0),
                -1
            )

            cv2.circle(
                frame,
                (x2, y2),
                8,
                (255, 0, 0),
                -1
            )

            # ------------------------------------------------
            # Collect enough measurements
            # ------------------------------------------------

            if len(measurements) == MEASUREMENT_FRAMES:

                average_width = (
                    sum(measurements)
                    / len(measurements)
                )

                final_size = get_tshirt_size(
                    average_width
                )

                status_text = (
                    "Measurement complete"
                )

                # Average measurement
                cv2.putText(
                    frame,
                    "Average Width: {:.1f} px".format(
                        average_width
                    ),
                    (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

                # Final size
                cv2.putText(
                    frame,
                    final_size,
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0, 255, 255),
                    3
                )

            else:

                # Measurement progress
                cv2.putText(
                    frame,
                    "Measurements: {}/{}".format(
                        len(measurements),
                        MEASUREMENT_FRAMES
                    ),
                    (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )

        # ----------------------------------------------------
        # Draw full MediaPipe pose
        # ----------------------------------------------------

        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

    # ========================================================
    # DISPLAY STATUS
    # ========================================================

    cv2.putText(
        frame,
        status_text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    # ========================================================
    # DISPLAY FULLSCREEN CAMERA
    # ========================================================

    cv2.imshow(
        window_name,
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ============================================================
# CLEAN UP
# ============================================================

cap.release()
pose.close()
cv2.destroyAllWindows()