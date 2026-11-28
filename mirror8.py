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

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# ============================================================
# BODY CONNECTIONS
# ============================================================

BODY_CONNECTIONS = [

    # Shoulder line
    (
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_SHOULDER
    ),

    # Left side of torso
    (
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.LEFT_HIP
    ),

    # Right side of torso
    (
        mp_pose.PoseLandmark.RIGHT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_HIP
    ),

    # Hip / lower torso line
    (
        mp_pose.PoseLandmark.LEFT_HIP,
        mp_pose.PoseLandmark.RIGHT_HIP
    ),

    # Left arm
    (
        mp_pose.PoseLandmark.LEFT_SHOULDER,
        mp_pose.PoseLandmark.LEFT_ELBOW
    ),

    (
        mp_pose.PoseLandmark.LEFT_ELBOW,
        mp_pose.PoseLandmark.LEFT_WRIST
    ),

    # Right arm
    (
        mp_pose.PoseLandmark.RIGHT_SHOULDER,
        mp_pose.PoseLandmark.RIGHT_ELBOW
    ),

    (
        mp_pose.PoseLandmark.RIGHT_ELBOW,
        mp_pose.PoseLandmark.RIGHT_WRIST
    )
]


# ============================================================
# BODY LANDMARK POINTS
# ============================================================

BODY_POINTS = [

    mp_pose.PoseLandmark.LEFT_SHOULDER,
    mp_pose.PoseLandmark.RIGHT_SHOULDER,

    mp_pose.PoseLandmark.LEFT_ELBOW,
    mp_pose.PoseLandmark.RIGHT_ELBOW,

    mp_pose.PoseLandmark.LEFT_WRIST,
    mp_pose.PoseLandmark.RIGHT_WRIST,

    mp_pose.PoseLandmark.LEFT_HIP,
    mp_pose.PoseLandmark.RIGHT_HIP
]


# ============================================================
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

window_name = "MIRFIT - T-Shirt Sizing"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)


# ============================================================
# MEASUREMENT STORAGE
# ============================================================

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

    # --------------------------------------------------------
    # Mirror effect
    # --------------------------------------------------------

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

        # ====================================================
        # GET BODY LANDMARKS
        # ====================================================

        left_shoulder = landmarks[
            mp_pose.PoseLandmark.LEFT_SHOULDER
        ]

        right_shoulder = landmarks[
            mp_pose.PoseLandmark.RIGHT_SHOULDER
        ]

        left_hip = landmarks[
            mp_pose.PoseLandmark.LEFT_HIP
        ]

        right_hip = landmarks[
            mp_pose.PoseLandmark.RIGHT_HIP
        ]

        left_elbow = landmarks[
            mp_pose.PoseLandmark.LEFT_ELBOW
        ]

        right_elbow = landmarks[
            mp_pose.PoseLandmark.RIGHT_ELBOW
        ]


        # ====================================================
        # CHECK 1: SHOULDER VISIBILITY
        # ====================================================

        shoulders_visible = (
            left_shoulder.visibility >= MIN_VISIBILITY and
            right_shoulder.visibility >= MIN_VISIBILITY
        )


        # ====================================================
        # CHECK 2: SHOULDER ALIGNMENT
        # ====================================================

        shoulder_tilt = abs(
            left_shoulder.y - right_shoulder.y
        )

        shoulders_level = (
            shoulder_tilt <= MAX_SHOULDER_TILT
        )


        # ====================================================
        # CHECK 3: BODY ORIENTATION
        # ====================================================

        shoulder_depth_difference = abs(
            left_shoulder.z - right_shoulder.z
        )

        facing_camera = (
            shoulder_depth_difference
            <= MAX_SHOULDER_DEPTH_DIFF
        )


        # ====================================================
        # CONVERT SHOULDER COORDINATES TO PIXELS
        # ====================================================

        x1 = int(left_shoulder.x * w)
        y1 = int(left_shoulder.y * h)

        x2 = int(right_shoulder.x * w)
        y2 = int(right_shoulder.y * h)


        # ====================================================
        # CALCULATE SHOULDER WIDTH IN PIXELS
        # ====================================================

        shoulder_width = math.hypot(
            x2 - x1,
            y2 - y1
        )


        # ====================================================
        # CHECK WHETHER POSTURE IS VALID
        # ====================================================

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


            # =================================================
            # CALCULATE SHOULDER WIDTH IN CM
            # USING MEDIAPIPE WORLD LANDMARKS
            # =================================================

            shoulder_width_cm = None

            if results.pose_world_landmarks:

                world_landmarks = (
                    results.pose_world_landmarks.landmark
                )

                world_left_shoulder = world_landmarks[
                    mp_pose.PoseLandmark.LEFT_SHOULDER
                ]

                world_right_shoulder = world_landmarks[
                    mp_pose.PoseLandmark.RIGHT_SHOULDER
                ]

                shoulder_width_m = math.sqrt(
                    (world_left_shoulder.x -
                     world_right_shoulder.x) ** 2 +

                    (world_left_shoulder.y -
                     world_right_shoulder.y) ** 2 +

                    (world_left_shoulder.z -
                     world_right_shoulder.z) ** 2
                )

                shoulder_width_cm = (
                    shoulder_width_m * 100
                )


            # =================================================
            # DRAW SELECTED BODY CONNECTIONS
            # =================================================

            for start, end in BODY_CONNECTIONS:

                start_point = landmarks[start]
                end_point = landmarks[end]

                start_x = int(start_point.x * w)
                start_y = int(start_point.y * h)

                end_x = int(end_point.x * w)
                end_y = int(end_point.y * h)

                cv2.line(
                    frame,
                    (start_x, start_y),
                    (end_x, end_y),
                    (0, 255, 0),
                    3
                )


            # =================================================
            # DRAW SELECTED LANDMARK POINTS
            # =================================================

            for point in BODY_POINTS:

                landmark = landmarks[point]

                point_x = int(landmark.x * w)
                point_y = int(landmark.y * h)

                cv2.circle(
                    frame,
                    (point_x, point_y),
                    6,
                    (255, 0, 0),
                    -1
                )


            # =================================================
            # DISPLAY SHOULDER WIDTH IN CM
            # =================================================

            if shoulder_width_cm is not None:

                cv2.putText(
                    frame,
                    "Shoulder Width: {:.1f} cm".format(
                        shoulder_width_cm
                    ),
                    (30, 200),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2
                )


            # =================================================
            # COLLECT ENOUGH MEASUREMENTS
            # =================================================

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


                # ------------------------------------------------
                # Average pixel measurement
                # ------------------------------------------------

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


                # ------------------------------------------------
                # Final size
                # ------------------------------------------------

                cv2.putText(
                    frame,
                    final_size,
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0, 255, 0),
                    3
                )

            else:

                # ------------------------------------------------
                # Measurement progress
                # ------------------------------------------------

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


    # ========================================================
    # DISPLAY STATUS
    # ========================================================

    cv2.putText(
        frame,
        status_text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )


    # ========================================================
    # DISPLAY FULLSCREEN CAMERA
    # ========================================================

    cv2.imshow(
        window_name,
        frame
    )


    # ========================================================
    # PRESS Q TO EXIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ============================================================
# CLEAN UP
# ============================================================

cap.release()

pose.close()

cv2.destroyAllWindows()