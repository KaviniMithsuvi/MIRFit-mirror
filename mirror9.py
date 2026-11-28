import cv2
import mediapipe as mp
import math
from collections import deque
from statistics import median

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


# ============================================================
# MEASUREMENT STABILITY SETTINGS
# ============================================================

# Number of recent measurements used to check stability
STABILITY_WINDOW = 8

# Maximum difference allowed between the smallest
# and largest measurement in the stability window
STABILITY_TOLERANCE = 3.0

# Number of consecutive stable checks required
STABLE_CHECKS_REQUIRED = 3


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
# WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

window_name = "Smart Mirror - T-Shirt Sizing"

cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

cv2.setWindowProperty(
    window_name,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)


# ============================================================
# MEASUREMENT STORAGE
# ============================================================

measurements = deque(maxlen=STABILITY_WINDOW)

final_size = None
final_width = None

stable_check_count = 0
measurement_complete = False


# ============================================================
# MAIN LOOP
# ============================================================

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        print("Camera frame could not be read.")
        break

    # --------------------------------------------------------
    # MIRROR EFFECT
    # --------------------------------------------------------

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    # --------------------------------------------------------
    # MEDIAPIPE PROCESSING
    # --------------------------------------------------------

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = pose.process(rgb)

    status_text = "Detecting person..."


    # ========================================================
    # PERSON DETECTED
    # ========================================================

    if results.pose_landmarks:

        landmarks = results.pose_landmarks.landmark

        # ----------------------------------------------------
        # GET LANDMARKS
        # ----------------------------------------------------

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

        left_knee = landmarks[
            mp_pose.PoseLandmark.LEFT_KNEE
        ]

        right_knee = landmarks[
            mp_pose.PoseLandmark.RIGHT_KNEE
        ]

        left_ankle = landmarks[
            mp_pose.PoseLandmark.LEFT_ANKLE
        ]

        right_ankle = landmarks[
            mp_pose.PoseLandmark.RIGHT_ANKLE
        ]


        # ----------------------------------------------------
        # CHECK SHOULDER VISIBILITY
        # ----------------------------------------------------

        shoulders_visible = (
            left_shoulder.visibility >= MIN_VISIBILITY
            and
            right_shoulder.visibility >= MIN_VISIBILITY
        )


        # ----------------------------------------------------
        # CHECK SHOULDER LEVEL
        # ----------------------------------------------------

        shoulder_tilt = abs(
            left_shoulder.y - right_shoulder.y
        )

        shoulders_level = (
            shoulder_tilt <= MAX_SHOULDER_TILT
        )


        # ----------------------------------------------------
        # CHECK WHETHER PERSON FACES CAMERA
        # ----------------------------------------------------

        shoulder_depth_difference = abs(
            left_shoulder.z - right_shoulder.z
        )

        facing_camera = (
            shoulder_depth_difference
            <= MAX_SHOULDER_DEPTH_DIFF
        )


        # ----------------------------------------------------
        # CONVERT SHOULDER LANDMARKS TO PIXELS
        # ----------------------------------------------------

        x1 = int(left_shoulder.x * w)
        y1 = int(left_shoulder.y * h)

        x2 = int(right_shoulder.x * w)
        y2 = int(right_shoulder.y * h)


        # ----------------------------------------------------
        # CALCULATE SHOULDER WIDTH
        # ----------------------------------------------------

        shoulder_width = math.hypot(
            x2 - x1,
            y2 - y1
        )


        # ====================================================
        # INVALID POSTURE
        # ====================================================

        if not shoulders_visible:

            status_text = "Please face the mirror clearly."

            measurements.clear()

            stable_check_count = 0
            measurement_complete = False

            final_size = None
            final_width = None


        elif not shoulders_level:

            status_text = "Please stand straight."

            measurements.clear()

            stable_check_count = 0
            measurement_complete = False

            final_size = None
            final_width = None


        elif not facing_camera:

            status_text = "Please face the mirror directly."

            measurements.clear()

            stable_check_count = 0
            measurement_complete = False

            final_size = None
            final_width = None


        # ====================================================
        # VALID POSTURE
        # ====================================================

        else:

            # ------------------------------------------------
            # KEEP MEASURING UNTIL STABLE
            # ------------------------------------------------

            if not measurement_complete:

                status_text = "Good position - measuring..."

                measurements.append(shoulder_width)


                # ------------------------------------------------
                # CHECK WHETHER MEASUREMENTS ARE STABLE
                # ------------------------------------------------

                if len(measurements) == STABILITY_WINDOW:

                    smallest = min(measurements)
                    largest = max(measurements)

                    measurement_range = (
                        largest - smallest
                    )


                    # --------------------------------------------
                    # MEASUREMENTS ARE STABLE
                    # --------------------------------------------

                    if measurement_range <= STABILITY_TOLERANCE:

                        stable_check_count += 1

                    else:

                        stable_check_count = 0


                    # --------------------------------------------
                    # FINAL MEASUREMENT
                    # --------------------------------------------

                    if stable_check_count >= STABLE_CHECKS_REQUIRED:

                        final_width = median(measurements)

                        final_size = get_tshirt_size(
                            final_width
                        )

                        measurement_complete = True

                        status_text = "Measurement complete"


                    # --------------------------------------------
                    # STILL WAITING FOR STABILITY
                    # --------------------------------------------

                    else:

                        status_text = "Hold still..."


            else:

                status_text = "Measurement complete"


            # =================================================
            # DRAW SHOULDER LINE
            # =================================================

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


            # =================================================
            # BODY CONNECTIONS
            # =================================================

            BODY_CONNECTIONS = [

                (
                    mp_pose.PoseLandmark.LEFT_SHOULDER,
                    mp_pose.PoseLandmark.RIGHT_SHOULDER
                ),

                (
                    mp_pose.PoseLandmark.LEFT_SHOULDER,
                    mp_pose.PoseLandmark.LEFT_HIP
                ),

                (
                    mp_pose.PoseLandmark.RIGHT_SHOULDER,
                    mp_pose.PoseLandmark.RIGHT_HIP
                ),

                (
                    mp_pose.PoseLandmark.LEFT_HIP,
                    mp_pose.PoseLandmark.RIGHT_HIP
                )
            ]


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
            # BODY POINTS
            # =================================================

            BODY_POINTS = [

                mp_pose.PoseLandmark.LEFT_SHOULDER,
                mp_pose.PoseLandmark.RIGHT_SHOULDER,
                mp_pose.PoseLandmark.LEFT_HIP,
                mp_pose.PoseLandmark.RIGHT_HIP
            ]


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
            # MEASUREMENT DISPLAY
            # =================================================

            if measurement_complete:

                # FINAL SIZE - GREEN

                cv2.putText(
                    frame,
                    final_size,
                    (30, 100),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0, 255, 0),
                    3
                )


                # FINAL WIDTH - BLACK

                cv2.putText(
                    frame,
                    "Final Width: {:.1f} px".format(
                        final_width
                    ),
                    (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 0),
                    2
                )


            else:

                # CURRENT WIDTH - BLACK

                cv2.putText(
                    frame,
                    "Current Width: {:.1f} px".format(
                        shoulder_width
                    ),
                    (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 0),
                    2
                )


                # STABILITY INFORMATION - BLACK

                cv2.putText(
                    frame,
                    "Stable Checks: {}/{}".format(
                        stable_check_count,
                        STABLE_CHECKS_REQUIRED
                    ),
                    (30, 180),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 0),
                    2
                )


    # ========================================================
    # STATUS TEXT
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
    # SHOW FRAME
    # ========================================================

    cv2.imshow(
        window_name,
        frame
    )


    # ========================================================
    # QUIT WITH Q
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

pose.close()

cv2.destroyAllWindows()