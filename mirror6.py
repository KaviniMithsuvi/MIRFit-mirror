import cv2
import mediapipe as mp
import math
from collections import deque


# ============================================================
# CALIBRATION
# ============================================================

# Measure the average shoulder-to-hip distance of a person
# standing at the FIXED mirror position.
#
# Example:
# If the average measured shoulder-to-hip distance is 45 cm,
# keep this as 45.0.
#
# IMPORTANT:
# Replace this with your experimentally measured value.
CALIBRATED_TORSO_HEIGHT_CM = 45.0


# ============================================================
# T-SHIRT SIZE RANGES
# ============================================================
#
# These are PROTOTYPE shoulder-width ranges.
# They must eventually be calibrated using real users/garments.
#
# Do NOT treat these as universal UK clothing standards.
#
#                    Min       Max
SHOULDER_SIZE_RANGES = {
    "XS":  (36.0, 40.0),
    "S":   (40.0, 44.0),
    "M":   (44.0, 48.0),
    "L":   (48.0, 52.0),
    "XL":  (52.0, 57.0),
    "XXL": (57.0, 63.0)
}


def get_tshirt_size(estimated_shoulder_cm):

    for size, (minimum, maximum) in SHOULDER_SIZE_RANGES.items():

        if minimum <= estimated_shoulder_cm < maximum:
            return "Size: " + size

    if estimated_shoulder_cm < 36.0:
        return "Size: XS"

    return "Size: XXL"


# ============================================================
# SETTINGS
# ============================================================

MIN_VISIBILITY = 0.70

MAX_SHOULDER_TILT = 0.08

MAX_SHOULDER_DEPTH_DIFF = 0.15

MEASUREMENT_FRAMES = 30


# ============================================================
# MEDIAPIPE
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
# CAMERA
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

measurements = deque(maxlen=MEASUREMENT_FRAMES)

final_size = None

final_shoulder_cm = None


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
    # MEDIAPIPE PROCESSING
    # --------------------------------------------------------

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = pose.process(rgb)


    status_text = "Detecting person..."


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

        left_wrist = landmark[
            mp_pose.PoseLandmark.LEFT_WRIST
        ]

        right_wrist = landmark[
            mp_pose.PoseLandmark.RIGHT_WRIST
        ]

        # ----------------------------------------------------
        # VISIBILITY CHECK
        # ----------------------------------------------------

        body_visible = (

            left_shoulder.visibility >= MIN_VISIBILITY and
            right_shoulder.visibility >= MIN_VISIBILITY and

            left_hip.visibility >= MIN_VISIBILITY and
            right_hip.visibility >= MIN_VISIBILITY
        )


        # ----------------------------------------------------
        # SHOULDER LEVEL CHECK
        # ----------------------------------------------------

        shoulder_tilt = abs(
            left_shoulder.y -
            right_shoulder.y
        )

        shoulders_level = (
            shoulder_tilt <= MAX_SHOULDER_TILT
        )


        # ----------------------------------------------------
        # FACING CAMERA CHECK
        # ----------------------------------------------------

        shoulder_depth_difference = abs(
            left_shoulder.z -
            right_shoulder.z
        )

        facing_camera = (
            shoulder_depth_difference
            <= MAX_SHOULDER_DEPTH_DIFF
        )


        # ----------------------------------------------------
        # CONVERT LANDMARKS TO PIXELS
        # ----------------------------------------------------

        ls_x = int(left_shoulder.x * w)
        ls_y = int(left_shoulder.y * h)

        rs_x = int(right_shoulder.x * w)
        rs_y = int(right_shoulder.y * h)

        lh_x = int(left_hip.x * w)
        lh_y = int(left_hip.y * h)

        rh_x = int(right_hip.x * w)
        rh_y = int(right_hip.y * h)


        # ----------------------------------------------------
        # SHOULDER WIDTH
        # ----------------------------------------------------

        shoulder_width_pixels = math.hypot(
            rs_x - ls_x,
            rs_y - ls_y
        )


        # ----------------------------------------------------
        # SHOULDER MIDPOINT
        # ----------------------------------------------------

        shoulder_mid_x = (
            ls_x + rs_x
        ) / 2.0

        shoulder_mid_y = (
            ls_y + rs_y
        ) / 2.0


        # ----------------------------------------------------
        # HIP MIDPOINT
        # ----------------------------------------------------

        hip_mid_x = (
            lh_x + rh_x
        ) / 2.0

        hip_mid_y = (
            lh_y + rh_y
        ) / 2.0


        # ----------------------------------------------------
        # TORSO HEIGHT
        # ----------------------------------------------------

        torso_height_pixels = math.hypot(
            hip_mid_x - shoulder_mid_x,
            hip_mid_y - shoulder_mid_y
        )


        # ----------------------------------------------------
        # SCALE-CORRECTED RATIO
        # ----------------------------------------------------

        if torso_height_pixels > 0:

            shoulder_torso_ratio = (
                shoulder_width_pixels /
                torso_height_pixels
            )

        else:

            shoulder_torso_ratio = 0


        # ----------------------------------------------------
        # VALID BODY POSITION
        # ----------------------------------------------------

        if not body_visible:

            status_text = (
                "Please stand clearly in front "
                "of the mirror."
            )

            measurements.clear()

            final_size = None
            final_shoulder_cm = None


        elif not shoulders_level:

            status_text = (
                "Please stand straight."
            )

            measurements.clear()

            final_size = None
            final_shoulder_cm = None


        elif not facing_camera:

            status_text = (
                "Please face the mirror directly."
            )

            measurements.clear()

            final_size = None
            final_shoulder_cm = None


        else:

            status_text = (
                "Good position - measuring..."
            )


            # ------------------------------------------------
            # STORE NORMALIZED MEASUREMENT
            # ------------------------------------------------

            measurements.append(
                shoulder_torso_ratio
            )


            # ------------------------------------------------
            # MEASUREMENT COMPLETE
            # ------------------------------------------------

            if len(measurements) == MEASUREMENT_FRAMES:

                average_ratio = (
                    sum(measurements) /
                    len(measurements)
                )


                # --------------------------------------------
                # SCALE CORRECTION
                # --------------------------------------------
                #
                # ratio = shoulder width / torso height
                #
                # Therefore:
                #
                # shoulder width =
                # ratio × calibrated torso height
                #
                # Example:
                # ratio = 0.90
                # torso height = 45 cm
                #
                # shoulder width =
                # 0.90 × 45 = 40.5 cm

                final_shoulder_cm = (
                    average_ratio *
                    CALIBRATED_TORSO_HEIGHT_CM
                )


                # --------------------------------------------
                # SIZE PREDICTION
                # --------------------------------------------

                final_size = get_tshirt_size(
                    final_shoulder_cm
                )

                status_text = (
                    "Measurement complete"
                )


            else:

                status_text = (
                    "Good position - measuring..."
                )


        # ====================================================
        # CUSTOM BODY SKELETON
        # ====================================================

        BODY_CONNECTIONS = [

            # Shoulders
            (
                mp_pose.PoseLandmark.LEFT_SHOULDER,
                mp_pose.PoseLandmark.RIGHT_SHOULDER
            ),

            # Left torso
            (
                mp_pose.PoseLandmark.LEFT_SHOULDER,
                mp_pose.PoseLandmark.LEFT_HIP
            ),

            # Right torso
            (
                mp_pose.PoseLandmark.RIGHT_SHOULDER,
                mp_pose.PoseLandmark.RIGHT_HIP
            ),

            # Hips
            (
                mp_pose.PoseLandmark.LEFT_HIP,
                mp_pose.PoseLandmark.RIGHT_HIP
            ),

            # Left hand
            (
                mp_pose.PoseLandmark.LEFT_SHOULDER,
                mp_pose.PoseLandmark.LEFT_WRIST
            ),

            # Right hand
            (
                mp_pose.PoseLandmark.RIGHT_SHOULDER,
                mp_pose.PoseLandmark.RIGHT_WRIST
            ),
        ]


        BODY_POINTS = [

            mp_pose.PoseLandmark.LEFT_SHOULDER,
            mp_pose.PoseLandmark.RIGHT_SHOULDER,

            mp_pose.PoseLandmark.LEFT_HIP,
            mp_pose.PoseLandmark.RIGHT_HIP,
        ]


        # ----------------------------------------------------
        # DRAW BODY CONNECTIONS
        # ----------------------------------------------------

        for connection in BODY_CONNECTIONS:

            start_landmark = landmarks[
                connection[0]
            ]

            end_landmark = landmarks[
                connection[1]
            ]

            start_x = int(start_landmark.x * w)
            start_y = int(start_landmark.y * h)

            end_x = int(end_landmark.x * w)
            end_y = int(end_landmark.y * h)

            cv2.line(
                frame,
                (start_x, start_y),
                (end_x, end_y),
                (255, 255, 255),
                2
            )


        # ----------------------------------------------------
        # DRAW BODY POINTS
        # ----------------------------------------------------

        for point in BODY_POINTS:

            landmark = landmarks[point]

            point_x = int(landmark.x * w)
            point_y = int(landmark.y * h)

            cv2.circle(
                frame,
                (point_x, point_y),
                5,
                (255, 255, 255),
                -1
            )


        # ====================================================
        # DISPLAY MEASUREMENT INFORMATION
        # ====================================================

        if len(measurements) > 0:

            average_ratio_display = (
                sum(measurements) /
                len(measurements)
            )

            cv2.putText(
                frame,
                "Scale Ratio: {:.3f}".format(
                    average_ratio_display
                ),
                (30, 150),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )


        cv2.putText(
            frame,
            "Measurements: {}/{}".format(
                len(measurements),
                MEASUREMENT_FRAMES
            ),
            (30, 185),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )


        # ----------------------------------------------------
        # FINAL RESULT
        # ----------------------------------------------------

        if final_size is not None:

            cv2.putText(
                frame,
                "Estimated Shoulder: {:.1f} cm".format(
                    final_shoulder_cm
                ),
                (30, 225),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                final_size,
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0, 255, 0),
                3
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
    # DISPLAY
    # ========================================================

    cv2.imshow(
        window_name,
        frame
    )


    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

pose.close()

cv2.destroyAllWindows()