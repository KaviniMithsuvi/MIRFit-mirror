# Setup and execution

The final evaluation reports Python 3.6.9, OpenCV 4.5.1, MediaPipe 0.8.5 and Ubuntu on NVIDIA Jetson Nano. These are reported versions, not a verified dependency lock. The original scripts import `cv2` and `mediapipe`; standard-library modules require no installation. The camera-only experiment also imports `nanocamera`. The Tasks experiment needs a newer Tasks-compatible MediaPipe build, separate from the reported legacy environment.

On the existing working Jetson installation, check the installed versions:

```bash
python3 --version
python3 -c "import cv2, mediapipe as mp; print(cv2.__version__); print(mp.__version__)"
```

Keep a functioning platform-specific OpenCV build; do not replace it blindly with a generic pip wheel. MediaPipe ARM availability and exact build provenance have not been verified. `requirements.txt` documents the main dependency; it is not a complete one-command Jetson installer. If starting from a fresh Jetson, obtain compatible builds for your JetPack/Python environment before proceeding.

Connect the USB webcam and HDMI display, open a graphical desktop session, and run from the repository root:

```bash
python3 src/mirror9.py
```

The script opens camera index 0 and a full-screen OpenCV window. Stand at a fixed distance with shoulders visible and level, face the camera and hold still. Press `q` to exit. The code does not enforce distance or camera resolution. The source uses three size categories, not the six shown in the final evaluation.

For the optional Tasks experiment see `models/README.md`. For other prototypes run the specific script from `experiments/` only after checking its environment requirements. No camera or Jetson execution was performed during this review.
