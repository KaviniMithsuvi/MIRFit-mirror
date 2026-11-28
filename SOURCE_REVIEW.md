# Source inventory and review

All nine supplied Python files are retained byte-for-byte. The main candidate is selected based on the stability algorithm, not filename/date alone; the exact final evaluation script is unknown.

| Original file | Location | Purpose |
|---|---|---|
| mirror9.py | src/ | Median of 8 recent measurements, 3 px spread tolerance, 3 consecutive stable checks; posture validation and fullscreen output |
| mirror.py | experiments/ | MediaPipe Tasks video API and external pose model |
| mirror2.py | experiments/ | Basic legacy MediaPipe Pose sizing |
| Mirror4.py | experiments/ | Posture checks and 30-frame average |
| mirror5.py | experiments/ | Posture checks, 30-frame averaging and visual feedback |
| mirror6.py | experiments/ | Torso-ratio centimeter estimation and six size categories |
| mirror8.py | experiments/ | Body overlay and 30-frame averaging |
| mirrortest3.py | experiments/ | 640x480 camera request, lower-complexity pose and 15-frame smoothing |
| opencv.py | experiments/ | nanocamera capture, resizing, blur and brightness adjustment |

## Main candidate behavior

- Shoulder landmark visibility >= 0.70, normalized vertical difference <= 0.08, normalized depth difference <= 0.15.
- Euclidean distance between shoulder image coordinates, expressed in pixels.
- Eight recent measurements; require max minus min <= 3 px for three successive checks; use median of the final window.
- Size thresholds: S below 150, M from 150 to below 180, L at or above 180 px.
- Invalid posture clears measurements and final result. No-person branch displays a detection message but does not clear stored measurement state; a new user could inherit stale state. Review before deployment.
- Camera resolution/distance not enforced; pixel thresholds are setup dependent.

## Differences from evaluation slides

The slides demonstrate XS (194 px), M (221 px), and L, and show a six-class pixel chart. None of the supplied scripts implements that exact chart. `mirror6.py` has six classes but uses an estimated centimeter value with a provisional 45 cm torso calibration, not the demonstrated pixel thresholds. Do not claim the final six-class source has been recovered. No accuracy, latency or FPS benchmark is available. The demonstration photos show an over-current warning; investigate power stability.

## Recommended next changes (not applied)

Confirm the exact final source and size thresholds, including the 196–199 px gap in the slide chart. Reset measurement state when no person is detected. Make camera index, resolution and calibration configurable; validate with measured ground truth and multiple participants. Document individual contributions. Obtain teammate and participant permission before publishing images or shared code. The original PPTX and optional model are not redistributed in this package; retain them privately.
