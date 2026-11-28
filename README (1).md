<h1 align="center">MIRFIT</h1>
<p align="center"><strong>Mirror-based FIT Recommendation System</strong><br>From live camera frames to personalized T-shirt size recommendations.</p>
<p align="center">
<img src="https://img.shields.io/badge/Python-3.6.9-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/OpenCV-4.5.1-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV" />
<img src="https://img.shields.io/badge/MediaPipe-0.8.5-0097A7?style=flat-square" alt="MediaPipe" />
<img src="https://img.shields.io/badge/NVIDIA-Jetson_Nano-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="Jetson Nano" />
</p>
<p align="center"><img src="images/prototype.jpg" width="620" alt="Actual MIRFIT smart mirror prototype with webcam and LED lighting" /></p>
<p align="center"><em>Physical prototype • CO3302 Computer Engineering Project • 2026</em></p>

## Overview

MIRFIT is an embedded computer vision prototype that recommends upper-body T-shirt sizes without requiring users to physically try on multiple garments. It captures live video, extracts shoulder landmarks using MediaPipe Pose, validates posture, stabilizes shoulder-width measurements and maps the resulting pixel distance to a size category. The final presentation demonstrates six-category sizing; the supplied stability-focused source snapshot implements three categories (S/M/L).

The project addresses the repetitive fitting-room process in clothing retail and demonstrates how computer vision can be integrated with a physical smart mirror.

## Prototype demonstration

| XS recommendation | M recommendation | L recommendation |
| :---: | :---: | :---: |
| <img src="images/demo-xs.jpg" width="260" alt="XS demo" /> | <img src="images/demo-m.jpg" width="260" alt="M demo" /> | <img src="images/demo-l.jpg" width="260" alt="L demo" /> |
| 194 px | 221 px | Width not confirmed |

These are observed outputs from the final evaluation, not ground-truth accuracy measurements.

## Technical highlights

- Live webcam acquisition, horizontal flipping and RGB conversion using OpenCV.
- ML-powered human pose estimation using MediaPipe Pose.
- Left and right shoulder landmark extraction and pixel-distance measurement.
- Posture validation based on landmark visibility, shoulder alignment and facing direction.
- Measurement stabilization using a recent-measurement window and consecutive stable checks.
- Rule-based T-shirt size classification using a fixed-distance size chart.
- Embedded processing on NVIDIA Jetson Nano and visual feedback on a smart mirror.

## System architecture

```mermaid
flowchart TD
    A[USB webcam] --> B[OpenCV preprocessing]
    B --> C[MediaPipe Pose]
    C --> D[Shoulder landmark extraction]
    D --> E{Valid posture?}
    E -- No --> F[Display repositioning guidance]
    F --> A
    E -- Yes --> G[Shoulder pixel distance]
    G --> H{Measurement stable?}
    H -- No --> A
    H -- Yes --> I[Rule-based size mapping]
    I --> J[Smart mirror display]
```

The final presentation also illustrates a pixels-to-centimeters calibration stage in the system design. The demonstrated output and size chart use pixel measurements; physical-unit calibration is not verified by the supplied results.

[View original system architecture](images/architecture.jpg) · [View original algorithm diagram](images/algorithm.jpg)

## Size recommendation logic — presentation vs. source

The final evaluation presentation documents the following fixed-distance pixel thresholds:

| Size | Shoulder-point distance (px) |
|---|---:|
| XS | ≤ 195 |
| S | 200–209 |
| M | 210–229 |
| L | 230–249 |
| XL | 250–259 |
| XXL | ≥ 260 |

The presented chart leaves 196–199 px unspecified. The supplied `src/mirror9.py` uses different thresholds: S below 150 px, M from 150 to below 180 px, and L at 180 px or above. Thus this snapshot cannot reproduce the six-category demonstration as documented. The experimental `mirror6.py` uses six centimeter-based categories with a provisional torso-height calibration. The exact demonstration script is not confirmed. These thresholds are prototype-specific and are not universal garment sizing standards.

## Technology stack

| Software | Role |
|---|---|
| Python 3.6.9 | Core application logic |
| OpenCV 4.5.1 | Video capture and image preprocessing |
| MediaPipe 0.8.5 | Pose estimation and landmark extraction |
| Ubuntu Linux | Jetson operating environment |

| Hardware | Role |
|---|---|
| NVIDIA Jetson Nano | Embedded processing |
| USB webcam | Live video input |
| HDMI monitor | Visual output |
| Two-way acrylic mirror | Reflective display surface |
| LED lighting and frame | Prototype illumination and structure |

## Evaluation and engineering limitations

The final evaluation demonstrated XS, M and L recommendations on the physical prototype. Quantitative classification accuracy, measurement error, latency and FPS were not reported in the supplied presentation.

The current approach depends on a fixed camera-to-user distance and shoulder width as its primary feature. Posture variation, loose clothing, lighting and calibration can affect the measurements. The demonstration photos also show a system over-current warning, so power stability is an area to investigate before further deployment.

## Future development

- Train and evaluate an ML-based size classifier using a larger labeled dataset.
- Improve calibration and automatically detect camera-to-user distance.
- Extend feature extraction to chest, waist and sleeve measurements.
- Support more clothing categories, full-body sizing and personalized recommendations.
- Explore retail-store integration.

## Project status and team

**Academic prototype demonstrated at final evaluation (2026).**

CO3302 — Computer Engineering Project, Faculty of Engineering, University of Sri Jayewardenepura.

Developed as a three-member team project:

- Wichramaarachchi S.R.
- Weerasinghe S.D.B.P.
- Devinuwara K.M. (Kavini Mithsuvi)

<!-- Replace this comment with a verified description of your individual contributions before publishing. -->

[LinkedIn — Kavini Mithsuvi](https://www.linkedin.com/in/kavini-mithsuvi-72b874378)

## Source code and reproduction

`src/mirror9.py` is the suggested entry point for inspecting the supplied stability-focused implementation, not a verified copy of the final demonstration build. It is preserved unchanged. Earlier and alternative implementations are in `experiments/`.

```text
src/mirror9.py    # Stability-focused source snapshot
experiments/      # Alternative implementations and camera test
images/           # Evaluation photographs and diagrams
models/           # Instructions for optional Tasks model
tests/           # Offline classification smoke test
docs/            # Setup and source review
```

Run from the repository root on a configured Jetson desktop with a USB webcam and compatible OpenCV/MediaPipe installations:

```bash
python3 src/mirror9.py
```

Press `q` to exit. Use a fixed camera-to-user distance. See [setup](docs/SETUP.md) and [implementation review](docs/SOURCE_REVIEW.md) for dependencies, known limitations and the development history. No hardware runtime testing was performed as part of this repository organization.

Run the offline size-rule smoke test (does not import OpenCV or access the camera):

```bash
python3 -m unittest discover -s tests
```

