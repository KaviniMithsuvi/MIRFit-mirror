
<h1 align="center">MIRFit Mirror</h1>

<h3 align="center">
Computer Vision-Based Clothing Size Recommendation System
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
  <img src="https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Jetson_Nano-76B900?style=for-the-badge&logo=nvidia&logoColor=white"/>
</p>

---

## Project Overview

MIRFit Mirror is a computer vision-based smart mirror system designed to provide real-time upper-body clothing size recommendations.

The system utilizes human pose estimation, body landmark detection and shoulder measurement extraction to recommend suitable clothing sizes ranging from XS to XXL.

This project combines computer vision, machine learning and embedded computing to provide an intelligent and convenient clothing fitting experience.

## Problem Statement

Traditional clothing size selection often requires manual body measurements or physically trying on multiple garments.

MIRFit aims to automate this process using computer vision and intelligent size recommendation techniques.

## Project Objectives

- Develop a real-time computer vision pipeline.
- Detect human body landmarks using MediaPipe Pose.
- Extract shoulder measurements.
- Implement posture validation and measurement stabilization.
- Recommend suitable clothing sizes from XS to XXL.
- Deploy the system on NVIDIA Jetson Nano.

## Key Features

- Real-time webcam processing
- Human pose estimation
- Body landmark detection
- Shoulder measurement extraction
- Posture validation
- Measurement stabilization
- Clothing size classification
- Smart mirror interface

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Camera Input]
    B --> C[OpenCV Image Processing]
    C --> D[MediaPipe Pose Estimation]
    D --> E[Body Landmark Detection]
    E --> F[Posture Validation]
    F --> G[Measurement Extraction]
    G --> H[Measurement Stabilization]
    H --> I[Clothing Size Classification]
    I --> J[Smart Mirror Display]
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core system development |
| OpenCV | Image processing and webcam integration |
| MediaPipe | Human pose estimation and landmark detection |
| Machine Learning | Clothing size classification |
| NVIDIA Jetson Nano | Embedded real-time processing |

## Performance Evaluation

The system will be evaluated based on:

- Shoulder measurement accuracy
- Clothing size classification accuracy
- Real-time processing speed
- Prediction latency
- Measurement stability

Actual performance results will be documented following system testing.

## Project Status

**2026 – Present | Under Development**

## Future Improvements

- Improve measurement and classification accuracy.
- Optimize real-time processing performance.
- Improve system performance under different lighting conditions.
- Extend support for additional body measurements.
- Enhance the smart mirror user interface.

## Academic Information

- **University:** University of Sri Jayewardenepura
- **Faculty:** Faculty of Engineering
- **Department:** Computer Engineering
- **Project Duration:** 2026 – Present

## Connect With Me

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/kavini-mithsuvi-72b874378)

