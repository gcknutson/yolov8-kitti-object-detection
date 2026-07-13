# Improving Object Detection Performance Using YOLOv8 on the KITTI Dataset
MIT Hands-On Deep Learning final project (15.773). Trains and evaluates YOLOv8 object detection on the KITTI autonomous-driving dataset, comparing how resolution and data augmentation affect detection accuracy, with the results framed against real-world aerospace/autonomy perception pipelines (onboard EO/lidar/radar processing for obstacle detection and navigation).

**Stack:** Python · Google Colab (A100 GPU) · YOLOv8 (Ultralytics) · PyTorch

## Problem

Object detection is foundational for autonomous systems, ground vehicles, aerial drones, and maritime platforms all need to identify and track objects in real time to support obstacle avoidance, path planning, and automated decision-making. This project trains YOLOv8 on a subset of KITTI (vehicle-mounted sensor images with labeled cars, pedestrians, and cyclists) and evaluates three training configurations to see what actually moves detection accuracy.

## Approach

- **Dataset**: 3,000 training / 500 validation images from KITTI, annotations converted from KITTI format to normalized YOLO bounding-box format
- **Model**: YOLOv8n (Ultralytics), pretrained weights fine-tuned on the KITTI subset
- **Configurations tested**:
  - Baseline — standard settings, 640×640 resolution, batch size 16, 25 epochs
  - Augmentation-heavy — mosaic, random scaling, copy-paste augmentation
  - High-resolution — 960×960 input, reduced batch size for GPU memory

## Results

| Model | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| Baseline | 0.761 | 0.481 | 0.834 | 0.665 |
| Augmentation-heavy | 0.760 | 0.481 | 0.839 | 0.663 |
| **High-resolution** | **0.838** | **0.566** | **0.883** | **0.742** |

Class-level (high-resolution model): Car 0.947 mAP50, Cyclist 0.800, Pedestrian 0.768 — cars detect most reliably (larger, more consistent visual structure), pedestrians/cyclists are harder due to smaller size and pose variability.

## Findings

Heavier augmentation didn't move the needle, KITTI already has enough lighting/perspective variation that more augmentation added little. Resolution did: going from 640 to 960 raised mAP50 from 0.761 to 0.838, the single biggest lever tested. That tradeoff (detection accuracy vs. GPU memory and inference latency) is the same one autonomous platforms face running perception models on edge compute, higher resolution helps small-object detection but costs speed, so real systems have to pick a resolution that clears both accuracy and real-time latency bars.

## Files

- `Final_15_773_Final_Project.ipynb` — full pipeline: dataset prep, annotation conversion, training for all three configurations, evaluation, and visualizations
- `Hands_On_Deep_Learning_Final_Project_Paper.pdf` - full written report: extended methodology, additional analysis, and discussion behind the results above
