# Video Deepfake Model Selection

## Hardware

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- VRAM: 4 GB
- PyTorch: 2.11.0+cu128
- TorchVision: 0.26.0+cu128
- Transformers: 5.16.1
- CUDA: 12.8

## Current Pipeline

Video
? FFprobe metadata
? OpenCV frame sampling
? Model preprocessing
? Video/deepfake model
? Frame-level predictions
? Temporal aggregation
? REAL / FAKE / SUSPICIOUS

## Requirements

The selected model must:

- Run locally
- Support GPU inference
- Be practical on 4 GB VRAM
- Have a usable pretrained checkpoint
- Be compatible with the current Python environment
- Produce meaningful authenticity predictions
- Avoid Gemini/API dependency for the primary detector

## Important Rule

The Video module must not call the Image API as a substitute for video verification.

The Video module needs its own inference pipeline.

## Selected Candidate

### VideoMAE Deepfake Detector

Model:

`Vansh180/VideoMae-ffc23-deepfake-detector`

Architecture:

VideoMAE

Task:

Binary video deepfake classification

Training dataset:

FaceForensics++ (C23)

Video sampling:

16 frames per video clip

Input resolution:

224 × 224

Published checkpoint size:

Approximately 86.2M parameters

Primary classes:

Real Video
Deepfake Video

## Selection Reason

This model was selected as the first candidate because it is specifically
designed for video deepfake detection rather than being an image detector
reused for video.

The model uses VideoMAE's spatiotemporal representation and was fine-tuned
for real-versus-deepfake video classification.

## Hardware Constraint

Target inference hardware:

NVIDIA GeForce RTX 3050 Laptop GPU
4 GB VRAM

The model must pass local GPU loading and inference tests before it is
integrated into the production Video verification pipeline.

## Status

Selected candidate — compatibility testing in progress.
