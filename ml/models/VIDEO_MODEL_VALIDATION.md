# VideoMAE Model Validation

## Candidate

Vansh180/VideoMae-ffc23-deepfake-detector

## Configuration

- Model type: VideoMAE
- Classes:
  - 0 = real
  - 1 = fake

## Hardware

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- VRAM: 4 GB

## Initial inference

The model successfully loaded and performed GPU inference.

Initial test:

- Frames: 16
- Real probability: 61.25%
- Fake probability: 38.75%
- Prediction: real
- Peak allocated VRAM: approximately 0.40 GB
- Peak reserved VRAM: approximately 0.45 GB

## Checkpoint Loading Warning

The Transformers loader reported:

- Unexpected q_bias parameters
- Unexpected v_bias parameters
- Missing query.bias parameters
- Missing key.bias parameters
- Missing value.bias parameters

This must be investigated before production integration.

## Status

Inference works.

Checkpoint compatibility validation: IN PROGRESS.