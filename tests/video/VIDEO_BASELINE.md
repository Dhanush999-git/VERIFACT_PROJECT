# VeriFact Video Verification Baseline

## Dataset

Local validation dataset:

- test_video_1.mp4 → FAKE
- test_video_2.mp4 → FAKE
- test_video_3.mp4 → FAKE
- test_video_4.mp4 → FAKE
- test_video_5.mp4 → FAKE
- test_video_6.mp4 → REAL
- test_video_7.mp4 → REAL
- test_video_8.mp4 → REAL
- test_video_9.mp4 → REAL
- test_video_10.mp4 → REAL

## Baseline Model

Model:
Vansh180/VideoMae-ffc23-deepfake-detector

Frames per video:
16

Device:
CUDA

## Baseline Results

Videos processed: 10
Correct predictions: 2
Incorrect predictions: 8
Local validation accuracy: 20.00%
Average inference time: 5.53 seconds

## Individual Results

| Video | Expected | Predicted | Real % | Fake % | Result |
|---|---|---|---:|---:|---|
| 1 | FAKE | REAL | 66.12 | 33.88 | FAIL |
| 2 | FAKE | SUSPICIOUS | 37.80 | 62.20 | FAIL |
| 3 | FAKE | REAL | 57.33 | 42.67 | FAIL |
| 4 | FAKE | SUSPICIOUS | 37.05 | 62.95 | FAIL |
| 5 | FAKE | REAL | 74.67 | 25.33 | FAIL |
| 6 | REAL | REAL | 56.63 | 43.37 | PASS |
| 7 | REAL | SUSPICIOUS | 50.40 | 49.60 | FAIL |
| 8 | REAL | SUSPICIOUS | 36.63 | 63.37 | FAIL |
| 9 | REAL | SUSPICIOUS | 52.91 | 47.09 | FAIL |
| 10 | REAL | REAL | 55.34 | 44.66 | PASS |

## Important Checkpoint Warning

The VideoMAE checkpoint produced the following loading warnings:

- q_bias parameters were unexpected.
- v_bias parameters were unexpected.
- query.bias parameters were missing.
- key.bias parameters were missing.
- value.bias parameters were missing.

These warnings must be investigated before making claims about model performance.

## Status

This is the baseline only.

Do not change verdict thresholds based on this result.
Do not claim 20% as the general accuracy of the VideoMAE model.