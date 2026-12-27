from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class FramePrediction:
    index: int
    timestamp: float
    fake_probability: float
    real_probability: float


@dataclass
class VideoPrediction:
    is_authentic: bool
    real_probability: float
    fake_probability: float
    confidence: float
    frames_analyzed: int
    suspicious_frames: int
    frame_predictions: list[FramePrediction]
    metadata: dict[str, Any]


class VideoDetector:
    def __init__(self) -> None:
        self.device = "cuda"

    def predict(
        self,
        video_path: str,
        frames: list[dict[str, Any]],
    ) -> VideoPrediction:
        raise NotImplementedError(
            "Video deepfake model has not been connected yet."
        )
