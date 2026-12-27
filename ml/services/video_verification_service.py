from typing import Dict

from ml.services.video_service import extract_sample_frames
from ml.services.video_metadata import get_video_metadata
from ml.services.video_aggregation import classify_video_verdict
from ml.models.videomae_detector import VideoMAEDetector


_detector = None


def get_detector():
    global _detector

    if _detector is None:
        _detector = VideoMAEDetector()

    return _detector


def verify_video(
    video_path: str,
    max_frames: int = 16
) -> Dict:

    # -----------------------------------------
    # 1. Read video metadata
    # -----------------------------------------

    metadata = get_video_metadata(video_path)

    # -----------------------------------------
    # 2. Extract sampled frames
    # -----------------------------------------

    frames_data = extract_sample_frames(
        video_path,
        max_frames=max_frames
    )

    if not frames_data:
        raise ValueError(
            "No frames could be extracted from video."
        )

    frames = [
        item["frame"]
        for item in frames_data
    ]

    timestamps = [
        item["timestamp"]
        for item in frames_data
    ]

    # -----------------------------------------
    # 3. Run VideoMAE inference
    # -----------------------------------------

    detector = get_detector()

    prediction = detector.predict(frames)

    real_probability = float(
        prediction["real_probability"]
    )

    fake_probability = float(
        prediction["fake_probability"]
    )

    # -----------------------------------------
    # 4. Classify final video verdict
    # -----------------------------------------

    verdict_result = classify_video_verdict(
        real_probability * 100,
        fake_probability * 100
    )

    # -----------------------------------------
    # 5. Build final response
    # -----------------------------------------

    return {
        "video": metadata,

        "verification": {
            "is_authentic": verdict_result["is_authentic"],

            "verdict": verdict_result["verdict"],

            "confidence": verdict_result["confidence"],

            "real_probability": verdict_result[
                "real_probability"
            ],

            "fake_probability": verdict_result[
                "fake_probability"
            ],

            "risk_level": verdict_result.get(
                "risk_level",
                "UNKNOWN"
            ),

            "frames_analyzed": len(frames),

            "timestamps": timestamps,
        },

        "model": {
            "name": "VideoMAE Deepfake Detector",

            "labels": {
                "0": "real",
                "1": "fake"
            }
        }
    }