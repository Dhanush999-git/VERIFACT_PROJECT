import os
import sys
from pathlib import Path
from threading import Lock

import torch


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

AUDIO_SOURCE_DIR = (
    PROJECT_ROOT
    / "ml"
    / "tests"
    / "audio_detector_v4_source"
)

CHECKPOINT_PATH = Path(
    os.getenv(
        "AUDIO_MODEL_CHECKPOINT",
        str(
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--Sara1708--deepfake-audio-wav2vec2"
            / "snapshots"
            / "6c43629c953d6ff008501bf5f3eb983ac2321ad6"
            / "stage2_best.pt"
        ),
    )
)

# Keep imports compatible with the original inference implementation.
if str(AUDIO_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIO_SOURCE_DIR))

from src.inference.predict import DeepfakeDetector


_detector = None
_detector_lock = Lock()
_inference_lock = Lock()


def get_audio_detector():
    """Load the audio detector once and reuse it for subsequent requests."""
    global _detector

    if _detector is not None:
        return _detector

    with _detector_lock:
        if _detector is not None:
            return _detector

        if not AUDIO_SOURCE_DIR.exists():
            raise FileNotFoundError(
                f"Audio model source not found: {AUDIO_SOURCE_DIR}"
            )

        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(
                "Audio checkpoint not found. Expected: "
                f"{CHECKPOINT_PATH}"
            )

        device = "cuda" if torch.cuda.is_available() else "cpu"

        _detector = DeepfakeDetector(
            checkpoint_path=str(CHECKPOINT_PATH),
            device=device,
            backbone_name="facebook/wav2vec2-base",
            threshold=0.5,
            use_mixed_precision=(device == "cuda"),
        )

    return _detector


def verify_audio(audio_path: str) -> dict:
    """Analyze an audio file and return a normalized verification result."""
    detector = get_audio_detector()

    # Avoid simultaneous GPU inference requests competing for VRAM.
    with _inference_lock:
        result = detector.predict(audio_path)

    spoof_probability = float(result["spoof_probability"])
    bonafide_probability = float(result["bonafide_probability"])
    prediction = str(result["prediction"]).lower()

    if prediction == "spoof":
        verdict = "AI_GENERATED"
    else:
        verdict = "LIKELY_AUTHENTIC"

    return {
        "success": True,
        "media_type": "audio",
        "verdict": verdict,
        "prediction": prediction,
        "confidence": round(float(result["confidence"]) * 100, 2),
        "spoof_probability": round(spoof_probability * 100, 2),
        "bonafide_probability": round(bonafide_probability * 100, 2),
        "duration_seconds": round(
            float(result["utterance_duration_sec"]), 2
        ),
        "windows_analyzed": int(result["n_windows"]),
        "model_version": "Wav2Vec2 Stage 2",
        "device": detector.device,
        "disclaimer": (
            "This is a model prediction, not proof of authenticity. "
            "Performance may vary across recording conditions and "
            "audio-generation methods."
        ),
    }