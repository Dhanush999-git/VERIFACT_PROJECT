from typing import List, Dict


def aggregate_frame_scores(fake_scores: List[float]) -> Dict:
    """
    Aggregate frame-level fake probabilities into a video-level result.

    fake_scores:
        List of fake probabilities between 0.0 and 1.0.
    """

    if not fake_scores:
        return {
            "fake_probability": 0.0,
            "real_probability": 1.0,
            "confidence": 0.0,
            "suspicious_frames": 0,
            "frames_analyzed": 0,
            "is_authentic": False,
        }

    # Clamp probabilities
    scores = [
        max(0.0, min(1.0, float(score)))
        for score in fake_scores
    ]

    # Weighted aggregation:
    # Give slightly more importance to consistently suspicious frames.
    sorted_scores = sorted(scores)

    if len(scores) >= 5:
        # Remove extreme lowest/highest values to reduce outlier influence.
        trimmed = sorted_scores[1:-1]
    else:
        trimmed = scores

    fake_probability = sum(trimmed) / len(trimmed)
    real_probability = 1.0 - fake_probability

    suspicious_frames = sum(
        1 for score in scores
        if score >= 0.5
    )

    confidence = max(
        fake_probability,
        real_probability
    )

    is_authentic = fake_probability < 0.5

    return {
        "fake_probability": round(fake_probability, 4),
        "real_probability": round(real_probability, 4),
        "confidence": round(confidence, 4),
        "suspicious_frames": suspicious_frames,
        "frames_analyzed": len(scores),
        "is_authentic": is_authentic,
    }


def classify_video_verdict(
    real_probability,
    fake_probability
):
    """
    Convert real/fake probabilities into a user-facing verdict.

    Inputs are percentages from 0 to 100.
    """

    real_probability = float(real_probability)
    fake_probability = float(fake_probability)

    real_probability = max(
        0.0,
        min(100.0, real_probability)
    )

    fake_probability = max(
        0.0,
        min(100.0, fake_probability)
    )

    total = real_probability + fake_probability

    if total > 0:
        real_probability = (
            real_probability / total
        ) * 100

        fake_probability = (
            fake_probability / total
        ) * 100
    else:
        real_probability = 50.0
        fake_probability = 50.0

    if fake_probability >= 75:
        verdict = "FAKE"
        is_authentic = False
        confidence = fake_probability
        risk_level = "HIGH"

    elif fake_probability >= 45:
        verdict = "SUSPICIOUS"
        is_authentic = False
        confidence = max(
            real_probability,
            fake_probability
        )
        risk_level = "MEDIUM"

    else:
        verdict = "REAL"
        is_authentic = True
        confidence = real_probability
        risk_level = "LOW"

    return {
        "is_authentic": is_authentic,
        "verdict": verdict,
        "confidence": round(confidence, 2),
        "real_probability": round(real_probability, 2),
        "fake_probability": round(fake_probability, 2),
        "risk_level": risk_level,
    }