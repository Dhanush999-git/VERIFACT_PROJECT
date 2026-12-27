from pathlib import Path

from ml.services.video_service import extract_sample_frames
from ml.models.videomae_detector import VideoMAEDetector
from ml.models.videomae_compat_detector import (
    VideoMAECompatDetector,
)


VIDEO_PATH = Path(
    "tests/video/samples/test_video_1.mp4"
)


def main():

    print("=" * 80)
    print("VERIFACT VIDEOMAE COMPATIBILITY COMPARISON")
    print("=" * 80)

    print("\nExtracting 16 frames...")

    frames_data = extract_sample_frames(
        str(VIDEO_PATH),
        max_frames=16,
    )

    frames = [
        item["frame"]
        for item in frames_data
    ]

    print(
        f"Frames extracted: {len(frames)}"
    )

    print("\n" + "-" * 80)
    print("CURRENT DETECTOR")
    print("-" * 80)

    current_detector = VideoMAEDetector()

    current_result = (
        current_detector.predict(frames)
    )

    print(
        f"Class: "
        f"{current_result['predicted_class']}"
    )

    print(
        f"Real: "
        f"{current_result['real_probability'] * 100:.2f}%"
    )

    print(
        f"Fake: "
        f"{current_result['fake_probability'] * 100:.2f}%"
    )

    print("\n" + "-" * 80)
    print("COMPATIBILITY DETECTOR")
    print("-" * 80)

    compat_detector = (
        VideoMAECompatDetector()
    )

    compat_result = (
        compat_detector.predict(frames)
    )

    print(
        f"Class: "
        f"{compat_result['predicted_class']}"
    )

    print(
        f"Real: "
        f"{compat_result['real_probability'] * 100:.2f}%"
    )

    print(
        f"Fake: "
        f"{compat_result['fake_probability'] * 100:.2f}%"
    )

    print("\n" + "=" * 80)
    print("COMPARISON COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()