from pathlib import Path
import time

from ml.services.video_service import extract_sample_frames
from ml.models.videomae_compat_detector import VideoMAECompatDetector


VIDEO_DIR = Path("tests/video/samples")


def expected_label(index: int) -> str:
    if 1 <= index <= 5:
        return "fake"

    if 6 <= index <= 10:
        return "real"

    raise ValueError(
        f"Unexpected video index: {index}"
    )


def main():

    print("=" * 80)
    print("VERIFACT VIDEOMAE COMPATIBILITY DATASET TEST")
    print("=" * 80)

    detector = VideoMAECompatDetector()

    results = []

    for index in range(1, 11):

        video_path = (
            VIDEO_DIR /
            f"test_video_{index}.mp4"
        )

        if not video_path.exists():

            print(
                f"\nMISSING: {video_path}"
            )

            continue

        expected = expected_label(index)

        print("\n" + "-" * 80)
        print(
            f"Video {index}: "
            f"{video_path.name}"
        )

        print(
            f"Expected: "
            f"{expected.upper()}"
        )

        start = time.perf_counter()

        try:

            frames_data = extract_sample_frames(
                str(video_path),
                max_frames=16,
            )

            frames = [
                item["frame"]
                for item in frames_data
            ]

            result = detector.predict(
                frames
            )

            predicted = result[
                "predicted_class"
            ]

            real_probability = (
                result["real_probability"]
                * 100
            )

            fake_probability = (
                result["fake_probability"]
                * 100
            )

            elapsed = (
                time.perf_counter()
                - start
            )

            correct = (
                predicted == expected
            )

            results.append(
                {
                    "index": index,
                    "expected": expected,
                    "predicted": predicted,
                    "real": real_probability,
                    "fake": fake_probability,
                    "time": elapsed,
                    "correct": correct,
                }
            )

            print(
                f"Predicted: "
                f"{predicted.upper()}"
            )

            print(
                f"Real: "
                f"{real_probability:.2f}%"
            )

            print(
                f"Fake: "
                f"{fake_probability:.2f}%"
            )

            print(
                f"Time: "
                f"{elapsed:.2f}s"
            )

            print(
                f"Correct: "
                f"{'YES' if correct else 'NO'}"
            )

        except Exception as exc:

            print(
                f"ERROR: {exc}"
            )

    print("\n")
    print("=" * 80)
    print("FINAL COMPATIBILITY RESULTS")
    print("=" * 80)

    if not results:

        print(
            "No videos were processed."
        )

        return

    correct_count = sum(
        1
        for result in results
        if result["correct"]
    )

    total = len(results)

    accuracy = (
        correct_count / total
    ) * 100

    average_time = (
        sum(
            result["time"]
            for result in results
        )
        / total
    )

    print(
        f"Videos processed: {total}"
    )

    print(
        f"Correct predictions: "
        f"{correct_count}"
    )

    print(
        f"Incorrect predictions: "
        f"{total - correct_count}"
    )

    print(
        f"Accuracy: "
        f"{accuracy:.2f}%"
    )

    print(
        f"Average inference time: "
        f"{average_time:.2f}s"
    )

    print("\n")

    print(
        f"{'VIDEO':<10}"
        f"{'EXPECTED':<12}"
        f"{'PREDICTED':<14}"
        f"{'REAL %':<10}"
        f"{'FAKE %':<10}"
        f"{'RESULT':<10}"
    )

    print("-" * 80)

    for result in results:

        print(
            f"{result['index']:<10}"
            f"{result['expected'].upper():<12}"
            f"{result['predicted'].upper():<14}"
            f"{result['real']:<10.2f}"
            f"{result['fake']:<10.2f}"
            f"{'PASS' if result['correct'] else 'FAIL':<10}"
        )


if __name__ == "__main__":
    main()