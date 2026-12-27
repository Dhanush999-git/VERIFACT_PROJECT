from pathlib import Path
import time

from ml.services.video_verification_service import verify_video


VIDEO_DIR = Path("tests/video/samples")


def expected_label(index: int) -> str:
    """
    Videos 1-5 are AI/fake.
    Videos 6-10 are real.
    """

    if 1 <= index <= 5:
        return "FAKE"

    if 6 <= index <= 10:
        return "REAL"

    raise ValueError(f"Unexpected video index: {index}")


def main():
    results = []

    print("=" * 80)
    print("VERIFACT VIDEO DATASET EVALUATION")
    print("=" * 80)

    for index in range(1, 11):

        video_path = VIDEO_DIR / f"test_video_{index}.mp4"

        if not video_path.exists():
            print(f"\nMISSING: {video_path}")
            continue

        expected = expected_label(index)

        print("\n" + "-" * 80)
        print(f"Video {index}: {video_path.name}")
        print(f"Expected: {expected}")

        start = time.perf_counter()

        try:
            result = verify_video(str(video_path))

            verification = result["verification"]

            verdict = verification["verdict"]
            confidence = verification["confidence"]
            real_probability = verification["real_probability"]
            fake_probability = verification["fake_probability"]
            frames_analyzed = verification["frames_analyzed"]

            elapsed = time.perf_counter() - start

            correct = verdict == expected

            results.append({
                "index": index,
                "expected": expected,
                "predicted": verdict,
                "confidence": confidence,
                "real": real_probability,
                "fake": fake_probability,
                "frames": frames_analyzed,
                "time": elapsed,
                "correct": correct,
            })

            print(f"Predicted: {verdict}")
            print(f"Real: {real_probability:.2f}%")
            print(f"Fake: {fake_probability:.2f}%")
            print(f"Confidence: {confidence:.2f}%")
            print(f"Frames: {frames_analyzed}")
            print(f"Time: {elapsed:.2f}s")
            print(f"Correct: {'YES' if correct else 'NO'}")

        except Exception as exc:
            print(f"ERROR: {exc}")

    # ------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("FINAL DATASET RESULTS")
    print("=" * 80)

    if not results:
        print("No videos were successfully processed.")
        return

    correct_count = sum(
        1 for result in results
        if result["correct"]
    )

    total = len(results)

    accuracy = (
        correct_count / total
    ) * 100

    average_time = (
        sum(result["time"] for result in results)
        / total
    )

    print(f"Videos processed: {total}")
    print(f"Correct predictions: {correct_count}")
    print(f"Incorrect predictions: {total - correct_count}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Average inference time: {average_time:.2f}s")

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
            f"{result['expected']:<12}"
            f"{result['predicted']:<14}"
            f"{result['real']:<10.2f}"
            f"{result['fake']:<10.2f}"
            f"{'PASS' if result['correct'] else 'FAIL':<10}"
        )


if __name__ == "__main__":
    main()