import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

TEST_DIR = Path(__file__).resolve().parent
AUDIO_DIR = TEST_DIR / "audio_samples"
SOURCE_DIR = TEST_DIR / "audio_detector_v4_source"

sys.path.insert(0, str(SOURCE_DIR))

from src.inference.predict import DeepfakeDetector


def main():
    checkpoint = hf_hub_download(
        repo_id="Sara1708/deepfake-audio-wav2vec2",
        filename="stage2_best.pt",
    )

    detector = DeepfakeDetector(
        checkpoint_path=checkpoint,
        device="cpu",
        threshold=0.5,
        use_mixed_precision=False,
    )

    print("=" * 90)
    print("VERIFACT AUDIO V4 — CLASSIFICATION SCORE ANALYSIS")
    print("=" * 90)

    results = []

    for audio_path in sorted(AUDIO_DIR.glob("*.wav")):
        name = audio_path.name.lower()

        if "(real)" in name:
            expected = "REAL"
        elif "(ai)" in name:
            expected = "AI"
        else:
            continue

        result = detector.predict(
            str(audio_path),
            return_per_window=True,
        )

        predicted = (
            "AI" if result["prediction"] == "spoof" else "REAL"
        )

        correct = predicted == expected

        results.append({
            "file": audio_path.name,
            "expected": expected,
            "predicted": predicted,
            "spoof_probability": result["spoof_probability"],
            "bonafide_probability": result["bonafide_probability"],
            "correct": correct,
        })

        print(f"\nFile: {audio_path.name}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(
            f"Spoof probability: "
            f"{result['spoof_probability']:.10f}"
        )
        print(
            f"Bonafide probability: "
            f"{result['bonafide_probability']:.10f}"
        )
        print(f"Window scores: {result['window_scores']}")
        print(f"Correct: {'YES' if correct else 'NO'}")

    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)

    total_correct = sum(row["correct"] for row in results)
    total = len(results)

    print(f"Overall accuracy: {total_correct}/{total}")

    for expected in ("REAL", "AI"):
        group = [row for row in results if row["expected"] == expected]
        correct = sum(row["correct"] for row in group)

        print(
            f"{expected} accuracy: "
            f"{correct}/{len(group)}"
        )


if __name__ == "__main__":
    main()