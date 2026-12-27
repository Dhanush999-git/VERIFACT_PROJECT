import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

# --------------------------------------------------
# Paths
# --------------------------------------------------

TEST_DIR = Path(__file__).resolve().parent
AUDIO_DIR = TEST_DIR / "audio_samples"
SOURCE_DIR = TEST_DIR / "audio_detector_v4_source"

sys.path.insert(0, str(SOURCE_DIR))

from src.inference.predict import DeepfakeDetector


def main():
    print("=" * 70)
    print("VERIFACT AUDIO V4 - DIAGNOSTICS")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Locate checkpoint
    # --------------------------------------------------

    checkpoint = hf_hub_download(
        repo_id="Sara1708/deepfake-audio-wav2vec2",
        filename="stage2_best.pt",
    )

    # --------------------------------------------------
    # 2. Load detector
    # --------------------------------------------------

    print("\nLoading detector on CPU...")

    detector = DeepfakeDetector(
        checkpoint_path=checkpoint,
        device="cpu",
        threshold=0.5,
        use_mixed_precision=False,
    )

    print("Detector loaded.")

    # --------------------------------------------------
    # 3. Display checkpoint metadata
    # --------------------------------------------------

    print("\nCHECKPOINT METADATA")
    print("-" * 70)

    for key, value in detector.info().items():
        print(f"{key}: {value}")

    # --------------------------------------------------
    # 4. Evaluate every recording
    # --------------------------------------------------

    audio_files = sorted(AUDIO_DIR.glob("*.wav"))

    if not audio_files:
        raise FileNotFoundError(
            f"No WAV files found in {AUDIO_DIR}"
        )

    results = []

    print("\nINDIVIDUAL PREDICTIONS")
    print("-" * 70)

    for audio_path in audio_files:
        name = audio_path.name
        lower_name = name.lower()

        if "(real)" in lower_name:
            expected = "REAL"
        elif "(ai)" in lower_name:
            expected = "FAKE"
        else:
            print(f"Skipping unknown filename: {name}")
            continue

        result = detector.predict(
            str(audio_path),
            return_per_window=True,
        )

        spoof_probability = result["spoof_probability"]
        bonafide_probability = result["bonafide_probability"]
        window_scores = result["window_scores"]

        predicted = (
            "FAKE"
            if result["prediction"] == "spoof"
            else "REAL"
        )

        correct = predicted == expected

        results.append({
            "file": name,
            "expected": expected,
            "predicted": predicted,
            "spoof_probability": spoof_probability,
            "bonafide_probability": bonafide_probability,
            "window_scores": window_scores,
            "correct": correct,
        })

        print(f"\nFile: {name}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print(
            f"Spoof probability: "
            f"{spoof_probability:.8f} "
            f"({spoof_probability * 100:.4f}%)"
        )
        print(
            f"Bonafide probability: "
            f"{bonafide_probability:.8f} "
            f"({bonafide_probability * 100:.4f}%)"
        )
        print(f"Window count: {result['n_windows']}")
        print(f"Window scores: {window_scores}")
        print(
            f"Duration: "
            f"{result['utterance_duration_sec']:.3f} seconds"
        )
        print(f"Correct: {correct}")

    # --------------------------------------------------
    # 5. Summary
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    total = len(results)
    correct = sum(item["correct"] for item in results)

    print(f"Total evaluated: {total}")
    print(
        f"Accuracy: {correct}/{total} "
        f"({correct / total * 100:.2f}%)"
        if total
        else "Accuracy: unavailable"
    )

    print("\nAI RECORDINGS")

    for item in results:
        if item["expected"] == "FAKE":
            print(
                f"{item['file']}: "
                f"spoof={item['spoof_probability']:.8f}, "
                f"prediction={item['predicted']}, "
                f"correct={item['correct']}"
            )

    print("\nDiagnostic run complete.")
    print("No model files or checkpoint weights were modified.")


if __name__ == "__main__":
    main()