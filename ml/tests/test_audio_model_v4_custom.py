import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

# Project paths
TEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TEST_DIR.parent.parent
SOURCE_DIR = TEST_DIR / "audio_detector_v4_source"
AUDIO_DIR = TEST_DIR / "audio_samples"

# Import the model's official inference implementation
sys.path.insert(0, str(SOURCE_DIR))

from src.inference.predict import DeepfakeDetector


def main():
    print("=" * 65)
    print("VERIFACT AUDIO DETECTOR V4 - EVALUATION")
    print("=" * 65)

    print("\n[1/4] Checking audio samples...")

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"Audio samples folder not found: {AUDIO_DIR}"
        )

    audio_files = sorted(AUDIO_DIR.glob("*.wav"))

    if not audio_files:
        raise FileNotFoundError(
            f"No WAV files found in: {AUDIO_DIR}"
        )

    print(f"Audio files found: {len(audio_files)}")

    print("\n[2/4] Locating the downloaded checkpoint...")

    checkpoint = hf_hub_download(
        repo_id="Sara1708/deepfake-audio-wav2vec2",
        filename="stage2_best.pt",
    )

    print(f"Checkpoint: {checkpoint}")

    print("\n[3/4] Loading detector on CPU...")
    print("This may take a few minutes on the first run.")

    detector = DeepfakeDetector(
        checkpoint_path=checkpoint,
        device="cpu",
        use_mixed_precision=False,
    )

    print("Detector loaded successfully.")

    print("\n[4/4] Evaluating recordings...")
    print("-" * 65)

    results = []
    correct = 0
    real_correct = 0
    fake_correct = 0
    real_total = 0
    fake_total = 0

    for audio_path in audio_files:
        filename = audio_path.name
        name_lower = filename.lower()

        # Expected labels are derived from the existing filenames.
        if "(real)" in name_lower:
            expected = "real"
        elif "(ai)" in name_lower:
            expected = "fake"
        else:
            print(f"Skipping unrecognized filename: {filename}")
            continue

        try:
            result = detector.predict(
                str(audio_path),
                return_per_window=True,
            )

            # The repository's inference code treats index 1
            # as the spoof/fake probability.
            spoof_probability = float(
                result.get("spoof_probability", 0.0)
            )

            prediction = result.get("prediction")

            if isinstance(prediction, str):
                predicted = prediction.lower()
                if predicted in ("spoof", "fake", "ai"):
                    predicted = "fake"
                elif predicted in ("bonafide", "bona fide", "real"):
                    predicted = "real"
            else:
                predicted = (
                    "fake" if spoof_probability > 0.5 else "real"
                )

            is_correct = predicted == expected

            if expected == "real":
                real_total += 1
                if is_correct:
                    real_correct += 1
            else:
                fake_total += 1
                if is_correct:
                    fake_correct += 1

            if is_correct:
                correct += 1

            results.append(
                {
                    "file": filename,
                    "expected": expected,
                    "predicted": predicted,
                    "spoof_probability": spoof_probability,
                    "correct": is_correct,
                }
            )

            print(f"\nFile: {filename}")
            print(f"Expected: {expected.upper()}")
            print(f"Predicted: {predicted.upper()}")
            print(
                f"Spoof probability: "
                f"{spoof_probability * 100:.2f}%"
            )
            print(f"Result: {'CORRECT' if is_correct else 'WRONG'}")

        except Exception as exc:
            print(f"\nERROR processing {filename}")
            print(f"{type(exc).__name__}: {exc}")

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    total = len(results)

    print(f"Successfully evaluated: {total}/{len(audio_files)}")

    if total:
        print(f"Overall accuracy: {correct}/{total} ({correct / total * 100:.2f}%)")

    if real_total:
        print(
            f"Real recordings: "
            f"{real_correct}/{real_total} "
            f"({real_correct / real_total * 100:.2f}%)"
        )

    if fake_total:
        print(
            f"AI recordings: "
            f"{fake_correct}/{fake_total} "
            f"({fake_correct / fake_total * 100:.2f}%)"
        )

    print("\nImportant: These 10 recordings provide only an initial")
    print("comparison, not a reliable estimate of general accuracy.")


if __name__ == "__main__":
    main()