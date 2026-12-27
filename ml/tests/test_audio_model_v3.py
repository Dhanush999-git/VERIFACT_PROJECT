import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

MODEL_NAME = "MelodyMachine/Deepfake-audio-detection-V2"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = PROJECT_ROOT / "ml" / "tests" / "audio_samples"

SAMPLE_RATE = 16000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------
# Audio loading
# ---------------------------------------------------------

def load_audio(audio_path: Path) -> np.ndarray:
    """
    Decode an audio file using FFmpeg into mono, 16 kHz,
    32-bit floating-point PCM.

    FFmpeg is used to avoid depending on TorchCodec.
    """

    command = [
        "ffmpeg",
        "-v", "error",
        "-i", str(audio_path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "pipe:1",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        check=False,
    )

    if result.returncode != 0:
        error = result.stderr.decode(
            "utf-8", errors="replace"
        )
        raise RuntimeError(
            f"FFmpeg failed for {audio_path.name}:\n{error}"
        )

    waveform = np.frombuffer(
        result.stdout,
        dtype=np.float32,
    ).copy()

    if waveform.size == 0:
        raise ValueError(
            f"No audio samples decoded from {audio_path.name}"
        )

    if not np.isfinite(waveform).all():
        raise ValueError(
            f"Non-finite audio samples found in {audio_path.name}"
        )

    return waveform


# ---------------------------------------------------------
# Ground-truth labels
# ---------------------------------------------------------

def get_ground_truth(filename: str):
    """
    Expected filenames:
        Recording_1(real).wav
        Recording_1(Ai).wav

    Returns:
        0 = real
        1 = AI-generated

    Unknown filenames are excluded from scoring.
    """

    name = filename.lower()

    if "(real)" in name:
        return 0

    if "(ai)" in name:
        return 1

    return None


# ---------------------------------------------------------
# Model label interpretation
# ---------------------------------------------------------

def identify_class_ids(model):
    """
    Infer real/fake label IDs from model configuration.

    Stop rather than silently assuming an unknown label mapping.
    """

    id2label = model.config.id2label

    print("\nModel label configuration:")
    print(id2label)

    real_ids = []
    fake_ids = []

    for class_id, label in id2label.items():
        normalized = str(label).strip().lower()

        if any(
            word in normalized
            for word in ["fake", "spoof", "synthetic", "generated"]
        ):
            fake_ids.append(int(class_id))

        elif any(
            word in normalized
            for word in ["real", "bonafide", "bona fide", "genuine"]
        ):
            real_ids.append(int(class_id))

    if len(real_ids) != 1 or len(fake_ids) != 1:
        raise RuntimeError(
            "Could not confidently identify the REAL and AI class IDs. "
            f"Model labels: {id2label}. "
            "Do not guess the class mapping."
        )

    if real_ids[0] == fake_ids[0]:
        raise RuntimeError("REAL and AI class IDs unexpectedly match.")

    return real_ids[0], fake_ids[0]


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

def main():
    print("=" * 65)
    print("VERIFACT AUDIO MODEL V3 — LOCAL EVALUATION")
    print("=" * 65)

    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Audio folder: {AUDIO_DIR}")

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(
            f"Audio sample directory not found: {AUDIO_DIR}"
        )

    audio_files = sorted(
        path
        for path in AUDIO_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
        and get_ground_truth(path.name) is not None
    )

    if not audio_files:
        raise FileNotFoundError(
            "No supported audio files with (real) or (Ai) "
            "in their filenames were found."
        )

    print(f"\nFound {len(audio_files)} labelled audio files.")

    print("\nLoading feature extractor...")
    feature_extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME
    )

    print("Loading pretrained model...")
    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)
    model.eval()

    real_id, fake_id = identify_class_ids(model)

    results = []
    errors = []

    print("\nStarting predictions...\n")

    for audio_path in audio_files:
        ground_truth = get_ground_truth(audio_path.name)

        try:
            waveform = load_audio(audio_path)

            inputs = feature_extractor(
                waveform,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                padding=True,
            )

            inputs = {
                key: value.to(DEVICE)
                for key, value in inputs.items()
            }

            with torch.inference_mode():
                outputs = model(**inputs)
                probabilities = torch.softmax(
                    outputs.logits.float(),
                    dim=-1,
                )[0]

            real_probability = float(probabilities[real_id].item())
            fake_probability = float(probabilities[fake_id].item())

            predicted_class = (
                1 if fake_probability > real_probability else 0
            )

            correct = predicted_class == ground_truth

            result = {
                "filename": audio_path.name,
                "ground_truth": ground_truth,
                "prediction": predicted_class,
                "real_probability": real_probability,
                "fake_probability": fake_probability,
                "correct": correct,
                "duration": len(waveform) / SAMPLE_RATE,
            }

            results.append(result)

            expected_label = (
                "AI" if ground_truth == 1 else "REAL"
            )
            predicted_label = (
                "AI" if predicted_class == 1 else "REAL"
            )

            print(f"File: {audio_path.name}")
            print(f"  Duration: {result['duration']:.2f} seconds")
            print(f"  Expected: {expected_label}")
            print(f"  Predicted: {predicted_label}")
            print(f"  REAL probability: {real_probability:.2%}")
            print(f"  AI probability:   {fake_probability:.2%}")
            print(f"  Correct: {'YES' if correct else 'NO'}")
            print("-" * 65)

        except Exception as exc:
            errors.append((audio_path.name, str(exc)))
            print(f"ERROR: {audio_path.name}")
            print(f"  {exc}")
            print("-" * 65)

    # -----------------------------------------------------
    # Metrics
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    total = len(results)

    if total == 0:
        print("No predictions completed successfully.")
        raise RuntimeError("Evaluation produced no usable predictions.")

    correct_count = sum(
        result["correct"] for result in results
    )

    accuracy = correct_count / total

    real_results = [
        result for result in results
        if result["ground_truth"] == 0
    ]

    ai_results = [
        result for result in results
        if result["ground_truth"] == 1
    ]

    real_accuracy = (
        sum(result["correct"] for result in real_results)
        / len(real_results)
        if real_results else 0.0
    )

    ai_accuracy = (
        sum(result["correct"] for result in ai_results)
        / len(ai_results)
        if ai_results else 0.0
    )

    print(f"Successful predictions: {total}")
    print(f"Prediction errors: {len(errors)}")
    print(f"Correct predictions: {correct_count}/{total}")
    print(f"Overall accuracy: {accuracy:.2%}")
    print(
        f"Real recording accuracy: "
        f"{real_accuracy:.2%} "
        f"({sum(r['correct'] for r in real_results)}/{len(real_results)})"
        if real_results else "No real recordings scored."
    )
    print(
        f"AI recording accuracy: "
        f"{ai_accuracy:.2%} "
        f"({sum(r['correct'] for r in ai_results)}/{len(ai_results)})"
        if ai_results else "No AI recordings scored."
    )

    if errors:
        print("\nFiles with errors:")
        for filename, message in errors:
            print(f"- {filename}: {message}")

    print("\nImportant:")
    print(
        "These results measure performance only on your available "
        "recordings. They do not establish general real-world accuracy."
    )


if __name__ == "__main__":
    main()