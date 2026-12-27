import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
)


MODEL_NAME = "Sara1708/deepfake-audio-wav2vec2"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AUDIO_DIR = PROJECT_ROOT / "ml" / "tests" / "audio_samples"

SAMPLE_RATE = 16000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_audio(path: Path) -> np.ndarray:
    command = [
        "ffmpeg",
        "-v", "error",
        "-i", str(path),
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
        raise RuntimeError(
            result.stderr.decode("utf-8", errors="replace")
        )

    waveform = np.frombuffer(
        result.stdout,
        dtype=np.float32,
    ).copy()

    if waveform.size == 0:
        raise ValueError(f"No audio samples decoded: {path.name}")

    return waveform


def get_ground_truth(filename: str):
    name = filename.lower()

    if "(real)" in name:
        return "real"

    if "(ai)" in name:
        return "fake"

    return None


def get_class_ids(model):
    id2label = model.config.id2label

    print("\nModel labels:", id2label)

    real_ids = []
    fake_ids = []

    for class_id, label in id2label.items():
        label = str(label).strip().lower()

        if any(word in label for word in (
            "fake", "spoof", "synthetic", "generated"
        )):
            fake_ids.append(int(class_id))

        elif any(word in label for word in (
            "real", "bonafide", "bona fide", "genuine"
        )):
            real_ids.append(int(class_id))

    if len(real_ids) != 1 or len(fake_ids) != 1:
        raise RuntimeError(
            "Could not confidently identify REAL and FAKE classes. "
            f"Model labels: {id2label}"
        )

    return real_ids[0], fake_ids[0]


def main():
    print("=" * 65)
    print("VERIFACT AUDIO MODEL V4 — EVALUATION")
    print("=" * 65)

    print("Model:", MODEL_NAME)
    print("Device:", DEVICE)
    print("Audio directory:", AUDIO_DIR)

    if not AUDIO_DIR.exists():
        raise FileNotFoundError(AUDIO_DIR)

    files = sorted(
        path
        for path in AUDIO_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in {
            ".wav", ".mp3", ".flac", ".ogg", ".m4a"
        }
        and get_ground_truth(path.name) is not None
    )

    if not files:
        raise FileNotFoundError(
            "No labelled recordings were found."
        )

    print("Recordings found:", len(files))

    print("\nLoading feature extractor...")
    extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)

    print("Loading model...")
    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    model.eval()

    real_id, fake_id = get_class_ids(model)

    results = []

    for path in files:
        expected = get_ground_truth(path.name)

        try:
            waveform = load_audio(path)

            inputs = extractor(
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
                logits = model(**inputs).logits.float()[0]
                probabilities = torch.softmax(logits, dim=-1)

            real_probability = float(
                probabilities[real_id].item()
            )
            fake_probability = float(
                probabilities[fake_id].item()
            )

            predicted = (
                "fake"
                if fake_probability > real_probability
                else "real"
            )

            correct = predicted == expected

            results.append({
                "filename": path.name,
                "expected": expected,
                "predicted": predicted,
                "real_probability": real_probability,
                "fake_probability": fake_probability,
                "correct": correct,
            })

            print(f"\nFile: {path.name}")
            print(f"  Expected: {expected.upper()}")
            print(f"  Predicted: {predicted.upper()}")
            print(f"  REAL probability: {real_probability:.6%}")
            print(f"  FAKE probability: {fake_probability:.6%}")
            print(f"  Logits: {logits.cpu().tolist()}")
            print(f"  Correct: {'YES' if correct else 'NO'}")

        except Exception as exc:
            print(f"\nERROR processing {path.name}: {exc}")

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)

    if not results:
        raise RuntimeError("No predictions completed successfully.")

    correct_count = sum(item["correct"] for item in results)
    accuracy = correct_count / len(results)

    real_results = [
        item for item in results
        if item["expected"] == "real"
    ]

    fake_results = [
        item for item in results
        if item["expected"] == "fake"
    ]

    real_correct = sum(
        item["correct"] for item in real_results
    )

    fake_correct = sum(
        item["correct"] for item in fake_results
    )

    print(f"Successful predictions: {len(results)}")
    print(f"Correct predictions: {correct_count}/{len(results)}")
    print(f"Overall accuracy: {accuracy:.2%}")

    if real_results:
        print(
            f"Real accuracy: {real_correct}/{len(real_results)} "
            f"({real_correct / len(real_results):.2%})"
        )

    if fake_results:
        print(
            f"AI accuracy: {fake_correct}/{len(fake_results)} "
            f"({fake_correct / len(fake_results):.2%})"
        )

    print(
        "\nNote: These metrics describe only your available recordings. "
        "They do not establish general detection accuracy."
    )


if __name__ == "__main__":
    main()
    