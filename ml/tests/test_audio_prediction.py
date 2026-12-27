from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_ID = "Vansh180/deepfake-audio-wav2vec2"

SAMPLES_DIR = Path(__file__).parent / "audio_samples"

TARGET_SAMPLE_RATE = 16000

AUDIO_FILES = [
    (f"Recording_{i}(real).wav", "real")
    for i in range(1, 6)
] + [
    (f"Recording_{i}(Ai).wav", "fake")
    for i in range(1, 6)
]


# ============================================================
# AUDIO DECODING WITH FFMPEG
# ============================================================

def load_audio(audio_path):
    """
    Decode an audio file through FFmpeg into mono float32
    PCM at 16 kHz. This avoids the TorchCodec dependency.
    """

    if not audio_path.is_file():
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}"
        )

    command = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", str(audio_path),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", str(TARGET_SAMPLE_RATE),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "pipe:1",
    ]

    process = subprocess.run(
        command,
        capture_output=True,
        check=False,
    )

    if process.returncode != 0:
        error_message = process.stderr.decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"FFmpeg could not decode the audio: {error_message}"
        )

    if not process.stdout:
        raise ValueError(
            "FFmpeg returned no audio samples."
        )

    waveform = np.frombuffer(
        process.stdout,
        dtype="<f4",
    ).copy()

    if waveform.size == 0:
        raise ValueError("The audio file is empty.")

    if not np.isfinite(waveform).all():
        raise ValueError(
            "Audio contains invalid numerical samples."
        )

    duration = waveform.size / TARGET_SAMPLE_RATE

    return waveform, duration


# ============================================================
# AUDIO PREDICTION
# ============================================================

def predict_audio(
    model,
    feature_extractor,
    audio_path,
    device,
):
    waveform, duration = load_audio(audio_path)

    inputs = feature_extractor(
        waveform,
        sampling_rate=TARGET_SAMPLE_RATE,
        return_tensors="pt",
        padding=True,
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        outputs = model(**inputs)

        probabilities = F.softmax(
            outputs.logits,
            dim=-1,
        )[0]

    # Use the model's actual label configuration.
    id2label = model.config.id2label

    scores = {
        str(id2label[index]).lower(): float(
            probabilities[index].item()
        )
        for index in range(len(probabilities))
    }

    predicted_label = max(scores, key=scores.get)

    return {
        "predicted": predicted_label,
        "scores": scores,
        "duration": duration,
    }


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    print("=" * 65)
    print("VERIFACT AUDIO MODEL EVALUATION")
    print("=" * 65)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("Model:", MODEL_ID)
    print("Audio directory:", SAMPLES_DIR)

    # Check the sample directory.
    if not SAMPLES_DIR.is_dir():
        raise FileNotFoundError(
            f"Audio samples directory not found: {SAMPLES_DIR}"
        )

    print("\nFiles found in audio directory:")

    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.is_file():
            print(f"  {path.name}")

    # Load the pretrained model.
    print("\nLoading feature extractor...")

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_ID
    )

    print("Loading pretrained model...")

    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID
    ).to(device)

    model.eval()

    print("Model loaded successfully.")
    print("Labels:", model.config.id2label)

    results = []
    failed_files = []

    # Evaluate each recording.
    for index, (filename, expected) in enumerate(
        AUDIO_FILES,
        start=1,
    ):
        audio_path = SAMPLES_DIR / filename

        print("\n" + "-" * 65)
        print(f"Recording {index}/{len(AUDIO_FILES)}")
        print("Filename:", filename)
        print("Expected:", expected)

        try:
            prediction = predict_audio(
                model,
                feature_extractor,
                audio_path,
                device,
            )

            predicted = prediction["predicted"]
            scores = prediction["scores"]
            correct = predicted == expected

            results.append({
                "filename": filename,
                "expected": expected,
                "predicted": predicted,
                "correct": correct,
            })

            print(
                f"Duration: {prediction['duration']:.2f} seconds"
            )

            print("\nProbabilities:")

            for label, score in scores.items():
                print(
                    f"  {label.upper()}: {score * 100:.2f}%"
                )

            print("Predicted:", predicted.upper())
            print(
                "Result:",
                "CORRECT" if correct else "INCORRECT",
            )

        except Exception as exc:
            failed_files.append({
                "filename": filename,
                "error": str(exc),
            })

            print("ERROR:", exc)

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print("Total recordings:", len(AUDIO_FILES))
    print("Successfully processed:", len(results))
    print("Failed recordings:", len(failed_files))

    if results:
        correct_count = sum(
            result["correct"] for result in results
        )

        accuracy = correct_count / len(results) * 100

        print(
            f"\nOverall accuracy: "
            f"{correct_count}/{len(results)} "
            f"({accuracy:.2f}%)"
        )

        for label in ("real", "fake"):
            class_results = [
                result
                for result in results
                if result["expected"] == label
            ]

            if class_results:
                class_correct = sum(
                    result["correct"]
                    for result in class_results
                )

                class_accuracy = (
                    class_correct / len(class_results)
                ) * 100

                print(
                    f"{label.upper()} detection: "
                    f"{class_correct}/{len(class_results)} "
                    f"({class_accuracy:.2f}%)"
                )

        print("\nCONFUSION MATRIX")

        print(
            "Real predicted REAL:",
            sum(
                r["expected"] == "real"
                and r["predicted"] == "real"
                for r in results
            ),
        )

        print(
            "Real predicted FAKE:",
            sum(
                r["expected"] == "real"
                and r["predicted"] == "fake"
                for r in results
            ),
        )

        print(
            "AI predicted REAL:",
            sum(
                r["expected"] == "fake"
                and r["predicted"] == "real"
                for r in results
            ),
        )

        print(
            "AI predicted FAKE:",
            sum(
                r["expected"] == "fake"
                and r["predicted"] == "fake"
                for r in results
            ),
        )

    if failed_files:
        print("\nFAILED FILES")

        for item in failed_files:
            print("-", item["filename"])
            print("  Reason:", item["error"])

    print("\nEvaluation completed.")
    print(
        "Accuracy applies only to successfully processed "
        "recordings in this test set."
    )


if __name__ == "__main__":
    main()