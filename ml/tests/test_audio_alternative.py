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

MODEL_ID = "garystafford/wav2vec2-deepfake-voice-detector"

SAMPLES_DIR = Path(__file__).parent / "audio_samples"

SAMPLE_RATE = 16000

AUDIO_FILES = [
    (f"Recording_{i}(real).wav", "real")
    for i in range(1, 6)
] + [
    (f"Recording_{i}(Ai).wav", "fake")
    for i in range(1, 6)
]


# ============================================================
# AUDIO DECODING
# ============================================================

def load_audio(audio_path):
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
        "-ar", str(SAMPLE_RATE),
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
        raise RuntimeError(
            process.stderr.decode(
                "utf-8",
                errors="replace",
            )
        )

    waveform = np.frombuffer(
        process.stdout,
        dtype="<f4",
    ).copy()

    if waveform.size == 0:
        raise ValueError("No audio samples decoded.")

    if not np.isfinite(waveform).all():
        raise ValueError(
            "Audio contains invalid numerical samples."
        )

    return waveform


# ============================================================
# PREDICTION
# ============================================================

def predict_audio(
    waveform,
    feature_extractor,
    model,
    device,
):
    inputs = feature_extractor(
        waveform,
        sampling_rate=SAMPLE_RATE,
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

    labels = model.config.id2label

    scores = {
        str(labels[index]).lower(): float(
            probabilities[index].item()
        )
        for index in range(len(probabilities))
    }

    predicted = max(scores, key=scores.get)

    return predicted, scores


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    print("=" * 70)
    print("VERIFACT - ALTERNATIVE AUDIO DETECTOR")
    print("=" * 70)

    print("Model:", MODEL_ID)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.reset_peak_memory_stats()

    print("\nLoading feature extractor...")

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_ID
    )

    print("Loading alternative pretrained model...")

    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID
    )

    model = model.to(device)
    model.eval()

    print("Model loaded successfully.")
    print("Architecture:", model.__class__.__name__)
    print("Labels:", model.config.id2label)
    print(
        "Parameters:",
        f"{sum(p.numel() for p in model.parameters()):,}",
    )

    if torch.cuda.is_available():
        allocated = (
            torch.cuda.memory_allocated() / (1024 ** 3)
        )

        print(f"GPU memory allocated: {allocated:.2f} GB")

    print("\nEvaluating existing recordings...")

    results = []
    failures = []

    for index, (filename, expected) in enumerate(
        AUDIO_FILES,
        start=1,
    ):
        path = SAMPLES_DIR / filename

        print("\n" + "-" * 70)
        print(f"Recording {index}/{len(AUDIO_FILES)}")
        print("Filename:", filename)
        print("Expected:", expected.upper())

        try:
            waveform = load_audio(path)

            duration = len(waveform) / SAMPLE_RATE

            print(f"Duration: {duration:.2f} seconds")

            # This model's documented training clips were
            # 2.5-13 seconds. Our existing clips are 2 seconds,
            # so flag this domain difference in the results.
            if duration < 2.5:
                print(
                    "WARNING: Clip is shorter than the "
                    "documented training range (2.5-13 seconds)."
                )

            predicted, scores = predict_audio(
                waveform,
                feature_extractor,
                model,
                device,
            )

            correct = predicted == expected

            results.append({
                "filename": filename,
                "expected": expected,
                "predicted": predicted,
                "correct": correct,
            })

            print("\nProbabilities:")

            for label, score in scores.items():
                print(f"  {label.upper()}: {score * 100:.2f}%")

            print("Predicted:", predicted.upper())
            print(
                "Result:",
                "CORRECT" if correct else "INCORRECT",
            )

        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            message = (
                "GPU ran out of memory. "
                "Stop the test and report this error."
            )

            failures.append((filename, message))
            print("ERROR:", message)

            # Do not repeatedly retry a model that cannot fit.
            break

        except Exception as exc:
            failures.append((filename, str(exc)))
            print("ERROR:", exc)

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 70)
    print("ALTERNATIVE MODEL EVALUATION SUMMARY")
    print("=" * 70)

    print("Total files configured:", len(AUDIO_FILES))
    print("Successfully processed:", len(results))
    print("Failed files:", len(failures))

    if results:
        correct_count = sum(
            result["correct"] for result in results
        )

        print(
            f"\nAccuracy: {correct_count}/{len(results)} "
            f"({100 * correct_count / len(results):.2f}%)"
        )

        for label in ("real", "fake"):
            group = [
                result for result in results
                if result["expected"] == label
            ]

            if group:
                correct = sum(
                    result["correct"] for result in group
                )

                print(
                    f"{label.upper()} detection: "
                    f"{correct}/{len(group)} "
                    f"({100 * correct / len(group):.2f}%)"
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

    if failures:
        print("\nFAILURES")

        for filename, error in failures:
            print(f"{filename}: {error}")

    if torch.cuda.is_available():
        peak_memory = (
            torch.cuda.max_memory_allocated()
            / (1024 ** 3)
        )

        print(f"\nPeak GPU memory allocated: {peak_memory:.2f} GB")

    print("\nEvaluation finished.")
    print("No existing production modules were modified.")


if __name__ == "__main__":
    main()