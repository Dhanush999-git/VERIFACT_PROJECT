from pathlib import Path
import subprocess

import numpy as np
import torch
import torch.nn.functional as F

from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
)

MODEL_ID = "Vansh180/deepfake-audio-wav2vec2"
SAMPLES_DIR = Path(__file__).parent / "audio_samples"
SAMPLE_RATE = 16000

TEST_FILES = [
    ("Recording_1(real).wav", "real"),
    ("Recording_1(Ai).wav", "fake"),
    ("Recording_2(real).wav", "real"),
    ("Recording_2(Ai).wav", "fake"),
]


def load_audio(path):
    command = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", str(path),
        "-map", "0:a:0",
        "-vn",
        "-ac", "1",
        "-ar", str(SAMPLE_RATE),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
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

    audio = np.frombuffer(
        result.stdout,
        dtype="<f4",
    ).copy()

    if audio.size == 0:
        raise ValueError("No audio samples decoded.")

    return audio


def predict(audio, extractor, model, device):
    inputs = extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        logits = model(**inputs).logits[0]
        probabilities = F.softmax(logits, dim=-1)

    labels = model.config.id2label

    return {
        str(labels[i]).lower(): probabilities[i].item()
        for i in range(len(probabilities))
    }


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Loading model:", MODEL_ID)

    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)

    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID
    ).to(device)

    model.eval()

    print("Labels:", model.config.id2label)
    print("Device:", device)

    for filename, expected in TEST_FILES:
        path = SAMPLES_DIR / filename

        print("\n" + "=" * 60)
        print("File:", filename)
        print("Expected:", expected.upper())

        try:
            original = load_audio(path)

            # Experiment A: original waveform.
            original_scores = predict(
                original,
                extractor,
                model,
                device,
            )

            # Experiment B: normalize waveform RMS to 0.1.
            # This is a diagnostic comparison, not a claimed fix.
            rms = float(np.sqrt(np.mean(original ** 2)))

            if rms > 1e-8:
                normalized = original * (0.1 / rms)
                normalized = np.clip(
                    normalized, -1.0, 1.0
                ).astype(np.float32)
            else:
                normalized = original.copy()

            normalized_scores = predict(
                normalized,
                extractor,
                model,
                device,
            )

            for name, scores in [
                ("Original waveform", original_scores),
                ("RMS-normalized waveform", normalized_scores),
            ]:
                prediction = max(scores, key=scores.get)

                print(f"\n{name}:")
                print(
                    f"  REAL: {scores.get('real', 0) * 100:.2f}%"
                )
                print(
                    f"  FAKE: {scores.get('fake', 0) * 100:.2f}%"
                )
                print("  Prediction:", prediction.upper())

        except Exception as exc:
            print("ERROR:", exc)

    print("\nNormalization comparison completed.")
    print("No production modules were modified.")


if __name__ == "__main__":
    main()