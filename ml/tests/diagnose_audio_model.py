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
    "Recording_1(real).wav",
    "Recording_1(Ai).wav",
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

    waveform = np.frombuffer(
        result.stdout,
        dtype="<f4",
    ).copy()

    if waveform.size == 0:
        raise ValueError("No audio samples decoded.")

    return waveform


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 65)
    print("VERIFACT AUDIO MODEL DIAGNOSTICS")
    print("=" * 65)

    print("PyTorch:", torch.__version__)
    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading model...")

    extractor = AutoFeatureExtractor.from_pretrained(MODEL_ID)

    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID
    ).to(device)

    model.eval()

    print("\nMODEL CONFIGURATION")
    print("-" * 65)
    print("Architecture:", model.__class__.__name__)
    print("Labels:", model.config.id2label)
    print("Number of labels:", model.config.num_labels)
    print("Expected sample rate:", SAMPLE_RATE)
    print("Extractor:", extractor.__class__.__name__)
    print("Extractor configuration:")
    print(extractor)

    for filename in TEST_FILES:
        path = SAMPLES_DIR / filename

        print("\n" + "=" * 65)
        print("FILE:", filename)

        if not path.is_file():
            print("ERROR: File not found.")
            continue

        waveform = load_audio(path)

        print("Sample count:", len(waveform))
        print("Duration:", f"{len(waveform) / SAMPLE_RATE:.3f}s")
        print("Minimum amplitude:", float(waveform.min()))
        print("Maximum amplitude:", float(waveform.max()))
        print("Mean amplitude:", float(waveform.mean()))
        print("RMS amplitude:", float(np.sqrt(np.mean(waveform ** 2))))
        print("Standard deviation:", float(waveform.std()))

        inputs = extractor(
            waveform,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,
        )

        print("\nEXTRACTOR OUTPUT")

        for key, value in inputs.items():
            print(
                f"{key}: shape={tuple(value.shape)}, "
                f"dtype={value.dtype}"
            )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            outputs = model(**inputs)

            logits = outputs.logits[0]
            probabilities = F.softmax(logits, dim=-1)

        print("\nRAW LOGITS:", logits.cpu().tolist())
        print("SOFTMAX PROBABILITIES:")

        for index, probability in enumerate(probabilities):
            label = model.config.id2label.get(
                index,
                str(index),
            )

            print(
                f"  Index {index} | {label}: "
                f"{probability.item() * 100:.4f}%"
            )

    print("\nDiagnostic completed.")
    print("No existing modules or model weights were modified.")


if __name__ == "__main__":
    main()