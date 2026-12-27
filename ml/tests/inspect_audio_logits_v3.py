import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
)

MODEL_NAME = "MelodyMachine/Deepfake-audio-detection-V2"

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
        check=True,
    )

    waveform = np.frombuffer(
        result.stdout,
        dtype=np.float32,
    ).copy()

    if waveform.size == 0:
        raise ValueError(f"Empty audio: {path.name}")

    return waveform


def main():
    print("Loading model...")

    extractor = AutoFeatureExtractor.from_pretrained(MODEL_NAME)

    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_NAME
    ).to(DEVICE)

    model.eval()

    print("Label mapping:", model.config.id2label)
    print("Device:", DEVICE)

    audio_files = sorted(
        path
        for path in AUDIO_DIR.glob("*")
        if path.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
        and ("(real)" in path.name.lower()
             or "(ai)" in path.name.lower())
    )

    if not audio_files:
        raise FileNotFoundError(
            f"No labelled recordings found in {AUDIO_DIR}"
        )

    collected_logits = []

    print("\nEvaluating recordings...\n")

    for path in audio_files:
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

        logits_list = logits.cpu().tolist()
        probabilities_list = probabilities.cpu().tolist()

        collected_logits.append(logits_list)

        print(f"File: {path.name}")
        print(f"  Logits: {logits_list}")
        print(f"  Probabilities: {probabilities_list}")
        print("-" * 60)

    logits_array = np.asarray(collected_logits, dtype=np.float64)

    print("\n" + "=" * 60)
    print("CROSS-RECORDING OUTPUT ANALYSIS")
    print("=" * 60)

    print("Recordings processed:", len(logits_array))
    print("Logit minimum by class:", logits_array.min(axis=0))
    print("Logit maximum by class:", logits_array.max(axis=0))
    print("Logit standard deviation by class:", logits_array.std(axis=0))
    print(
        "Maximum absolute logit difference across recordings:",
        float(np.max(np.abs(logits_array - logits_array[0])))
    )

    print(
        "\nNote: Similar outputs are evidence of limited discrimination "
        "on these samples, not proof of the underlying cause."
    )


if __name__ == "__main__":
    main()