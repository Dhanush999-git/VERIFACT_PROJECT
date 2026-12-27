from pathlib import Path

import numpy as np
import soundfile as sf


AUDIO_DIR = Path(__file__).resolve().parent / "audio_samples"


def analyze_audio(file_path: Path) -> dict:
    audio, sample_rate = sf.read(file_path, dtype="float32")

    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    audio = np.asarray(audio, dtype=np.float64)

    duration = len(audio) / sample_rate
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0

    clipping_percent = (
        float(np.mean(np.abs(audio) >= 0.999) * 100)
        if len(audio)
        else 0.0
    )

    return {
        "file": file_path.name,
        "class": "AI" if "(ai)" in file_path.name.lower() else "REAL",
        "sample_rate": sample_rate,
        "duration": duration,
        "peak": peak,
        "rms": rms,
        "clipping_percent": clipping_percent,
    }


def main():
    files = sorted(AUDIO_DIR.glob("*.wav"))

    if not files:
        print(f"No WAV files found in: {AUDIO_DIR}")
        return

    results = []

    print("=" * 105)
    print("VERIFACT AUDIO — RECORDING CHARACTERISTICS")
    print("=" * 105)

    for file_path in files:
        result = analyze_audio(file_path)
        results.append(result)

        print(f"\nFile: {result['file']}")
        print(f"Class: {result['class']}")
        print(f"Sample rate: {result['sample_rate']} Hz")
        print(f"Duration: {result['duration']:.3f} seconds")
        print(f"Peak amplitude: {result['peak']:.6f}")
        print(f"RMS amplitude: {result['rms']:.6f}")
        print(f"Clipped samples: {result['clipping_percent']:.4f}%")

    print("\n" + "=" * 105)
    print("CLASS COMPARISON")
    print("=" * 105)

    for label in ("REAL", "AI"):
        group = [item for item in results if item["class"] == label]

        if not group:
            continue

        print(f"\n{label} recordings: {len(group)}")
        print(
            "Average duration: "
            f"{np.mean([item['duration'] for item in group]):.3f} seconds"
        )
        print(
            "Average RMS: "
            f"{np.mean([item['rms'] for item in group]):.6f}"
        )
        print(
            "Average peak: "
            f"{np.mean([item['peak'] for item in group]):.6f}"
        )


if __name__ == "__main__":
    main()