from pathlib import Path
import subprocess
import json

import numpy as np

SAMPLES_DIR = Path(__file__).parent / "audio_samples"


def inspect_audio(path):
    # Read the original file's metadata.
    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "a:0",
        "-show_entries",
        "stream=sample_rate,channels,codec_name,bits_per_sample",
        "-show_entries",
        "format=duration,size",
        "-of", "json",
        str(path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )

    metadata = json.loads(result.stdout)

    # Decode to mono float32 at 16 kHz for comparable measurements.
    command = [
        "ffmpeg",
        "-nostdin",
        "-v", "error",
        "-i", str(path),
        "-map", "0:a:0",
        "-ac", "1",
        "-ar", "16000",
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "pipe:1",
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        check=True,
    )

    audio = np.frombuffer(
        result.stdout,
        dtype="<f4",
    ).copy()

    if audio.size == 0:
        raise ValueError("No audio samples found.")

    rms = float(np.sqrt(np.mean(audio ** 2)))
    peak = float(np.max(np.abs(audio)))

    # Count samples very close to the digital limits.
    clipping_ratio = float(
        np.mean(np.abs(audio) >= 0.999)
    )

    return {
        "metadata": metadata,
        "duration": len(audio) / 16000,
        "rms": rms,
        "peak": peak,
        "clipping_percent": clipping_ratio * 100,
        "mean": float(np.mean(audio)),
        "std": float(np.std(audio)),
    }


def main():
    print("=" * 90)
    print("VERIFACT AUDIO SAMPLE ANALYSIS")
    print("=" * 90)

    if not SAMPLES_DIR.is_dir():
        raise FileNotFoundError(SAMPLES_DIR)

    for path in sorted(SAMPLES_DIR.glob("*.wav")):
        expected = (
            "FAKE" if "(Ai)" in path.name else "REAL"
        )

        print("\n" + "-" * 90)
        print("File:", path.name)
        print("Expected class:", expected)

        try:
            info = inspect_audio(path)

            metadata = info["metadata"]
            streams = metadata.get("streams", [])
            audio_stream = streams[0] if streams else {}

            print(
                "Original sample rate:",
                audio_stream.get("sample_rate", "unknown"),
            )
            print(
                "Original channels:",
                audio_stream.get("channels", "unknown"),
            )
            print(
                "Original codec:",
                audio_stream.get("codec_name", "unknown"),
            )
            print(
                "File size:",
                metadata.get("format", {}).get("size", "unknown"),
                "bytes",
            )
            print(f"Duration: {info['duration']:.3f} seconds")
            print(f"RMS amplitude: {info['rms']:.6f}")
            print(f"Peak amplitude: {info['peak']:.6f}")
            print(
                f"Clipping samples: "
                f"{info['clipping_percent']:.4f}%"
            )
            print(f"Mean amplitude: {info['mean']:.6f}")
            print(f"Standard deviation: {info['std']:.6f}")

        except Exception as exc:
            print("ERROR:", exc)

    print("\nAnalysis complete. No files were modified.")


if __name__ == "__main__":
    main()