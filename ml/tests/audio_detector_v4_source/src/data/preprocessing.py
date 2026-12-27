"""
Audio preprocessing for ASVspoof 2019 LA.

Given an audio path, produces a list of fixed-length 4-second
segments at 16 kHz mono, ready to feed into Wav2Vec 2.0.

Pipeline:
    Load audio using FFmpeg
    -> Convert to mono
    -> Resample to 16 kHz
    -> Window with 50% overlap
    -> Zero-pad short clips to one full window
"""

from typing import List
import subprocess

import numpy as np
import torch


SAMPLE_RATE = 16000
WINDOW_SECONDS = 4.0
OVERLAP_RATIO = 0.5

WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)  # 64000
HOP_SAMPLES = int(
    WINDOW_SAMPLES * (1.0 - OVERLAP_RATIO)
)  # 32000


def load_audio(
    path: str,
    target_sr: int = SAMPLE_RATE,
) -> torch.Tensor:
    """
    Load audio using FFmpeg and return a 1-D mono float32
    waveform at the target sample rate.

    FFmpeg handles audio decoding, mono conversion, and
    resampling, avoiding the need for torchaudio.load().
    """

    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vn",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(target_sr),
        "pipe:1",
    ]

    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "FFmpeg was not found. Ensure FFmpeg is installed "
            "and available in your system PATH."
        ) from exc

    if result.returncode != 0:
        error_message = result.stderr.decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"FFmpeg failed to load audio '{path}'.\n"
            f"{error_message}"
        )

    if not result.stdout:
        raise ValueError(
            f"No audio samples were decoded from: {path}"
        )

    waveform_np = np.frombuffer(
        result.stdout,
        dtype=np.float32,
    ).copy()

    if waveform_np.size == 0:
        raise ValueError(
            f"Audio file contains no samples: {path}"
        )

    waveform = torch.from_numpy(waveform_np)

    return waveform


def segment_waveform(
    waveform: torch.Tensor,
    window_samples: int = WINDOW_SAMPLES,
    hop_samples: int = HOP_SAMPLES,
) -> List[torch.Tensor]:
    """
    Split a 1-D waveform into fixed-length windows with overlap.

    Short waveforms are zero-padded to one full window.
    Longer waveforms are split using the configured hop size.
    """

    if waveform.ndim != 1:
        raise ValueError(
            "Expected a 1-D waveform, but received shape "
            f"{tuple(waveform.shape)}"
        )

    if window_samples <= 0:
        raise ValueError(
            "window_samples must be greater than zero."
        )

    if hop_samples <= 0:
        raise ValueError(
            "hop_samples must be greater than zero."
        )

    n = waveform.shape[0]

    if n == 0:
        raise ValueError(
            "Cannot segment an empty waveform."
        )

    if n <= window_samples:
        padded = torch.zeros(
            window_samples,
            dtype=waveform.dtype,
        )
        padded[:n] = waveform

        return [padded]

    windows = []
    start = 0

    while start < n:
        end = start + window_samples

        if end <= n:
            windows.append(waveform[start:end])
        else:
            tail = waveform[start:]

            padded = torch.zeros(
                window_samples,
                dtype=waveform.dtype,
            )
            padded[:tail.shape[0]] = tail

            windows.append(padded)
            break

        start += hop_samples

    return windows


def preprocess(path: str) -> List[torch.Tensor]:
    """
    Full preprocessing pipeline:
    Load audio, convert to mono at 16 kHz, and create windows.
    """

    waveform = load_audio(path)

    return segment_waveform(waveform)