from __future__ import annotations

import cv2
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class VideoMetadata:
    duration_sec: float
    width: int
    height: int
    fps: float
    frame_count: int
    has_audio: bool
    video_codec: str | None = None
    audio_codec: str | None = None


def validate_video_file(video_path: str | Path) -> Path:
    """
    Validate that the supplied video exists and is non-empty.
    """
    path = Path(video_path)

    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Video path is not a file: {path}")

    if path.stat().st_size == 0:
        raise ValueError("Video file is empty.")

    return path


def _run_ffprobe(video_path: Path) -> dict[str, Any]:
    """
    Run ffprobe and return JSON metadata.
    """
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(video_path),
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed: {result.stderr.strip()}"
        )

    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "ffprobe returned invalid JSON."
        ) from exc


def _parse_fraction(value: str | None) -> float:
    """
    Parse FFprobe values such as:
        30/1
        30000/1001
    """
    if not value:
        return 0.0

    try:
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            denominator_value = float(denominator)

            if denominator_value == 0:
                return 0.0

            return float(numerator) / denominator_value

        return float(value)

    except (ValueError, ZeroDivisionError):
        return 0.0


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """
    Extract basic video metadata using FFprobe.
    """
    path = validate_video_file(video_path)

    metadata = _run_ffprobe(path)

    streams = metadata.get("streams", [])

    video_stream = next(
        (
            stream
            for stream in streams
            if stream.get("codec_type") == "video"
        ),
        None,
    )

    audio_stream = next(
        (
            stream
            for stream in streams
            if stream.get("codec_type") == "audio"
        ),
        None,
    )

    if video_stream is None:
        raise ValueError("No video stream was found.")

    format_data = metadata.get("format", {})

    duration = float(
        video_stream.get("duration")
        or format_data.get("duration")
        or 0.0
    )

    fps = _parse_fraction(
        video_stream.get("avg_frame_rate")
        or video_stream.get("r_frame_rate")
    )

    frame_count = int(
        video_stream.get("nb_frames")
        or round(duration * fps)
        if duration > 0 and fps > 0
        else 0
    )

    return VideoMetadata(
        duration_sec=round(duration, 3),
        width=int(video_stream.get("width") or 0),
        height=int(video_stream.get("height") or 0),
        fps=round(fps, 3),
        frame_count=frame_count,
        has_audio=audio_stream is not None,
        video_codec=video_stream.get("codec_name"),
        audio_codec=audio_stream.get("codec_name")
        if audio_stream
        else None,
    )
def extract_sample_frames(
    video_path: str | Path,
    max_frames: int = 20,
    max_dimension: int = 640,
) -> list[dict[str, Any]]:
    """
    Extract evenly distributed frames from a video.

    Returns:
        [
            {
                "index": int,
                "timestamp": float,
                "frame": numpy.ndarray
            }
        ]
    """
    path = validate_video_file(video_path)

    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        raise RuntimeError("Unable to open video with OpenCV.")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if fps <= 0 or frame_count <= 0:
        capture.release()
        raise RuntimeError(
            "Unable to determine video FPS or frame count."
        )

    sample_count = min(max_frames, frame_count)

    if sample_count <= 0:
        capture.release()
        return []

    if sample_count == 1:
        indices = [frame_count // 2]
    else:
        indices = [
            round(
                i * (frame_count - 1) / (sample_count - 1)
            )
            for i in range(sample_count)
        ]

    frames: list[dict[str, Any]] = []

    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)

        success, frame = capture.read()

        if not success or frame is None:
            continue

        height, width = frame.shape[:2]

        largest_dimension = max(width, height)

        if largest_dimension > max_dimension:
            scale = max_dimension / largest_dimension

            new_width = max(1, int(width * scale))
            new_height = max(1, int(height * scale))

            frame = cv2.resize(
                frame,
                (new_width, new_height),
                interpolation=cv2.INTER_AREA,
            )

        timestamp = index / fps

        frames.append(
            {
                "index": index,
                "timestamp": round(timestamp, 3),
                "frame": frame,
            }
        )

    capture.release()

    return frames

def save_sample_frames(
    video_path: str | Path,
    output_dir: str | Path,
    max_frames: int = 10,
    max_dimension: int = 640,
) -> list[Path]:
    """
    Extract sample frames and save them as JPEG files.

    This is primarily a debugging/verification utility.
    """
    frames = extract_sample_frames(
        video_path,
        max_frames=max_frames,
        max_dimension=max_dimension,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    saved_files: list[Path] = []

    for frame_data in frames:
        timestamp = frame_data["timestamp"]
        frame = frame_data["frame"]

        filename = (
            f"frame_{frame_data['index']:06d}_"
            f"{timestamp:.3f}s.jpg"
        )

        destination = output_path / filename

        success = cv2.imwrite(
            str(destination),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )

        if success:
            saved_files.append(destination)

    return saved_files