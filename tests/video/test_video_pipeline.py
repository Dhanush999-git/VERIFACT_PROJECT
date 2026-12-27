from pathlib import Path

from ml.services.video_service import (
    get_video_metadata,
    extract_sample_frames,
)


VIDEO_PATH = (
    Path(__file__).parent
    / "samples"
    / "test_video.mp4"
)


def main() -> None:
    print("=" * 60)
    print("VERIFACT VIDEO PIPELINE TEST")
    print("=" * 60)

    print("\n[1] Checking video metadata...")

    metadata = get_video_metadata(VIDEO_PATH)

    print(f"Duration:    {metadata.duration_sec:.2f}s")
    print(f"Resolution:  {metadata.width}x{metadata.height}")
    print(f"FPS:         {metadata.fps}")
    print(f"Frames:      {metadata.frame_count}")
    print(f"Audio:       {metadata.has_audio}")
    print(f"Video codec: {metadata.video_codec}")
    print(f"Audio codec: {metadata.audio_codec}")

    print("\n[2] Extracting sample frames...")

    frames = extract_sample_frames(
        VIDEO_PATH,
        max_frames=10,
        max_dimension=640,
    )

    print(f"Extracted:   {len(frames)} frames")

    if frames:
        print(
            "Timestamps:",
            [frame["timestamp"] for frame in frames],
        )

        print(
            "First frame:",
            frames[0]["frame"].shape,
        )

    print("\nVideo preprocessing test complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()