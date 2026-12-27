from __future__ import annotations

import cv2
import numpy as np
import torch

from transformers import (
    VideoMAEForVideoClassification,
    VideoMAEImageProcessor,
)


MODEL_NAME = "Vansh180/VideoMae-ffc23-deepfake-detector"
VIDEO_PATH = "tests/video/samples/test_video.mp4"

NUM_FRAMES = 16


def extract_video_frames(
    video_path: str,
    num_frames: int = 16,
) -> list[np.ndarray]:

    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        raise RuntimeError(
            f"Unable to open video: {video_path}"
        )

    frame_count = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    )

    if frame_count <= 0:
        capture.release()
        raise RuntimeError("Video has no readable frames.")

    indices = np.linspace(
        0,
        frame_count - 1,
        num_frames,
        dtype=int,
    )

    frames: list[np.ndarray] = []

    for index in indices:

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(index),
        )

        success, frame = capture.read()

        if not success or frame is None:
            continue

        frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB,
        )

        frames.append(frame)

    capture.release()

    if not frames:
        raise RuntimeError(
            "No frames could be extracted."
        )

    return frames


def main() -> None:

    print("=" * 60)
    print("VideoMAE Inference Test")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    print()
    print("Loading processor...")

    processor = VideoMAEImageProcessor.from_pretrained(
        MODEL_NAME
    )

    print("Processor loaded.")

    print()
    print("Loading model...")

    model = VideoMAEForVideoClassification.from_pretrained(
        MODEL_NAME
    )

    model = model.to(device)
    model.eval()

    print("Model loaded.")

    print()
    print("Extracting frames...")

    frames = extract_video_frames(
        VIDEO_PATH,
        NUM_FRAMES,
    )

    print("Frames extracted:", len(frames))

    if len(frames) < NUM_FRAMES:
        print(
            f"WARNING: requested {NUM_FRAMES} frames "
            f"but extracted {len(frames)}."
        )

    print()
    print("Preparing model input...")

    inputs = processor(
        frames,
        return_tensors="pt",
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    print("Input prepared.")

    print()
    print("Running inference...")

    with torch.no_grad():

        outputs = model(**inputs)

    logits = outputs.logits

    probabilities = torch.softmax(
        logits,
        dim=-1,
    )[0]

    predicted_index = int(
        torch.argmax(probabilities).item()
    )

    predicted_label = model.config.id2label[
        predicted_index
    ]

    print()
    print("=" * 60)
    print("RESULT")
    print("=" * 60)

    for index, probability in enumerate(probabilities):

        label = model.config.id2label[index]

        print(
            f"{label}: "
            f"{float(probability) * 100:.2f}%"
        )

    print()
    print("Predicted class:", predicted_label)
    print("Predicted index:", predicted_index)

    if device.type == "cuda":

        torch.cuda.synchronize()

        print()
        print(
            "Peak allocated VRAM:",
            round(
                torch.cuda.max_memory_allocated()
                / 1024**3,
                2,
            ),
            "GB",
        )

        print(
            "Peak reserved VRAM:",
            round(
                torch.cuda.max_memory_reserved()
                / 1024**3,
                2,
            ),
            "GB",
        )

    print()
    print("VIDEOMAE INFERENCE TEST: PASSED")


if __name__ == "__main__":
    main()