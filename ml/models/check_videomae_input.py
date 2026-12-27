from __future__ import annotations

import cv2
import numpy as np

from transformers import VideoMAEImageProcessor


MODEL_NAME = "Vansh180/VideoMae-ffc23-deepfake-detector"
VIDEO_PATH = "tests/video/samples/test_video.mp4"


def main():

    processor = VideoMAEImageProcessor.from_pretrained(
        MODEL_NAME
    )

    capture = cv2.VideoCapture(VIDEO_PATH)

    frame_count = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    indices = np.linspace(
        0,
        frame_count - 1,
        16,
        dtype=int,
    )

    frames = []

    for index in indices:

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            int(index),
        )

        success, frame = capture.read()

        if success:
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            frames.append(frame)

    capture.release()

    inputs = processor(
        frames,
        return_tensors="pt",
    )

    print("Input keys:", list(inputs.keys()))

    for key, value in inputs.items():
        print(
            key,
            "shape:",
            tuple(value.shape),
            "dtype:",
            value.dtype,
        )


if __name__ == "__main__":
    main()
    