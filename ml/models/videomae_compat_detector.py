from typing import List

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import (
    VideoMAEImageProcessor,
    VideoMAEForVideoClassification,
)


MODEL_NAME = "Vansh180/VideoMae-ffc23-deepfake-detector"


class VideoMAECompatDetector:

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(
            f"Loading compatible VideoMAE on "
            f"{self.device}"
        )

        self.processor = (
            VideoMAEImageProcessor.from_pretrained(
                MODEL_NAME
            )
        )

        # Load the normal architecture.
        self.model = (
            VideoMAEForVideoClassification
            .from_pretrained(MODEL_NAME)
        )

        # Download the original checkpoint.
        checkpoint_path = hf_hub_download(
            MODEL_NAME,
            "model.safetensors"
        )

        checkpoint = load_file(
            checkpoint_path,
            device="cpu"
        )

        # Restore q_bias -> query.bias
        # and v_bias -> value.bias.
        for layer_index in range(12):

            q_key = (
                f"videomae.encoder.layer."
                f"{layer_index}."
                f"attention.attention.q_bias"
            )

            v_key = (
                f"videomae.encoder.layer."
                f"{layer_index}."
                f"attention.attention.v_bias"
            )

            query_bias = (
                self.model
                .videomae
                .encoder
                .layer[layer_index]
                .attention
                .attention
                .query
                .bias
            )

            value_bias = (
                self.model
                .videomae
                .encoder
                .layer[layer_index]
                .attention
                .attention
                .value
                .bias
            )

            query_bias.data.copy_(
                checkpoint[q_key]
            )

            value_bias.data.copy_(
                checkpoint[v_key]
            )

        self.model.to(self.device)
        self.model.eval()

        self.labels = {
            0: "real",
            1: "fake",
        }

        print(
            "Checkpoint q_bias/v_bias restored."
        )

    @torch.inference_mode()
    def predict(self, frames: List):

        inputs = self.processor(
            list(frames),
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        outputs = self.model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1,
        )[0]

        real_probability = float(
            probabilities[0].item()
        )

        fake_probability = float(
            probabilities[1].item()
        )

        predicted_index = int(
            torch.argmax(probabilities).item()
        )

        return {
            "real_probability": real_probability,
            "fake_probability": fake_probability,
            "predicted_class": self.labels[
                predicted_index
            ],
            "predicted_index": predicted_index,
        }   