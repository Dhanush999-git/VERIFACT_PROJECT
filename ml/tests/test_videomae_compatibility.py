from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from transformers import VideoMAEForVideoClassification


MODEL_NAME = "Vansh180/VideoMae-ffc23-deepfake-detector"


def main():
    print("=" * 80)
    print("VERIFACT VIDEOMAE COMPATIBILITY DIAGNOSTIC")
    print("=" * 80)

    print("\n[1] Downloading checkpoint...")
    checkpoint_path = hf_hub_download(
        MODEL_NAME,
        "model.safetensors"
    )

    print(f"Checkpoint: {checkpoint_path}")

    print("\n[2] Loading raw checkpoint...")
    checkpoint = load_file(
        checkpoint_path,
        device="cpu"
    )

    print("Raw checkpoint loaded.")

    print("\n[3] Checking checkpoint bias tensors...")

    q_bias_key = (
        "videomae.encoder.layer.0."
        "attention.attention.q_bias"
    )

    v_bias_key = (
        "videomae.encoder.layer.0."
        "attention.attention.v_bias"
    )

    q_bias = checkpoint[q_bias_key]
    v_bias = checkpoint[v_bias_key]

    print(f"q_bias shape: {tuple(q_bias.shape)}")
    print(f"v_bias shape: {tuple(v_bias.shape)}")

    print("\n[4] Loading current Transformers model...")

    model = VideoMAEForVideoClassification.from_pretrained(
        MODEL_NAME
    )

    model.eval()

    print("Model loaded.")

    query_bias = (
        model
        .videomae
        .encoder
        .layer[0]
        .attention
        .attention
        .query
        .bias
    )

    key_bias = (
        model
        .videomae
        .encoder
        .layer[0]
        .attention
        .attention
        .key
        .bias
    )

    value_bias = (
        model
        .videomae
        .encoder
        .layer[0]
        .attention
        .attention
        .value
        .bias
    )

    print("\n[5] Current model bias shapes...")

    print(
        f"query.bias shape: "
        f"{tuple(query_bias.shape)}"
    )

    print(
        f"key.bias shape: "
        f"{tuple(key_bias.shape)}"
    )

    print(
        f"value.bias shape: "
        f"{tuple(value_bias.shape)}"
    )

    print("\n[6] Comparing dimensions...")

    print(
        "q_bias ↔ query.bias:",
        q_bias.shape == query_bias.shape
    )

    print(
        "v_bias ↔ value.bias:",
        v_bias.shape == value_bias.shape
    )

    print(
        "key.bias exists:",
        key_bias is not None
    )

    print("\n[7] Bias statistics...")

    print(
        f"q_bias mean: {q_bias.mean().item():.6f}"
    )

    print(
        f"q_bias std: {q_bias.std().item():.6f}"
    )

    print(
        f"v_bias mean: {v_bias.mean().item():.6f}"
    )

    print(
        f"v_bias std: {v_bias.std().item():.6f}"
    )

    print("\n[8] Current model bias statistics...")

    print(
        f"query.bias mean: "
        f"{query_bias.mean().item():.6f}"
    )

    print(
        f"query.bias std: "
        f"{query_bias.std().item():.6f}"
    )

    print(
        f"key.bias mean: "
        f"{key_bias.mean().item():.6f}"
    )

    print(
        f"key.bias std: "
        f"{key_bias.std().item():.6f}"
    )

    print(
        f"value.bias mean: "
        f"{value_bias.mean().item():.6f}"
    )

    print(
        f"value.bias std: "
        f"{value_bias.std().item():.6f}"
    )

    print("\n" + "=" * 80)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()