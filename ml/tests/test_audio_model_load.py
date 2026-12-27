import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

MODEL_ID = "Vansh180/deepfake-audio-wav2vec2"


def main():
    print("=" * 60)
    print("VeriFact Audio Model - Loading Test")
    print("=" * 60)

    print("\nPyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    print(f"\nLoading feature extractor: {MODEL_ID}")

    feature_extractor = AutoFeatureExtractor.from_pretrained(
        MODEL_ID
    )

    print("Feature extractor loaded successfully.")

    print("\nLoading pretrained audio classification model...")

    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID
    )

    model.eval()

    print("Model loaded successfully.")

    print("\nModel information:")
    print("Architecture:", model.__class__.__name__)
    print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
    print("Labels:", model.config.id2label)
    print("Sampling rate:", getattr(feature_extractor, "sampling_rate", "Unknown"))

    if torch.cuda.is_available():
        model = model.to("cuda")
        print("\nModel moved to GPU successfully.")

    print("\nRESULT: Model loading test PASSED.")
    print("No existing VeriFact modules were modified.")


if __name__ == "__main__":
    main()