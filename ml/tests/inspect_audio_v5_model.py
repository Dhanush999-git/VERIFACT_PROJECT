from pathlib import Path
from huggingface_hub import hf_hub_download
import onnxruntime as ort

MODEL_REPO = "ayush2635/Dhwani-Multilingual-Deepfake-Audio-Detection-Model"
MODEL_FILENAME = "best_model.onnx"


def main():
    print("=" * 70)
    print("VERIFACT AUDIO V5 - MODEL INSPECTION")
    print("=" * 70)

    print("\nDownloading or locating the pretrained ONNX model...")
    print(f"Repository: {MODEL_REPO}")
    print("The model file is approximately 1.26 GB.")

    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename=MODEL_FILENAME,
    )

    model_size_gb = Path(model_path).stat().st_size / (1024 ** 3)

    print("\nModel downloaded successfully.")
    print(f"Local path: {model_path}")
    print(f"File size: {model_size_gb:.2f} GB")

    print("\nLoading ONNX model for inspection...")
    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"],
    )

    print("\nInput information:")
    for item in session.get_inputs():
        print(f"  Name: {item.name}")
        print(f"  Shape: {item.shape}")
        print(f"  Type: {item.type}")

    print("\nOutput information:")
    for item in session.get_outputs():
        print(f"  Name: {item.name}")
        print(f"  Shape: {item.shape}")
        print(f"  Type: {item.type}")

    print("\nExecution providers:")
    print(session.get_providers())

    print("\nInspection completed.")
    print("No application files or model weights were modified.")


if __name__ == "__main__":
    main()
