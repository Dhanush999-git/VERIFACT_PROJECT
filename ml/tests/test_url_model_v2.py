import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "najlajj453/malicious-url-distilbert"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 65)
    print("VERIFACT URL MODEL V2 TEST")
    print("=" * 65)
    print("Device:", device)
    print("Model:", MODEL_NAME)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    print("\nModel labels:", model.config.id2label)

    urls = [
        "https://www.google.com",
        "https://www.wikipedia.org",
        "https://www.microsoft.com",
        "https://github.com",
        "http://secure-login-verify.example.com/account",
        "http://192.0.2.1/update/account/verify",
        "http://example.com/download/malware.exe",
    ]

    print("\n" + "=" * 65)
    print("PREDICTIONS")
    print("=" * 65)

    for url in urls:
        inputs = tokenizer(
            url,
            return_tensors="pt",
            truncation=True,
            max_length=64,
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]

        predicted_id = int(probabilities.argmax().item())
        raw_label = model.config.id2label.get(
            predicted_id, str(predicted_id)
        )

        print(f"\nURL: {url}")
        print(f"Raw label: {raw_label}")
        print(f"Confidence: {probabilities[predicted_id].item():.2%}")

        for index, probability in enumerate(probabilities.tolist()):
            label = model.config.id2label.get(index, str(index))
            print(f"  {label}: {probability:.2%}")

    print("\nTest completed.")


if __name__ == "__main__":
    main()