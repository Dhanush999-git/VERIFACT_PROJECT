from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch


MODEL_NAME = "CrabInHoney/urlbert-tiny-v4-malicious-url-classifier"

LABELS = {
    0: "BENIGN",
    1: "DEFACEMENT",
    2: "MALWARE",
    3: "PHISHING",
}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("VERIFACT URL VERIFICATION — MODEL TEST")
    print("=" * 70)
    print(f"Device: {device}")
    print(f"Model: {MODEL_NAME}")

    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print("Loading classification model...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.to(device)
    model.eval()

    print("\nModel loaded successfully.")
    print("Model labels:", model.config.id2label)

    # Harmless examples and deliberately suspicious URL patterns.
    # These are smoke tests, not a validated accuracy benchmark.
    test_urls = [
    "wikiobits.com/Obits/TonyProudfoot",
    "http://www.824555.com/app/member/SportOption.php?uid=guest&langx=gb",
    "https://www.google.com",
    "https://www.wikipedia.org",
    "https://www.microsoft.com",
]
    print("\n" + "=" * 70)
    print("PREDICTIONS")
    print("=" * 70)

    for url in test_urls:
        inputs = tokenizer(
            url,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        )

        inputs = {key: value.to(device) for key, value in inputs.items()}

        with torch.inference_mode():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1)[0]

        predicted_index = int(torch.argmax(probabilities).item())
        predicted_label = LABELS.get(
            predicted_index,
            f"UNKNOWN_{predicted_index}",
        )

        print(f"\nURL: {url}")
        print(f"Prediction: {predicted_label}")
        print(f"Confidence: {probabilities[predicted_index].item() * 100:.2f}%")

        for index, probability in enumerate(probabilities.tolist()):
            label = LABELS.get(index, f"UNKNOWN_{index}")
            print(f"  {label}: {probability * 100:.2f}%")

    print("\n" + "=" * 70)
    print("URL MODEL TEST COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()