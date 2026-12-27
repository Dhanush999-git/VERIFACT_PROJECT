from transformers import AutoConfig

MODEL_NAME = "Vansh180/VideoMae-ffc23-deepfake-detector"


def main() -> None:
    print("Loading VideoMAE configuration...")

    config = AutoConfig.from_pretrained(MODEL_NAME)

    print("Model:", MODEL_NAME)
    print("Architecture:", config.architectures)
    print("Model type:", config.model_type)
    print("Number of labels:", config.num_labels)
    print("Labels:", config.id2label)

    print("Configuration test: PASSED")


if __name__ == "__main__":
    main()