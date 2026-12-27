from transformers import VideoMAEForVideoClassification


MODEL_NAME = "Vansh180/VideoMae-ffc23-deepfake-detector"


def main():
    model = VideoMAEForVideoClassification.from_pretrained(
        MODEL_NAME
    )

    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("Total parameters:", total)
    print(
        "Total parameters (M):",
        round(total / 1_000_000, 2),
    )

    print("Trainable parameters:", trainable)
    print(
        "Trainable parameters (M):",
        round(trainable / 1_000_000, 2),
    )


if __name__ == "__main__":
    main()