"""Train, evaluate, and run a four-class grape leaf classifier."""

import argparse
import json
from pathlib import Path

CLASSES = ["downy_mildew", "erineum_mite", "healthy", "powdery_mildew"]


def image_transform(training=False):
    from torchvision import transforms

    spatial = (
        [transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()]
        if training
        else [transforms.Resize(256), transforms.CenterCrop(224)]
    )
    return transforms.Compose([
        *spatial,
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_split(directory, batch_size, training=False):
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

    dataset = ImageFolder(directory, transform=image_transform(training))
    if dataset.classes != CLASSES:
        raise ValueError(f"{directory}: expected class folders {CLASSES}")
    return DataLoader(dataset, batch_size=batch_size, shuffle=training)


def build_model(pretrained=False):
    from torch import nn
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    return model


def evaluate(model, loader, device):
    import torch
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    model.eval()
    expected, predicted = [], []
    with torch.inference_mode():
        for images, labels in loader:
            expected.extend(labels.tolist())
            predicted.extend(model(images.to(device)).argmax(dim=1).cpu().tolist())

    labels = list(range(len(CLASSES)))
    return {
        "images": len(expected),
        "accuracy": accuracy_score(expected, predicted),
        "macro_f1": f1_score(
            expected, predicted, labels=labels, average="macro", zero_division=0
        ),
        "per_class": classification_report(
            expected, predicted, labels=labels, target_names=CLASSES,
            output_dict=True, zero_division=0,
        ),
    }


def train(args, device):
    import torch
    from torch import nn

    if min(args.head_epochs, args.fine_tune_epochs, args.batch_size) < 1:
        raise ValueError("Epoch counts and batch size must be positive.")

    torch.manual_seed(args.seed)
    training = load_split(args.data / "train", args.batch_size, training=True)
    validation = load_split(args.data / "val", args.batch_size)
    model = build_model(pretrained=True).to(device)
    loss_function = nn.CrossEntropyLoss()
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_f1 = -1.0

    stages = [(True, args.head_epochs, 1e-3), (False, args.fine_tune_epochs, 1e-4)]
    for frozen, epochs, learning_rate in stages:
        model.features.requires_grad_(not frozen)
        optimizer = torch.optim.AdamW(
            filter(lambda parameter: parameter.requires_grad, model.parameters()),
            lr=learning_rate,
        )
        for epoch in range(1, epochs + 1):
            model.train()
            if frozen:
                model.features.eval()
            for images, labels in training:
                optimizer.zero_grad()
                logits = model(images.to(device))
                loss_function(logits, labels.to(device)).backward()
                optimizer.step()
            score = evaluate(model, validation, device)["macro_f1"]
            stage = "head" if frozen else "fine-tune"
            print(f"{stage} epoch {epoch}/{epochs}: validation macro F1 {score:.4f}")
            if score > best_f1:
                best_f1 = score
                torch.save({"weights": model.state_dict(), "classes": CLASSES}, args.checkpoint)


def predict(model, path, device):
    import torch
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        tensor = image_transform()(ImageOps.exif_transpose(image).convert("RGB"))
    model.eval()
    with torch.inference_mode():
        scores = model(tensor.unsqueeze(0).to(device)).softmax(dim=1).cpu()[0]
    return {
        "label": CLASSES[scores.argmax().item()],
        "scores": dict(zip(CLASSES, scores.tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train", help="Fit and save the best validation model.")
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--head-epochs", type=int, default=5)
    fit.add_argument("--fine-tune-epochs", type=int, default=15)
    fit.add_argument("--seed", type=int, default=42)

    score = commands.add_parser("evaluate", help="Score a labeled split.")
    score.add_argument("--split", type=Path, required=True)
    image = commands.add_parser("predict", help="Classify one image.")
    image.add_argument("--image", type=Path, required=True)

    for command in (fit, score, image):
        command.add_argument("--checkpoint", type=Path, required=True)
    for command in (fit, score):
        command.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "train":
        train(args, device)
        return

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("classes") != CLASSES:
        parser.error("checkpoint does not contain the expected class mapping")
    model = build_model()
    model.load_state_dict(checkpoint["weights"])
    model.to(device)
    if args.command == "evaluate":
        result = evaluate(model, load_split(args.split, args.batch_size), device)
    else:
        result = predict(model, args.image, device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
