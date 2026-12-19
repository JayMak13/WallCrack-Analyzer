"""Train only on a labeled dataset you own or are permitted to use."""
from __future__ import annotations

import argparse
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# Keep pretrained-weight downloads within the project instead of a user-profile
# cache, which also makes a deployment build more predictable.
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parent / ".torch"))

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from crack_ml import CLASS_NAMES, FOLDER_TO_CLASS, MODEL_PATH, PROJECT_DIR
from training_data import labeled_samples, stratified_split


class CrackDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path).convert("RGB") as image:
            return self.transform(image), target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dataset", type=Path, required=True, help="A reviewed, labeled dataset directory")
    parser.add_argument("--output", type=Path, default=PROJECT_DIR / "local_models" / "crack_classifier.pt")
    parser.add_argument("--pretrained", action="store_true", help="Explicitly download torchvision backbone weights")
    args = parser.parse_args()
    torch.manual_seed(42)
    output = args.output.resolve()
    if output == MODEL_PATH.resolve() or output.exists():
        parser.error("Choose a new output file; the legacy checkpoint and existing files will not be overwritten.")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    try:
        samples = labeled_samples(args.dataset, FOLDER_TO_CLASS, CLASS_NAMES)
        train_samples, validation_samples = stratified_split(samples, len(CLASS_NAMES))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Images: {len(samples)} | train: {len(train_samples)} | validation: {len(validation_samples)}")
    print("Class counts:", {CLASS_NAMES[key]: value for key, value in Counter(y for _, y in samples).items()})

    train_transform = transforms.Compose([
        transforms.Resize(160), transforms.RandomResizedCrop(128, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=.2, contrast=.2, saturation=.1), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(160), transforms.CenterCrop(128), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    train_loader = DataLoader(CrackDataset(train_samples, train_transform), batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(CrackDataset(validation_samples, eval_transform), batch_size=args.batch_size)
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if args.pretrained else None
    model = models.mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASS_NAMES))
    if args.pretrained:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3, weight_decay=1e-4)
    # Hairline images outnumber every other class roughly 3:1.  Balanced loss
    # prevents the model from learning to answer "hairline" too often simply
    # because it is the commonest label.
    train_counts = Counter(label for _, label in train_samples)
    class_weights = torch.tensor(
        [len(train_samples) / max(train_counts[index], 1) for index in range(len(CLASS_NAMES))],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    best_accuracy = -1.0
    best_state = None
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
        model.eval(); correct = total = 0
        with torch.inference_mode():
            for images, labels in validation_loader:
                predicted = model(images.to(device)).argmax(1).cpu()
                correct += (predicted == labels).sum().item(); total += len(labels)
        accuracy = correct / max(total, 1)
        print(f"Epoch {epoch + 1}/{args.epochs}: validation accuracy {accuracy:.1%}")
        if accuracy > best_accuracy:
            best_accuracy, best_state = accuracy, {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects an existing local checkpoint.
    with output.open("xb") as f:
        torch.save({
            "model_state_dict": best_state, "class_names": CLASS_NAMES,
            "validation_accuracy": best_accuracy, "training_images": len(samples),
            "model_version": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        }, f)
    print(f"Saved {output} (validation split accuracy: {best_accuracy:.1%}; not an independent benchmark)")



if __name__ == "__main__":
    main()
