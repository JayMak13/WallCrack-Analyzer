"""Evaluate the trained classifier on the deterministic held-out split.

Use only a reviewed, local checkpoint and labeled dataset.
The output intentionally includes per-class recall, because headline accuracy
can hide a model that ignores a less-common crack category.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from crack_ml import CLASS_NAMES, FOLDER_TO_CLASS, MIN_TORCH_VERSION, MODEL_PATH, build_model
from train_model import CrackDataset
from training_data import labeled_samples, stratified_split, read_checkpoint, validation_metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    try:
        release = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[^\s]+)?", str(torch.__version__))
        if not release or tuple(map(int, release.groups())) < MIN_TORCH_VERSION:
            raise ValueError("Install the supported PyTorch version from requirements-ml.txt.")
        checkpoint = torch.load(read_checkpoint(args.checkpoint, args.sha256, MODEL_PATH), map_location="cpu", weights_only=True)
        validation_metadata(checkpoint, CLASS_NAMES)
        samples = labeled_samples(args.dataset, FOLDER_TO_CLASS, CLASS_NAMES)
        _, validation_samples = stratified_split(samples, len(CLASS_NAMES))
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Cannot evaluate checkpoint: {exc}\n")
    class_names = CLASS_NAMES
    transform = transforms.Compose([
        transforms.Resize(160), transforms.CenterCrop(128), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    loader = DataLoader(CrackDataset(validation_samples, transform), batch_size=32)
    model = build_model(len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    matrix = [[0 for _ in class_names] for _ in class_names]
    with torch.inference_mode():
        for images, labels in loader:
            predicted = model(images).argmax(1)
            for actual, prediction in zip(labels.tolist(), predicted.tolist()):
                matrix[actual][prediction] += 1
    total = sum(sum(row) for row in matrix)
    correct = sum(matrix[index][index] for index in range(len(class_names)))
    recalls = {
        class_names[index]: round(matrix[index][index] / max(sum(matrix[index]), 1), 4)
        for index in range(len(class_names))
    }
    report = {
        "model_version": checkpoint.get("model_version"),
        "validation_images": total,
        "evaluation_scope": "deterministic validation split (not independent of training selection)",
        "accuracy": round(correct / max(total, 1), 4),
        "per_class_recall": recalls,
        "confusion_matrix": {class_names[index]: matrix[index] for index in range(len(class_names))},
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
