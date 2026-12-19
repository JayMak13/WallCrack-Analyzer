"""Deterministic dataset enumeration and validation for reviewed training data."""
from __future__ import annotations

import hashlib
import math
import random
import zipfile
from io import BytesIO
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_CHECKPOINT_BYTES = 128 * 1024 * 1024


def labeled_samples(root, folder_to_class, class_names):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root}")
    found = {name: [] for name in class_names}
    seen = {}
    for folder, label in folder_to_class.items():
        for p in sorted((root / folder).rglob("*")):
            if p.suffix.lower() not in IMAGE_EXTENSIONS or p.is_symlink() or not p.is_file():
                continue
            if not p.resolve().is_relative_to(root):
                continue
            with p.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").digest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).digest()
            if digest in seen:
                if seen[digest] != label:
                    raise ValueError("The dataset contains identical image files with conflicting labels.")
                continue
            seen[digest] = label
            found[label].append(p)
    short = [f"{name}: {len(items)}" for name, items in found.items() if len(items) < 2]
    if short:
        raise ValueError("At least two distinct images per class are required. Missing: " + ", ".join(short))
    return [(path, i) for i, name in enumerate(class_names) for path in found[name]]


def stratified_split(samples, class_count, validation_ratio=.2, seed=42):
    if not 0 < validation_ratio < 1 or class_count < 1:
        raise ValueError("Expected a validation ratio strictly between zero and one and at least one class.")
    rng = random.Random(seed)
    by_label = [[] for _ in range(class_count)]
    for p, label in samples:
        if not 0 <= label < class_count:
            raise ValueError("The dataset contains an unknown class index.")
        by_label[label].append((p, label))
    train, validation = [], []
    for items in by_label:
        if len(items) < 2:
            raise ValueError("Every class must have both training and validation images.")
        rng.shuffle(items)
        n = min(len(items) - 1, max(1, round(len(items)*validation_ratio)))
        validation.extend(items[:n])
        train.extend(items[n:])
    return train, validation


def _checkpoint_source(path, excluded_path):
    path = Path(path).resolve(strict=True)
    excluded_path = Path(excluded_path).resolve()
    if path == excluded_path or (excluded_path.exists() and path.samefile(excluded_path)):
        raise ValueError("The bundled legacy checkpoint is not supported. Use a reviewed local checkpoint.")
    if not path.is_file() or path.suffix.lower() not in (".pt", ".pth"):
        raise ValueError("Expected a local .pt or .pth checkpoint file.")
    return path


def _verified_bytes(path, expected_sha256, excluded_path):
    path = _checkpoint_source(path, excluded_path)
    if not isinstance(expected_sha256, str) or len(expected_sha256) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected_sha256):
        raise ValueError("Provide a 64-character SHA-256 digest from a source you trust.")
    with path.open("rb") as f:
        data = f.read(MAX_CHECKPOINT_BYTES + 1)
    if len(data) > MAX_CHECKPOINT_BYTES:
        raise ValueError("The checkpoint is larger than 128 MiB.")
    if hashlib.sha256(data).hexdigest() != expected_sha256.lower():
        raise ValueError("The checkpoint SHA-256 does not match.")
    return path, data


def verify_checkpoint(path, expected_sha256, excluded_path):
    path, _ = _verified_bytes(path, expected_sha256, excluded_path)
    return path


def read_checkpoint(path, expected_sha256, excluded_path):
    _, data = _verified_bytes(path, expected_sha256, excluded_path)
    try:
        with zipfile.ZipFile(BytesIO(data)) as archive:
            files = archive.infolist()
            if not files or len(files) > 1200 or sum(f.file_size for f in files) > MAX_CHECKPOINT_BYTES:
                raise ValueError("Checkpoint contents exceed the supported archive size.")
            if any(f.filename.endswith(("/constants.pkl", "/byteorder.pkl")) or "/code/" in f.filename for f in files):
                raise ValueError("TorchScript archives are not supported.")
            if not any(f.filename.endswith("/data.pkl") for f in files):
                raise ValueError("Expected a weights-only PyTorch checkpoint archive.")
    except zipfile.BadZipFile as exc:
        raise ValueError("Expected a modern, ZIP-backed PyTorch checkpoint.") from exc
    return BytesIO(data)


def validation_metadata(checkpoint, class_names):
    if not isinstance(checkpoint, dict) or checkpoint.get("class_names") != list(class_names) or not isinstance(checkpoint.get("model_state_dict"), dict):
        raise ValueError("Unexpected checkpoint metadata or class list.")
    accuracy = checkpoint.get("validation_accuracy")
    if isinstance(accuracy, bool) or not isinstance(accuracy, (float,int)) or not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError("Checkpoint validation accuracy metadata is invalid.")
