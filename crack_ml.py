"""Optional offline inference with an explicitly trusted local checkpoint."""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from io import BytesIO
import math
import os
from pathlib import Path
import re
from typing import Any, Optional
import zipfile

try:
    import torch
    from PIL import Image
    from torchvision import models, transforms
    TORCH_AVAILABLE = True
except (ImportError, OSError, RuntimeError, AttributeError):
    TORCH_AVAILABLE = False

PROJECT_DIR = Path(__file__).resolve().parent
# This path remains the offline trainer's output, not a runtime default.
MODEL_PATH = PROJECT_DIR / "models" / "crack_classifier.pt"
MIN_DEPLOYMENT_VALIDATION_ACCURACY = 0.75
MAX_CHECKPOINT_BYTES = 24 * 1024 * 1024
MAX_ARCHIVE_BYTES = 32 * 1024 * 1024
MIN_TORCH_VERSION = (2, 15, 0)
CLASS_NAMES = [
    "diagonal", "hairline_shrinkage", "horizontal", "map_crazing",
    "stair_step", "vertical_settlement_minor",
]
FOLDER_TO_CLASS = {
    "DIAGONAL OR INCLINED": "diagonal",
    "HAIRLINE": "hairline_shrinkage",
    "HORIZONTAL": "horizontal",
    "MAP PATTERN": "map_crazing",
    "STAIR STEP": "stair_step",
    "VERTICAL": "vertical_settlement_minor",
}


def build_model(class_count: int):
    """Return the same MobileNetV3 architecture used by the trainer."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch and torchvision are not installed.")
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, class_count)
    return model


def _trusted_payload() -> bytes | None:
    configured = os.environ.get("WALLCRACK_TRUSTED_MODEL", "")
    fingerprint = os.environ.get("WALLCRACK_TRUSTED_MODEL_SHA256", "").lower()
    if not configured or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        return None
    path = Path(configured).expanduser()
    if not path.is_absolute() or path.suffix.lower() not in {".pt", ".pth"}:
        return None
    path = path.resolve(strict=True)
    if path == MODEL_PATH.resolve() or not path.is_file():
        return None
    if MODEL_PATH.exists() and path.samefile(MODEL_PATH):
        return None
    with path.open("rb") as source:
        data = source.read(MAX_CHECKPOINT_BYTES + 1)
    if not data or len(data) > MAX_CHECKPOINT_BYTES or sha256(data).hexdigest() != fingerprint:
        return None
    with zipfile.ZipFile(BytesIO(data)) as archive:
        entries = archive.infolist()
        if not entries or len(entries) > 1200 or sum(x.file_size for x in entries) > MAX_ARCHIVE_BYTES:
            return None
        if any(Path(x.filename).name in {"constants.pkl", "byteorder.pkl"} or
               "/code/" in x.filename for x in entries):
            return None  # Do not pass a TorchScript bundle into torch.load.
    return data


def _load_trusted_model():
    if not TORCH_AVAILABLE:
        return None
    release = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:\+[^\s]+)?$", str(torch.__version__))
    if not release or tuple(map(int, release.groups())) < MIN_TORCH_VERSION:
        return None
    payload = _trusted_payload()
    if payload is None:
        return None
    checkpoint = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping) or checkpoint.get("class_names") != CLASS_NAMES:
        return None
    accuracy = checkpoint.get("validation_accuracy")
    if type(accuracy) not in (float, int) or not math.isfinite(accuracy) or not MIN_DEPLOYMENT_VALIDATION_ACCURACY <= accuracy <= 1:
        return None
    version = checkpoint.get("model_version")
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,48}", version):
        return None
    state = checkpoint.get("model_state_dict")
    model = build_model(len(CLASS_NAMES))
    expected = model.state_dict()
    if not isinstance(state, Mapping) or state.keys() != expected.keys():
        return None
    for k, tensor in state.items():
        ref = expected[k]
        if (type(tensor) is not torch.Tensor or tensor.layout != torch.strided or
                tensor.device.type != "cpu" or tensor.shape != ref.shape or tensor.dtype != ref.dtype or
                (tensor.is_floating_point() and not torch.isfinite(tensor).all().item())):
            return None
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, version


def predict_image(image) -> Optional[dict[str, Any]]:
    """Classify an in-memory process image; failure keeps geometric mode usable."""
    try:
        loaded = _load_trusted_model()
        if loaded is None:
            return None
        model, version = loaded
        transform = transforms.Compose([
            transforms.Resize(160), transforms.CenterCrop(128), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                batch = transform(source.convert("RGB")).unsqueeze(0)
        else:
            batch = transform(image.convert("RGB")).unsqueeze(0)
        with torch.inference_mode():
            scores = torch.softmax(model(batch)[0], dim=0).tolist()
        if len(scores) != len(CLASS_NAMES) or any(not math.isfinite(x) or not 0 <= x <= 1 for x in scores):
            return None
        best = max(range(len(scores)), key=scores.__getitem__)
        return {
            "primary_type": CLASS_NAMES[best], "primary_confidence": float(scores[best]),
            "model_version": version,
        }
    except Exception:
        return None
