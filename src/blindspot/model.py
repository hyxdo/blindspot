"""A small wrapper that turns numpy images into ranked classifier predictions."""

from __future__ import annotations

import difflib
import hashlib
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch
from torch import nn
from torchvision import models


@dataclass(frozen=True)
class Prediction:
    index: int
    label: str
    prob: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert an HxWx3 uint8 array to the CxHxW tensor torchvision expects."""
    return torch.from_numpy(image.copy()).permute(2, 0, 1)


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Classifier:
    """Wraps a model with its preprocessing, labels, and an identifying record."""

    def __init__(
        self,
        model: nn.Module,
        preprocess: Callable[[torch.Tensor], torch.Tensor],
        labels: Sequence[str],
        identity: dict[str, Any],
        device: str | torch.device = "cpu",
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device = torch.device(device)
        self.model = model.eval().to(self.device)
        self.preprocess = preprocess
        self.labels = list(labels)
        self.identity = identity
        self.batch_size = batch_size

    @classmethod
    def pretrained(
        cls,
        arch: str = "resnet18",
        checkpoint: str | Path | None = None,
        device: str | None = None,
    ) -> "Classifier":
        """Load a torchvision ImageNet model, optionally with fine-tuned weights."""
        weights = models.get_model_weights(arch).DEFAULT
        model = models.get_model(arch, weights=weights)
        identity: dict[str, Any] = {
            "arch": arch,
            "weights": str(weights),
            "checkpoint": None,
            "checkpoint_sha256": None,
        }
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            identity["checkpoint"] = str(checkpoint)
            identity["checkpoint_sha256"] = file_sha256(checkpoint)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(model, weights.transforms(), weights.meta["categories"], identity, device)

    @torch.inference_mode()
    def probabilities(self, images: Iterable[np.ndarray]) -> np.ndarray:
        """Consume images once and return an N x num_classes array of probabilities."""
        # Preprocess before batching so only resized tensors need to accumulate.
        tensors = (self.preprocess(to_tensor(image)) for image in images)
        batches = []
        while batch := list(islice(tensors, self.batch_size)):
            inputs = torch.stack(batch).to(self.device)
            batches.append(self.model(inputs).softmax(dim=1).cpu().numpy())
            del batch, inputs
        if not batches:
            return np.zeros((0, len(self.labels)), dtype=np.float32)
        return np.concatenate(batches)

    def resolve_label(self, label: str) -> str:
        """Return the matching class name, or raise with the closest suggestions."""
        by_lowercase = {name.lower(): name for name in self.labels}
        if label.lower() in by_lowercase:
            return by_lowercase[label.lower()]
        close = difflib.get_close_matches(label, self.labels, n=3)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(f"unknown class {label!r}.{hint}")

    def rank(self, probs: np.ndarray, k: int = 5) -> list[Prediction]:
        if k == 1:
            i = int(np.argmax(probs))
            return [Prediction(i, self.labels[i], float(probs[i]))]
        top = np.argsort(-probs, kind="stable")[:k]
        return [Prediction(int(i), self.labels[int(i)], float(probs[i])) for i in top]

    def predict(self, images: Iterable[np.ndarray], k: int = 5) -> list[list[Prediction]]:
        return [self.rank(probs, k) for probs in self.probabilities(images)]
