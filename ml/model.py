"""The PyTorch model: a small multi-label MLP on top of frozen text embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class BookDNA(nn.Module):
    """Multi-layer perceptron for multi-label book DNA prediction.

    The feature extractor produces the learned "DNA" representation used for
    similarity search; the classifier head turns it into per-label logits.
    Forward returns logits (not probabilities) because BCEWithLogitsLoss is
    numerically more stable than sigmoid + BCE.
    """

    def __init__(
        self,
        input_dim: int,
        n_labels: int,
        hidden_dims: tuple[int, ...] = (256,),
        dropout: float = 0.3,
    ):
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one layer")

        layers: list[nn.Module] = []
        previous = input_dim
        for dim in hidden_dims:
            layers += [
                nn.Linear(previous, dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            previous = dim

        self.feature_extractor = nn.Sequential(*layers)
        self.classifier = nn.Linear(previous, n_labels)
        self.input_dim = input_dim
        self.n_labels = n_labels
        self.hidden_dims = tuple(hidden_dims)
        self.dropout = dropout

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return the task-specific representation (penultimate activations)."""
        return self.feature_extractor(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(x))

    @property
    def embedding_dim(self) -> int:
        return self.hidden_dims[-1]

    def config(self) -> dict:
        return {
            "input_dim": self.input_dim,
            "n_labels": self.n_labels,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
        }


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(
    path: Path,
    model: BookDNA,
    *,
    label_order: list[str],
    encoder_name: str,
    training_config: dict | None = None,
    metrics: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "model_class": "BookDNA",
            "state_dict": model.state_dict(),
            "model_config": model.config(),
            "label_order": list(label_order),
            "encoder_name": encoder_name,
            "training_config": training_config or {},
            "metrics": metrics or {},
            "torch_version": torch.__version__,
        },
        path,
    )


def load_checkpoint(path: Path, map_location: str = "cpu") -> tuple[BookDNA, dict]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    config = payload["model_config"]
    model = BookDNA(
        input_dim=config["input_dim"],
        n_labels=config["n_labels"],
        hidden_dims=tuple(config["hidden_dims"]),
        dropout=config["dropout"],
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


if __name__ == "__main__":
    # A quick architecture smoke test:
    #   python -m ml.model
    model = BookDNA(input_dim=384, n_labels=8, hidden_dims=(256, 128))
    logits = model(torch.randn(4, 384))
    print(model)
    print("logits:", tuple(logits.shape))
    print("DNA dim:", model.embedding_dim)
    print("parameters:", count_parameters(model))
