from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class EarlyStopping:
    patience: int
    mode: str = "max"
    min_delta: float = 1e-4

    best: float | None = None
    num_bad_epochs: int = 0

    def step(self, metric: float) -> bool:
        if self.best is None:
            self.best = metric
            return False

        improved = metric > (self.best + self.min_delta) if self.mode == "max" else metric < (self.best - self.min_delta)

        if improved:
            self.best = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        return self.num_bad_epochs >= self.patience


class CheckpointManager:
    def __init__(self, checkpoint_dir: str) -> None:
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, state: dict, name: str) -> Path:
        path = self.dir / name
        torch.save(state, path)
        return path
