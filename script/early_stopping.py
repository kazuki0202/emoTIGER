"""Epoch limits and validation-loss patience shared by the four recommenders."""

from __future__ import annotations

import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class EarlyStopping:
    max_epochs: int
    patience: int

    def __post_init__(self) -> None:
        if type(self.max_epochs) is not int or self.max_epochs <= 0:
            raise ValueError("epochs must be a positive integer")
        if type(self.patience) is not int or self.patience < 0:
            raise ValueError("patience must be a nonnegative integer (0 disables early stopping)")

    def reached(self, completed: int, best_epoch: int) -> bool:
        # Both values are already checkpointed. Resume with the same count, even for older runs.
        return self.patience > 0 and best_epoch > 0 and completed - best_epoch >= self.patience

    def status(self, completed: int, best_epoch: int) -> dict[str, int | bool]:
        return {
            "max_epochs": self.max_epochs,
            "patience": self.patience,
            "epochs_without_improvement": completed - best_epoch,
            "stopped_early": completed < self.max_epochs and self.reached(completed, best_epoch),
        }

    def report(self, completed: int, best_epoch: int, loss: float, seconds: float) -> None:
        wait = f"  patience={completed - best_epoch}/{self.patience}" if self.patience else ""
        stop = "  early stopping" if completed < self.max_epochs and self.reached(completed, best_epoch) else ""
        print(
            f"Epoch {completed}/{self.max_epochs}  validation_loss={loss:.7g}  best_epoch={best_epoch}"
            f"{wait}  epoch_seconds={seconds:.1f}{stop}",
            file=sys.stderr, flush=True,
        )
