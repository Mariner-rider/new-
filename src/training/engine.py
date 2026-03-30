from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import torch
from loguru import logger
from torch.utils.data import DataLoader

from src.training.metrics import pck, pixel_error_distance


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn,
        scheduler=None,
        output_dir: str = "artifacts/outputs",
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.scheduler = scheduler
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_csv = self.output_dir / "metrics.csv"
        if not self.metrics_csv.exists():
            with self.metrics_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "split", "loss", "heatmap_loss", "regression_loss", "edge_loss", "pck", "pixel_error"])

    def _step(self, batch: Dict, device: torch.device, train: bool) -> Dict[str, float]:
        images = batch["image"].to(device)
        targets = {
            "target_heatmaps": batch["target_heatmaps"].to(device),
            "target_coords": batch["target_coords"].to(device),
            "visibility": batch["visibility"].to(device),
        }

        if train:
            self.optimizer.zero_grad(set_to_none=True)

        preds = self.model(images)
        losses = self.loss_fn(preds, targets, images=images)
        total_loss = losses["total_loss"]

        if train:
            total_loss.backward()
            self.optimizer.step()

        coords = preds.get("normalized_coords", targets["target_coords"])
        image_size = (images.shape[-1], images.shape[-2])
        pck_value = pck(coords.detach(), targets["target_coords"], targets["visibility"], image_size=image_size)
        pix_err = pixel_error_distance(coords.detach(), targets["target_coords"], targets["visibility"], image_size=image_size)

        return {
            "loss": float(total_loss.item()),
            "heatmap_loss": float(losses["heatmap_loss"].item()),
            "regression_loss": float(losses["regression_loss"].item()),
            "edge_loss": float(losses["edge_loss"].item()),
            "pck": pck_value,
            "pixel_error": pix_err,
        }

    @staticmethod
    def _aggregate(batch_metrics: list[Dict[str, float]]) -> Dict[str, float]:
        keys = batch_metrics[0].keys()
        return {k: sum(m[k] for m in batch_metrics) / len(batch_metrics) for k in keys}

    def run_epoch(self, loader: DataLoader, device: torch.device, train: bool) -> Dict[str, float]:
        self.model.train(mode=train)
        metrics = [self._step(batch, device, train=train) for batch in loader]
        return self._aggregate(metrics)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        epochs: int,
        early_stopper,
        checkpoint_manager,
    ) -> None:
        best_pck = -1.0

        for epoch in range(1, epochs + 1):
            train_metrics = self.run_epoch(train_loader, device, train=True)
            val_metrics = self.run_epoch(val_loader, device, train=False)

            if self.scheduler is not None:
                if self.scheduler.__class__.__name__.lower().startswith("reduce"):
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()

            logger.info(
                "epoch={} train_loss={:.4f} val_loss={:.4f} val_pck={:.4f} val_pixel_err={:.2f} val_edge_loss={:.4f}",
                epoch,
                train_metrics["loss"],
                val_metrics["loss"],
                val_metrics["pck"],
                val_metrics["pixel_error"],
                val_metrics["edge_loss"],
            )

            self._append_csv(epoch, "train", train_metrics)
            self._append_csv(epoch, "val", val_metrics)

            state = {
                "epoch": epoch,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }
            checkpoint_manager.save(state, "last.pt")

            if val_metrics["pck"] > best_pck:
                best_pck = val_metrics["pck"]
                checkpoint_manager.save(state, "best.pt")

            if early_stopper.step(val_metrics["pck"]):
                logger.info("Early stopping triggered at epoch {} with best val_pck={:.4f}", epoch, best_pck)
                break

    def _append_csv(self, epoch: int, split: str, metrics: Dict[str, float]) -> None:
        with self.metrics_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    epoch,
                    split,
                    metrics["loss"],
                    metrics["heatmap_loss"],
                    metrics["regression_loss"],
                    metrics["edge_loss"],
                    metrics["pck"],
                    metrics["pixel_error"],
                ]
            )
