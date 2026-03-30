from __future__ import annotations

import argparse
from functools import partial

import torch
from torch.utils.data import DataLoader

from src.data.augmentations import build_eval_augmentations, build_train_augmentations
from src.data.coco_parser import parse_coco_keypoints
from src.data.dataset import DatasetConfig, GarmentKeypointDataset
from src.data.keypoint_schema import GARMENT_TYPE_TO_ID
from src.models.network import HRNetKeypointModel
from src.training.callbacks import CheckpointManager, EarlyStopping
from src.training.engine import Trainer
from src.training.losses import LossWeights, MultiTaskKeypointLoss
from src.training.targets import collate_keypoint_batch
from src.utils.config import load_yaml_config
from src.utils.logger import configure_logger


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: dict):
    name = cfg["training"].get("scheduler", "cosine")
    epochs = int(cfg["training"]["epochs"])

    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(epochs // 3, 1), gamma=0.1)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    configure_logger(cfg["paths"]["logs"], cfg["logging"]["level"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_samples = parse_coco_keypoints(cfg["paths"]["train_annotations"], cfg["paths"]["data_root"])
    val_samples = parse_coco_keypoints(cfg["paths"]["val_annotations"], cfg["paths"]["data_root"])

    ds_cfg = DatasetConfig(
        normalize_keypoints=cfg["dataset"]["normalize_keypoints"],
        missing_value=cfg["dataset"]["missing_value"],
    )
    train_dataset = GarmentKeypointDataset(
        samples=train_samples,
        transform=build_train_augmentations(tuple(cfg["model"]["input_size"])),
        config=ds_cfg,
    )
    val_dataset = GarmentKeypointDataset(
        samples=val_samples,
        transform=build_eval_augmentations(tuple(cfg["model"]["input_size"])),
        config=ds_cfg,
    )

    collate_fn = partial(
        collate_keypoint_batch,
        num_keypoints=cfg["model"]["num_keypoints"],
        heatmap_size=tuple(cfg["model"]["heatmap_size"]),
        sigma=float(cfg["model"]["sigma"]),
        garment_type_to_id=GARMENT_TYPE_TO_ID,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"].get("num_workers", 4),
        pin_memory=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"].get("num_workers", 4),
        pin_memory=True,
        collate_fn=collate_fn,
    )

    model = HRNetKeypointModel(
        num_keypoints=cfg["model"]["num_keypoints"],
        variant=cfg["model"].get("hrnet_variant", "w32"),
        pretrained_backbone=cfg["model"].get("pretrained_backbone", True),
        predict_coords=cfg["model"].get("predict_coords", True),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = build_scheduler(optimizer, cfg)

    loss_fn = MultiTaskKeypointLoss(
        weights=LossWeights(
            heatmap=cfg["training"].get("heatmap_loss_weight", 1.0),
            regression=cfg["training"].get("regression_loss_weight", 0.25),
            edge=cfg["training"].get("edge_loss_weight", 0.25),
        ),
        edge_method=cfg["training"].get("edge_extractor", "canny"),
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        scheduler=scheduler,
        output_dir=cfg["paths"]["outputs"],
    )

    early_stopper = EarlyStopping(
        patience=cfg["training"]["early_stopping_patience"],
        mode="max",
        min_delta=cfg["training"].get("early_stopping_min_delta", 1e-4),
    )
    checkpoint_manager = CheckpointManager(cfg["paths"]["checkpoints"])

    trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=cfg["training"]["epochs"],
        early_stopper=early_stopper,
        checkpoint_manager=checkpoint_manager,
    )


if __name__ == "__main__":
    main()
