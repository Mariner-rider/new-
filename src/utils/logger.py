from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def configure_logger(log_dir: str, level: str = "INFO") -> None:
    """Configure console + file logging for training/inference pipelines."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger.remove()
    logger.add(sys.stderr, level=level)
    logger.add(
        Path(log_dir) / "pipeline.log",
        level=level,
        rotation="20 MB",
        retention="14 days",
        enqueue=True,
    )
