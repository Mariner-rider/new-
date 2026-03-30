from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


class ConfigError(Exception):
    pass


def load_yaml_config(path: str) -> Dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigError(f"Config not found: {path}")
    with file_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
