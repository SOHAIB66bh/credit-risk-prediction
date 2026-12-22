"""Small helpers shared by the whole project."""
import json
import logging
import random
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path="configs/config.yaml"):
    """Read the YAML configuration file (relative paths resolve from the project root)."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve(relative_path):
    """Turn a path from the config into an absolute path inside the project."""
    return PROJECT_ROOT / relative_path


def set_seed(seed):
    """Seed Python and NumPy so that every run gives identical results."""
    random.seed(seed)
    np.random.seed(seed)


def get_logger(name="credit_risk"):
    """Console logger with a compact format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def save_json(obj, path):
    """Write ``obj`` as pretty JSON, creating parent folders when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, default=float)
