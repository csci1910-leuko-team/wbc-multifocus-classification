"""Paths and archived experiment settings for a source checkout."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "experiments" / "configs"
MODELS = tuple(sorted(p.stem for p in CONFIG_DIR.glob("*.json")))


def load_config(model):
    if model not in MODELS:
        raise ValueError(f"Unknown experiment: {model}")
    return json.loads((CONFIG_DIR / f"{model}.json").read_text())
