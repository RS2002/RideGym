"""Fixed evaluation windows for two-stage dispatch policies."""

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from benchmark.config import load_split_window_paths


def evaluation_config(cfg, split, hour):
    """Select a fixed validation or test episode, independently of training."""
    if split not in ("val", "test"):
        raise ValueError(f"Unknown evaluation split {split}")
    if cfg.network_kind != "nyc":
        offset = 1_000_000 if split == "val" else 2_000_000
        return replace(cfg, seed=cfg.seed + offset)
    if not cfg.nyc_splits_dir:
        raise ValueError("NYC training requires a splits directory for held-out evaluation")
    root = Path(cfg.nyc_splits_dir)
    entries = json.loads((root / "manifest.json").read_text())["splits"][split]
    paths = load_split_window_paths(str(root), split)
    for entry, path in zip(entries, paths):
        if datetime.fromisoformat(entry["start"]).hour == int(hour):
            return replace(cfg, nyc_split=split, nyc_splits_dir=None, nyc_order_path=path)
    raise ValueError(f"No {split} window starts at hour {hour}")
