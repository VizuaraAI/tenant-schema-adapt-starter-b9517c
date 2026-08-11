"""Small shared helpers: config loading, seeding, result rows."""

from __future__ import annotations

import json
import os
import random
from typing import Any

DEFAULTS: dict[str, Any] = {
    "seed": 0,
    "model": {"name": "Qwen/Qwen2.5-1.5B-Instruct", "dtype": "bfloat16"},
    "adapter": {
        "rank": 8,
        "alpha": 16,
        "dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
    },
    "train": {
        "epochs": 3,
        "lr": 2e-4,
        "batch_size": 8,
        "max_length": 1024,
        "log_every": 20,
    },
    "data": {"n_tenants": 64, "n_custom_fields": 6, "n_examples_per_tenant": 300},
    "eval": {"n_eval_examples": 100, "max_new_tokens": 128, "batch_size": 8},
    "drift": {"n_steps": 4, "replay_size": 60, "ortho_scale": 0.5},
    "paths": {
        "data_root": "runs/data",
        "adapter_root": "runs/adapters",
        "results_root": "runs/results",
    },
}


def load_config(path: str | None = None) -> dict[str, Any]:
    """Load a YAML config, falling back to `DEFAULTS` for anything missing.

    PyYAML is optional: without it you get the defaults, which are enough to
    run everything in this repo.
    """
    config = _deep_copy(DEFAULTS)
    if not path or not os.path.exists(path):
        return config
    try:
        import yaml
    except ImportError:
        print(f"PyYAML not installed, ignoring {path} and using defaults.")
        return config
    with open(path, encoding="utf-8") as handle:
        overrides = yaml.safe_load(handle) or {}
    return _deep_merge(config, overrides)


def _deep_copy(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _deep_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_deep_copy(v) for v in value]
    return value


def _deep_merge(base: dict, overrides: dict) -> dict:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def append_result(path: str, row: dict[str, Any]) -> None:
    """Append one row to a JSONL results file. One row per table cell."""
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def print_table(rows: list[dict[str, Any]], columns: list[str]) -> None:
    """Print results in the shape of the paper's table, so you can eyeball them."""
    if not rows:
        print("(no rows)")
        return
    widths = {c: max(len(c), max(len(str(r.get(c, ""))) for r in rows)) for c in columns}
    header = "  ".join(c.ljust(widths[c]) for c in columns)
    print(header)
    print("-" * len(header))
    for row in rows:
        print("  ".join(str(row.get(c, "")).ljust(widths[c]) for c in columns))
