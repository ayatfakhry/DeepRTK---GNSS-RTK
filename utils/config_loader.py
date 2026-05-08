"""
utils/config_loader.py
──────────────────────
Loads YAML configuration and exposes it as a nested dot-accessible object.
"""

import yaml
from pathlib import Path
from types import SimpleNamespace


def _to_namespace(d: dict) -> SimpleNamespace:
    """Recursively convert a dict to SimpleNamespace for dot-access."""
    ns = SimpleNamespace()
    for k, v in d.items():
        setattr(ns, k, _to_namespace(v) if isinstance(v, dict) else v)
    return ns


def load_config(path: str = "configs/config.yaml") -> SimpleNamespace:
    """
    Load YAML config from *path* and return as a SimpleNamespace tree.

    Parameters
    ----------
    path : str
        Path to the YAML configuration file.

    Returns
    -------
    SimpleNamespace
        Dot-accessible config object, e.g. ``cfg.model.d_model``.
    """
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path.resolve()}")

    with open(cfg_path, "r") as f:
        raw = yaml.safe_load(f)

    return _to_namespace(raw)
