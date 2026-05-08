"""
models/model_factory.py
────────────────────────
Build any supported model from a config namespace.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from pathlib import Path

from models.transformer_rtk import TransformerRTK
from models.lstm_residual import LSTMResidual


def build_model(cfg) -> nn.Module:
    """
    Instantiate the model specified in ``cfg.model.type``.

    Supported types
    ───────────────
    ``TransformerRTK``  – Transformer encoder (default, best accuracy)
    ``LSTMResidual``    – Bidirectional LSTM baseline

    Parameters
    ----------
    cfg : SimpleNamespace loaded from config.yaml

    Returns
    -------
    nn.Module (on CPU; call .to(device) after)
    """
    m = cfg.model
    if m.type == "TransformerRTK":
        model = TransformerRTK(
            input_dim=m.input_dim,
            d_model=m.d_model,
            nhead=m.nhead,
            num_encoder_layers=m.num_encoder_layers,
            dim_feedforward=m.dim_feedforward,
            dropout=m.dropout,
            output_dim=m.output_dim,
            seq_len=cfg.data.sequence_length,
        )
    elif m.type == "LSTMResidual":
        model = LSTMResidual(
            input_dim=m.input_dim,
            hidden_size=m.d_model,
            n_layers=m.num_encoder_layers,
            dropout=m.dropout,
            output_dim=m.output_dim,
        )
    else:
        raise ValueError(f"Unknown model type: '{m.type}'. "
                         f"Choose 'TransformerRTK' or 'LSTMResidual'.")
    return model


def resolve_device(cfg) -> torch.device:
    """Return the best available device based on ``cfg.training.device``."""
    pref = cfg.training.device.lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    cfg,
    filename: str = "best_model.pt",
) -> None:
    """Save full training checkpoint."""
    ckpt_dir = Path(cfg.paths.checkpoints)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch":      epoch,
        "val_loss":   val_loss,
        "model_type": cfg.model.type,
        "model_state": model.state_dict(),
        "optim_state": optimizer.state_dict(),
        "config":     vars(cfg),
    }, ckpt_dir / filename)


def load_checkpoint(
    path: str, cfg, device: torch.device
) -> tuple[nn.Module, dict]:
    """Load model from checkpoint and return (model, checkpoint_dict)."""
    ckpt = torch.load(path, map_location=device)
    model = build_model(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    return model, ckpt
