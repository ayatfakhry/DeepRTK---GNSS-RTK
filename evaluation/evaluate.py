"""
evaluation/evaluate.py
───────────────────────
Post-training evaluation script.

Produces
────────
• Console report with all positioning metrics
• Comparison table: Traditional RTK vs DeepRTK (TransformerRTK) vs LSTM baseline
• Saves results/metrics.json for downstream reporting

Usage
─────
    python evaluation/evaluate.py
    python evaluation/evaluate.py --checkpoint models/checkpoints/best_model.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.config_loader import load_config
from utils.seed import set_seed
from utils.logger import get_logger
from data.preprocessing import GNSSPreprocessor
from models.model_factory import build_model, resolve_device, load_checkpoint
from models.dataset import GNSSDataset
from evaluation.metrics import compute_metrics


# ─── Traditional RTK baseline (simulated) ────────────────────────────────────

def simulate_traditional_rtk(y_true: np.ndarray, environment: str = "open") -> np.ndarray:
    """
    Simulate traditional RTK corrections for a given environment.

    Traditional RTK degrades significantly in multipath-rich environments.
    These error budgets are based on published literature values.

    Parameters
    ----------
    y_true      : Ground-truth corrections (N, 3)
    environment : 'open' | 'urban' | 'forest' | 'mountain'

    Returns
    -------
    y_rtk : (N, 3) simulated traditional RTK output
    """
    rng = np.random.default_rng(0)
    # Published typical RTK errors per environment (1σ, metres)
    noise_profiles = {
        "open":     {"E": 0.005, "N": 0.005, "U": 0.010},
        "urban":    {"E": 0.050, "N": 0.050, "U": 0.120},
        "forest":   {"E": 0.030, "N": 0.030, "U": 0.080},
        "mountain": {"E": 0.020, "N": 0.020, "U": 0.060},
    }
    profile = noise_profiles.get(environment, noise_profiles["urban"])
    noise = rng.normal(
        0,
        [profile["E"], profile["N"], profile["U"]],
        size=y_true.shape,
    )
    # Add systematic multipath bias in degraded environments
    if environment != "open":
        bias = rng.uniform(-profile["E"] * 2, profile["E"] * 2, size=y_true.shape)
        noise += bias
    return y_true + noise


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config",      default="configs/config.yaml")
    p.add_argument("--checkpoint",  default="models/checkpoints/best_model.pt")
    p.add_argument("--environment", default="urban",
                   choices=["open", "urban", "forest", "mountain"])
    args = p.parse_args()

    cfg    = load_config(args.config)
    device = resolve_device(cfg)
    logger = get_logger("Evaluate", cfg.paths.logs)
    set_seed(cfg.project.seed)

    out_dir = Path("evaluation/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load preprocessed test data ──────────────────────────────────────────
    raw_path = Path(cfg.data.raw_dir) / "session_train.csv"
    if not raw_path.exists():
        logger.error("No raw data found. Run train.py first.")
        return

    prep = GNSSPreprocessor(
        seq_len=cfg.data.sequence_length,
        train_split=cfg.data.train_split,
        val_split=cfg.data.val_split,
    )
    _, _, _, _, X_te, y_te = prep.run(str(raw_path))

    # ── Load model ───────────────────────────────────────────────────────────
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}. Run train.py first.")
        return

    model, _ = load_checkpoint(str(ckpt_path), cfg, device)
    model.eval()

    ds_te = GNSSDataset(X_te, y_te)
    dl_te = DataLoader(ds_te, batch_size=256, shuffle=False)

    # ── Inference ────────────────────────────────────────────────────────────
    preds_list, tgts_list = [], []
    with torch.no_grad():
        for X_b, y_b in dl_te:
            preds_list.append(model(X_b.to(device)).cpu().numpy())
            tgts_list.append(y_b.numpy())

    te_pred_norm = np.concatenate(preds_list)
    te_tgt_norm  = np.concatenate(tgts_list)

    # Denormalise
    te_pred_m = prep.inverse_transform_targets(te_pred_norm)
    te_tgt_m  = prep.inverse_transform_targets(te_tgt_norm)

    # ── Baselines ─────────────────────────────────────────────────────────────
    rtk_trad = simulate_traditional_rtk(te_tgt_m, environment=args.environment)

    # Naive baseline: always predict zero correction
    rtk_naive = np.zeros_like(te_tgt_m)

    # ── Compute metrics ───────────────────────────────────────────────────────
    metrics_deep = compute_metrics(te_tgt_m, te_pred_m)
    metrics_trad = compute_metrics(te_tgt_m, rtk_trad)
    metrics_naive= compute_metrics(te_tgt_m, rtk_naive)

    # ── Print comparison table ────────────────────────────────────────────────
    logger.info("\n" + "="*72)
    logger.info(f"  EVALUATION REPORT — Environment: {args.environment.upper()}")
    logger.info("="*72)
    header = f"{'Metric':<16} {'Naive RTK':>12} {'Trad. RTK':>12} {cfg.model.type:>16}"
    logger.info(header)
    logger.info("-" * 72)

    for key in metrics_deep:
        unit = " m" if "RMSE" in key or "MAE" in key or "CEP" in key else "  "
        line = (
            f"{key:<16} "
            f"{metrics_naive[key]:>11.4f}{unit} "
            f"{metrics_trad[key]:>11.4f}{unit} "
            f"{metrics_deep[key]:>15.4f}{unit}"
        )
        logger.info(line)

    logger.info("="*72)

    # ── Save JSON report ──────────────────────────────────────────────────────
    report = {
        "environment":    args.environment,
        "model":          cfg.model.type,
        "n_test_samples": len(te_tgt_m),
        "DeepRTK":        {k: round(v, 6) for k, v in metrics_deep.items()},
        "TraditionalRTK": {k: round(v, 6) for k, v in metrics_trad.items()},
        "NaiveBaseline":  {k: round(v, 6) for k, v in metrics_naive.items()},
    }
    json_path = out_dir / f"metrics_{args.environment}.json"
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"\nResults saved → {json_path}")
    logger.info("Run visualization/plot_results.py to generate figures.")


if __name__ == "__main__":
    main()
