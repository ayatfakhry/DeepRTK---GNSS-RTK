"""
train.py
──────────
Main training entry-point for DeepRTK.

Usage
─────
    python train.py                          # use default configs/config.yaml
    python train.py --config configs/config.yaml
    python train.py --model LSTMResidual     # override model type

What it does
────────────
1. Load config and set seed
2. Simulate or load raw GNSS data
3. Preprocess → window → split
4. Build model + optimiser + scheduler
5. Train with early stopping
6. Save best checkpoint + scaler
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.config_loader import load_config
from utils.seed import set_seed
from utils.logger import get_logger
from data.gnss_simulator import GNSSSimulator, SimulatorConfig
from data.preprocessing import GNSSPreprocessor
from data.augmentation import build_augmentation_pipeline
from models.model_factory import build_model, resolve_device, save_checkpoint
from models.dataset import GNSSDataset
from evaluation.metrics import compute_metrics


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train DeepRTK correction model")
    p.add_argument("--config", default="configs/config.yaml")
    p.add_argument("--model",  default=None, help="Override model type")
    p.add_argument("--epochs", type=int, default=None)
    return p.parse_args()


# ─── Helpers ──────────────────────────────────────────────────────────────────

def build_scheduler(
    optimiser: torch.optim.Optimizer, cfg, n_steps: int
) -> torch.optim.lr_scheduler._LRScheduler:
    name = cfg.training.scheduler.lower()
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=cfg.training.epochs, eta_min=1e-6
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(optimiser, step_size=20, gamma=0.5)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, patience=5, factor=0.5, verbose=True
        )
    raise ValueError(f"Unknown scheduler: {name}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimiser: torch.optim.Optimizer | None,
    device: torch.device,
    grad_clip: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    One forward (+ optionally backward) pass over *loader*.

    Returns
    -------
    mean_loss  : float
    all_preds  : (N, 3) numpy array
    all_targets: (N, 3) numpy array
    """
    training = optimiser is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    preds_list, tgts_list = [], []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            pred = model(X_batch)
            loss = criterion(pred, y_batch)

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimiser.step()

            total_loss += loss.item() * len(X_batch)
            preds_list.append(pred.detach().cpu().numpy())
            tgts_list.append(y_batch.cpu().numpy())

    n = sum(len(p) for p in preds_list)
    return (
        total_loss / n,
        np.concatenate(preds_list),
        np.concatenate(tgts_list),
    )


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    cfg  = load_config(args.config)

    # CLI overrides
    if args.model:
        cfg.model.type = args.model
    if args.epochs:
        cfg.training.epochs = args.epochs

    set_seed(cfg.project.seed)
    logger = get_logger("DeepRTK", cfg.paths.logs)

    logger.info(f"Project: {cfg.project.name} v{cfg.project.version}")
    logger.info(f"Model:   {cfg.model.type}")

    # ── 1. Generate / load raw GNSS data ─────────────────────────────────────
    raw_path = Path(cfg.data.raw_dir) / "session_train.csv"
    Path(cfg.data.raw_dir).mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        logger.info("Simulating GNSS data (this takes ~30s)…")
        sim_cfg = SimulatorConfig(
            n_epochs=7200,   # 2 hours @ 1 Hz
            lat=48.8566, lon=2.3522, alt=50.0,
            constellations=cfg.data.constellations,
            seed=cfg.project.seed,
        )
        sim = GNSSSimulator(sim_cfg)
        df  = sim.generate()
        df.to_csv(raw_path, index=False)
        logger.info(f"Saved {len(df):,} observations → {raw_path}")
    else:
        logger.info(f"Found existing data at {raw_path}")

    # ── 2. Preprocessing ─────────────────────────────────────────────────────
    logger.info("Preprocessing…")
    prep = GNSSPreprocessor(
        seq_len=cfg.data.sequence_length,
        train_split=cfg.data.train_split,
        val_split=cfg.data.val_split,
        processed_dir=cfg.data.processed_dir,
    )
    X_tr, y_tr, X_vl, y_vl, X_te, y_te = prep.run(str(raw_path))
    prep.save_scaler(f"{cfg.data.processed_dir}/scaler.npz")
    logger.info(
        f"Shapes — train: {X_tr.shape}  val: {X_vl.shape}  test: {X_te.shape}"
    )

    # ── 3. DataLoaders ────────────────────────────────────────────────────────
    augment = build_augmentation_pipeline(cfg)
    ds_tr = GNSSDataset(X_tr, y_tr, augment=augment)
    ds_vl = GNSSDataset(X_vl, y_vl)
    ds_te = GNSSDataset(X_te, y_te)

    dl_tr = DataLoader(ds_tr, batch_size=cfg.training.batch_size, shuffle=True,  num_workers=0, pin_memory=False)
    dl_vl = DataLoader(ds_vl, batch_size=cfg.training.batch_size, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=cfg.training.batch_size, shuffle=False, num_workers=0)

    # ── 4. Model + optimiser ──────────────────────────────────────────────────
    device = resolve_device(cfg)
    logger.info(f"Device: {device}")

    model = build_model(cfg).to(device)
    logger.info(f"Parameters: {model.n_parameters:,}")

    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    scheduler = build_scheduler(optimiser, cfg, len(dl_tr))
    criterion = nn.HuberLoss(delta=1.0)   # robust to outliers vs pure MSE

    # ── 5. Training loop ──────────────────────────────────────────────────────
    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "val_rmse": []}

    logger.info("Starting training…")
    for epoch in range(1, cfg.training.epochs + 1):
        t0 = time.time()

        tr_loss, _, _       = run_epoch(model, dl_tr, criterion, optimiser, device, cfg.training.grad_clip)
        vl_loss, vl_pred, vl_tgt = run_epoch(model, dl_vl, criterion, None,       device)

        # Denormalise for metric computation
        vl_pred_m = prep.inverse_transform_targets(vl_pred)
        vl_tgt_m  = prep.inverse_transform_targets(vl_tgt)
        vl_metrics = compute_metrics(vl_tgt_m, vl_pred_m)

        # Scheduler step
        if cfg.training.scheduler == "plateau":
            scheduler.step(vl_loss)
        else:
            scheduler.step()

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(vl_loss)
        history["val_rmse"].append(vl_metrics["RMSE_3D"])

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch:3d}/{cfg.training.epochs} | "
            f"TrainLoss={tr_loss:.4f} | ValLoss={vl_loss:.4f} | "
            f"Val RMSE={vl_metrics['RMSE_3D']*100:.2f} cm | "
            f"LR={optimiser.param_groups[0]['lr']:.2e} | {elapsed:.1f}s"
        )

        # Early stopping + checkpoint
        if vl_loss < best_val_loss:
            best_val_loss = vl_loss
            patience_counter = 0
            save_checkpoint(model, optimiser, epoch, vl_loss, cfg, "best_model.pt")
            logger.info(f"  ✓ New best checkpoint saved (val_loss={vl_loss:.5f})")
        else:
            patience_counter += 1
            if patience_counter >= cfg.training.patience:
                logger.info(f"Early stopping at epoch {epoch} (patience={cfg.training.patience})")
                break

    # ── 6. Final evaluation on test set ──────────────────────────────────────
    logger.info("\n── Test Set Evaluation ──")
    from models.model_factory import load_checkpoint
    model, _ = load_checkpoint(
        f"{cfg.paths.checkpoints}/best_model.pt", cfg, device
    )
    _, te_pred, te_tgt = run_epoch(model, dl_te, criterion, None, device)
    te_pred_m = prep.inverse_transform_targets(te_pred)
    te_tgt_m  = prep.inverse_transform_targets(te_tgt)
    te_metrics = compute_metrics(te_tgt_m, te_pred_m)

    for k, v in te_metrics.items():
        logger.info(f"  {k:15s}: {v:.4f} m")

    # Save history
    np.save(f"{cfg.paths.checkpoints}/history.npy", history)
    logger.info("Training complete. Run evaluation/evaluate.py to generate reports.")


if __name__ == "__main__":
    main()
