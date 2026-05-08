"""
inference.py
─────────────
Real-time GNSS-RTK correction inference engine.

Designed for integration into rover software or ROS2 pipelines.
Maintains a rolling buffer of GNSS epochs and emits a correction
vector (ΔE, ΔN, ΔU) every time a new epoch arrives.

Usage
─────
    python inference.py --checkpoint models/checkpoints/best_model.pt \\
                        --scaler     data/processed/scaler.npz \\
                        --stream     data/raw/session_train.csv   # simulate stream
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from utils.config_loader import load_config
from utils.logger import get_logger
from data.preprocessing import GNSSPreprocessor, FEATURE_COLUMNS
from models.model_factory import load_checkpoint, resolve_device


class RealTimeRTKEngine:
    """
    Sliding-window correction engine for live GNSS streams.

    Parameters
    ----------
    model       : Trained PyTorch model.
    scaler_path : Path to saved scaler .npz file.
    seq_len     : Window length (must match training).
    device      : Torch device.

    Example
    -------
    >>> engine = RealTimeRTKEngine(model, "data/processed/scaler.npz", seq_len=50)
    >>> correction = engine.update(epoch_features)  # dict of feature values
    """

    def __init__(
        self,
        model: torch.nn.Module,
        scaler_path: str,
        seq_len: int = 50,
        device: torch.device = torch.device("cpu"),
    ):
        self.model = model.eval().to(device)
        self.seq_len = seq_len
        self.device = device
        self._buffer: deque = deque(maxlen=seq_len)

        # Load normalisation parameters
        arr = np.load(scaler_path)
        self._feat_mean = arr["feat_mean"].astype(np.float32)
        self._feat_std  = arr["feat_std"].astype(np.float32)
        self._tgt_mean  = arr["tgt_mean"].astype(np.float32)
        self._tgt_std   = arr["tgt_std"].astype(np.float32)

    def update(self, features: dict) -> Optional[np.ndarray]:
        """
        Feed one new GNSS epoch and get a correction if the buffer is full.

        Parameters
        ----------
        features : dict with keys matching FEATURE_COLUMNS

        Returns
        -------
        correction : np.ndarray shape (3,) = [ΔE, ΔN, ΔU] in metres,
                     or None if buffer not yet full.
        """
        feat_vec = np.array([features.get(k, 0.0) for k in FEATURE_COLUMNS],
                            dtype=np.float32)

        # Normalise
        feat_norm = (feat_vec - self._feat_mean) / (self._feat_std + 1e-8)
        self._buffer.append(feat_norm)

        if len(self._buffer) < self.seq_len:
            return None   # not enough history yet

        # Build tensor
        X = np.stack(list(self._buffer), axis=0)[np.newaxis]   # (1, L, F)
        X_t = torch.from_numpy(X).to(self.device)

        with torch.no_grad():
            pred_norm = self.model(X_t).cpu().numpy()[0]        # (3,)

        # Denormalise
        correction = pred_norm * self._tgt_std + self._tgt_mean
        return correction

    def reset(self) -> None:
        """Clear the epoch buffer (e.g. on session restart)."""
        self._buffer.clear()


# ─── Stream simulation ────────────────────────────────────────────────────────

def stream_from_csv(
    csv_path: str,
    engine: RealTimeRTKEngine,
    logger,
    realtime: bool = False,
) -> list[dict]:
    """
    Feed a CSV file into the engine epoch by epoch, simulating a live stream.

    Parameters
    ----------
    csv_path : Path to raw GNSS observables CSV.
    engine   : Initialised RealTimeRTKEngine.
    realtime : If True, sleep 1 s between epochs to mimic 1 Hz operation.

    Returns
    -------
    list of dicts: {epoch, dE_m, dN_m, dU_m, latency_ms}
    """
    # Build epoch-level features (reuse preprocessor logic)
    prep = GNSSPreprocessor.__new__(GNSSPreprocessor)
    prep.seq_len = engine.seq_len

    df_raw = pd.read_csv(csv_path)
    df_feat = prep._remove_outliers(df_raw)
    df_feat = prep._engineer_features(df_feat)

    results = []
    for _, row in df_feat.iterrows():
        t0 = time.perf_counter()
        features = row[FEATURE_COLUMNS].to_dict()
        correction = engine.update(features)
        latency = (time.perf_counter() - t0) * 1000   # ms

        if correction is not None:
            results.append({
                "epoch":    int(row["epoch"]),
                "dE_m":     round(float(correction[0]), 5),
                "dN_m":     round(float(correction[1]), 5),
                "dU_m":     round(float(correction[2]), 5),
                "latency_ms": round(latency, 3),
            })
            if int(row["epoch"]) % 100 == 0:
                logger.info(
                    f"Epoch {int(row['epoch']):5d} | "
                    f"ΔE={correction[0]*100:+.2f} cm | "
                    f"ΔN={correction[1]*100:+.2f} cm | "
                    f"ΔU={correction[2]*100:+.2f} cm | "
                    f"Latency={latency:.2f} ms"
                )

        if realtime:
            time.sleep(1.0)

    return results


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config",     default="configs/config.yaml")
    p.add_argument("--checkpoint", default="models/checkpoints/best_model.pt")
    p.add_argument("--scaler",     default="data/processed/scaler.npz")
    p.add_argument("--stream",     default="data/raw/session_train.csv")
    p.add_argument("--realtime",   action="store_true")
    args = p.parse_args()

    cfg    = load_config(args.config)
    device = resolve_device(cfg)
    logger = get_logger("Inference", cfg.paths.logs)

    # Load model
    ckpt_path = Path(args.checkpoint)
    scaler_path = Path(args.scaler)

    if not ckpt_path.exists():
        logger.error(f"Checkpoint not found: {ckpt_path}")
        return
    if not scaler_path.exists():
        logger.error(f"Scaler not found: {scaler_path}")
        return

    model, ckpt = load_checkpoint(str(ckpt_path), cfg, device)
    logger.info(f"Loaded model from epoch {ckpt['epoch']} (val_loss={ckpt['val_loss']:.5f})")

    engine = RealTimeRTKEngine(
        model=model,
        scaler_path=str(scaler_path),
        seq_len=cfg.data.sequence_length,
        device=device,
    )

    logger.info(f"Streaming from: {args.stream}")
    results = stream_from_csv(args.stream, engine, logger, realtime=args.realtime)

    # Summary
    if results:
        latencies = [r["latency_ms"] for r in results]
        logger.info(
            f"\nStreamed {len(results)} corrections | "
            f"Mean latency: {np.mean(latencies):.2f} ms | "
            f"Max latency:  {np.max(latencies):.2f} ms"
        )

        # Save corrections
        out_path = "data/processed/corrections_live.csv"
        pd.DataFrame(results).to_csv(out_path, index=False)
        logger.info(f"Corrections saved → {out_path}")


if __name__ == "__main__":
    main()
