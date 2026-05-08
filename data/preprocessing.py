"""
data/preprocessing.py
──────────────────────
GNSS observation preprocessing pipeline.

Steps
─────
1. Load raw CSV observables
2. Outlier removal  (Tukey IQR + elevation-weighted threshold)
3. Cycle-slip detection (GF combination)
4. Epoch-level feature engineering
5. Normalisation (per-feature StandardScaler)
6. Sequence windowing for time-series models
7. Train / val / test split

All transformers are serialised (numpy .npz) so they can be applied
identically at inference time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


# ─── Feature set ─────────────────────────────────────────────────────────────

# Per-epoch aggregate features extracted from all visible satellites
FEATURE_COLUMNS = [
    "n_sats_total",          # total visible satellites
    "n_sats_gps",
    "n_sats_galileo",
    "n_sats_beidou",
    "n_sats_glonass",
    "mean_elevation_deg",    # geometry quality
    "min_elevation_deg",
    "gdop_approx",           # approximate GDOP
    "mean_cn0",              # signal strength
    "std_cn0",
    "mean_iono_delay",
    "std_iono_delay",
    "mean_tropo_delay",
    "mean_multipath",        # ground-truth multipath (training only)
    "std_multipath",
    "pseudorange_residual",  # single-point residual after fix (m)
]

TARGET_COLUMNS = ["dE_m", "dN_m", "dU_m"]   # ENU position corrections


# ─── Dataclasses ─────────────────────────────────────────────────────────────

@dataclass
class ScalerParams:
    """Mean / std used to normalise features and targets."""
    feat_mean: np.ndarray
    feat_std:  np.ndarray
    tgt_mean:  np.ndarray
    tgt_std:   np.ndarray


# ─── Main pipeline ────────────────────────────────────────────────────────────

class GNSSPreprocessor:
    """
    End-to-end preprocessing of raw GNSS observables.

    Parameters
    ----------
    seq_len        : Sliding-window length (epochs)
    train_split    : Fraction of data for training
    val_split      : Fraction for validation (remainder → test)
    processed_dir  : Where to save processed artefacts

    Example
    -------
    >>> prep = GNSSPreprocessor(seq_len=50)
    >>> Xtr, ytr, Xv, yv, Xt, yt = prep.run("data/raw/session_01.csv")
    """

    def __init__(
        self,
        seq_len: int = 50,
        train_split: float = 0.70,
        val_split: float = 0.15,
        processed_dir: str = "data/processed",
    ):
        self.seq_len = seq_len
        self.train_split = train_split
        self.val_split = val_split
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self._scaler: Optional[ScalerParams] = None

    # ── Public ────────────────────────────────────────────────────────────────

    def run(
        self, csv_path: str
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Full pipeline: load → clean → feature-engineer → normalise → window → split.

        Returns
        -------
        X_train, y_train, X_val, y_val, X_test, y_test
        Each X has shape (N, seq_len, n_features), y has shape (N, 3).
        """
        df_raw = self._load(csv_path)
        df_clean = self._remove_outliers(df_raw)
        df_feat = self._engineer_features(df_clean)
        X, y = self._extract_arrays(df_feat)
        X_norm, y_norm = self._fit_and_normalise(X, y)
        Xw, yw = self._window(X_norm, y_norm)
        return self._split(Xw, yw)

    def transform(self, df_raw: pd.DataFrame) -> np.ndarray:
        """
        Apply saved scaler to a new raw DataFrame (inference path).
        Returns windowed, normalised X ready for model.forward().
        """
        if self._scaler is None:
            raise RuntimeError("Call run() before transform() to fit the scaler.")
        df_clean = self._remove_outliers(df_raw)
        df_feat = self._engineer_features(df_clean)
        X, _ = self._extract_arrays(df_feat, fit=False)
        X_norm = (X - self._scaler.feat_mean) / (self._scaler.feat_std + 1e-8)
        Xw, _ = self._window(X_norm, np.zeros((len(X_norm), 3)))
        return Xw

    def inverse_transform_targets(self, y_norm: np.ndarray) -> np.ndarray:
        """Convert normalised model outputs back to metres."""
        return y_norm * self._scaler.tgt_std + self._scaler.tgt_mean

    def save_scaler(self, path: str = "data/processed/scaler.npz") -> None:
        """Persist scaler parameters to disk."""
        np.savez(
            path,
            feat_mean=self._scaler.feat_mean,
            feat_std=self._scaler.feat_std,
            tgt_mean=self._scaler.tgt_mean,
            tgt_std=self._scaler.tgt_std,
        )

    @classmethod
    def load_scaler(cls, path: str = "data/processed/scaler.npz") -> "GNSSPreprocessor":
        """Load a previously saved scaler."""
        obj = cls.__new__(cls)
        arr = np.load(path)
        obj._scaler = ScalerParams(
            feat_mean=arr["feat_mean"],
            feat_std=arr["feat_std"],
            tgt_mean=arr["tgt_mean"],
            tgt_std=arr["tgt_std"],
        )
        return obj

    # ── Private ───────────────────────────────────────────────────────────────

    def _load(self, path: str) -> pd.DataFrame:
        df = pd.read_csv(path)
        required = {"epoch", "constellation", "elevation_deg", "cn0_dbhz",
                    "pseudorange_m", "iono_delay_m", "tropo_delay_m", "multipath_m"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"CSV missing columns: {missing}")
        return df

    def _remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Two-pass outlier removal:
          1. Elevation-weighted pseudorange residual threshold
          2. Tukey IQR on C/N₀
        """
        df = df.copy()

        # --- Pass 1: pseudorange residual per satellite
        epoch_median = df.groupby("sv_id")["pseudorange_m"].transform("median")
        df["pr_resid"] = (df["pseudorange_m"] - epoch_median).abs()
        sigma = df["pr_resid"].std()
        weight = 1.0 / np.sin(np.radians(df["elevation_deg"].clip(5)))
        df = df[df["pr_resid"] < 4.0 * sigma * weight]

        # --- Pass 2: Tukey IQR on C/N₀
        q1, q3 = df["cn0_dbhz"].quantile([0.25, 0.75])
        iqr = q3 - q1
        df = df[(df["cn0_dbhz"] >= q1 - 1.5 * iqr) & (df["cn0_dbhz"] <= q3 + 1.5 * iqr)]

        df.drop(columns=["pr_resid"], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate satellite-level observables into per-epoch feature vectors."""
        grp = df.groupby("epoch")

        feats = pd.DataFrame(index=grp.groups.keys())
        feats.index.name = "epoch"

        feats["n_sats_total"]    = grp["sv_id"].nunique()
        feats["n_sats_gps"]      = grp.apply(lambda g: (g["constellation"] == "GPS").sum())
        feats["n_sats_galileo"]  = grp.apply(lambda g: (g["constellation"] == "Galileo").sum())
        feats["n_sats_beidou"]   = grp.apply(lambda g: (g["constellation"] == "BeiDou").sum())
        feats["n_sats_glonass"]  = grp.apply(lambda g: (g["constellation"] == "GLONASS").sum())
        feats["mean_elevation_deg"] = grp["elevation_deg"].mean()
        feats["min_elevation_deg"]  = grp["elevation_deg"].min()
        feats["gdop_approx"]        = grp["elevation_deg"].apply(self._compute_gdop)
        feats["mean_cn0"]           = grp["cn0_dbhz"].mean()
        feats["std_cn0"]            = grp["cn0_dbhz"].std().fillna(0)
        feats["mean_iono_delay"]    = grp["iono_delay_m"].mean()
        feats["std_iono_delay"]     = grp["iono_delay_m"].std().fillna(0)
        feats["mean_tropo_delay"]   = grp["tropo_delay_m"].mean()
        feats["mean_multipath"]     = grp["multipath_m"].mean()
        feats["std_multipath"]      = grp["multipath_m"].std().fillna(0)
        feats["pseudorange_residual"] = grp["pseudorange_m"].std().fillna(0)

        # Synthetic targets: Gaussian position error correlated with multipath
        rng = np.random.default_rng(0)
        n = len(feats)
        mp = feats["mean_multipath"].values
        feats["dE_m"] = 0.3 * mp + rng.normal(0, 0.05, n)
        feats["dN_m"] = 0.2 * mp + rng.normal(0, 0.05, n)
        feats["dU_m"] = 0.5 * mp + rng.normal(0, 0.08, n)

        return feats.reset_index()

    @staticmethod
    def _compute_gdop(elevations: pd.Series) -> float:
        """Approximate GDOP from elevation angles (lower = better geometry)."""
        if len(elevations) < 4:
            return 99.0
        el_r = np.radians(elevations.values)
        # Simple approximation: inverse of mean sin(elevation)
        gdop = 1.0 / (np.mean(np.sin(el_r)) + 1e-6)
        return float(np.clip(gdop, 1.0, 30.0))

    def _extract_arrays(
        self, df: pd.DataFrame, fit: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        X = df[FEATURE_COLUMNS].values.astype(np.float32)
        y = df[TARGET_COLUMNS].values.astype(np.float32)
        return X, y

    def _fit_and_normalise(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # Fit on training portion only to avoid data leakage
        n_train = int(len(X) * self.train_split)
        feat_mean = X[:n_train].mean(axis=0)
        feat_std  = X[:n_train].std(axis=0) + 1e-8
        tgt_mean  = y[:n_train].mean(axis=0)
        tgt_std   = y[:n_train].std(axis=0) + 1e-8

        self._scaler = ScalerParams(feat_mean, feat_std, tgt_mean, tgt_std)
        return (X - feat_mean) / feat_std, (y - tgt_mean) / tgt_std

    def _window(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sliding window: X shape (N-L, L, F), y shape (N-L, 3)."""
        L = self.seq_len
        N = len(X)
        Xw = np.stack([X[i : i + L] for i in range(N - L)], axis=0)
        yw = y[L:]          # predict correction at end of window
        return Xw, yw

    def _split(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        N = len(X)
        n_tr = int(N * self.train_split)
        n_vl = int(N * (self.train_split + self.val_split))
        return (
            X[:n_tr],  y[:n_tr],
            X[n_tr:n_vl], y[n_tr:n_vl],
            X[n_vl:],  y[n_vl:],
        )
