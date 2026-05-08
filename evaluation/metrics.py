"""
evaluation/metrics.py
──────────────────────
Positioning accuracy metrics for GNSS-RTK systems.

Metrics implemented
───────────────────
RMSE_E, RMSE_N, RMSE_U   – per-axis root mean square error (m)
RMSE_3D                   – 3-D position RMSE (m)
MAE_3D                    – 3-D mean absolute error (m)
CEP50                     – 50th-percentile circular error probable (m)
CEP95                     – 95th-percentile circular error probable (m)
R2                        – coefficient of determination
Precision, Recall, F1     – classification at 10 cm threshold
"""

from __future__ import annotations

import numpy as np
from typing import Dict


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root mean square error over all elements."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination R²."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - ss_res / (ss_tot + 1e-10))


def cep(errors_2d: np.ndarray, percentile: float = 50.0) -> float:
    """
    Circular Error Probable at *percentile* %.

    Parameters
    ----------
    errors_2d : 1-D horizontal position errors (metres).
    percentile: 50 → CEP50, 95 → CEP95.
    """
    return float(np.percentile(np.abs(errors_2d), percentile))


def precision_recall_f1(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.10
) -> tuple[float, float, float]:
    """
    Binary precision / recall / F1 at a *threshold* metre level.

    A prediction is 'accurate' if 3-D error < threshold.
    """
    errors_3d = np.sqrt(np.sum((y_true - y_pred) ** 2, axis=1))
    tp = np.sum(errors_3d < threshold)
    fp = np.sum(errors_3d >= threshold)
    fn = fp   # symmetric for this metric
    precision = tp / (tp + fp + 1e-10)
    recall    = tp / (tp + fn + 1e-10)
    f1        = 2 * precision * recall / (precision + recall + 1e-10)
    return float(precision), float(recall), float(f1)


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, threshold: float = 0.10
) -> Dict[str, float]:
    """
    Compute the full suite of positioning accuracy metrics.

    Parameters
    ----------
    y_true : (N, 3) ground-truth ENU corrections (metres)
    y_pred : (N, 3) predicted ENU corrections (metres)
    threshold : metre threshold for precision/recall (default 10 cm)

    Returns
    -------
    dict mapping metric name → value (all in metres or dimensionless)
    """
    assert y_true.shape == y_pred.shape and y_true.ndim == 2 and y_true.shape[1] == 3

    errors = y_true - y_pred   # (N, 3)

    # Per-axis RMSE
    rmse_e = rmse(y_true[:, 0], y_pred[:, 0])
    rmse_n = rmse(y_true[:, 1], y_pred[:, 1])
    rmse_u = rmse(y_true[:, 2], y_pred[:, 2])
    rmse_3d = float(np.sqrt(rmse_e**2 + rmse_n**2 + rmse_u**2))

    # 2-D horizontal errors
    h_err = np.sqrt(errors[:, 0]**2 + errors[:, 1]**2)

    # 3-D errors
    err_3d = np.sqrt(np.sum(errors**2, axis=1))

    prec, rec, f1 = precision_recall_f1(y_true, y_pred, threshold)

    return {
        "RMSE_E":   rmse_e,
        "RMSE_N":   rmse_n,
        "RMSE_U":   rmse_u,
        "RMSE_3D":  rmse_3d,
        "MAE_3D":   float(np.mean(err_3d)),
        "CEP50":    cep(h_err, 50.0),
        "CEP95":    cep(h_err, 95.0),
        "R2":       r2_score(y_true.ravel(), y_pred.ravel()),
        "Precision":prec,
        "Recall":   rec,
        "F1":       f1,
    }
