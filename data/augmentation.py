"""
data/augmentation.py
────────────────────
Data augmentation strategies for GNSS-RTK deep learning training.

Implemented augmentations
─────────────────────────
1. MultipathAugmentation      – additive multipath bias (elevation-dependent)
2. AtmosphericScaling         – scale iono/tropo delays
3. SignalDropout              – randomly zero-out satellites (urban canyon)
4. GaussianNoise              – white noise on all features
5. UrbanCanyonAugmentation    – composite: dropout + multipath + CN₀ degradation
6. ComposeAugmentation        – chain multiple augmentations

All augmentors implement a consistent __call__(X: np.ndarray) -> np.ndarray
interface, where X has shape (N, seq_len, n_features).

Feature index map (must match FEATURE_COLUMNS in preprocessing.py)
───────────────────────────────────────────────────────────────────
 0  n_sats_total          8  std_cn0
 1  n_sats_gps            9  mean_iono_delay
 2  n_sats_galileo       10  std_iono_delay
 3  n_sats_beidou        11  mean_tropo_delay
 4  n_sats_glonass       12  mean_multipath
 5  mean_elevation_deg   13  std_multipath
 6  min_elevation_deg    14  pseudorange_residual
 7  mean_cn0
"""

from __future__ import annotations

import numpy as np
from abc import ABC, abstractmethod
from typing import List


# ─── Base class ───────────────────────────────────────────────────────────────

class BaseAugmentation(ABC):
    """Abstract base class for all GNSS augmentations."""

    def __init__(self, prob: float = 0.5, seed: int | None = None):
        """
        Parameters
        ----------
        prob : Probability of applying this augmentation to each sample.
        seed : Optional RNG seed for reproducibility.
        """
        self.prob = prob
        self._rng = np.random.default_rng(seed)

    @abstractmethod
    def _apply(self, X: np.ndarray) -> np.ndarray:
        """Apply augmentation to a single sample X of shape (seq_len, n_feat)."""

    def __call__(self, X: np.ndarray) -> np.ndarray:
        """
        Apply augmentation stochastically over a batch.

        Parameters
        ----------
        X : (N, seq_len, n_features)

        Returns
        -------
        X_aug : same shape as X
        """
        X = X.copy()
        for i in range(len(X)):
            if self._rng.random() < self.prob:
                X[i] = self._apply(X[i])
        return X


# ─── Concrete augmentations ───────────────────────────────────────────────────

class MultipathAugmentation(BaseAugmentation):
    """
    Add stochastic multipath bias to the pseudorange-residual and
    mean-multipath feature channels.

    Amplitude is inversely proportional to mean elevation
    (low-elevation satellites suffer more multipath).
    """

    def __init__(self, amplitude: float = 2.0, **kwargs):
        super().__init__(**kwargs)
        self.amplitude = amplitude

    def _apply(self, X: np.ndarray) -> np.ndarray:
        # Mean elevation stored in index 5
        mean_el = X[:, 5].mean()
        sigma = self.amplitude * np.exp(-mean_el / 25.0)
        bias = self._rng.normal(0, sigma, size=X.shape[0])

        # Perturb multipath (idx 12) and pseudorange residual (idx 14)
        X[:, 12] += bias
        X[:, 14] += np.abs(bias) * 0.5
        return X


class AtmosphericScaling(BaseAugmentation):
    """
    Scale ionospheric and tropospheric delay features to simulate
    different solar activity and weather conditions.
    """

    def __init__(self, iono_scale_range=(0.5, 2.5), tropo_scale_range=(0.8, 1.4), **kwargs):
        super().__init__(**kwargs)
        self.iono_range = iono_scale_range
        self.tropo_range = tropo_scale_range

    def _apply(self, X: np.ndarray) -> np.ndarray:
        iono_sf = self._rng.uniform(*self.iono_range)
        tropo_sf = self._rng.uniform(*self.tropo_range)
        X[:, 9]  *= iono_sf    # mean_iono_delay
        X[:, 10] *= iono_sf    # std_iono_delay
        X[:, 11] *= tropo_sf   # mean_tropo_delay
        return X


class SignalDropout(BaseAugmentation):
    """
    Simulate satellite signal loss by reducing n_sats counts and
    degrading GDOP (implicitly, via constellation counts).

    Models urban canyons, tree canopy, and mountainous masking.
    """

    def __init__(self, drop_fraction: float = 0.3, **kwargs):
        super().__init__(**kwargs)
        self.drop_fraction = drop_fraction

    def _apply(self, X: np.ndarray) -> np.ndarray:
        # Reduce satellite counts (indices 0–4)
        for idx in range(5):
            reduction = self._rng.uniform(0, self.drop_fraction)
            X[:, idx] = np.maximum(0, X[:, idx] * (1 - reduction))

        # Increase pseudorange residual to reflect poor geometry
        geometry_penalty = 1.0 + self._rng.uniform(0.2, 1.0)
        X[:, 14] *= geometry_penalty
        return X


class GaussianNoise(BaseAugmentation):
    """
    Additive white Gaussian noise on all features.
    Noise magnitude is scaled per feature by a fraction of its std.
    """

    def __init__(self, noise_fraction: float = 0.05, **kwargs):
        super().__init__(**kwargs)
        self.noise_fraction = noise_fraction

    def _apply(self, X: np.ndarray) -> np.ndarray:
        feature_std = X.std(axis=0) + 1e-8
        noise = self._rng.normal(0, self.noise_fraction * feature_std, size=X.shape)
        return X + noise


class UrbanCanyonAugmentation(BaseAugmentation):
    """
    Composite augmentation mimicking urban canyon conditions:
      - Heavy signal dropout (few visible satellites)
      - Strong multipath from building reflections
      - Degraded C/N₀
      - Elevated pseudorange residuals

    This is the harshest single augmentation and is useful for
    testing model robustness.
    """

    def __init__(self, severity: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.severity = severity  # 0–2 scale

    def _apply(self, X: np.ndarray) -> np.ndarray:
        # --- Satellite dropout: lose 30–60% of sats
        drop = self._rng.uniform(0.3, 0.6) * self.severity
        for idx in range(5):
            X[:, idx] = np.maximum(1, X[:, idx] * (1 - drop))

        # --- Elevation degradation (only low-elevation sats remain)
        el_penalty = self._rng.uniform(0.5, 0.8)
        X[:, 5] *= el_penalty    # mean_elevation_deg
        X[:, 6] *= el_penalty    # min_elevation_deg

        # --- CN₀ degradation
        cn0_loss = self._rng.uniform(3, 8) * self.severity
        X[:, 7] -= cn0_loss      # mean_cn0
        X[:, 8]  += cn0_loss * 0.3  # std_cn0 increases

        # --- Multipath spike
        mp_bias = self._rng.normal(0, 3.0 * self.severity, size=X.shape[0])
        X[:, 12] += mp_bias
        X[:, 13] += np.abs(mp_bias) * 0.5

        # --- Pseudorange residual
        X[:, 14] *= 1.0 + self._rng.uniform(0.5, 2.0) * self.severity

        return X


class ComposeAugmentation:
    """
    Chain multiple augmentations sequentially.

    Example
    -------
    >>> aug = ComposeAugmentation([
    ...     MultipathAugmentation(prob=0.4),
    ...     AtmosphericScaling(prob=0.3),
    ...     GaussianNoise(prob=0.5),
    ... ])
    >>> X_aug = aug(X_batch)
    """

    def __init__(self, transforms: List[BaseAugmentation]):
        self.transforms = transforms

    def __call__(self, X: np.ndarray) -> np.ndarray:
        for t in self.transforms:
            X = t(X)
        return X


# ─── Factory ─────────────────────────────────────────────────────────────────

def build_augmentation_pipeline(cfg) -> ComposeAugmentation:
    """
    Build augmentation pipeline from config namespace.

    Parameters
    ----------
    cfg : SimpleNamespace with ``augmentation`` sub-namespace (from config.yaml)

    Returns
    -------
    ComposeAugmentation
    """
    aug_cfg = cfg.augmentation
    return ComposeAugmentation([
        MultipathAugmentation(
            amplitude=aug_cfg.multipath_amplitude,
            prob=aug_cfg.multipath_prob,
        ),
        AtmosphericScaling(
            iono_scale_range=(1.0, aug_cfg.ionosphere_scale),
            tropo_scale_range=(1.0, aug_cfg.troposphere_scale),
            prob=0.35,
        ),
        SignalDropout(
            drop_fraction=aug_cfg.dropout_prob,
            prob=aug_cfg.urban_canyon_prob,
        ),
        GaussianNoise(
            noise_fraction=aug_cfg.noise_std,
            prob=0.50,
        ),
    ])
