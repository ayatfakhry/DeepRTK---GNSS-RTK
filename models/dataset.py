"""
models/dataset.py
──────────────────
PyTorch Dataset wrappers for GNSS-RTK sequences.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from data.augmentation import ComposeAugmentation
from typing import Optional


class GNSSDataset(Dataset):
    """
    Wraps pre-windowed (X, y) numpy arrays for DataLoader consumption.

    Parameters
    ----------
    X          : Feature sequences, shape (N, seq_len, n_features).
    y          : Target corrections, shape (N, 3).
    augment    : Optional ComposeAugmentation applied at training time.

    Example
    -------
    >>> ds = GNSSDataset(X_train, y_train, augment=aug_pipeline)
    >>> dl = DataLoader(ds, batch_size=64, shuffle=True, num_workers=4)
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        augment: Optional[ComposeAugmentation] = None,
    ):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx]   # (seq_len, n_features)
        y = self.y[idx]   # (3,)

        if self.augment is not None:
            # Augment expects (N, L, F); wrap in batch dim, then squeeze
            x_np = x.numpy()[np.newaxis]      # (1, L, F)
            x_np = self.augment(x_np)
            x = torch.from_numpy(x_np[0])    # (L, F)

        return x, y
