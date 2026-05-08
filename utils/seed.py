"""
utils/seed.py
─────────────
Ensures full reproducibility across NumPy, Python random, and PyTorch.
"""

import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Fix all random seeds for reproducibility.

    Parameters
    ----------
    seed : int
        Global random seed.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic cuDNN (slight perf cost, important for research)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
