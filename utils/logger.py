"""
utils/logger.py
───────────────
Configures a colourised console + rotating file logger used project-wide.
"""

import logging
import sys
from pathlib import Path


def get_logger(name: str = "DeepRTK", log_dir: str = "models/logs") -> logging.Logger:
    """
    Return (or create) a named logger that writes to stdout and a log file.

    Parameters
    ----------
    name    : Logger name (shown in every log line).
    log_dir : Directory where ``<name>.log`` is written.

    Returns
    -------
    logging.Logger
    """
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    fh = logging.FileHandler(log_path / f"{name}.log", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
