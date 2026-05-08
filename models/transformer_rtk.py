"""
models/transformer_rtk.py
──────────────────────────
Transformer-based GNSS-RTK correction predictor.

Architecture overview
─────────────────────
Input: (batch, seq_len, input_dim)   — normalised GNSS feature sequences

  ┌─────────────────────────────────┐
  │  Linear Embedding  (input_dim → d_model)   │
  └───────────────┬─────────────────┘
                  │
  ┌───────────────▼─────────────────┐
  │  Positional Encoding (learnable)│
  └───────────────┬─────────────────┘
                  │
  ┌───────────────▼─────────────────┐
  │  Transformer Encoder            │
  │  (N layers, multi-head attn)    │
  └───────────────┬─────────────────┘
                  │ mean-pool over sequence
  ┌───────────────▼─────────────────┐
  │  Regression Head                │
  │  Linear(d_model, 64) → GELU     │
  │  Linear(64, output_dim=3)       │
  └───────────────┬─────────────────┘
                  │
Output: (batch, 3)   — ΔE, ΔN, ΔU corrections (normalised metres)

Design choices
──────────────
• Learnable positional encoding outperforms sinusoidal for short sequences
  typical in GNSS (< 100 epochs).
• Layer normalisation applied *before* attention (Pre-LN) for training stability.
• Dropout applied at embedding, attention, and head stages.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
from torch import Tensor


class LearnablePositionalEncoding(nn.Module):
    """
    Learnable 1-D positional embeddings.

    Preferred over sinusoidal encoding for short, fixed-length GNSS windows
    because the model can learn GNSS-specific temporal patterns.
    """

    def __init__(self, seq_len: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.pe = nn.Embedding(seq_len, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, d_model)

        Returns
        -------
        (batch, seq_len, d_model)
        """
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        return self.dropout(x + self.pe(positions))


class TransformerRTK(nn.Module):
    """
    Transformer encoder for GNSS-RTK correction regression.

    Parameters
    ----------
    input_dim          : Number of input features per epoch.
    d_model            : Internal representation dimension.
    nhead              : Number of attention heads (d_model % nhead == 0).
    num_encoder_layers : Stack depth.
    dim_feedforward    : FFN hidden dimension inside each encoder layer.
    dropout            : Dropout probability.
    output_dim         : Number of regression targets (default 3: E, N, U).
    seq_len            : Sequence length for positional encoding.

    Example
    -------
    >>> model = TransformerRTK(input_dim=16, d_model=128, nhead=8,
    ...                        num_encoder_layers=4, dim_feedforward=256)
    >>> x = torch.randn(32, 50, 16)   # batch=32, seq=50, feats=16
    >>> out = model(x)                # (32, 3)
    """

    def __init__(
        self,
        input_dim: int = 16,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        output_dim: int = 3,
        seq_len: int = 50,
    ):
        super().__init__()

        # ── Input projection ──────────────────────────────────────────────────
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )

        # ── Positional encoding ───────────────────────────────────────────────
        self.pos_enc = LearnablePositionalEncoding(seq_len, d_model, dropout)

        # ── Transformer encoder (Pre-LN variant) ──────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,   # Pre-LN for stable training
        )
        encoder_norm = nn.LayerNorm(d_model)
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=encoder_norm,
        )

        # ── Regression head ───────────────────────────────────────────────────
        self.head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim),
        )

        # ── Weight initialisation ─────────────────────────────────────────────
        self._init_weights()

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : (batch_size, seq_len, input_dim)

        Returns
        -------
        corrections : (batch_size, output_dim)
        """
        # Project to model dimension
        x = self.input_proj(x)                     # (B, L, d_model)

        # Positional encoding
        x = self.pos_enc(x)                        # (B, L, d_model)

        # Self-attention encoding
        x = self.transformer_encoder(x)            # (B, L, d_model)

        # Aggregate over time dimension (mean pooling > CLS token for regression)
        x = x.mean(dim=1)                          # (B, d_model)

        # Regress corrections
        return self.head(x)                        # (B, 3)

    def _init_weights(self) -> None:
        """Xavier uniform for linear layers, zero biases."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @property
    def n_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
