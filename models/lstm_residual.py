"""
models/lstm_residual.py
────────────────────────
Bidirectional LSTM with residual connections — used as the deep-learning
baseline and ablation comparison against TransformerRTK.

Architecture
────────────
Input: (batch, seq_len, input_dim)

  ┌──────────────────────────┐
  │ Input Projection          │  Linear(input_dim → hidden_size)
  └────────────┬─────────────┘
               │
  ┌────────────▼─────────────┐
  │ BiLSTM Block × n_layers   │  each layer: BiLSTM + residual + LayerNorm
  └────────────┬─────────────┘
               │ last hidden state (concat fwd + bwd)
  ┌────────────▼─────────────┐
  │ Regression Head           │  Linear → GELU → Dropout → Linear
  └────────────┬─────────────┘
               │
Output: (batch, 3)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class LSTMResidualBlock(nn.Module):
    """
    One BiLSTM layer with:
      - Bidirectional LSTM
      - Residual connection (projected if dims differ)
      - LayerNorm post-residual

    Parameters
    ----------
    input_size  : Feature dimension coming in.
    hidden_size : LSTM hidden units per direction.
    dropout     : Dropout on LSTM outputs.
    """

    def __init__(self, input_size: int, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        output_size = hidden_size * 2  # bidirectional

        # Residual projection (only if input_size ≠ output_size)
        self.residual_proj = (
            nn.Linear(input_size, output_size, bias=False)
            if input_size != output_size else nn.Identity()
        )
        self.norm = nn.LayerNorm(output_size)

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, input_size)

        Returns
        -------
        (batch, seq_len, hidden_size * 2)
        """
        out, _ = self.lstm(x)
        out = self.dropout(out)
        return self.norm(out + self.residual_proj(x))


class LSTMResidual(nn.Module):
    """
    Stacked Bidirectional LSTM with residual connections for GNSS-RTK
    correction regression.

    Parameters
    ----------
    input_dim   : Number of input features per epoch.
    hidden_size : LSTM hidden units per direction per layer.
    n_layers    : Number of stacked BiLSTM blocks.
    dropout     : Dropout probability.
    output_dim  : Number of regression targets (default 3: E, N, U).

    Example
    -------
    >>> model = LSTMResidual(input_dim=16, hidden_size=128, n_layers=3)
    >>> x = torch.randn(32, 50, 16)
    >>> out = model(x)   # (32, 3)
    """

    def __init__(
        self,
        input_dim: int = 16,
        hidden_size: int = 128,
        n_layers: int = 3,
        dropout: float = 0.1,
        output_dim: int = 3,
    ):
        super().__init__()

        # Build stacked residual BiLSTM blocks
        layers = []
        in_size = input_dim
        for _ in range(n_layers):
            layers.append(LSTMResidualBlock(in_size, hidden_size, dropout))
            in_size = hidden_size * 2
        self.encoder = nn.Sequential(*layers)

        # Regression head uses the last time-step's representation
        self.head = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, output_dim),
        )

        self._init_weights()

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x : (batch_size, seq_len, input_dim)

        Returns
        -------
        corrections : (batch_size, output_dim)
        """
        # Run all BiLSTM blocks
        for block in self.encoder:
            x = block(x)             # (B, L, hidden*2)

        # Take the final time-step
        x = x[:, -1, :]             # (B, hidden*2)
        return self.head(x)         # (B, 3)

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LSTM):
                for name, param in module.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    @property
    def n_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
