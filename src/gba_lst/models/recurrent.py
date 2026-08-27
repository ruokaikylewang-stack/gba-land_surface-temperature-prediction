"""LSTM / GRU sequence models over a single land pixel's time window.

input_size=1 for the LST-only variant, input_size=n_features+1 for the
full-feature variant (engineered features + raw LST channel).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(
        self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2, residual: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        # nn.LSTM's own dropout kwarg only fires between stacked recurrent
        # layers (a no-op for num_layers=1), so it's paired with an explicit
        # Dropout on the final timestep's output -- the same dropout value
        # regularizes both the inter-layer connections and the fc head.
        # Default 0.0 so existing configs keep their original,
        # already-evaluated behavior -- opt in with `dropout: <value>` in a
        # model config's `params`.
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
        self.residual = residual
        if residual:
            # Zero-init so the model starts out as an exact persistence
            # predictor (pred == last observed value) and only has to learn a
            # correction from there, instead of the absolute LST value from
            # scratch. Default off so existing configs keep their original,
            # already-evaluated behavior -- opt in per config with
            # `residual: true` in `params`.
            nn.init.zeros_(self.fc.weight)
            nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        pred = self.fc(self.dropout(out[:, -1, :]))
        if self.residual:
            # x[:, -1, -1:] is this window's own most recent timestep, last
            # channel -- the raw LST for lst_only, or the appended raw-LST
            # channel for full_feature (see feature_dataset.py) -- i.e. the
            # persistence baseline, in the same standardized units as pred.
            pred = pred + x[:, -1, -1:]
        return pred


class GRUModel(nn.Module):
    def __init__(
        self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2, residual: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)
        self.residual = residual
        if residual:
            nn.init.zeros_(self.fc.weight)
            nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        pred = self.fc(self.dropout(out[:, -1, :]))
        if self.residual:
            pred = pred + x[:, -1, -1:]
        return pred
