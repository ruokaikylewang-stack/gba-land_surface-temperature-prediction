"""Spatiotemporal attention fusion network over the full spatial grid.

``ST_AFN`` operates on (batch, T, C, H, W) windows: spatial encoder
with skip connections -> windowed spatial attention -> temporal attention ->
U-Net-style decoder.

It used to carry an internal ``.to(device)`` call inside submodules based
on a module-level ``device`` global (see the old 融合网络.ipynb) -- that's
gone here; callers move the whole model with a single external
``model.to(device)`` like any other torch module.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1), :].unsqueeze(0)


class SpatialEncoder(nn.Module):
    """(B,T,C,H,W) -> (B,T,out_channels,H/8,W/8), plus the two intermediate
    (post-pool) feature maps for use as U-Net skip connections."""

    def __init__(self, in_channels: int = 1, hidden_channels: int = 4, out_channels: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.conv2 = nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU(inplace=True)
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor):
        B, T, C, H, W = x.shape
        x = x.reshape(B * T, C, H, W)

        skip_features = []
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        skip_features.append(x.view(B, T, self.hidden_channels, H // 2, W // 2))

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        skip_features.append(x.view(B, T, self.out_channels, H // 4, W // 4))

        x = self.pool(x)
        _, C_out, H_out, W_out = x.shape
        x = x.reshape(B, T, C_out, H_out, W_out)
        return x, skip_features


class WindowAttention2D(nn.Module):
    """Self-attention within local spatial windows, applied per (batch, time)."""

    def __init__(self, dim: int, window_h: int = 6, window_w: int = 8, num_heads: int = 2, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.window_h, self.window_w = window_h, window_w
        self.pos_encoding = PositionalEncoding(dim, max_len=window_h * window_w)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=num_heads, dim_feedforward=dim * 4, dropout=dropout, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        wh, ww = self.window_h, self.window_w

        if H <= wh and W <= ww:
            x = x.reshape(B * T, H * W, C)
            x = self.pos_encoding(x)
            x = self.transformer(x)
            return x.reshape(B, T, C, H, W)

        pad_h, pad_w = (wh - H % wh) % wh, (ww - W % ww) % ww
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        H_pad, W_pad = H + pad_h, W + pad_w

        x = x.view(B, T, C, H_pad // wh, wh, W_pad // ww, ww)
        x = x.permute(0, 1, 3, 5, 2, 4, 6)
        num_windows = (H_pad // wh) * (W_pad // ww)
        x = x.reshape(B * T * num_windows, wh * ww, C)
        x = self.pos_encoding(x)
        x = self.transformer(x)
        x = x.reshape(B, T, H_pad // wh, W_pad // ww, C, wh, ww)
        x = x.permute(0, 1, 4, 2, 5, 3, 6)
        x = x.reshape(B, T, C, H_pad, W_pad)
        if pad_h or pad_w:
            x = x[:, :, :, :H, :W]
        return x


class TemporalAttention(nn.Module):
    """Self-attention across time, applied independently at each spatial location."""

    def __init__(self, feature_dim: int, d_model: int = 8, nhead: int = 2, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(feature_dim, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len=100)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4, dropout=dropout, activation="gelu", batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, feature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        x = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, T, C)
        x = self.pos_encoding(self.input_proj(x))
        x = self.transformer(x)
        x = self.output_proj(x)
        x = x.reshape(B, H, W, T, C)
        return x.permute(0, 3, 4, 1, 2)


class UNetDecoder(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 1, skip_channels: list[int] | None = None, apply_sigmoid: bool = True):
        super().__init__()
        if skip_channels is None:
            skip_channels = [in_channels, in_channels]

        self.up1 = nn.ConvTranspose2d(in_channels + skip_channels[0], in_channels * 2, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(in_channels * 2)
        self.up2 = nn.ConvTranspose2d(in_channels * 2 + skip_channels[1], in_channels * 4, kernel_size=4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(in_channels * 4)
        self.up3 = nn.ConvTranspose2d(in_channels * 4, out_channels, kernel_size=4, stride=2, padding=1)
        self.relu = nn.ReLU(inplace=True)
        # ST_AFN/ST_AFN_Lite target is min-max scaled to [0,1] (sigmoid output
        # head), but this decoder is reused by convlstm.py's multiscale mode
        # for a z-score-standardized target -- apply_sigmoid=False there, so
        # the raw (unbounded) conv output passes through untouched.
        self.sigmoid = nn.Sigmoid() if apply_sigmoid else nn.Identity()

    def forward(self, x: torch.Tensor, skip_features: list[torch.Tensor] | None = None) -> torch.Tensor:
        if skip_features:
            skip = skip_features[0]
            if skip.shape[2:] != x.shape[2:]:
                skip = F.interpolate(skip, size=x.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.relu(self.bn1(self.up1(x)))

        if skip_features and len(skip_features) > 1:
            skip = skip_features[1]
            if skip.shape[2:] != x.shape[2:]:
                skip = F.interpolate(skip, size=x.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.relu(self.bn2(self.up2(x)))
        x = self.up3(x)
        return self.sigmoid(x)


class AdditiveTemporalPool(nn.Module):
    """Softmax-weighted average over time: a content-based score per
    timestep (``nn.Linear(feature_dim, 1)``) plus a learned per-position
    bias, instead of a full transformer stack. Parameter count is
    ``feature_dim + max_len`` versus TemporalAttention's ~tens of thousands
    -- see ST_AFN_Lite for why that matters with only 192 (highly
    overlapping) training windows."""

    def __init__(self, feature_dim: int, max_len: int = 12):
        super().__init__()
        self.score = nn.Linear(feature_dim, 1)
        self.pos_bias = nn.Parameter(torch.zeros(max_len, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        feat = x.permute(0, 1, 3, 4, 2)  # (B,T,H,W,C)
        scores = self.score(feat) + self.pos_bias[:T].view(1, T, 1, 1, 1)
        weights = torch.softmax(scores, dim=1)
        pooled = (feat * weights).sum(dim=1)  # (B,H,W,C)
        return pooled.permute(0, 3, 1, 2)  # (B,C,H,W)


class ST_AFN_Lite(nn.Module):
    """Parameter-light variant of ST_AFN, for when 192 highly-overlapping
    12-month windows (264 total samples, but train/val/test windows within a
    split share 11 of 12 months with their neighbors) give the two stacked
    transformer stacks in ST_AFN -- windowed spatial self-attention and
    temporal self-attention, each 2 layers -- little independent signal to
    fit despite the huge pixel count per sample.

    Drops windowed spatial attention entirely: the CNN encoder's receptive
    field plus U-Net skip connections already give local spatial context, and
    the spatial *structure* (coastline, urban core, terrain) repeats across
    every sample, so a convolutional inductive bias should generalize better
    from few samples than a learned attention pattern would. Replaces the
    temporal transformer with ``AdditiveTemporalPool``, a single learned
    softmax-weighted average over time. Same CNN encoder / U-Net decoder
    backbone as ST_AFN, so params/checkpoints for those parts are structured
    the same way.
    """

    def __init__(
        self,
        in_channels: int = 1,
        cnn_hidden: int = 16,
        cnn_out: int = 32,
        dropout: float = 0.15,
        output_h: int = 292,
        output_w: int = 445,
        max_len: int = 12,
    ):
        super().__init__()
        self.output_h, self.output_w = output_h, output_w
        self.spatial_encoder = SpatialEncoder(in_channels, cnn_hidden, cnn_out)
        self.temporal_pool = AdditiveTemporalPool(cnn_out, max_len=max_len)
        self.dropout = nn.Dropout(dropout)
        self.decoder = UNetDecoder(in_channels=cnn_out, out_channels=1, skip_channels=[cnn_hidden, cnn_out])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, skip_features_raw = self.spatial_encoder(x)
        skip_features = [skip_features_raw[0].mean(dim=1), skip_features_raw[1].mean(dim=1)]

        x = self.temporal_pool(x)  # (B, C_out, H_out, W_out)
        x = self.dropout(x)

        x = self.decoder(x, skip_features)
        if x.shape[-2:] != (self.output_h, self.output_w):
            x = F.interpolate(x, size=(self.output_h, self.output_w), mode="bilinear", align_corners=False)
        return x


class ST_AFN(nn.Module):
    """Fusion architecture: spatial encoder with skip connections ->
    windowed spatial attention -> temporal attention -> U-Net decoder."""

    def __init__(
        self,
        in_channels: int = 1,
        cnn_hidden: int = 4,
        cnn_out: int = 8,
        window_h: int = 6,
        window_w: int = 8,
        window_num_heads: int = 2,
        window_num_layers: int = 2,
        temporal_d_model: int = 8,
        temporal_nhead: int = 2,
        temporal_num_layers: int = 2,
        dropout: float = 0.1,
        output_h: int = 292,
        output_w: int = 445,
    ):
        super().__init__()
        self.output_h, self.output_w = output_h, output_w
        self.pos_encoding = PositionalEncoding(d_model=cnn_out, max_len=100)
        self.spatial_encoder = SpatialEncoder(in_channels, cnn_hidden, cnn_out)
        self.window_attention = WindowAttention2D(
            dim=cnn_out, window_h=window_h, window_w=window_w, num_heads=window_num_heads, num_layers=window_num_layers, dropout=dropout
        )
        self.temporal_attention = TemporalAttention(
            feature_dim=cnn_out, d_model=temporal_d_model, nhead=temporal_nhead, num_layers=temporal_num_layers, dropout=dropout
        )
        self.decoder = UNetDecoder(in_channels=cnn_out, out_channels=1, skip_channels=[cnn_hidden, cnn_out])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape
        x, skip_features_raw = self.spatial_encoder(x)
        _, T, C_out, H_out, W_out = x.shape

        skip_features = [skip_features_raw[0].mean(dim=1), skip_features_raw[1].mean(dim=1)]

        x = x.permute(0, 3, 4, 1, 2).contiguous().view(B * H_out * W_out, T, C_out)
        x = self.pos_encoding(x)
        x = x.view(B, H_out, W_out, T, C_out).permute(0, 3, 4, 1, 2)

        x = self.window_attention(x)
        x = self.temporal_attention(x)
        x = x.mean(dim=1)  # (B, C_out, H_out, W_out)

        x = self.decoder(x, skip_features)
        if x.shape[-2:] != (self.output_h, self.output_w):
            x = F.interpolate(x, size=(self.output_h, self.output_w), mode="bilinear", align_corners=False)
        return x
