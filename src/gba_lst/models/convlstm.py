"""ConvLSTM over the full spatial grid (single or multi-channel input)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fusion import SpatialEncoder, UNetDecoder


class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3, norm: bool = False):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
        )
        # GroupNorm, not BatchNorm: this cell runs once per timestep inside a
        # Python loop, and BatchNorm's running statistics don't have a
        # well-defined meaning shared across timesteps, whereas GroupNorm
        # normalizes per-sample and is safe to reuse the same module across
        # time. Gated behind `norm` (only on for ConvLSTM's `multiscale`
        # mode) so the plain configs' already-evaluated behavior is
        # unaffected -- see ConvLSTM below.
        self.gate_norm = nn.GroupNorm(4, 4 * hidden_dim) if norm else None
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor, h: torch.Tensor, c: torch.Tensor):
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        if self.gate_norm is not None:
            gates = self.gate_norm(gates)
        i, f, o, g = torch.split(gates, self.hidden_dim, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_new = f * c + i * g
        h_new = o * torch.tanh(c_new)
        return h_new, c_new


class LightSpatialEncoder(nn.Module):
    """Same idea as fusion.py's SpatialEncoder (2 conv+BN+ReLU+pool stages),
    but only 2 maxpools total instead of 3 -- (B,T,C,H,W) -> (B,T,out_channels,
    H/4,W/4), one skip map at H/2 instead of two. A separate, self-contained
    class rather than a parameterized SpatialEncoder so convlstm.py's
    downsample_pools=2 option can't destabilize fusion_st_afn's
    already-evaluated, unrelated use of SpatialEncoder."""

    def __init__(self, in_channels: int = 1, hidden_channels: int = 8, out_channels: int = 16):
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

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        skip = x.view(B, T, self.hidden_channels, H // 2, W // 2)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        _, C_out, H_out, W_out = x.shape
        x = x.reshape(B, T, C_out, H_out, W_out)
        return x, skip


class LightDecoder(nn.Module):
    """Matching 2-stage decoder for LightSpatialEncoder: one skip connection,
    two ConvTranspose2d upsamples (vs UNetDecoder's two skips / three ups)."""

    def __init__(self, in_channels: int, out_channels: int = 1, skip_channels: int | None = None):
        super().__init__()
        skip_channels = in_channels if skip_channels is None else skip_channels
        self.up1 = nn.ConvTranspose2d(in_channels + skip_channels, in_channels * 2, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(in_channels * 2)
        self.up2 = nn.ConvTranspose2d(in_channels * 2, out_channels, kernel_size=4, stride=2, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            if skip.shape[2:] != x.shape[2:]:
                skip = F.interpolate(skip, size=x.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.relu(self.bn1(self.up1(x)))
        return self.up2(x)


class ConvLSTM(nn.Module):
    def __init__(
        self,
        input_dim: int = 1,
        hidden_dim: int = 16,
        kernel_size: int = 3,
        num_layers: int = 2,
        residual: bool = False,
        multiscale: bool = False,
        downsample_pools: int = 3,
        cnn_hidden: int = 8,
        cnn_out: int = 16,
        output_h: int = 292,
        output_w: int = 445,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.residual = residual
        self.multiscale = multiscale
        self.downsample_pools = downsample_pools
        self.output_h, self.output_w = output_h, output_w

        if multiscale:
            # A 2-layer, 3x3-kernel ConvLSTM running directly on the full
            # grid has an effective receptive field of only ~5x5 pixels --
            # nowhere near enough to see regional-scale thermal patterns
            # (urban heat islands, coastal gradients). multiscale=True
            # downsamples each frame *before* the recurrence so the same 3x3
            # kernel covers more physical ground per step, then a matching
            # decoder (with skip connections) brings the recurrent hidden
            # state back up to the original resolution.
            #
            # downsample_pools=3 (the original option) reuses fusion_st_afn's
            # SpatialEncoder/UNetDecoder as-is: 8x downsample, biggest
            # receptive-field gain, but funnels everything through an H/8 x
            # W/8 bottleneck -- a 2026-08-17 full run found this traded away
            # enough fine per-pixel precision that it under*performed the
            # plain (non-multiscale) model on the test set (R2 0.799 vs
            # 0.848) despite a similar val loss, most visible as bilinear
            # smoothing after the final upsample.
            #
            # downsample_pools=2 (LightSpatialEncoder/LightDecoder) instead
            # downsamples only 4x, trading some of that receptive-field gain
            # back for less resolution loss through the bottleneck -- try
            # this first if downsample_pools=3 keeps losing to the plain
            # model on a real (non-smoke) run.
            #
            # apply_sigmoid=False (downsample_pools=3 path only) because this
            # model's target is z-score standardized, not the [0,1] min-max
            # scaling ST_AFN's sigmoid head assumes.
            if downsample_pools == 3:
                self.encoder = SpatialEncoder(input_dim, cnn_hidden, cnn_out)
                self.decoder = UNetDecoder(in_channels=hidden_dim, out_channels=1, skip_channels=[cnn_hidden, cnn_out], apply_sigmoid=False)
            elif downsample_pools == 2:
                self.encoder = LightSpatialEncoder(input_dim, cnn_hidden, cnn_out)
                self.decoder = LightDecoder(in_channels=hidden_dim, out_channels=1, skip_channels=cnn_hidden)
            else:
                raise ValueError(f"unsupported downsample_pools: {downsample_pools!r} (must be 2 or 3)")
            recurrent_input_dim = cnn_out
            self.output_conv = None
        else:
            recurrent_input_dim = input_dim
            self.encoder = None
            self.decoder = None
            self.output_conv = nn.Conv2d(hidden_dim, 1, kernel_size=1)

        self.cells = nn.ModuleList(
            [ConvLSTMCell(recurrent_input_dim if i == 0 else hidden_dim, hidden_dim, kernel_size, norm=multiscale) for i in range(num_layers)]
        )

        if residual:
            # Zero-init the layer that actually produces the final output (in
            # whichever mode) so the model starts out as an exact per-pixel
            # persistence predictor and only has to learn a correction on
            # top, rather than reconstructing the absolute LST field from
            # scratch -- this model tested *worse* than plain persistence
            # (R2 0.508 vs 0.552) without this. Default off so the original
            # config's already-evaluated behavior is untouched -- opt in with
            # `residual: true` in a model config's `params`.
            if not multiscale:
                final_layer = self.output_conv
            elif downsample_pools == 3:
                final_layer = self.decoder.up3
            else:
                final_layer = self.decoder.up2
            nn.init.zeros_(final_layer.weight)
            nn.init.zeros_(final_layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, T, C, H, W)
        batch, T, _, H, W = x.shape
        device = x.device

        if self.multiscale:
            x_enc, skip_raw = self.encoder(x)
            if self.downsample_pools == 3:
                skip = [skip_raw[0].mean(dim=1), skip_raw[1].mean(dim=1)]
            else:
                skip = skip_raw.mean(dim=1)
            recurrent_input = x_enc
            Hc, Wc = x_enc.shape[-2:]
        else:
            recurrent_input = x
            Hc, Wc = H, W

        h = [torch.zeros(batch, self.hidden_dim, Hc, Wc, device=device) for _ in range(self.num_layers)]
        c = [torch.zeros(batch, self.hidden_dim, Hc, Wc, device=device) for _ in range(self.num_layers)]
        for t in range(T):
            x_t = recurrent_input[:, t]
            for n in range(self.num_layers):
                input_t = x_t if n == 0 else h[n - 1]
                h[n], c[n] = self.cells[n](input_t, h[n], c[n])

        if self.multiscale:
            pred = self.decoder(h[-1], skip)
            if pred.shape[-2:] != (self.output_h, self.output_w):
                pred = F.interpolate(pred, size=(self.output_h, self.output_w), mode="bilinear", align_corners=False)
        else:
            pred = self.output_conv(h[-1])

        if self.residual:
            # x[:, -1, -1:] is this window's most recent timestep, last
            # channel -- the raw LST for lst_only, or the appended raw-LST
            # channel for full_feature -- i.e. the per-pixel persistence
            # baseline, in the same standardized units as pred.
            pred = pred + x[:, -1, -1:]
        return pred
