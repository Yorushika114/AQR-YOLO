# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""AMEM v2 (Adaptive Morphology Enhancement & Spatial Routing Module).

Fixes all identified bottlenecks in AMEM v1:
1. Pixel-wise directional spatial router (3x3 + 1x7 + 7x1 DWConv) combined with bounded
   global morphology bias instead of collapsed global-scalar routing weights.
2. Aliasing-free deterministic alignment (bilinear upsampling; 0.5*avg + 0.5*max downsampling)
   replacing nearest-neighbor interpolation.
3. Lightweight unified bottleneck embedding (embed_dim=48) + single-stream BN near-identity
   residual (bn.weight=0.02) replacing double-zero attenuation and heavy 9-way full-width convs.
4. Lossless P2/4 channel-compressed PixelUnshuffle detail injection into P3/8.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _LightMorphBlock(nn.Module):
    """Lightweight multi-receptive-field + anisotropic directional depthwise enhancement block."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw_local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dw_mid = nn.Conv2d(channels, channels, 3, padding=3, dilation=3, groups=channels, bias=False)
        self.dw_h = nn.Conv2d(channels, channels, (1, 9), padding=(0, 4), groups=channels, bias=False)
        self.dw_v = nn.Conv2d(channels, channels, (9, 1), padding=(4, 0), groups=channels, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act1 = nn.SiLU(inplace=True)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.act2 = nn.SiLU(inplace=True)
        mid = max(channels // 4, 8)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw_local(x) + self.dw_mid(x) + self.dw_h(x) + self.dw_v(x)
        y = self.act1(self.bn1(y))
        y = self.act2(self.bn2(self.pw(y)))
        return y * self.se(y)


class _SpatialDirRouterStem(nn.Module):
    """Shared directional strip DWConv stem producing local morphological cues for pixel routing."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.dw_h = nn.Conv2d(channels, channels, (1, 7), padding=(0, 3), groups=channels, bias=False)
        self.dw_v = nn.Conv2d(channels, channels, (7, 1), padding=(3, 0), groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.dw3(x) + self.dw_h(x) + self.dw_v(x)))


class MorphologyConditionedScaleRouter(nn.Module):
    """Spatially-adaptive cross-scale morphology router with lightweight bottleneck enhancement."""

    def __init__(self, channels, hidden_dim: int = 16, p2_channels: int = 0, embed_dim: int = 48):
        super().__init__()
        if len(channels) < 2 or any(c < 1 for c in channels):
            raise ValueError("MCSR requires at least two positive feature channels")
        if hidden_dim < 1:
            raise ValueError("MCSR hidden_dim must be positive")
        self.channels = tuple(int(c) for c in channels)
        self.num_scales = len(self.channels)
        self.embed_dim = int(embed_dim)
        self.router_dim = 12  # per-scale compact channels fed to spatial router
        self.descriptor_dim = self.num_scales * 4
        self.p2_channels = int(p2_channels)

        # Lossless compressed P2/4 detail injection into P3/8
        if self.p2_channels > 0:
            p2_mid = max(self.p2_channels // 4, 8)
            self.p2_inject = nn.Sequential(
                nn.Conv2d(self.p2_channels, p2_mid, 1, bias=False),
                nn.BatchNorm2d(p2_mid),
                nn.SiLU(inplace=True),
                nn.PixelUnshuffle(2),
                nn.Conv2d(p2_mid * 4, self.channels[0], 1, bias=False),
                nn.BatchNorm2d(self.channels[0]),
            )
            nn.init.constant_(self.p2_inject[-1].weight, 0.05)
        else:
            self.p2_inject = None

        # 1. Input bottleneck projections (C_s -> embed_dim)
        self.in_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c, self.embed_dim, 1, bias=False),
                    nn.BatchNorm2d(self.embed_dim),
                    nn.SiLU(inplace=True),
                )
                for c in self.channels
            ]
        )

        # 2. Scale-prior + bounded global bias + pixel-wise directional spatial router
        self.base_logits = nn.Parameter(torch.eye(self.num_scales) * 1.5)
        self.router = nn.Sequential(
            nn.LayerNorm(self.descriptor_dim),
            nn.Linear(self.descriptor_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.num_scales * self.num_scales),
        )
        nn.init.normal_(self.router[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.router[-1].bias)

        self.router_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(self.embed_dim, self.router_dim, 1, bias=False),
                    nn.BatchNorm2d(self.router_dim),
                    nn.SiLU(inplace=True),
                )
                for _ in self.channels
            ]
        )
        cat_dim = self.router_dim * self.num_scales
        self.spatial_stem = _SpatialDirRouterStem(cat_dim)
        self.spatial_heads = nn.ModuleList([nn.Conv2d(cat_dim, self.num_scales, 1) for _ in self.channels])
        for h in self.spatial_heads:
            nn.init.zeros_(h.bias)

        # 3. Lightweight directional refinement & near-identity normalized residual back to C_t
        self.refine = nn.ModuleList([_LightMorphBlock(self.embed_dim) for _ in self.channels])
        self.out_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(self.embed_dim, c, 1, bias=False),
                    nn.BatchNorm2d(c),
                )
                for c in self.channels
            ]
        )
        for seq in self.out_proj:
            # Near-identity BN gamma=0.02 avoids epoch-0 perturbation while guaranteeing immediate grad flow
            nn.init.constant_(seq[-1].weight, 0.02)
            nn.init.zeros_(seq[-1].bias)

        self._last_routing_mean: torch.Tensor | None = None

    @staticmethod
    def _align(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """Aliasing-free deterministic scale alignment (0.5*avg + 0.5*max down, bilinear up)."""
        sh, sw = x.shape[-2], x.shape[-1]
        th, tw = size
        if sh == th and sw == tw:
            return x
        if sh > th and sw > tw and sh % th == 0 and sw % tw == 0:
            kh, kw = sh // th, sw // tw
            return 0.5 * F.avg_pool2d(x, (kh, kw), (kh, kw)) + 0.5 * F.max_pool2d(x, (kh, kw), (kh, kw))
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def _descriptor(self, feature: torch.Tensor) -> torch.Tensor:
        horizontal = (feature[..., 1:] - feature[..., :-1]).abs().mean(dim=(1, 2, 3))
        vertical = (feature[..., 1:, :] - feature[..., :-1, :]).abs().mean(dim=(1, 2, 3))
        return torch.stack(
            [
                feature.mean(dim=(1, 2, 3)),
                feature.std(dim=(1, 2, 3), unbiased=False),
                horizontal,
                vertical,
            ],
            dim=1,
        )

    def describe(self, features: list[torch.Tensor]) -> torch.Tensor:
        if len(features) != self.num_scales:
            raise ValueError(f"MCSR expected {self.num_scales} features, got {len(features)}")
        return torch.cat([self._descriptor(f) for f in features], dim=1)

    def forward(
        self,
        features: list[torch.Tensor],
        descriptor: torch.Tensor | None = None,
        p2: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        """Route pixel-adaptive cross-scale residual features back into P3/P4/P5."""
        feats = list(features)
        if p2 is not None and self.p2_inject is not None:
            p2_feat = self.p2_inject(p2)
            if p2_feat.shape[-2:] != feats[0].shape[-2:]:
                p2_feat = self._align(p2_feat, feats[0].shape[-2:])
            feats[0] = feats[0] + p2_feat

        if descriptor is None:
            descriptor = self.describe(feats)
        global_delta = torch.tanh(self.router(descriptor).view(-1, self.num_scales, self.num_scales))
        base = self.base_logits.unsqueeze(0) + global_delta  # (B, T, S)

        embeds = [proj(f) for proj, f in zip(self.in_proj, feats)]
        rcues = [rp(z) for rp, z in zip(self.router_proj, embeds)]

        outputs = []
        routing_rows = []
        for t_idx, target in enumerate(feats):
            thw = target.shape[-2:]
            aligned_r = [self._align(r, thw) for r in rcues]
            spatial_feat = self.spatial_stem(torch.cat(aligned_r, dim=1))
            spatial_delta = 1.5 * torch.tanh(self.spatial_heads[t_idx](spatial_feat))
            logits = base[:, t_idx].unsqueeze(-1).unsqueeze(-1) + spatial_delta
            weights = logits.softmax(dim=1)  # (B, S, H_t, W_t)

            if not self.training:
                routing_rows.append(weights.detach().mean(dim=(0, 2, 3)))  # (S,)

            aligned_e = [self._align(z, thw) for z in embeds]
            stacked = torch.stack(aligned_e, dim=1)  # (B, S, E, H_t, W_t)
            routed = (stacked * weights.unsqueeze(2)).sum(dim=1)
            refined = self.refine[t_idx](routed)
            outputs.append(target + self.out_proj[t_idx](refined))

        if routing_rows:
            self._last_routing_mean = torch.stack(routing_rows, dim=0)  # (T, S)
        return outputs
