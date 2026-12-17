# -*- coding: utf-8 -*-
"""
Dual-branch conditional diffusion denoiser with multiscale U-Net branches.

1. Downsample and upsample along Z, Y, and X while preserving T.
2. Use one residual block per encoder/decoder level; num_blocks controls only
   the bottleneck depth.
3. Fuse timestep, OMNI scalar, and OMNI sequence embeddings by concatenation,
   then use separate WAM and IPE condition projections.
4. Use eight physical coordinate channels: cyclic absolute UTC hour sine
   and cosine, physical height scaled by 1e6 m, normalized latitude, cyclic
   longitude sine and cosine, and local solar time sine and cosine.
5. Add vertical-column context only inside the IPE bottleneck. WAM and IPE
   latent features remain fully independent.
6. Zero-initialize FiLM modulation and the final residual/context convolutions
   so residual paths start close to identity.

Tensor convention
-----------------
All state tensors use [B, C, T, Z, Y, X]. Spatial convolutions act on [Z, Y, X]
independently for every time frame. Temporal convolutions act along T at every
spatial voxel.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor

# Explicit marker for deployment verification.
MODEL_ARCH_VERSION = "revision3_zyx_cross_attn_absolute_hour_no_tec_v1"
PRECISION_POLICY_VERSION = "fp32_coupling_v2"



@dataclass
class ModelConfig:
    wam_channels: int = 7
    ipe_channels: int = 10
    cond_voxel_wam_channels: int = 0
    cond_voxel_ipe_channels: int = 0
    cond_history_wam_channels: int = 0
    cond_history_ipe_channels: int = 0
    num_scalar_conditions: int = 11
    omni_seq_channels: int = 6
    base_channels: int = 32

    # Number of bottleneck residual blocks.
    num_blocks: int = 3
    emb_dim: int = 128
    dropout: float = 0.05
    use_coord_channels: bool = True

    unet_depth: int = 2
    max_channel_multiplier: int = 4

    # WAM -> IPE cross-attention configuration.
    cross_attn_head_dim: int = 32
    cross_attn_num_heads: int = 4
    cross_attn_window: int = 8

    # Preserve physical/model-space boundaries while using low-precision features.
    fp32_sensitive_ops: bool = True


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: Tensor) -> Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0, device=t.device))
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2:
            emb = F.pad(emb, (0, 1))
        return emb


class ScalarConditionEncoder(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim * 2, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        if mask is None:
            mask = torch.ones_like(x)
        return self.net(torch.cat([x, mask], dim=-1))


class OmniSequenceEncoder(nn.Module):
    def __init__(self, in_channels: int, emb_dim: int):
        super().__init__()
        hidden = max(emb_dim // 2, 1)
        self.net = nn.Sequential(
            nn.Conv1d(in_channels * 2, hidden, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(hidden, emb_dim, 3, padding=1),
            nn.SiLU(),
        )
        self.proj = nn.Linear(emb_dim, emb_dim)

    def forward(self, seq: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        if mask is None:
            mask = torch.ones_like(seq)
        h = self.net(torch.cat([seq, mask], dim=1))

        # Existing masks use the same validity along the channel axis. The
        # first channel therefore supplies the temporal validity weights.
        time_mask = mask[:, :1]
        valid = time_mask.sum(dim=2).clamp_min(1.0)
        pooled = (h * time_mask).sum(dim=2) / valid
        return self.proj(pooled)


class FiLM(nn.Module):
    """Feature-wise affine modulation initialized as the identity transform."""

    def __init__(self, emb_dim: int, channels: int):
        super().__init__()
        self.to_gamma_beta = nn.Linear(emb_dim, channels * 2)
        nn.init.zeros_(self.to_gamma_beta.weight)
        nn.init.zeros_(self.to_gamma_beta.bias)

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        gamma, beta = self.to_gamma_beta(emb).chunk(2, dim=1)
        shape = [x.shape[0], x.shape[1]] + [1] * (x.dim() - 2)
        return x * (1.0 + gamma.view(*shape)) + beta.view(*shape)


def _group_count(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _apply_spatial(module: nn.Module, x: Tensor) -> Tensor:
    """Apply a 3-D module to [Z,Y,X] independently at every time frame."""
    b, c, t, z, y, x_size = x.shape
    h = x.permute(0, 2, 1, 3, 4, 5).reshape(b * t, c, z, y, x_size)
    h = module(h)
    z2, y2, x2 = h.shape[-3:]
    return h.reshape(b, t, h.shape[1], z2, y2, x2).permute(0, 2, 1, 3, 4, 5)


def _apply_temporal(module: nn.Module, x: Tensor) -> Tensor:
    """Apply a 1-D module along T independently at every spatial voxel."""
    b, c, t, z, y, x_size = x.shape
    h = x.permute(0, 3, 4, 5, 1, 2).reshape(b * z * y * x_size, c, t)
    h = module(h)
    return h.reshape(b, z, y, x_size, h.shape[1], h.shape[2]).permute(0, 4, 5, 1, 2, 3)


class SpatiotemporalResBlock(nn.Module):
    """Factorized spatial-temporal residual block with FiLM conditioning."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        emb_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.spatial1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.film = FiLM(emb_dim, out_channels)

        self.norm2 = nn.GroupNorm(_group_count(out_channels), out_channels)
        self.spatial2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.temporal = nn.Conv1d(out_channels, out_channels, 3, padding=1)
        self.dropout = nn.Dropout(dropout)

        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv3d(in_channels, out_channels, 1)
        )

        # The learned residual branch starts at zero, while the skip path is
        # immediately usable. PyTorch Conv1d biases are already zero by default.
        nn.init.zeros_(self.spatial2.weight)
        if self.spatial2.bias is not None:
            nn.init.zeros_(self.spatial2.bias)

    def forward(self, x: Tensor, emb: Tensor) -> Tensor:
        residual = _apply_spatial(self.skip, x)

        h = _apply_spatial(self.norm1, x)
        h = F.silu(h)
        h = _apply_spatial(self.spatial1, h)
        h = self.film(h, emb)

        h = _apply_spatial(self.norm2, h)
        h = F.silu(h)
        h = self.dropout(h)
        h = _apply_spatial(self.spatial2, h)
        h = _apply_temporal(self.temporal, h)
        return residual + h


class Factorized4DBlock(SpatiotemporalResBlock):
    def __init__(self, channels: int, emb_dim: int, dropout: float):
        super().__init__(channels, channels, emb_dim, dropout)

    @staticmethod
    def apply_spatial(module: nn.Module, x: Tensor) -> Tensor:
        return _apply_spatial(module, x)

    @staticmethod
    def apply_temporal(module: nn.Module, x: Tensor) -> Tensor:
        return _apply_temporal(module, x)


class SpatialDownsample(nn.Module):
    """Downsample altitude/latitude/longitude; preserve only T."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=(2, 2, 2),
            padding=1,
        )

    def forward(self, x: Tensor) -> Tensor:
        return _apply_spatial(self.conv, x)



class SpatialUpsample(nn.Module):
    """Upsample altitude/latitude/longitude, then refine."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, 3, padding=1)

    def forward(self, x: Tensor, target_spatial_shape: Tuple[int, int, int]) -> Tensor:
        target_z, target_y, target_x = target_spatial_shape
        b, c, t, z, y, x_size = x.shape
        # Trilinear interpolation upsamples altitude, latitude, and longitude
        # together, applied independently to every time frame.
        h = x.permute(0, 2, 1, 3, 4, 5).reshape(b * t, c, z, y, x_size)
        h = F.interpolate(
            h,
            size=(target_z, target_y, target_x),
            mode="trilinear",
            align_corners=False,
        )
        h = h.reshape(b, t, c, target_z, target_y, target_x).permute(0, 2, 1, 3, 4, 5)
        return _apply_spatial(self.conv, h)



class VerticalColumnContext(nn.Module):
    """IPE-only global context derived from each complete vertical column.

    For every (B,T,Y,X) column, mean and max features over Z are combined and
    broadcast back to all altitude levels. This gives the IPE bottleneck access
    to whole-column information without mixing WAM and IPE latent features.
    """

    def __init__(self, channels: int, fp32_sensitive_ops: bool = True):
        super().__init__()
        self.fp32_sensitive_ops = bool(fp32_sensitive_ops)
        hidden = max(channels, 8)
        self.net = nn.Sequential(
            nn.Conv3d(channels * 2, hidden, 1),
            nn.SiLU(),
            nn.Conv3d(hidden, channels, 1),
        )
        final = self.net[-1]
        assert isinstance(final, nn.Conv3d)
        nn.init.zeros_(final.weight)
        if final.bias is not None:
            nn.init.zeros_(final.bias)

    def forward(self, x: Tensor) -> Tensor:
        if self.fp32_sensitive_ops and torch.is_autocast_enabled(x.device.type):
            with torch.autocast(device_type=x.device.type, enabled=False):
                return self._forward_impl(x.float())
        return self._forward_impl(x)

    def _forward_impl(self, x: Tensor) -> Tensor:
        mean_z = x.mean(dim=3, keepdim=True)
        max_z = x.amax(dim=3, keepdim=True)
        context = torch.cat([mean_z, max_z], dim=1)
        context = _apply_spatial(self.net, context)
        return x + context.expand(-1, -1, -1, x.shape[3], -1, -1)


class CrossBranchAttention(nn.Module):
    """Decoupled cross-attention from a WAM source to an IPE query.

    Query features come from the IPE bottleneck and key/value features from the
    WAM bottleneck. A learned horizontal offset field (flow) is first used to
    shift the WAM key/value positions, so the coupling is advective rather than
    purely column-wise. Attention is then evaluated along the vertical Z axis
    with a band mask.
    """

    def __init__(
        self,
        channels: int,
        head_dim: int = 32,
        num_heads: int = 4,
        window: int = 8,
        fp32_sensitive_ops: bool = True,
    ):
        super().__init__()
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.window = int(window)
        self.fp32_sensitive_ops = bool(fp32_sensitive_ops)
        inner = self.head_dim * self.num_heads
        self.to_q = nn.Linear(channels, inner, bias=False)
        self.to_k = nn.Linear(channels, inner, bias=False)
        self.to_v = nn.Linear(channels, inner, bias=False)
        self.to_out = nn.Linear(inner, channels, bias=False)

        # Learned horizontal flow: WAM features -> (dy, dx) per (t, y, x).
        self.offset_head = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.SiLU(),
            nn.Conv3d(channels, 2, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
        )
        final_off = self.offset_head[-1]
        assert isinstance(final_off, nn.Conv3d)
        nn.init.zeros_(final_off.weight)
        if final_off.bias is not None:
            nn.init.zeros_(final_off.bias)

    def _band_mask(self, zi: int, zw: int, device: torch.device) -> Tensor:
        i = torch.arange(zi, device=device, dtype=torch.float32)
        j = torch.arange(zw, device=device, dtype=torch.float32)
        center = i * ((zw - 1) / max(zi - 1, 1))
        dist = (j[None, :] - center[:, None]).abs()
        return dist <= self.window

    def _warp_kv(self, kv: Tensor) -> Tensor:
        # kv: [B, C, T, Zw, Y, X]
        b, c, t, zw, y, x = kv.shape

        # Per-(t,y,x) flow, shared across Z. Zero-initialized, so it starts as
        # the identity (no horizontal shift).
        feat = kv.mean(dim=3, keepdim=True)  # [B, C, T, 1, Y, X]
        off = _apply_spatial(self.offset_head, feat)  # [B, 2, T, 1, Y, X]
        off = off.squeeze(3)  # [B, 2, T, Y, X]

        n = b * t
        kv_flat = kv.permute(0, 2, 1, 3, 4, 5).reshape(n, c, zw, y, x)

        # Pixel-center coordinates match align_corners=False, including size 1.
        zz = (torch.arange(zw, device=kv.device, dtype=kv.dtype) + 0.5) * (2.0 / zw) - 1.0
        yy = (torch.arange(y, device=kv.device, dtype=kv.dtype) + 0.5) * (2.0 / y) - 1.0
        xx = (torch.arange(x, device=kv.device, dtype=kv.dtype) + 0.5) * (2.0 / x) - 1.0

        gz = zz[:, None, None].expand(zw, y, x)
        gy = yy[None, :, None].expand(zw, y, x)
        gx = xx[None, None, :].expand(zw, y, x)

        dy = off[:, 0:1].reshape(b, t, 1, y, x).expand(b, t, zw, y, x).reshape(n, zw, y, x)
        dx = off[:, 1:2].reshape(b, t, 1, y, x).expand(b, t, zw, y, x).reshape(n, zw, y, x)

        gy = gy[None].expand(n, zw, y, x) + dy
        gx = gx[None].expand(n, zw, y, x) + dx
        gz = gz[None].expand(n, zw, y, x)

        grid = torch.stack([gx, gy, gz], dim=-1)  # grid_sample coordinates: (x, y, z).
        warped = F.grid_sample(
            kv_flat,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return warped.reshape(b, t, c, zw, y, x).permute(0, 2, 1, 3, 4, 5)

    def forward(self, q: Tensor, kv: Tensor) -> Tensor:
        if self.fp32_sensitive_ops and torch.is_autocast_enabled(q.device.type):
            # Protect projections before they can overflow in FP16.
            with torch.autocast(device_type=q.device.type, enabled=False):
                return self._forward_impl(q.float(), kv.float())
        return self._forward_impl(q, kv)

    def _forward_impl(self, q: Tensor, kv: Tensor) -> Tensor:
        # q:  [B, C, T, Zi, Y, X]
        # kv: [B, C, T, Zw, Y, X]
        b, c, t, zi, y, x_size = q.shape
        zw = kv.shape[3]
        n = b * t * y * x_size

        if self.fp32_sensitive_ops and torch.is_autocast_enabled(kv.device.type):
            # Flow, sampling coordinates, and interpolation retain FP32 precision.
            with torch.autocast(device_type=kv.device.type, enabled=False):
                kv = self._warp_kv(kv.float())
        else:
            kv = self._warp_kv(kv)

        q_col = q.permute(0, 2, 4, 5, 3, 1).reshape(n, zi, c)
        k_col = kv.permute(0, 2, 4, 5, 3, 1).reshape(n, zw, c)

        Q = self.to_q(q_col).view(n, zi, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.to_k(k_col).view(n, zw, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.to_v(k_col).view(n, zw, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.fp32_sensitive_ops:
            # Promote before the dot product so FP16 scores cannot overflow first.
            with torch.autocast(device_type=q.device.type, enabled=False):
                scores = torch.matmul(Q.float(), K.float().transpose(-1, -2)) / (self.head_dim ** 0.5)
                mask = self._band_mask(zi, zw, q.device)
                scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
                attn = F.softmax(scores, dim=-1)
                out = torch.matmul(attn, V.float())
        else:
            scores = torch.matmul(Q, K.transpose(-1, -2)) / (self.head_dim ** 0.5)
            mask = self._band_mask(zi, zw, q.device)
            scores = scores.masked_fill(~mask[None, None, :, :], float("-inf"))
            attn = F.softmax(scores, dim=-1)
            out = torch.matmul(attn, V)
        out = out.permute(0, 2, 1, 3).reshape(n, zi, self.head_dim * self.num_heads)
        out = self.to_out(out)
        return out.reshape(b, t, y, x_size, zi, c).permute(0, 5, 1, 4, 2, 3)


class CrossBranchInject(nn.Module):
    """One-way, additive, zero-initialized WAM -> IPE injection.

    A cross-attention context is projected through a zero-initialized 1x1
    convolution and added back to the IPE bottleneck. At initialization the
    injection is exactly zero, so the model starts as the decoupled dual-branch
    baseline and the coupling is learned as a controlled residual correction.
    """

    def __init__(
        self,
        channels: int,
        head_dim: int = 32,
        num_heads: int = 4,
        window: int = 8,
        fp32_sensitive_ops: bool = True,
    ):
        super().__init__()
        self.attention = CrossBranchAttention(
            channels, head_dim, num_heads, window,
            fp32_sensitive_ops=fp32_sensitive_ops,
        )
        self.zero_conv = nn.Conv3d(channels, channels, 1)
        nn.init.zeros_(self.zero_conv.weight)
        if self.zero_conv.bias is not None:
            nn.init.zeros_(self.zero_conv.bias)

    def forward(self, h: Tensor, source: Tensor) -> Tensor:
        if self.attention.fp32_sensitive_ops and torch.is_autocast_enabled(h.device.type):
            with torch.autocast(device_type=h.device.type, enabled=False):
                context = self.attention(h.float(), source.float())
                delta = _apply_spatial(self.zero_conv, context)
                return h.float() + delta
        context = self.attention(h, source)
        delta = _apply_spatial(self.zero_conv, context)
        return h + delta


class BranchNet(nn.Module):
    """Horizontal multi-scale spatiotemporal U-Net for one native Z grid."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cfg: ModelConfig,
        use_vertical_column_context: bool = False,
        use_cross_context: bool = False,
    ):
        super().__init__()
        depth = max(int(cfg.unet_depth), 1)
        bottleneck_blocks = max(int(cfg.num_blocks), 1)

        channels = [
            cfg.base_channels * min(2**level, cfg.max_channel_multiplier)
            for level in range(depth + 1)
        ]
        self.channels = channels
        self.fp32_sensitive_ops = bool(cfg.fp32_sensitive_ops)
        self.in_proj = nn.Conv3d(in_channels, channels[0], 3, padding=1)

        # Exactly one block at each encoder resolution.
        self.encoder_stages = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        for level in range(depth):
            self.encoder_stages.append(
                SpatiotemporalResBlock(
                    channels[level],
                    channels[level],
                    cfg.emb_dim,
                    cfg.dropout,
                )
            )
            self.downsamples.append(
                SpatialDownsample(channels[level], channels[level + 1])
            )

        # num_blocks controls only bottleneck depth.
        self.mid_blocks = nn.ModuleList(
            [
                SpatiotemporalResBlock(
                    channels[-1],
                    channels[-1],
                    cfg.emb_dim,
                    cfg.dropout,
                )
                for _ in range(bottleneck_blocks)
            ]
        )
        self.vertical_column_context = (
            VerticalColumnContext(channels[-1], fp32_sensitive_ops=cfg.fp32_sensitive_ops)
            if use_vertical_column_context
            else nn.Identity()
        )
        self.use_cross_context = use_cross_context
        self.cross_inject = (
            CrossBranchInject(
                channels[-1],
                head_dim=cfg.cross_attn_head_dim,
                num_heads=cfg.cross_attn_num_heads,
                window=cfg.cross_attn_window,
                fp32_sensitive_ops=cfg.fp32_sensitive_ops,
            )
            if use_cross_context
            else None
        )

        # Exactly one block at each decoder resolution.
        self.upsamples = nn.ModuleList()
        self.decoder_stages = nn.ModuleList()
        for level in reversed(range(depth)):
            self.upsamples.append(
                SpatialUpsample(channels[level + 1], channels[level])
            )
            self.decoder_stages.append(
                SpatiotemporalResBlock(
                    channels[level] * 2,
                    channels[level],
                    cfg.emb_dim,
                    cfg.dropout,
                )
            )

        self.out_norm = nn.GroupNorm(_group_count(channels[0]), channels[0])
        self.out_proj = nn.Conv3d(channels[0], out_channels, 3, padding=1)

    def forward(
        self,
        x: Tensor,
        emb: Tensor,
        wam_bottleneck: Optional[Tensor] = None,
        return_bottleneck: bool = False,
    ) -> Tensor:
        amp_enabled = torch.is_autocast_enabled(x.device.type)
        if self.fp32_sensitive_ops and amp_enabled:
            # Read log densities and physical coordinates before FP16 rounding.
            with torch.autocast(device_type=x.device.type, enabled=False):
                h = _apply_spatial(self.in_proj, x.float())
            h = h.to(dtype=torch.get_autocast_dtype(x.device.type))
        else:
            h = _apply_spatial(self.in_proj, x)
        skips = []

        for stage, downsample in zip(self.encoder_stages, self.downsamples):
            h = stage(h, emb)
            skips.append(h)
            h = downsample(h)

        for block in self.mid_blocks:
            h = block(h, emb)
        if self.cross_inject is not None and wam_bottleneck is not None:
            h = self.cross_inject(h, wam_bottleneck)
        bottleneck = h
        h = self.vertical_column_context(h)

        for upsample, stage, skip in zip(
            self.upsamples,
            self.decoder_stages,
            reversed(skips),
        ):
            h = upsample(h, skip.shape[-3:])
            h = torch.cat([h, skip], dim=1)
            h = stage(h, emb)

        if self.fp32_sensitive_ops and amp_enabled:
            # Predict continuous log densities in FP32 before exponentiation.
            with torch.autocast(device_type=x.device.type, enabled=False):
                h = _apply_spatial(self.out_norm, h.float())
                h = F.silu(h)
                out = _apply_spatial(self.out_proj, h)
        else:
            h = _apply_spatial(self.out_norm, h)
            h = F.silu(h)
            out = _apply_spatial(self.out_proj, h)
        if return_bottleneck:
            return out, bottleneck
        return out



class ColumnNullDualBranchDiffusion(nn.Module):
    @staticmethod
    def architecture_signature() -> str:
        """Return the architecture identifier used for checkpoint validation."""
        return MODEL_ARCH_VERSION

    """Conditional dual-branch U-Net denoiser used by the diffusion objective."""

    COORD_CHANNELS = 8

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg = replace(cfg, cond_voxel_ipe_channels=0)
        self.cfg = cfg

        self.time_emb = SinusoidalTimeEmbedding(cfg.emb_dim)
        self.scalar_encoder = ScalarConditionEncoder(
            cfg.num_scalar_conditions,
            cfg.emb_dim,
        )
        self.omni_seq_encoder = OmniSequenceEncoder(
            cfg.omni_seq_channels,
            cfg.emb_dim,
        )

        # Concatenate rather than add heterogeneous condition embeddings.
        self.condition_fusion = nn.Sequential(
            nn.Linear(cfg.emb_dim * 3, cfg.emb_dim * 2),
            nn.SiLU(),
            nn.Linear(cfg.emb_dim * 2, cfg.emb_dim),
            nn.SiLU(),
        )
        self.wam_condition_proj = nn.Sequential(
            nn.Linear(cfg.emb_dim, cfg.emb_dim),
            nn.SiLU(),
            nn.Linear(cfg.emb_dim, cfg.emb_dim),
        )
        self.ipe_condition_proj = nn.Sequential(
            nn.Linear(cfg.emb_dim, cfg.emb_dim),
            nn.SiLU(),
            nn.Linear(cfg.emb_dim, cfg.emb_dim),
        )

        coord_ch = self.COORD_CHANNELS if cfg.use_coord_channels else 0
        wam_in = (
            cfg.wam_channels
            + cfg.cond_voxel_wam_channels
            + cfg.cond_history_wam_channels
            + coord_ch
        )
        ipe_in = (
            cfg.ipe_channels
            + cfg.cond_history_ipe_channels
            + coord_ch
        )

        self.wam_branch = BranchNet(
            wam_in,
            cfg.wam_channels,
            cfg,
            use_vertical_column_context=False,
        )
        self.ipe_branch = BranchNet(
            ipe_in,
            cfg.ipe_channels,
            cfg,
            use_vertical_column_context=True,
            use_cross_context=True,
        )


    @staticmethod
    def _as_batch_axis(values: Tensor, batch_size: int, axis_size: int) -> Tensor:
        """Normalize coordinate arrays to [B, axis_size]."""
        if values.dim() == 0:
            values = values.view(1, 1)
        elif values.dim() == 1:
            if values.numel() == axis_size:
                values = values.unsqueeze(0)
            elif values.numel() == batch_size:
                values = values[:, None]
            else:
                raise ValueError(
                    f"Cannot interpret coordinate shape {tuple(values.shape)} "
                    f"for B={batch_size}, axis={axis_size}."
                )
        elif values.dim() != 2:
            raise ValueError(f"Expected scalar/1-D/2-D coordinate, got {tuple(values.shape)}")

        if values.shape[0] == 1 and batch_size > 1:
            values = values.expand(batch_size, -1)
        if values.shape[1] == 1 and axis_size > 1:
            values = values.expand(-1, axis_size)
        if values.shape != (batch_size, axis_size):
            raise ValueError(
                f"Coordinate shape resolved to {tuple(values.shape)}, expected "
                f"({batch_size}, {axis_size})."
            )
        return values

    def _cyclic_hour(
        self,
        cond: Mapping[str, Tensor],
        batch_size: int,
        time_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """Return absolute UTC hour for cyclic encoding.

        Priority:
        1. cond['utc_hour']
        2. cond['time_unix'] converted to UTC hour
        """
        if "utc_hour" in cond:
            hour = cond["utc_hour"].to(device=device, dtype=dtype)
            hour = self._as_batch_axis(hour, batch_size, time_size)
        elif "time_unix" in cond:
            unix = cond["time_unix"].to(device=device, dtype=dtype)
            unix = self._as_batch_axis(unix, batch_size, time_size)
            hour = torch.remainder(unix, 86400.0) / 3600.0
        else:
            raise ValueError("Absolute time encoding requires cond['utc_hour'] or cond['time_unix'].")
        return torch.remainder(hour, 24.0)

    def _coords(
        self,
        ref: Tensor,
        cond: Mapping[str, Tensor],
        branch: str,
    ) -> Tensor:
        b, _, t, z, y, x_size = ref.shape
        device, dtype = ref.device, ref.dtype

        cyclic_hour = self._cyclic_hour(
            cond,
            b,
            t,
            device,
            dtype,
        )
        phase_t = cyclic_hour * (2.0 * torch.pi / 24.0)

        def expand_time(v: Tensor) -> Tensor:
            return v[:, None, :, None, None, None].expand(b, 1, t, z, y, x_size)

        time_sin_ch = expand_time(torch.sin(phase_t))
        time_cos_ch = expand_time(torch.cos(phase_t))

        lat = cond["lat_deg"].to(device=device, dtype=dtype)
        lon = cond["lon_deg"].to(device=device, dtype=dtype)
        lat = self._as_batch_axis(lat, b, y)
        lon = self._as_batch_axis(lon, b, x_size)

        lat_ch = (lat / 90.0)[:, None, None, None, :, None].expand(
            b, 1, t, z, y, x_size
        )
        lon_phase = torch.deg2rad(torch.remainder(lon + 180.0, 360.0) - 180.0)
        lon_sin_ch = torch.sin(lon_phase)[:, None, None, None, None, :].expand(
            b, 1, t, z, y, x_size
        )
        lon_cos_ch = torch.cos(lon_phase)[:, None, None, None, None, :].expand(
            b, 1, t, z, y, x_size
        )
        # East-positive longitude advances local solar time by 24 h per 360 deg.
        local_solar_phase = phase_t[:, :, None] + lon_phase[:, None, :]
        local_time_sin_ch = torch.sin(local_solar_phase)[:, None, :, None, None, :].expand(
            b, 1, t, z, y, x_size
        )
        local_time_cos_ch = torch.cos(local_solar_phase)[:, None, :, None, None, :].expand(
            b, 1, t, z, y, x_size
        )

        if branch == "wam":
            height = cond["wam_height_m"].to(device=device, dtype=dtype)
            if height.dim() == 5:
                height = height.unsqueeze(1)
            if height.dim() != 6:
                raise ValueError(
                    "wam_height_m must have shape [B,T,Z,Y,X] or "
                    f"[B,1,T,Z,Y,X], got {tuple(height.shape)}"
                )
            if height.shape[0] == 1 and b > 1:
                height = height.expand(b, -1, -1, -1, -1, -1)
            height_ch = height
        else:
            alt = cond["ipe_alt_m"].to(device=device, dtype=dtype)
            alt = self._as_batch_axis(alt, b, z)
            height_ch = alt[:, None, None, :, None, None].expand(
                b, 1, t, z, y, x_size
            )

        # Fixed physical scaling preserves absolute altitude information.
        height_ch = height_ch / 1.0e6

        return torch.cat(
            [
                time_sin_ch,
                time_cos_ch,
                height_ch,
                lat_ch,
                lon_sin_ch,
                lon_cos_ch,
                local_time_sin_ch,
                local_time_cos_ch,
            ],
            dim=1,
        )

    def _embeddings(
        self,
        t: Tensor,
        cond: Mapping[str, Tensor],
    ) -> Tuple[Tensor, Tensor]:
        time_emb = self.time_emb(t)
        scalar_emb = self.scalar_encoder(
            cond["omni_scalars"],
            cond.get("omni_scalar_mask"),
        )
        sequence_emb = self.omni_seq_encoder(
            cond["omni_seq"],
            cond.get("omni_seq_mask"),
        )
        shared = self.condition_fusion(
            torch.cat([time_emb, scalar_emb, sequence_emb], dim=-1)
        )
        return self.wam_condition_proj(shared), self.ipe_condition_proj(shared)

    def _branch_input(
        self,
        x: Tensor,
        cond: Mapping[str, Tensor],
        branch: str,
    ) -> Tensor:
        parts = [x]
        cond_voxels = cond.get("cond_voxels_wam") if branch == "wam" else None
        history_channels = getattr(self.cfg, f"cond_history_{branch}_channels")
        cond_history = cond.get(f"cond_history_{branch}") if history_channels > 0 else None
        if cond_voxels is not None:
            parts.append(cond_voxels.to(device=x.device, dtype=x.dtype))
        if cond_history is not None:
            parts.append(cond_history.to(device=x.device, dtype=x.dtype))
        if self.cfg.use_coord_channels:
            parts.append(self._coords(x, cond, branch))
        return torch.cat(parts, dim=1)

    def forward(
        self,
        x_t: Mapping[str, Tensor],
        t: Tensor,
        cond: Mapping[str, Tensor],
    ) -> Dict[str, Tensor]:
        wam_emb, ipe_emb = self._embeddings(t, cond)
        wam_in = self._branch_input(x_t["wam"], cond, "wam")
        ipe_in = self._branch_input(x_t["ipe"], cond, "ipe")
        wam_out, wam_bottleneck = self.wam_branch(wam_in, wam_emb, return_bottleneck=True)
        ipe_out = self.ipe_branch(ipe_in, ipe_emb, wam_bottleneck=wam_bottleneck)
        return {
            "wam": wam_out,
            "ipe": ipe_out,
        }



# ---------------------------------------------------------------------------
# Rolling (H,S) diffusion
# ---------------------------------------------------------------------------
class RollingDiffusion(ColumnNullDualBranchDiffusion):
    """Parent model plus one extra coordinate channel carrying alpha_bar per frame."""

    COORD_CHANNELS = 9

    def __init__(self, cfg: ModelConfig):
        # Rolling history enters as the clean prefix of x_t, controlled by train.py.
        super().__init__(replace(
            cfg, cond_voxel_ipe_channels=0,
            cond_history_wam_channels=0, cond_history_ipe_channels=0,
        ))

    def _coords(
        self,
        ref: Tensor,
        cond: Mapping[str, Tensor],
        branch: str,
    ) -> Tensor:
        base = super()._coords(ref, cond, branch)  # [B,8,T,Z,Y,X]
        b, _, t, z, y, x = base.shape
        alpha = cond.get("frame_alpha")
        if alpha is None:
            alpha_ch = torch.zeros(b, 1, t, z, y, x, device=ref.device, dtype=ref.dtype)
        else:
            alpha = alpha.to(ref.device, ref.dtype)
            if alpha.dim() == 2:
                alpha = alpha[:, None, :]
            alpha_ch = alpha[:, :, :, None, None, None].expand(b, alpha.shape[1], t, z, y, x)
        return torch.cat([base, alpha_ch], dim=1)
