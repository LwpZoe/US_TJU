# models/seg_cls_interaction.py

from typing import Sequence
import torch
import torch.nn as nn
import torch.nn.functional as F


class SegmentationGuidedChannelAttention(nn.Module):
    def __init__(
        self,
        seg_channels: int,
        cls_channels: int,
        hidden_channels: int = None,
        residual_scale: float = 0.1,
        debug_stats: bool = False,
    ):
        super().__init__()
        hidden_channels = hidden_channels or max(min(seg_channels, cls_channels) // 4, 32)

        self.seg_proj = nn.Sequential(
            nn.Conv2d(seg_channels, hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.attn_conv = nn.Sequential(
            nn.Conv2d(hidden_channels, cls_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))
        self.debug_stats = bool(debug_stats)
        self._printed = False

    def forward(self, seg_feat: torch.Tensor, cls_feat: torch.Tensor) -> torch.Tensor:
        if seg_feat.shape[-2:] != cls_feat.shape[-2:]:
            seg_feat = F.interpolate(seg_feat, size=cls_feat.shape[-2:], mode="bilinear", align_corners=False)

        attn = self.seg_proj(seg_feat)
        attn = self.attn_conv(attn)

        if self.debug_stats and not self._printed:
            print("seg-attn mean:", attn.mean().item(), "std:", attn.std().item())
            print("cls-feat mean:", cls_feat.mean().item(), "std:", cls_feat.std().item())
            self._printed = True

        return cls_feat * (1.0 + self.residual_scale * attn)
        
class EncoderSegPriorGuidedClassification(nn.Module):
    """
    Lightweight C1 module:
    build a segmentation-like spatial prior from encoder features,
    then reweight classification FPN features.
    """

    def __init__(
        self,
        encoder_channels,
        cls_channels: int,
        prior_channels: int = 64,
        residual_scale: float = 0.1,
        debug_stats: bool = False,
    ):
        super().__init__()
        if not encoder_channels:
            raise ValueError("encoder_channels cannot be empty.")

        self.encoder_channels = [int(c) for c in encoder_channels]
        self.cls_channels = int(cls_channels)
        self.debug_stats = bool(debug_stats)
        self._printed = False

        self.proj = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, prior_channels, kernel_size=1, bias=False),
                nn.GroupNorm(1, prior_channels),
                nn.SiLU(inplace=True),
            )
            for ch in self.encoder_channels
        ])

        self.prior_head = nn.Sequential(
            nn.Conv2d(prior_channels, prior_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, prior_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(prior_channels, cls_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def forward(self, encoder_features, cls_feat):
        feats = list(encoder_features)
        if len(feats) > len(self.proj):
            feats = feats[-len(self.proj):]

        target_size = cls_feat.shape[-2:]
        prior = None

        for feat, proj in zip(feats, self.proj):
            p = proj(feat)
            if p.shape[-2:] != target_size:
                p = F.interpolate(p, size=target_size, mode="bilinear", align_corners=False)
            prior = p if prior is None else prior + p

        prior = prior / max(len(feats), 1)
        attn = self.prior_head(prior).to(dtype=cls_feat.dtype)

        if self.debug_stats and not self._printed:
            print("encoder-seg-prior attn mean:", attn.mean().item(), "std:", attn.std().item())
            self._printed = True

        return cls_feat * (1.0 + self.residual_scale.to(dtype=cls_feat.dtype) * attn)

# 分割指导分类
class ClassificationGuidedSegmentationLite(nn.Module):
    """
    Lightweight C2 module:
    build a classification-style global semantic context from encoder features,
    then use it to modulate segmentation FPN features.

    This module only changes segmentation branch features.
    Detection/regression/classification branches keep their original paths.
    """

    def __init__(
        self,
        encoder_channels,
        seg_channels: int,
        context_channels: int = None,
        hidden_dim: int = 128,
        residual_scale: float = 0.1,
        debug_stats: bool = False,
    ):
        super().__init__()
        if not encoder_channels:
            raise ValueError("encoder_channels cannot be empty.")

        self.encoder_channels = [int(c) for c in encoder_channels]
        self.seg_channels = int(seg_channels)
        self.context_channels = int(context_channels or self.encoder_channels[-1])
        self.hidden_dim = int(hidden_dim)
        self.debug_stats = bool(debug_stats)
        self._printed = False

        self.context_proj = nn.Sequential(
            nn.Linear(self.context_channels, self.hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.hidden_dim, 2 * self.seg_channels),
        )

        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))

        # Initialize as near-identity modulation:
        # gamma ≈ 0, beta ≈ 0, so output ≈ input at training start.
        last = self.context_proj[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, encoder_features, seg_feat):
        feats = list(encoder_features)
        if len(feats) == 0:
            return seg_feat

        # Use deepest encoder feature as classification-style global semantic context.
        context_feat = feats[-1]

        if context_feat.shape[1] != self.context_channels:
            raise ValueError(
                f"ClassificationGuidedSegmentationLite expected deepest feature "
                f"channels={self.context_channels}, got {context_feat.shape[1]}"
            )

        context = F.adaptive_avg_pool2d(context_feat, output_size=1).flatten(1)
        gamma_beta = self.context_proj(context)
        gamma, beta = gamma_beta.chunk(2, dim=1)

        gamma = gamma.to(dtype=seg_feat.dtype).unsqueeze(-1).unsqueeze(-1)
        beta = beta.to(dtype=seg_feat.dtype).unsqueeze(-1).unsqueeze(-1)
        alpha = self.residual_scale.to(dtype=seg_feat.dtype)

        if self.debug_stats and not self._printed:
            print(
                "cls-guided-seg gamma mean:",
                gamma.mean().item(),
                "std:",
                gamma.std().item(),
            )
            print(
                "cls-guided-seg beta mean:",
                beta.mean().item(),
                "std:",
                beta.std().item(),
            )
            self._printed = True

        return seg_feat * (1.0 + alpha * gamma) + alpha * beta
