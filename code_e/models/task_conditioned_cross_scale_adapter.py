"""Task-conditioned cross-scale feature adapter."""

from typing import Iterable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TaskConditionedCrossScaleAdapter(nn.Module):
    """
    Cross-scale feature fusion controlled by a task condition vector.

    Input:
        features: list of feature maps
            [
                [B, C0, H0, W0],
                [B, C1, H1, W1],
                ...
            ]

        cond_vec: [B, condition_dim]

    Output:
        list of feature maps with the same shapes as the input.
    """

    def __init__(
        self,
        feature_channels: Iterable[int],
        condition_dim: int = 128,
        adapter_channels: int = 64,
        reduction: int = 4,
        residual_scale: float = 0.05,
        apply_stages: Optional[Iterable[int]] = None,
        debug_stats: bool = False,
    ):
        super().__init__()

        self.feature_channels = list(feature_channels)
        self.num_stages = len(self.feature_channels)
        self.condition_dim = int(condition_dim)
        self.adapter_channels = int(adapter_channels)
        self.reduction = max(1, int(reduction))
        self.residual_scale = float(residual_scale)
        self.debug_stats = bool(debug_stats)

        if apply_stages is None:
            self.apply_stage_indices = set(range(self.num_stages))
        else:
            self.apply_stage_indices = {
                int(i) for i in apply_stages
                if 0 <= int(i) < self.num_stages
            }

        # Project each encoder stage to a common channel width.
        self.input_projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, self.adapter_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.adapter_channels),
                nn.GELU(),
            )
            for ch in self.feature_channels
        ])

        # Cross-scale fusion for each target stage.
        self.fusion_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    self.adapter_channels,
                    self.adapter_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                ),
                nn.BatchNorm2d(self.adapter_channels),
                nn.GELU(),
            )
            for _ in range(self.num_stages)
        ])

        # Project fused features back to the original stage channels.
        self.output_projections = nn.ModuleList([
            nn.Conv2d(
                self.adapter_channels,
                ch,
                kernel_size=1,
                bias=True,
            )
            for ch in self.feature_channels
        ])

        # Task-conditioned channel gates.
        hidden_dim = max(
            self.adapter_channels // self.reduction,
            16,
        )

        self.condition_gates = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.condition_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.adapter_channels),
                nn.Sigmoid(),
            )
            for _ in range(self.num_stages)
        ])

        # Start close to identity.
        for layer in self.output_projections:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def _to_bchw(self, feature: torch.Tensor) -> torch.Tensor:
        """
        Convert BHWC features to BCHW when necessary.
        """
        if feature.ndim != 4:
            raise ValueError(
                f"Expected a 4D feature map, got shape {tuple(feature.shape)}"
            )

        # Most project encoders already return BCHW.
        # This heuristic handles BHWC as well.
        if feature.shape[1] in self.feature_channels:
            return feature

        if feature.shape[-1] in self.feature_channels:
            return feature.permute(0, 3, 1, 2).contiguous()

        return feature

    def forward(
        self,
        features: List[torch.Tensor],
        cond_vec: torch.Tensor,
    ) -> List[torch.Tensor]:

        if len(features) != self.num_stages:
            raise ValueError(
                f"Expected {self.num_stages} feature stages, "
                f"got {len(features)}"
            )

        bchw_features = [
            self._to_bchw(feature) for feature in features
        ]

        projected = [
            proj(feature)
            for proj, feature in zip(
                self.input_projections,
                bchw_features,
            )
        ]

        outputs = []

        for target_idx, target_feature in enumerate(bchw_features):
            if target_idx not in self.apply_stage_indices:
                outputs.append(target_feature)
                continue

            target_size = projected[target_idx].shape[-2:]
            fused = torch.zeros_like(projected[target_idx])

            count = 0
            for source_feature in projected:
                resized = F.interpolate(
                    source_feature,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )
                fused = fused + resized
                count += 1

            fused = fused / max(count, 1)
            fused = self.fusion_layers[target_idx](fused)

            # Task-conditioned channel modulation.
            gate = self.condition_gates[target_idx](cond_vec)
            gate = gate.unsqueeze(-1).unsqueeze(-1)
            fused = fused * gate

            update = self.output_projections[target_idx](fused)
            output = target_feature + self.residual_scale * update

            if self.debug_stats:
                print(
                    f"[TaskConditionedCrossScaleAdapter] "
                    f"stage={target_idx}, "
                    f"gate_mean={gate.mean().item():.6f}, "
                    f"gate_std={gate.std().item():.6f}"
                )

            outputs.append(output)

        return outputs