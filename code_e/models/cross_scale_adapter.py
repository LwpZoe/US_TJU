from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossScaleAdapter(nn.Module):
    """
    Lightweight cross-scale feature adapter.

    Each feature scale receives projected context from all other scales.
    The spatial resolution of every source feature is resized to the
    target feature resolution before fusion.
    """

    def __init__(
        self,
        feature_channels: Sequence[int],
        adapter_channels: int = 64,
        reduction: int = 4,
        residual_scale: float = 0.05,
        apply_stages=None,
        debug_stats: bool = False,
    ):
        super().__init__()

        if not feature_channels:
            raise ValueError(
                "feature_channels cannot be empty."
            )

        self.feature_channels = [
            int(ch) for ch in feature_channels
        ]
        self.num_stages = len(self.feature_channels)
        self.adapter_channels = int(adapter_channels)
        self.residual_scale = float(residual_scale)
        self.debug_stats = bool(debug_stats)
        self._debug_printed = False

        if apply_stages is None:
            self.apply_stage_indices = set(
                range(self.num_stages)
            )
        else:
            self.apply_stage_indices = {
                int(i) for i in apply_stages
            }

        self.input_projections = nn.ModuleList()
        for channels in self.feature_channels:
            self.input_projections.append(
                nn.Sequential(
                    nn.Conv2d(
                        channels,
                        self.adapter_channels,
                        kernel_size=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(
                        self.adapter_channels
                    ),
                    nn.GELU(),
                )
            )

        self.fusion_layers = nn.ModuleList()
        for target_channels in self.feature_channels:
            self.fusion_layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        self.adapter_channels,
                        max(
                            self.adapter_channels
                            // reduction,
                            8,
                        ),
                        kernel_size=1,
                        bias=False,
                    ),
                    nn.BatchNorm2d(
                        max(
                            self.adapter_channels
                            // reduction,
                            8,
                        )
                    ),
                    nn.GELU(),
                    nn.Conv2d(
                        max(
                            self.adapter_channels
                            // reduction,
                            8,
                        ),
                        target_channels,
                        kernel_size=1,
                        bias=True,
                    ),
                )
            )

        self.stage_scales = nn.Parameter(
            torch.full(
                (self.num_stages,),
                self.residual_scale,
                dtype=torch.float32,
            )
        )

        # Start close to identity.
        for layer in self.fusion_layers:
            last_conv = layer[-1]
            nn.init.zeros_(last_conv.weight)
            nn.init.zeros_(last_conv.bias)

    def forward(self, features):
        if not isinstance(features, (list, tuple)):
            raise TypeError(
                "features must be a list or tuple."
            )

        if len(features) != self.num_stages:
            raise ValueError(
                f"Expected {self.num_stages} feature stages, "
                f"got {len(features)}."
            )

        projected = [
            proj(feat)
            for proj, feat in zip(
                self.input_projections,
                features,
            )
        ]

        outputs = []

        for target_idx, target in enumerate(features):
            if target_idx not in self.apply_stage_indices:
                outputs.append(target)
                continue

            target_size = target.shape[-2:]
            context = None

            for source_idx, source in enumerate(projected):
                if source_idx == target_idx:
                    continue

                source_resized = F.interpolate(
                    source,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False,
                )

                if context is None:
                    context = source_resized
                else:
                    context = context + source_resized

            if context is None:
                outputs.append(target)
                continue

            context = context / max(
                self.num_stages - 1,
                1,
            )

            update = self.fusion_layers[target_idx](
                context
            )

            scale = self.stage_scales[target_idx].to(
                dtype=target.dtype,
                device=target.device,
            )

            if self.debug_stats and not self._debug_printed:
                print(
                    "Cross-scale adapter update mean:",
                    update.mean().item(),
                    "std:",
                    update.std().item(),
                    "scale:",
                    scale.item(),
                )
                self._debug_printed = True

            outputs.append(
                target + scale * update
            )

        if isinstance(features, tuple):
            return tuple(outputs)

        return outputs