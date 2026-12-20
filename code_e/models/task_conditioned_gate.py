# models/task_conditioned_gate.py

from typing import Iterable, Sequence

import torch
import torch.nn as nn


def _normalize_apply_stages(apply_stages: Iterable[int], num_stages: int):
    if apply_stages is None:
        return set(range(num_stages))

    values = [int(v) for v in apply_stages]
    if not values:
        return set()

    if all(1 <= v <= num_stages for v in values):
        values = [v - 1 for v in values]
    elif not all(0 <= v < num_stages for v in values):
        raise ValueError(
            f"Invalid apply_stages={values} for num_stages={num_stages}. "
            "Use either 0-based [0..N-1] or 1-based [1..N]."
        )

    return set(sorted(set(values)))


class TaskConditionedChannelGate(nn.Module):
    """
    Task-conditioned channel gating for multi-scale encoder features.

    Input:
        features_list: list/tuple of feature maps, e.g.
            [
                [B, C1, H/4,  W/4],
                [B, C2, H/8,  W/8],
                [B, C3, H/16, W/16],
                [B, C4, H/32, W/32],
            ]
        cond_vec: [B, D] task-conditioned vector

    Output:
        gated features with identical shapes
    """

    def __init__(
        self,
        feature_channels: Sequence[int],
        condition_dim: int = 128,
        reduction: int = 16,
        init_scale: float = 0.1,
        apply_stages: Iterable[int] = None,
        residual: bool = True,
        debug_gate_stats: bool = False,
    ):
        super().__init__()
        if not feature_channels:
            raise ValueError("feature_channels cannot be empty.")

        self.feature_channels = [int(ch) for ch in feature_channels]
        self.condition_dim = int(condition_dim)
        self.reduction = int(reduction)
        self.num_stages = len(self.feature_channels)
        self.apply_stage_indices = _normalize_apply_stages(apply_stages, self.num_stages)
        self.residual = bool(residual)
        self.debug_gate_stats = bool(debug_gate_stats)
        self._debug_printed = False
        self._stage_mismatch_warned = False

        self.gate_mlps = nn.ModuleList()
        for channels in self.feature_channels:
            hidden = max(channels // self.reduction, 8)
            self.gate_mlps.append(
                nn.Sequential(
                    nn.Linear(self.condition_dim, hidden),
                    nn.GELU(),
                    nn.Linear(hidden, channels),
                )
            )

        self.stage_scales = nn.Parameter(
            torch.full((self.num_stages,), float(init_scale), dtype=torch.float32)
        )

        # Initialize last linear layer to near-identity behavior.
        for mlp in self.gate_mlps:
            last = mlp[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(self, features_list, cond_vec: torch.Tensor):
        if not isinstance(features_list, (list, tuple)):
            raise TypeError(f"features_list must be list/tuple, got {type(features_list)}")
        if cond_vec.dim() != 2:
            raise ValueError(f"cond_vec must be [B, D], got shape={tuple(cond_vec.shape)}")
        if cond_vec.shape[1] != self.condition_dim:
            raise ValueError(
                f"cond_vec dim mismatch: expected {self.condition_dim}, got {cond_vec.shape[1]}"
            )
        if len(features_list) == 0:
            return features_list

        max_modulated = min(len(features_list), self.num_stages)
        if len(features_list) != self.num_stages and not self._stage_mismatch_warned:
            print(
                "Warning: TaskConditionedChannelGate feature-stage mismatch "
                f"(features={len(features_list)}, gates={self.num_stages}); "
                "applying to minimum shared stages."
            )
            self._stage_mismatch_warned = True

        outputs = []
        for stage_idx, feat in enumerate(features_list):
            if stage_idx < max_modulated and stage_idx in self.apply_stage_indices:
                gate = torch.sigmoid(self.gate_mlps[stage_idx](cond_vec))
                gate = gate.to(dtype=feat.dtype).unsqueeze(-1).unsqueeze(-1)
                
                if self.debug_gate_stats and not self._debug_printed:
                    print(
                        "gate mean:",
                        gate.mean().item(),
                        "gate std:",
                        gate.std().item(),
                    )
                    self._debug_printed = True
                alpha = self.stage_scales[stage_idx].to(dtype=feat.dtype)

                if self.residual:
                    feat = feat * (1.0 + alpha * gate)
                else:
                    feat = feat * (alpha * gate)

            outputs.append(feat)

        if isinstance(features_list, tuple):
            return tuple(outputs)
        return outputs