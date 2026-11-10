"""Confidence-gated range-token Radar conditioning for the LiDAR UNet.

This module deliberately keeps the complete v2 residual path.  New range-token
attention is added before the 2-D feature pyramid, so a v2 checkpoint can be
loaded without changing its initial prediction.  The attention output
projection is zero-initialized, following the same stable residual-conditioning
principle as the original conditioner.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

from .range_aware_condition import RangeAwareRadarConditioner


@dataclass(frozen=True)
class RangeTokenRadarConditionConfig:
    range_bins: int = 128
    block_out_channels: tuple[int, ...] = (320, 640, 1280, 1280)
    layers_per_block: int = 2
    radar_channels: tuple[int, ...] = (16, 32, 64)
    attention_dim: int = 128
    attention_heads: int = 4


class RangeTokenRadarConditioner(RangeAwareRadarConditioner):
    """Extend the v2 conditioner with local attention over Radar range tokens.

    For every encoded angular cell, a query derived from the legacy collapsed
    feature attends only to the range tokens at that angular location.  A
    1x3x3 token-context convolution provides a small angular neighborhood
    without constructing expensive global attention matrices.
    """

    NEW_MODULE_PREFIXES = (
        "token_context",
        "token_key",
        "token_value",
        "range_score",
        "attention_query",
        "attention_output",
        "coarse_occupancy_head",
    )

    def __init__(self, config: RangeTokenRadarConditionConfig | None = None) -> None:
        config = config or RangeTokenRadarConditionConfig()
        if config.attention_dim % config.attention_heads:
            raise ValueError("attention_dim must be divisible by attention_heads")
        super().__init__(config)  # The v2 field names/shapes stay unchanged.
        self.config = config
        radar_channels = config.radar_channels[-1]
        first = config.block_out_channels[0]
        dimension = config.attention_dim

        self.token_context = nn.Sequential(
            nn.Conv3d(
                radar_channels,
                radar_channels,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1),
            ),
            nn.GroupNorm(min(16, radar_channels), radar_channels),
            nn.SiLU(),
        )
        self.token_key = nn.Conv3d(radar_channels, dimension, 1)
        self.token_value = nn.Conv3d(radar_channels, dimension, 1)
        # These logits serve both as a learned Radar-confidence prior in the
        # attention and as the auxiliary coarse range-bin prediction.
        self.range_score = nn.Conv3d(radar_channels, 1, 1)
        self.attention_query = nn.Conv2d(first, dimension, 1)
        self.attention_output = nn.Conv2d(dimension, first, 1)
        nn.init.zeros_(self.attention_output.weight)
        nn.init.zeros_(self.attention_output.bias)
        self.coarse_occupancy_head = nn.Sequential(
            nn.Conv2d(dimension, max(dimension // 2, 16), 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(max(dimension // 2, 16), 1, 1),
        )

    @property
    def encoded_range_bins(self) -> int:
        return self.config.range_bins // 8

    def _range_attention(
        self,
        token_feature: torch.Tensor,
        collapsed_feature: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, _channels, ranges, height, width = token_feature.shape
        heads = self.config.attention_heads
        head_dim = self.config.attention_dim // heads
        context = self.token_context(token_feature)

        query = self.attention_query(collapsed_feature)
        query = query.reshape(batch, heads, head_dim, height, width)
        query = query.permute(0, 3, 4, 1, 2)  # B,H,W,heads,D

        def arrange_tokens(values: torch.Tensor) -> torch.Tensor:
            values = values.reshape(batch, heads, head_dim, ranges, height, width)
            return values.permute(0, 4, 5, 1, 3, 2)  # B,H,W,heads,R,D

        keys = arrange_tokens(self.token_key(context))
        values = arrange_tokens(self.token_value(context))
        range_logits = self.range_score(context).squeeze(1)  # B,R,H,W
        confidence = torch.sigmoid(range_logits)
        log_confidence = torch.nn.functional.logsigmoid(range_logits)
        log_confidence = log_confidence.permute(0, 2, 3, 1).unsqueeze(3)

        scale = head_dim**-0.5
        scores = torch.einsum("byxgd,byxgrd->byxgr", query, keys) * scale
        scores = scores + log_confidence
        weights = torch.softmax(scores.float(), dim=-1).to(dtype=values.dtype)
        attended = torch.einsum("byxgr,byxgrd->byxgd", weights, values)
        attended = attended.permute(0, 3, 4, 1, 2).reshape(
            batch, self.config.attention_dim, height, width
        )
        auxiliary = {
            "coarse_occupancy_logits": self.coarse_occupancy_head(attended),
            "coarse_range_logits": range_logits,
            "range_confidence": confidence,
            "range_attention": weights.mean(dim=3).permute(0, 3, 1, 2),
        }
        return self.attention_output(attended), auxiliary

    def forward(
        self, power: torch.Tensor, doppler: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, dict[str, torch.Tensor]]:
        expected = (self.config.range_bins, 32, 128)
        if power.ndim != 4 or tuple(power.shape[1:]) != expected:
            raise ValueError(f"Expected [B,{expected}], got {tuple(power.shape)}")
        if doppler.shape != power.shape:
            raise ValueError("Power and Doppler must have identical shapes")

        volume = torch.stack((power, doppler * power), dim=1)
        token_feature = self.range_encoder(volume)
        collapsed = self.range_collapse(token_feature).squeeze(2)
        attention_residual, auxiliary = self._range_attention(
            token_feature, collapsed
        )
        feature = collapsed + attention_residual

        residuals: list[torch.Tensor] = []
        residual_index = 0
        residuals.append(self.zero_residuals[residual_index](feature))
        residual_index += 1
        for block_index, _ in enumerate(self.config.block_out_channels):
            for _ in range(self.config.layers_per_block):
                residuals.append(self.zero_residuals[residual_index](feature))
                residual_index += 1
            if block_index < len(self.downsamplers):
                feature = self.downsamplers[block_index](feature)
                residuals.append(self.zero_residuals[residual_index](feature))
                residual_index += 1
                feature = self.channel_projections[block_index](feature)
        return tuple(residuals), self.mid_projection(feature), auxiliary

    def config_dict(self) -> dict[str, Any]:
        return asdict(self.config)

    @classmethod
    def from_unet_config(cls, unet_config: Any) -> "RangeTokenRadarConditioner":
        channels: Sequence[int] = tuple(unet_config.block_out_channels)
        layers = unet_config.layers_per_block
        if not isinstance(layers, int):
            values = set(layers)
            if len(values) != 1:
                raise ValueError("UNet layers_per_block must be uniform")
            layers = values.pop()
        return cls(
            RangeTokenRadarConditionConfig(
                block_out_channels=tuple(int(value) for value in channels),
                layers_per_block=int(layers),
            )
        )

    def load_v2_weights(self, path: str | Path) -> tuple[list[str], list[str]]:
        """Load the compatible v2 path while leaving new modules initialized."""
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        result = self.load_state_dict(payload["state_dict"], strict=False)
        unexpected = list(result.unexpected_keys)
        missing = list(result.missing_keys)
        if unexpected:
            raise RuntimeError(f"Unexpected v2 conditioner keys: {unexpected}")
        invalid_missing = [
            key for key in missing if not key.startswith(self.NEW_MODULE_PREFIXES)
        ]
        if invalid_missing:
            raise RuntimeError(
                f"Missing non-v3 conditioner keys while loading v2: {invalid_missing}"
            )
        return missing, unexpected

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": self.config_dict(), "state_dict": self.state_dict()}, path
        )

    @classmethod
    def load(cls, path: str | Path, *, map_location: str | torch.device = "cpu"):
        try:
            payload = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location=map_location)
        config = payload["config"].copy()
        for key in ("block_out_channels", "radar_channels"):
            config[key] = tuple(config[key])
        model = cls(RangeTokenRadarConditionConfig(**config))
        model.load_state_dict(payload["state_dict"], strict=True)
        return model
