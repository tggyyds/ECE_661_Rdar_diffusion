"""Range-aware Conv3D radar conditioning for a Stable-Diffusion UNet."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
from torch import nn


def _zero_conv(channels: int) -> nn.Conv2d:
    layer = nn.Conv2d(channels, channels, 1)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _block3d(inputs: int, outputs: int, stride: tuple[int, int, int]):
    return nn.Sequential(
        nn.Conv3d(inputs, outputs, 3, stride=stride, padding=1),
        nn.GroupNorm(min(16, outputs), outputs),
        nn.SiLU(),
        nn.Conv3d(outputs, outputs, 3, padding=1),
        nn.GroupNorm(min(16, outputs), outputs),
        nn.SiLU(),
    )


@dataclass(frozen=True)
class RangeAwareRadarConditionConfig:
    range_bins: int = 128
    block_out_channels: tuple[int, ...] = (320, 640, 1280, 1280)
    layers_per_block: int = 2
    radar_channels: tuple[int, ...] = (16, 32, 64)


class RangeAwareRadarConditioner(nn.Module):
    """Encode ``[power, power*Doppler, R, E, A]`` with local 3D kernels."""

    def __init__(self, config: RangeAwareRadarConditionConfig | None = None) -> None:
        super().__init__()
        self.config = config or RangeAwareRadarConditionConfig()
        c = self.config.radar_channels
        if len(c) != 3 or self.config.range_bins % 8:
            raise ValueError("Expected three radar stages and range_bins divisible by 8")
        self.range_encoder = nn.Sequential(
            _block3d(2, c[0], (2, 2, 2)),
            _block3d(c[0], c[1], (2, 1, 1)),
            _block3d(c[1], c[2], (2, 1, 1)),
        )
        first = self.config.block_out_channels[0]
        self.range_collapse = nn.Sequential(
            nn.Conv3d(c[2], first, (self.config.range_bins // 8, 1, 1)),
            nn.GroupNorm(min(32, first), first),
            nn.SiLU(),
        )
        channels = self.config.block_out_channels
        self.downsamplers = nn.ModuleList()
        self.channel_projections = nn.ModuleList()
        for current, following in zip(channels[:-1], channels[1:]):
            self.downsamplers.append(
                nn.Sequential(
                    nn.Conv2d(current, current, 3, stride=2, padding=1),
                    nn.GroupNorm(min(32, current), current),
                    nn.SiLU(),
                )
            )
            self.channel_projections.append(
                nn.Sequential(
                    nn.Conv2d(current, following, 3, padding=1),
                    nn.GroupNorm(min(32, following), following),
                    nn.SiLU(),
                )
            )
        residual_channels = [channels[0]]
        for index, current in enumerate(channels):
            residual_channels.extend([current] * self.config.layers_per_block)
            if index < len(channels) - 1:
                residual_channels.append(current)
        self.zero_residuals = nn.ModuleList([_zero_conv(v) for v in residual_channels])
        self.mid_projection = _zero_conv(channels[-1])

    def forward(self, power: torch.Tensor, doppler: torch.Tensor):
        expected = (self.config.range_bins, 32, 128)
        if power.ndim != 4 or tuple(power.shape[1:]) != expected:
            raise ValueError(f"Expected [B,{expected}], got {tuple(power.shape)}")
        if doppler.shape != power.shape:
            raise ValueError("Power and Doppler must have identical shapes")
        volume = torch.stack((power, doppler * power), dim=1)
        feature = self.range_collapse(self.range_encoder(volume)).squeeze(2)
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
        return tuple(residuals), self.mid_projection(feature)

    def config_dict(self) -> dict[str, Any]:
        return asdict(self.config)

    @classmethod
    def from_unet_config(cls, unet_config: Any) -> "RangeAwareRadarConditioner":
        channels: Sequence[int] = tuple(unet_config.block_out_channels)
        layers = unet_config.layers_per_block
        if not isinstance(layers, int):
            values = set(layers)
            if len(values) != 1:
                raise ValueError("UNet layers_per_block must be uniform")
            layers = values.pop()
        return cls(
            RangeAwareRadarConditionConfig(
                block_out_channels=tuple(int(value) for value in channels),
                layers_per_block=int(layers),
            )
        )

    @classmethod
    def load(cls, path: str, *, map_location="cpu"):
        try:
            payload = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location=map_location)
        config = payload["config"].copy()
        for key in ("block_out_channels", "radar_channels"):
            config[key] = tuple(config[key])
        model = cls(RangeAwareRadarConditionConfig(**config))
        model.load_state_dict(payload["state_dict"], strict=True)
        return model
