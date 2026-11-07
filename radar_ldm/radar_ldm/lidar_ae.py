# Copied verbatim from ~/Lotus-range-aware-v2/radar_lidar/lidar_autoencoder.py (architecture unchanged; AE-v1 is retrained in J2).
"""LiDAR-specific deterministic autoencoder for occupancy and range."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class LidarAutoencoderConfig:
    latent_channels: int = 4
    base_channels: int = 32


class _Block(nn.Sequential):
    def __init__(self, inputs: int, outputs: int, *, stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1),
            nn.GroupNorm(min(32, outputs), outputs),
            nn.SiLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1),
            nn.GroupNorm(min(32, outputs), outputs),
            nn.SiLU(),
        )


class LidarAutoencoder(nn.Module):
    """Map explicit occupancy/range fields to a Lotus-compatible latent."""

    def __init__(self, config: LidarAutoencoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or LidarAutoencoderConfig()
        c = self.config.base_channels
        self.encoder = nn.Sequential(
            _Block(2, c),
            _Block(c, 2 * c, stride=2),
            _Block(2 * c, 4 * c, stride=2),
            _Block(4 * c, 8 * c, stride=2),
            nn.Conv2d(8 * c, self.config.latent_channels, 1),
            nn.Tanh(),
        )
        self.decoder_input = _Block(self.config.latent_channels, 8 * c)
        self.decoder = nn.ModuleList(
            [_Block(8 * c, 4 * c), _Block(4 * c, 2 * c), _Block(2 * c, c)]
        )
        self.occupancy_head = nn.Conv2d(c, 1, 1)
        self.range_head = nn.Conv2d(c, 1, 1)

    @staticmethod
    def pack(ranges: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if ranges.shape != mask.shape or ranges.ndim != 4 or ranges.shape[1] != 1:
            raise ValueError(
                f"Expected matching [B,1,H,W], got "
                f"{tuple(ranges.shape)}/{tuple(mask.shape)}"
            )
        occupancy = mask.clamp(0.0, 1.0)
        valid_range = ranges.clamp(0.0, 1.0) * occupancy
        return torch.cat((occupancy, valid_range), dim=1)

    def encode(self, ranges: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(self.pack(ranges, mask))
        if latent.shape[1:] != (self.config.latent_channels, 16, 64):
            raise RuntimeError(
                "Expected [B,1,128,512] LiDAR and [B,4,16,64] latent; got "
                f"{tuple(latent.shape)}"
            )
        return latent

    def decode(self, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feature = self.decoder_input(latent)
        for block in self.decoder:
            feature = F.interpolate(
                feature, scale_factor=2, mode="bilinear", align_corners=False
            )
            feature = block(feature)
        occupancy_logits = self.occupancy_head(feature)
        normalized_range = torch.sigmoid(self.range_head(feature))
        return occupancy_logits, normalized_range

    def forward(self, ranges: torch.Tensor, mask: torch.Tensor):
        latent = self.encode(ranges, mask)
        occupancy_logits, normalized_range = self.decode(latent)
        return occupancy_logits, normalized_range, latent

    def config_dict(self) -> dict[str, Any]:
        return asdict(self.config)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": self.config_dict(), "state_dict": self.state_dict()}, path
        )

    @classmethod
    def load(
        cls, path: str | Path, *, map_location: str | torch.device = "cpu"
    ) -> "LidarAutoencoder":
        try:
            payload = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location=map_location)
        model = cls(LidarAutoencoderConfig(**payload["config"]))
        model.load_state_dict(payload["state_dict"], strict=True)
        return model
