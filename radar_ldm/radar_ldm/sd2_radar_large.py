"""SD2-Radar-Large (SD2-Initialized Radar-Conditioned Predictor) — evaluation-only adapter.

Faithful port of the prior project's single-step inference (Lotus-range-aware-v2,
scripts/evaluate_radar2lidar_ablation_v2.py, num_inference_steps = 1):
  latent = UNet_SD2(fixed_noise, t = 999, encoder_hidden_states = CLIP(""), class_labels = task embedding,
                    down/mid residuals = RangeTokenRadarConditioner(power, doppler))
  occupancy logits, range = OLD_AE.decode(latent)
It is NOT a multi-step diffusion sampler. Weights are loaded unmodified from the previously trained checkpoint
(radar2lidar_range_token_v3_15k/final); nothing here trains or alters them.
Differences vs our models (must be disclosed): own (old) LiDAR AE trained on unmasked labels; trained on GPU with
fp16 and the old loss set; fixed noise drawn once (seed 42) and shared by all frames.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch


def task_embedding(b, device, dtype):
    task = torch.tensor([1.0, 0.0], device=device, dtype=dtype).unsqueeze(0)
    return torch.cat((torch.sin(task), torch.cos(task)), dim=-1).repeat(b, 1)


class SD2RadarLarge:
    def __init__(self, model_dir, lotus_repo, prompt_path, device="cpu", seed=42, dtype=torch.float32):
        from diffusers import UNet2DConditionModel
        sys.path.insert(0, str(lotus_repo))
        from radar_lidar.lidar_autoencoder import LidarAutoencoder as OldAE
        from radar_lidar.range_token_condition import RangeTokenRadarConditioner
        model_dir = Path(model_dir)
        self.device, self.dtype = device, dtype
        self.unet = UNet2DConditionModel.from_pretrained(model_dir / "unet").to(device, dtype).eval()
        self.cond = RangeTokenRadarConditioner.load(model_dir / "range_token_radar_conditioner.pt").to(device, dtype).eval()
        self.ae = OldAE.load(model_dir / "lidar_autoencoder.pt").to(device, dtype).eval()
        self.prompt = torch.load(prompt_path, map_location="cpu").to(device, dtype)
        g = torch.Generator("cpu").manual_seed(seed)  # drawn on CPU so every device uses the same noise
        self.fixed = torch.randn((1, 4, 16, 64), generator=g).to(device, dtype)
        self.t = torch.full((1,), 999, dtype=torch.long, device=device)

    def params_M(self):
        n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6  # noqa: E731
        return {"sd2_unet": n(self.unet), "radar_conditioner": n(self.cond), "old_ae": n(self.ae)}

    @torch.no_grad()
    def predict(self, power, doppler):
        """power, doppler: [B,128,32,128] float32 (raw npz arrays). Returns occupancy probability, range in [0,1]."""
        b = power.shape[0]
        down, mid, _aux = self.cond(power.to(self.device, self.dtype), doppler.to(self.device, self.dtype))
        latent = self.unet(self.fixed.expand(b, -1, -1, -1), self.t.expand(b),
                           encoder_hidden_states=self.prompt.expand(b, -1, -1),
                           class_labels=task_embedding(b, self.device, self.dtype),
                           down_block_additional_residuals=down, mid_block_additional_residual=mid,
                           return_dict=False)[0]
        logits, rng = self.ae.decode(latent)
        return torch.sigmoid(logits.float()), rng.float().clamp(0, 1)
