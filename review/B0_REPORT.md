# B0 — classical radar points (CFAR), validation [M] (2026-11-13, CPU, $0)

**What:** OS-CFAR along range on our preprocessed cascade heatmap, followed by azimuth peak picking. Detections become points in the common field of view and range, and are scored with **the same per-frame observed-region metric code as every model** (`train_ldm._host_metrics`).
- **Script:** `radar_ldm/scripts/b0_cfar.py` (commit 1ba43a7).
- **Results:** `results/b0_cfar/`.
- **Test split:** locked.
- **Role:** B0 is a geometric reference ("what the radar gives"), **not a metric lower bound** (REVISED_RESEARCH_PLAN §4).

**Detector:**
- 8 training + 2 guard cells on each side of the cell under test; threshold = 12th smallest of the 16 training values + α (log domain).
- Range bin 0 is always excluded.
- Grid searched: α ∈ {0.02 … 0.30} (10 values) × minimum range {0, 0.5 m} × peak picking {none, azimuth ±1, azimuth ±1 and elevation ±1}, i.e. 60 settings.
- **Selection:** maximum mean OR-F on the 512 selection frames (the rule used for τ). Result: **α = 0.08, r_min = 0.5 m, azimuth peak picking**, OR-F 0.306 on the 512 frames.
  - α is inside its grid.
  - r_min sits at the edge of a 2-point grid; every r_min = 0 setting is much worse because of near-field leakage.

**Mapping check:** on 48 validation frames, flipping azimuth lowers OR-F from 0.307 to 0.213, so the heatmap's azimuth axis matches the LiDAR range image. Flipping elevation costs less (0.307 → 0.294), consistent with the ≈ 17° physical elevation resolution (FOV_AUDIT).

**Held-out validation (4664 frames; 95 % sequence bootstrap CI, 8 sequences):**

| | OR-CD (m) | OR-F@0.25 | OR-HD95 (m) | OR-IoU | UPF |
|---|---|---|---|---|---|
| B0 CFAR | **0.694** [0.543, 0.960] | **0.306** [0.194, 0.401] | 2.08 [1.85, 2.42] | 0.042 [0.039, 0.046] | 0.46 [0.45, 0.47] |
| Tiny-S DDIM-1 s0 (τ\*, for reference) | 0.231 | 0.734 | 0.913 | 0.917 | 0.27 |

- **Detections:** ≈ 9 900 per frame (3-D range–angle cells). Only ≈ 550 range-image pixels per frame fall in the observed region.
- **Range MAE:** not defined for a sparse detector (blanked).
- **IoU** is low by construction: one pixel per radar cell, on a grid 4 × 4 times finer than the radar's.

**Reading:**
- The learned models' OR-Chamfer is about **3× lower** than what a classical detector extracts from the same heatmap.
- The shuffled-radar controls (OR-CD ≈ 1.2 m) are worse than B0, and B0 is worse than every radar-conditioned model.
- One detector configuration only. A stronger classical pipeline (for example, tuned per range band) could do better, so this is a reference point, not a bound.
