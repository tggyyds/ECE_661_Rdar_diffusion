# Requirements completion plan (post-test; validation only)

| ID | What completes it | Acceptance condition (objective) | Stage / cost | Report output |
|---|---|---|---|---|
| **B2 DDPM** | DDPM-1000 with the frozen Tiny-S (seeds 0–2) on all validation frames (CPU) | (i) The run finishes with no non-finite latent; (ii) the reproduction gate passes (DDIM-1/5 rows match the frozen TPU per-frame values, \|ΔOR-CD\| < 0.02 m per frame, mean < 1 mm); (iii) per-frame metrics exist for the 4 664 held-out frames for every seed. *Quality is reported as measured; there is no performance threshold.* | Stage 1, CPU, $0 | Supp. table "Sampling budgets" (DDIM 1/2/5/10/50 + DDPM-1000, per seed + pooled, CIs); latency row from PT-B |
| **B3 DDIM-50** | DDIM 1/2/5/10/50 in the same run | same (i)–(iii); latency for 1/2/5/10/50 already measured [M] | Stage 1, CPU, $0 | same table + accuracy–latency plot |
| **D2(a,b)** | Grid: radar / GT / DDIM-1 / DDIM-5 / DDIM-50 / DDPM-1000, range image + BEV point cloud, all 8 pre-listed gallery frames | figure built only from saved outputs; frames = the pre-listed gallery (no selection) | Stage 1, CPU, $0 | Supp. figure (post-test) |
| **B1 ε** | `pt_tinys_eps_cos_s1` (TPU) + CPU evaluation | (i) Run reaches 30 000 steps (or a reported partial stop); (ii) CPU evaluation at all budgets on held-out validation; (iii) paired comparison vs x₀ s1 with sequence CIs. *No requirement that ε wins or loses.* | Stage 2: PT-A (≤ $8.78 shared with the linear run) | Supp. table + learning curves |
| **Schedule** | `pt_tinys_x0_lin_s1` (TPU) + CPU evaluation | as B1 ε | Stage 2: PT-A | Supp. table |
| **Optional: temporal** | `pt_tinys_tmp3_s1` (TPU) + CPU evaluation with inference ablations | (i) Implementation tests pass (done: 10/10); (ii) the run reaches 30 000 steps (or a reported partial stop); (iii) aligned vs single-frame s1 and vs repeated-current-frame, paired with sequence CIs; (iv) parameter/compute/latency cost reported. *A negative result counts as completed.* | Stage 2: PT-B (≤ $10.13) | Supp. section + table + figure; one sentence in the main paper only if it fits |
| D2(c–e) for new models | metrics from the CPU evaluation; latency from PT-B | all fields filled or explicitly "not measured" | Stage 2–3 | Supp. tables |

**Order.**
1. **Stage 1 (CPU, now):**
   - audit and protocol (done);
   - DDPM/DDIM-50 run (running);
   - ε / linear / temporal implementation and tests (done; XLA-CPU checks running);
   - galleries (after the run).
2. **Stage 2 (after approval):** PT-A and PT-B.
3. **Stage 3:**
   - CPU evaluation of the new checkpoints;
   - supplementary figures and tables;
   - `REQUIREMENTS_COVERAGE_FINAL.md`;
   - the 6-page NeurIPS paper and the separate supplement.

**What will still be true after completion.**
- All new results are validation-only and post-test; none is test-confirmed.
- The observed-region change still lacks recorded course approval.
- The diffusion-vs-regression study stays a separate additional exploration; it does not replace the Optional Requirement.
