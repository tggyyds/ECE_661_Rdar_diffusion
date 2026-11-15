# Draft — Results and Limitations (course report)

*Draft for the final report. §5.1–5.4 are validation results on 4 664 held-out validation frames; §5.5 gives the one-time test results (7 368 test frames), obtained with every choice frozen on validation. Sources: FINAL_VALIDATION_SUMMARY.md, CLAIM_C_FINAL_VALIDATION_REPORT.md, FINAL_TEST_REPORT.md, figures F22–F28 and F25T–F28T.*

---

## 5 Results

### 5.1 Setup of the comparison
All models are evaluated on the same 4 664 held-out validation frames from 8 ColoRadar sequences. The remaining 512 validation frames were used only to choose each model's occupancy threshold τ (by maximum mean F@0.25); the chosen τ was 0.70 for every model.

**Metrics.** We report observed-region (OR) metrics: Chamfer distance, HD95, F-score at 0.25 m, IoU and range MAE. They are computed only in directions where the LiDAR returned a point or verified free space within 7.59 m, which is about 20 % of the range image. Alongside them we report the unverifiable prediction fraction (UPF), the share of predicted points in directions the LiDAR never observed.

**Uncertainty in the estimates.** Confidence intervals resample whole sequences, because frames within a sequence are strongly correlated. Pooled comparisons between Tiny-S and Regression-S also resample over the three training seeds of each model.

### 5.2 Main results
*(Table 1 = FINAL_VALIDATION_SUMMARY §1; Figure = F27.)*

**Radar use.** Every learned model reconstructs observed geometry far better than a classical CFAR detector applied to the same radar heatmap: OR-Chamfer 0.21–0.23 m vs 0.69 m. Replacing the radar input with zeros or with another sequence's radar raises Chamfer to 0.9–3.7 m for every model and seed, so all models genuinely use the radar signal.

**Lightweight diffusion vs SD2-Radar-Large.** The 3.3 M-parameter Tiny-S diffusion model with one DDIM step reaches OR-Chamfer 0.227 m (mean of three seeds). SD2-Radar-Large, a 925 M-parameter fine-tuned Stable Diffusion 2 model, reaches 0.226 m.

On seed 0's paired comparison, Tiny-S's Chamfer is 1.02× SD2's (95 % CI 0.99–1.05), and its F-score is 0.019 lower. Both are inside the pre-registered margins of 1.15× and −0.05. Tiny-S uses 281× fewer parameters and 9.1× fewer multiply-accumulates. On a TPU v6e-1 it runs in 14.9 ms end to end at batch 1, against 58.6 ms for SD2.

**Scaling up.** Tiny-L (27 M parameters) lowers Chamfer by 7.7 % relative to the three-seed Tiny-S mean (CI 5.4–9.5 %; 9.1 % relative to Tiny-S seed 0 alone). It is the most accurate model in our study (0.210 m), still runs in 14.7 ms, and is Pareto-optimal in both the latency and the compute view of Figure F27.

Our pre-registered lightweight criterion A has three clauses:
- Tiny-S is within 15 % of SD2's Chamfer and 0.05 of its F-score;
- Tiny-S uses at least 5× fewer operations and 100× fewer parameters;
- scaling up to Tiny-L improves Chamfer by less than 10 %.

On validation, with confidence intervals required to lie entirely on the passing side (Figure F28), all three clauses hold. Two qualifications apply:
- Tiny-L was trained with a single seed, so its own seed-to-seed variation is not in the interval. With Tiny-S's seed variation as a guide, the true improvement could approach 10 %.
- Tiny-L itself is only 34× smaller than SD2. It does not meet the 100× parameter requirement and is therefore not a "lightweight" model in the sense of the criterion. The criterion is passed by Tiny-S matching SD2 at a fraction of the cost, not by Tiny-L's higher accuracy.

**Sampling steps.** More DDIM steps made geometry worse, not better. For example, Tiny-S with 5 steps has 0.233 m Chamfer against 0.227 m with 1 step, and three times the latency. One step is the deployed sampler. Longer samplers (DDIM-50, DDPM-1000) were not evaluated.

### 5.3 Is diffusion useful? (Claim C)
To isolate the effect of the diffusion objective, Regression-S shares Tiny-S's encoder, backbone, decoder, losses, data and training schedule, but predicts the latent directly and deterministically. Both models were trained with three seeds. The claim and its thresholds were pre-registered. The exact definitions of the boundary region and of the uncertainty metrics were fixed later, after the seed-0 Chamfer results were known, but before any boundary or uncertainty result was computed.

**Main geometry.** Tiny-S is not significantly better than Regression-S on Chamfer (pooled difference −0.005 m, 95 % CI −0.012 to +0.0005) or on HD95 (−0.003 m, CI −0.04 to +0.03). Seeds 1 and 2 individually favour Tiny-S on Chamfer. The pooled interval, which accounts for seed-to-seed variation, includes zero. This is not evidence that the two models are equivalent.

**Boundary regions.** Near depth discontinuities and occupied/free edges, Tiny-S's range error is lower than Regression-S's in all three seeds (pooled −0.055 m, CI −0.091 to −0.023). It is also lower in 21 of the 24 sequence-seed pairs. The relative gain at boundaries (7–9 %) is no larger than Tiny-S's gain in range accuracy over the whole image (8–10 %). We therefore attribute it to generally better range prediction and do **not** claim a boundary-specific benefit.

**Uncertainty from sampling.** Drawing eight samples with different initial noise gives a per-pixel spread that ranks the actual range errors well above chance:
- Spearman ρ = 0.43 (CI 0.41–0.46);
- area under the sparsification error curve 46 % of random (CI upper bound 0.50, below the pre-set 0.8 limit);
- consistent in every sequence and seed.

The deterministic regression model cannot provide such a signal. We show only that the spread *ranks* errors; we do not show that it is calibrated in metres.

**Verdict.** By the pre-registered rule, Claim C is **supported on validation**, through the boundary-error and uncertainty-ranking criteria. The verdict survives Holm and Bonferroni correction over the three geometry tests and over all four success criteria. With five sampling steps, Tiny-S loses its boundary advantage.

### 5.4 Efficiency
*(Table = FINAL_VALIDATION_SUMMARY §2.)*

All latencies are measured end to end on a TPU v6e-1 (fp32, compile excluded, median of 100 runs). All models run well within the 200 ms radar frame period.

At batch 1, latency is dominated by dispatch overhead. Regression-S, Tiny-S and Tiny-L all take 14–15 ms despite a 1.4× difference in compute. Throughput at batch 32 separates them more (2.05–2.26 ms per frame) and shows SD2 at 7.65 ms per frame. Peak device memory is 0.4–1.6 GB for our models, against at most 5.9 GB for SD2.

### 5.5 Final test
After all choices were frozen on validation, the test split was evaluated once (8 sequences, 7 368 frames), using the same checkpoints, sampler (DDIM-1), threshold (τ = 0.70) and statistics. Nothing was tuned or re-run on test. *(Table = FINAL_TEST_REPORT §2; Figures F25T–F28T.)*

**Harder data, same picture.** Test is harder than validation for every model: OR-Chamfer is 0.06–0.07 m higher, and the test split contains longboard sequences that validation lacks. The ordering of models is largely unchanged:
- Tiny-S DDIM-1: 0.299 m (three-seed mean);
- Regression-S: 0.297 m;
- SD2-Radar-Large: 0.289 m;
- Tiny-L: 0.284 m;
- the classical CFAR baseline: 1.00 m.

Zero or shuffled radar input again raises Chamfer to 1.0–4.2 m for every model.

**Criterion A holds on test.** All three clauses have confidence intervals entirely on the passing side:
- Tiny-S's Chamfer is 1.03× SD2's (CI 0.99–1.06), and its F-score is 0.022 lower (CI −0.039 to −0.005);
- Tiny-S uses 281× fewer parameters and 9.1× fewer operations;
- Tiny-L improves Chamfer by 5.0 % (CI 3.3–6.7 %).

The qualifications of §5.2 still apply: Tiny-L has one seed and is itself not lightweight (34×).

**Claim C holds on test.**
- Tiny-S's boundary range error is lower than Regression-S's: pooled −0.060 m (CI −0.085 to −0.034). This holds in every seed and in all 24 sequence-seed pairs.
- Its sample spread ranks errors: Spearman ρ = 0.43 (CI 0.39–0.46); AUSE ratio 0.49 (CI upper bound 0.54 < 0.8).
- Chamfer and HD95 again show no established difference (Chamfer +0.0015 m, CI −0.008 to +0.015).
- The boundary gain (7–8 %) is again no larger than the whole-image range gain (9 %), so we still do not claim a boundary-specific benefit.
- The verdict survives Holm and Bonferroni correction.

---

## 6 Limitations

**Evaluation scope.**
- **One test run, small margins of safety.** The test split was used exactly once, with every choice frozen on validation. On test, Tiny-S is somewhat further from SD2 than on validation (Chamfer ratio 1.03 vs 1.01), though well inside the pre-registered margin.
- **Observed region only.** OR metrics score only LiDAR-observed directions within 7.59 m. 27–29 % of our models' predicted points fall in unobserved directions (UPF), against 15 % for SD2 (test: 27–38 % vs 17 %). Under the original unmasked protocol, which counts every unobserved pixel as empty, SD2 is far better than our models (Chamfer 0.23 vs 0.78–0.84 m on validation; 0.30 vs 1.02–1.12 m on test). Our models were trained with observed-region masks, which weakly penalise over-prediction into unobserved space. Every quality conclusion is therefore conditional on the observed-region protocol.
- **Threshold at the grid edge.** τ = 0.70 was selected for every model at the upper edge of the pre-registered grid. A higher threshold might score better; we did not extend the grid after seeing results.

**Statistical power and design.**
- **Few independent units.** Only 8 validation sequences and 3 seeds (1 for Tiny-L and SD2) are available. Sequence-level confidence intervals are wide, and some differences may go undetected. Non-significant differences must not be read as equivalence, since no equivalence margin was defined.
- **Seed-0 implementation difference.** Tiny-S seed 0 was trained with a different optimizer implementation path from seeds 1–2. The update rule is the same, and the paths differ only in floating-point rounding. Seed 0 is also the weakest Tiny-S seed. We cannot separate the effect of the random seed from this implementation difference.
- **Partly post-hoc Claim C definitions.** Claim C's boundary and uncertainty definitions were written after the seed-0 Chamfer/HD95 results were known. They were frozen before any boundary or uncertainty number was computed, and their thresholds were never changed.

**Untested parts of the plan.**
- **Uncertainty is ranking only.** The sampling spread ranks errors; its calibration was not evaluated.
- **Incomplete scaling and sampler studies:**
  - Tiny-M was never trained.
  - Tiny-L has one seed.
  - DDIM-50 and DDPM-1000 were not run, so the pre-registered sampler comparison (Claim B) is only partly tested.
  - Latency was measured in fp32 only, not bf16.
  - Batch-32 latency is measured for one-step sampling only.
- **Baselines.** SD2-Radar-Large is a single previously trained reference that uses an older autoencoder; it was not retrained under our protocol. B0 is a single CFAR configuration and a reference point, not a lower bound.

**Data and infrastructure.**
- **Data.** Validation contains no longboard sequences, while the test set contains three. Radar–LiDAR pairing is nearest-timestamp, up to 50 ms apart, without motion compensation.
- **Infrastructure.** The host-memory safeguard used for the later training runs initialised its reference level too early, which made it about 32 GB less sensitive than intended. No training run was affected or stopped by it. A corrected guard has been prepared and tested on CPU for future runs.
