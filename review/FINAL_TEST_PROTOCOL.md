# Final test protocol — FROZEN, NOT EXECUTED

**Status (2026-11-15):** prepared for approval. **The test split is locked.**
- `TEST_LOCK.json` does not exist.
- No test frame, label, prediction or metric has been read.
- Executing this protocol needs your separate approval (§7), and so does any paid session it uses (§8).

**Machine-readable freeze:** `review/FINAL_TEST_FREEZE.json`, written by `radar_ldm/scripts/test_freeze.py build`.
- It holds every checkpoint, weight file, metadata file and code file below, with its sha256.
- `python radar_ldm/scripts/test_freeze.py verify` re-hashes all of them. On 2026-11-15 it reported 32 local files verified, 0 problems, 1 bucket-only file (Tiny-L), and TEST_LOCK.json absent.
- Nothing in this protocol may be changed after test access, and no checkpoint or selection rule may be changed because of test outcomes.

## 1. What is evaluated (selection on validation only; frozen)
| Key | Model | Checkpoint (EMA weights) | sha256 | Location |
|---|---|---|---|---|
| regs_s0 | Regression-S, seed 0 | `runs/j6_regs_s0/ckpt_final.pt` | `e284774e4b377539e337132ad011aa5bab3fa10d8d0f8a4b5347d64092081e27` | local + bucket |
| regs_s1 | Regression-S, seed 1 | `runs/j6_regs_s1/ckpt_final.pt` | `1b72e6f88823235637398fa2c60d7c880ecb46f3bd776a60fe59c1606ca89e37` | local + bucket |
| regs_s2 | Regression-S, seed 2 | `runs/j6_regs_s2/ckpt_final.pt` | `7dfe2d980457be2383fbf99e94468bb6ab2fcddca0daea29080db6f9fd54865f` | local + bucket |
| tinys_s0 | Tiny-S (x0, cosine), seed 0 | `runs/j4_tinys_x0cos_s0/ckpt_step30000.pt` | `779f7f3c8f4d317f19c2461662294f64310053f9a0c1f7c89ebc9015fd616e91` | local + bucket |
| tinys_s1 | Tiny-S, seed 1 | `runs/j4_tinys_x0cos_s1/ckpt_final.pt` | `e799b21192f09d8682aae8d93d78d6107fbab75ebae43d1eace8c21475553224` | local + bucket |
| tinys_s2 | Tiny-S, seed 2 | `runs/j4_tinys_x0cos_s2/ckpt_final.pt` | `b1d9477aacb9bbcafeadc66e038300148583f1302e67acfe7e2226c780440539` | local + bucket |
| tinyl_s0 | Tiny-L (x0, cosine), seed 0 | `runs/j8_tinyl_x0cos_s0/ckpt_final.pt` | `3a314b3cda6dc3d82ff1c233aa184f3874b755551a5ec0e24198c5781bcc9842` (logged when kept, `results/batch_d2/session/bd.log`) | **bucket only** |
| sd2 | SD2-Radar-Large (external reference, 1 step) | `sd2/final/*` (5 files) | per file in `results/sd2_radar_large/SHA256SUMS_ALL` (UNet `2604efb3…`, conditioner `35bb6363…`, old AE `840d6c17…`) | local + bucket |
| AE | LiDAR AE-v1 (frozen decoder for every Tiny/Regression model) | `results/runs/j2_ae_v1_s0/ae_v1_frozen.pt` | `af7fcd9fdc37c0078ae92e66f15c2262497f434c625593fdd64a7c68f6046e2e` | local |
| B0 | classical OS-CFAR | `radar_ldm/scripts/b0_cfar.py`, α = 0.08, r_min = 0.5 m, azimuth peak picking | (code sha in the freeze file) | local |

- **Tiny-S seed 0** uses `ckpt_step30000` (C3). This is the checkpoint behind every Tiny-S seed-0 validation number.
- **Seed-0 training difference:** Tiny-S seed 0 was trained with the non-capturable AdamW path; seeds 1 and 2 used `--opt_device_scalars`. This is disclosed (§9) and cannot be separated from the seed effect.
- **Excluded from the test:**
  - DDIM budgets other than 1 and 5, and DDPM-1000. None of them was selected on validation (F23: more steps were monotonically worse; DDPM-1000 and DDIM-50 were never run). Claim B therefore stays partially tested; see §9.
  - Tiny-M, which was never trained.
  - The AE oracle, an optional diagnostic: if run, it is reported separately and never compared as a model.

## 2. Sampler, inputs and noise (frozen)
- **Deployed sampler:** DDIM-1, η = 0, "trailing" spacing (the single step is t = 999), with EMA weights. The secondary sampler is DDIM-5, η = 0; it is reported but never used for selection.
- **Noise:** `torch.Generator().manual_seed(1234)`, consumed in evaluate.py's batch order (batch 32), the same rule as validation.
  - For the Claim C K = 8 draws, draws 1…7 use `manual_seed(1_000_003 · k + frame_index)`, where frame_index is the position in the test frame list (addendum §2.1).
- **Regression-S:** deterministic. **SD2-Radar-Large:** single step, `--configs single`, frozen weights (never modified).
- **Inputs:** the radar cube only. Masks are never model inputs. The static `band_any` is applied to predictions, as on validation.
- **Frames:** the 8 test sequences of `splits.json` (sha256 in the freeze file), 7 882 frames before the inclusive duplicate-block exclusion (`data.py`, same rule as validation).
  - Frames with empty GT are excluded for all models identically, and their count is reported.
  - **No frame is selected or dropped on the basis of any model output.**

## 3. Threshold rule (frozen)
- **τ\*:** per model, sampler and seed, τ\* = argmax of mean OR-F@0.25 on the **512 validation selection frames**, over the pre-registered grid 0.30, 0.35, …, 0.70 (ties go to the value closest to 0.5).
  - Result: **τ\* = 0.70 for every model, sampler and seed.** The per-entry values are stored in the freeze file.
- **Test use:** the frozen τ\* is applied unchanged to every test frame, and also to the zero/shuffle controls. **τ is never re-selected on test.**
- **τ = 0.5 (fixed)** is reported as well, labelled.
- **Disclosed limitation:** τ\* sits at the upper edge of the pre-registered grid. The grid is not extended, because extending it would be a post-hoc change.

## 4. Metrics (DATA_PROTOCOL §5, REVISED_RESEARCH_PLAN §6; unchanged)
**Primary: observed-region (OR-) metrics, all-frame**
- OR-Chamfer; OR-HD95 (and OR-HD); OR-F@0.25 (with P, R); OR-IoU (micro and per-frame mean); range MAE on GT-occupied pixels.
- Empty-prediction rule: c = 7.5897 m for CD / HD / HD95, and F = 0.
- Every caption says "observed region".

**Mandatory next to the OR metrics:**
- **UPF**, with its split into HOLE / no-return / rejected-FAR.
- **Empty-prediction (failure) rate.**
- **Original-protocol (unmasked) metrics:** orig_CD, orig_F, orig_HD95, orig_IoU, orig_failure, reported as the pessimistic opposite bound.
- Per range bin and per elevation band (appendix).
- The non-failed-frame metrics (appendix).

**Claim C metrics** (CLAIM_C_PROTOCOL_ADDENDUM, frozen at 4ff4b46, unchanged):
- **BR-MAE**, δ = 0.5 m (primary), with δ = 0.25 / 1.0 as sensitivity analyses.
  - Boundary region B = dilate(D, 5 × 5) ∩ V ∩ band, where D marks GT range jumps > δ and GT occupied/FREE edges.
  - The masks come from GT only and are identical for every model.
- **BR-OccErr** (secondary).
- **Uncertainty arm** (K = 8 DDIM-1 draws, std vs the deployed draw's |error|):
  - per-frame Spearman ρ and the AUSE / AUSE_random ratio;
  - the degeneracy rule (|m| < 20, constant std or err, AUSE_random ≤ 1e-6 m → invalid, counted, imputation sensitivity);
  - the 7-draw diagnostic.

**Controls:**
- Zero radar and shuffled radar (donor seed 0) at the frozen τ\*.
- Frames: every 8th test frame, a pre-registered subset (REVISED_RESEARCH_PLAN §6.11).
- Proposal criterion: radar Chamfer ≤ 0.5 × zero and ≤ 0.5 × shuffle.

**Efficiency:** latency is not re-measured on test, because it does not depend on the data. The measured TPU v6e-1 numbers (F24_efficiency.csv) are reported with their provenance; no estimated latency enters any table.

## 5. Statistical analysis (as on validation; code paths F22 / F24 / F25 / F26 / F27)
**Unit of variation:** the 8 test sequences, and the 3 training seeds where they exist. Frames and pixels are never treated as independent.

**Per seed:** paired sequence-cluster bootstrap with 2000 resamples (rng seed 0) and percentile 95 % CIs, plus per-sequence means.

**Pooled Regression-S vs Tiny-S (3 seeds each):**
- Two-stage bootstrap: sequences are shared (paired), and seeds are resampled independently per model.
- Reported with its sequence-only and seed-only components and the between-seed SD.
- **Seed stability:** seed s − seed 0, same model.

**Claim C decision on test (frozen §4 categories):**
- **Supported:** at least one of OR-CD, OR-HD95 or BR-MAE (δ 0.5) has a pooled 3-seed CI entirely in Tiny-S's favour, **or** the uncertainty criterion holds. That criterion requires all three of:
  - mean ρ ≥ 0.3;
  - the ρ CI excludes 0;
  - the upper bound of the AUSE-ratio CI is below 0.8.
- **Not supported:** none of the above holds.
- **Demonstrated negative:** only under addendum §4 (a) and (b).

**Multiplicity:** reported next to the unadjusted decision, and noted if they disagree.
- Holm over the 3 geometry tests {OR-CD, OR-HD95, BR-MAE δ0.5}.
- Holm and Bonferroni over the 4 success paths {OR-CD, OR-HD95, BR-MAE δ0.5, uncertainty}.
- Two-sided bootstrap p-values, floored at 1/2000. The uncertainty arm uses the larger of its two one-sided p-values.

**Criterion A** (REVISED_RESEARCH_PLAN §1, unchanged thresholds), frozen here before test because Tiny-S now has 3 seeds:
- **(A1) quality clause:** Tiny-S DDIM-1 OR-Chamfer ≤ 1.15 × SD2 **and** OR-F@0.25 ≥ SD2 − 0.05.
  - Decided on the **3-seed mean** of Tiny-S vs SD2 (the pre-registered rule is a point-estimate rule).
  - Reported with the pooled CI of the ratio and per seed. If the seeds disagree, the verdict is reported as "mixed".
  - "Lightweight costs real accuracy" if Chamfer > 1.30 × SD2.
- **(A2) efficiency clause:** at least 5× fewer GMAC per frame and at least 100× fewer parameters than SD2. These are fixed architecture properties: Tiny-S has 9.1× fewer GMAC and 281× fewer parameters.
- **(A3) diminishing-returns clause:** Tiny-L improves on Tiny-S by < 10 % Chamfer.
  - Measured as 1 − Tiny-L / Tiny-S (3-seed mean), using Tiny-L seed 0 and the pooled CI.
  - "Falsified as a trade-off" if Tiny-L beats Tiny-S by > 20 %.
  - On validation, the point estimate (9.1 %) is below 10 % but its CI reaches 10.2 %. A CI that straddles 10 % is reported as **undetermined**.
- **Complete criterion A:** A1 ∧ A2 ∧ A3.
  - **Tiny-L does not satisfy the parameter requirement** (27.0 M; 34× fewer than SD2, not ≥ 100×). Tiny-L's better quality can therefore never by itself pass criterion A.
  - Tiny-M was not trained, so the scaling statement rests on S and L only.

**Claim B:** only DDIM-1 vs DDIM-5 is measured on test. The pre-registered comparison against DDPM-1000 / DDIM-50 cannot be decided and is reported as **not tested**; it is not filled in.

**Proposal success criteria:**
- radar vs zero and radar vs shuffle, both ≤ 0.5×, on the control subset;
- latency < 200 ms (measured, validation benchmark).

## 6. Planned figures and tables (test versions of the validation figures; same code, test data roots)
- **Table 1:** all models (B0, Regression-S s0–2 and their mean, Tiny-S s0–2 and their mean, with DDIM-1 primary and DDIM-5 secondary, Tiny-L s0, SD2).
  - Columns: OR-CD, OR-F, OR-IoU, OR-HD95, range MAE, UPF, failure rate, and the unmasked orig_* metrics. CIs are given.
  - Efficiency columns: parameters, GMAC, measured latency at batch 1 and batch 32, peak device memory.
- **Table 2:** Claim C (per seed, pooled, multiplicity), with the verdict.
- **Table 3:** Criterion A clauses with their verdicts.
- **Test figures:** test versions of F25 (seeds), F26 (Claim C), F27 (Pareto: measured latency and calculated GMAC), and F22 / F24 (Tiny-S / Tiny-L vs SD2).
  - Each is labelled **TEST** and kept next to its validation version. Validation figures are never overwritten.
- **Appendix:** controls, per-sequence and per-scene tables (the longboard sequences exist only in test), range bins, elevation bands, and non-failed-frame metrics.

## 7. One-time test access procedure
**Before approval** (CPU, $0, no test access; prepared but not yet done):
1. **Test-mode code.** These are pure plumbing changes, each verified on validation to reproduce the existing validation outputs exactly:
   - `claim_c_cpu.py`: accept `--split test` **only if TEST_LOCK.json exists**, as evaluate.py does; run without the 512-selection subset; take τ\* from the freeze file instead of selecting it.
   - A test data root for the F22/F24/F25/F26/F27 builders.
   - A launcher, `run_final_test.sh`, that calls `test_freeze.py verify` first and aborts on any mismatch.
2. **Rebuild the freeze:** `test_freeze.py build`. Its diff against the current freeze may only add these code files. Commit.

**After your approval:**
3. **Write the lock.** Write `TEST_LOCK.json` at the repo root, holding: the freeze-file sha256, the git commit, τ\*, the sampler, the EMA choice and the checkpoint hashes. Commit it **before** any test frame is staged or read. Its existence is what unlocks the loader and evaluate.py.
4. **Verify integrity:** `test_freeze.py verify` locally (0 problems required). On the VM, sha-verify every checkpoint, including Tiny-L, against the freeze before loading.
5. **Run each configuration once** (§8 order). Outputs go to `results/final_test/`, which is never overwritten.
6. **Do not inspect early.** Nobody looks at test outputs until every run has finished. Then the analysis scripts run once, in one pass, and write their tables and figures.
7. **Report everything,** including negative and unfavourable results. The validation results are not modified.

## 8. Compute, storage and execution plan (estimates marked [S])
**Bucket constraint:** the Tiny-L checkpoint is only in the group bucket, which is reachable only from a TPU VM. The course CLI offers no other sanctioned download path; its `bucket` command only prints a token, which is not used.

**Option T (recommended): one TPU v6e-1 flex session, needs separate approval.**
- **Model evaluations, same backend as all validation numbers:**
  - Regression-S ×3 ≈ 13 min each [S];
  - Tiny-S ×3 (DDIM-1 + DDIM-5) ≈ 31 min each [S];
  - Tiny-L (DDIM-1 + DDIM-5) ≈ 35 min [S];
  - SD2 ≈ 30 min [S];
  - controls on the every-8th subset ≈ 20 min [S];
  - staging and setup ≈ 15 min [S].
  - These scale the measured validation durations by 7 882 / 5 176 ≈ 1.52.
- **Total about 4 h:** request **5 h, quote $6.75**. Same zone rules as E2 (europe-west4-a, then southamerica-west1-a; no On-Demand; no retry loops). Explicit stop, ended_at verified.
- **Claim C on CPU** ($0, locally, afterwards, from the sha-verified local checkpoints):
  - Tiny-S K = 8 ≈ 52 min per seed [S] (the 3 seeds run in parallel);
  - Tiny-S DDIM-5 and Regression-S ≈ 10 min each [S].
- **Storage:**
  - per-frame CSVs ≈ 65 MB per configuration × 12 ≈ 0.8 GB [S];
  - Claim C predictions ≈ 7.5 GB [S] (git-ignored).
  - Checkpoints are not copied anywhere new.

**Option C ($0 except Tiny-L):** all evaluations on the local CPU.
- Local SD2 weights match SHA256SUMS_ALL. CPU and TPU agree for Tiny-S DDIM-1: mean OR-CD difference 1e-4 (F23_cpu_tpu_consistency). Regression-S s2 agrees within 1.8 × 10⁻³ on tail metrics.
- Tiny-L still needs a ≤ 1 h session to fetch its checkpoint, or Tiny-L is reported as not tested.
- The test numbers would then come from a different backend than the validation numbers. That is disclosed; all within-test comparisons stay on one backend.

## 9. Stopping and failure-handling rules
- **Integrity:** any sha mismatch, a missing checkpoint, or a freeze-file mismatch → abort before any test frame is loaded, and report. Nothing is substituted.
- **Infrastructure failure** (crash, OOM, preemption, no capacity):
  - Log it in `results/failures.csv`.
  - A configuration may be re-run **only** if it produced no per-frame output, and then with identical arguments.
  - Never re-run because of a result.
  - A configuration that cannot complete is reported as "—" with a footnote, never interpolated.
- **Session deadline:**
  - A local hard stop 6 min before the broker deadline; completed outputs are kept.
  - Missing configurations are reported, and finishing them needs a new approval.
  - No automatic retry, no second session, no On-Demand.
- **Memory:** evaluation-only, so the training guard does not apply. Host memory is monitored as in validation. If memory runs short, stop and report; limits are not raised.
- **Locked definitions:** no checkpoint, sampler, τ, frame filter, metric definition, statistic or threshold changes after TEST_LOCK. A bug found after test access is reported as such. Any correction is applied identically to every model and disclosed, and the uncorrected numbers are kept.
- **One access:** after the run, the test split is not used for any further selection, tuning or model change.

## 10. Disclosures that go with every test result
- **Claim C provenance:** the operational definitions (boundary region, uncertainty arm, statistics) were finalised on 2026-11-13, after the seed-0 Chamfer/HD95 validation results were known. The protocol is not fully pre-registered.
- **Tiny-S seed 0** used a different optimizer implementation path (non-capturable AdamW) from seeds 1 and 2 (`--opt_device_scalars`). The experiments cannot separate seed effects from this implementation difference.
- **Memory-guard timing:** E1R/E2 runs used a post-hoc guard timing whose baseline was set early (MEMORY_GUARD_AUDIT.md). It did not affect any training update; no run was stopped by it.
- **Validation results are validation-level support,** and test results are reported separately. Both are kept.
