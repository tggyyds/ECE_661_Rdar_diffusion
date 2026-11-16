# Final test protocol — FROZEN; EXECUTED ONCE on 2026-11-15

> **Status update (2026-11-15, after the run):** this protocol was executed exactly once (approval "Go: Option T", lock 3883eef, results c4c44ed). Results: review/FINAL_TEST_REPORT.md. The text below is the protocol as frozen before test access and is left unchanged, so its "not executed" wording describes the state at that time. This file is not part of FINAL_TEST_FREEZE.json.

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
- Frames: a fixed subset of 960 test frames, taken with evaluate.py's deterministic `--subset 960` stride (every ⌊N/960⌋-th frame, about every 8th). This is the same mechanism as the 512-frame validation selection subset and follows the every-8th-frame idea of REVISED_RESEARCH_PLAN §6.11. Fixed 2026-11-15, before any test access.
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

**Criterion A** (REVISED_RESEARCH_PLAN §1, thresholds unchanged). The decision rule was fixed before any test access and is implemented in `figures/scripts/F28_criterion_a.py`.
- **Estimation:** every quantity is estimated on the **3-seed mean of Tiny-S**, against SD2 (one seed) and Tiny-L (one seed).
  - The 95 % CI comes from a two-stage bootstrap: sequences resampled and shared by all models, Tiny-S seeds resampled; 2000 resamples, seed 0.
  - Per-seed values (paired sequence bootstrap) are reported next to it.
- **Verdict per clause:**
  - **met:** the CI lies entirely on the passing side;
  - **not met:** the CI lies entirely on the failing side;
  - **undetermined:** otherwise.
  - The same rule applies to A1 and A3.
  - *Change of 2026-11-15, before any test access:* the earlier draft used the point estimate for A1. It was made symmetric with A3 and stricter. On validation, A1 is met under either rule.
- **(A1) quality:** Tiny-S DDIM-1 OR-Chamfer ≤ 1.15 × SD2 **and** OR-F@0.25 ≥ SD2 − 0.05. "Lightweight costs real accuracy" if the Chamfer-ratio CI lies entirely above 1.30.
- **(A2) efficiency** (calculated architecture properties): at least 5× fewer GMAC per frame and at least 100× fewer parameters than SD2. Tiny-S has 9.1× and 281×.
- **(A3) diminishing returns:** Tiny-L improves on Tiny-S by < 10 % Chamfer (1 − Tiny-L / mean Tiny-S). "Trade-off" if the CI lies entirely above 20 %.
  - **Limitation:** Tiny-L has one seed, so its seed variability is not in the CI.
  - If Tiny-L is not evaluated (option C without its checkpoint), A3 is "not tested" and complete criterion A is "not established".
- **Complete criterion A:** A1 ∧ A2 ∧ A3.
  - **Tiny-L does not satisfy the ≥ 100× parameter requirement** (27.0 M; 34× fewer than SD2), so it is not a lightweight model under A. Its better quality can never by itself pass criterion A; A3 asks only whether it improves on Tiny-S by less than 10 %.
  - Tiny-M was not trained.
- **Validation result** (F28; computed after this rule was written): A1 met (ratio 1.006 [0.968, 1.041]; ΔF −0.016 [−0.030, −0.005]); A2 met; A3 met (improvement 7.7 % [5.4, 9.5 %], without Tiny-L seed variability).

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
- **Test figures:** F25T (seeds), F26T (Claim C), F27T (final table and Pareto: measured latency and calculated GMAC) and F28T (criterion A, including Tiny-S / Tiny-L vs SD2). They are produced by `figures/run_final_test_analysis.py`, the same code as validation with `ECE661_SPLIT=test`.
  - Each is labelled **TEST** and kept next to its validation version. Validation figures are never overwritten.
- **Appendix:** controls, per-sequence and per-scene tables (the longboard sequences exist only in test), range bins, elevation bands, and non-failed-frame metrics.

## 7. One-time test access procedure
**Before approval** (CPU, $0, no test access): **done 2026-11-15.**
1. **Test-mode code.** Each part is lock-gated or validation-identical, and verified on validation:
   - **`claim_c_cpu.py`:** `--split test` is accepted only if TEST_LOCK.json exists (refusal tested). On test there is no 512 selection subset, and the latent cache is optional (it is unused by the metrics). Validation reproduction over 128 frames — Regression-S s0 with and without the cache, and Tiny-S s0 with K = 8 — matches the committed per-frame outputs with a maximum difference of 0.
   - **`b0_cfar.py`:** `--split test --fixed α,r_min,peak` runs only the frozen detector; it is lock-gated (refusal tested). On 32 frames, the validation selection grid reproduces the committed output exactly.
   - **Analysis:** `figures/split_mode.py` plus test branches in F25, F26 and F27, and the new F28. Rebuilding the validation F25 / F26 / F27 data after the change gave **byte-identical** data files. Test outputs use the ids F25T…F28T, and their captions are reworded to TEST.
   - **Launchers:**
     - `radar_ldm/scripts/run_final_test_vm.sh`: `MODE=vm` is option T and `MODE=local` is option C. Both need a TEST_LOCK.json whose `freeze_sha256` matches the freeze file. Checkpoints are sha-verified against the freeze, and each configuration runs once.
     - `radar_ldm/scripts/run_final_test_cpu.sh`: freeze verify, lock check, optional CPU evaluations, Claim C, B0, then the one-pass analysis.
   - **End-to-end dry run** (`MODE=dry`): validation frames, no test access, scratch output. See §11.
2. **Rebuild the freeze:** `test_freeze.py build` now also hashes the files above (37 local files). Commit.

**After your approval:**
3. **Write the lock.** `python radar_ldm/scripts/write_test_lock.py --approval "<date, option, user's words>"` writes `TEST_LOCK.json` at the repo root as `{"freeze_sha256": sha256(review/FINAL_TEST_FREEZE.json), "git_commit", "approved": true, "approval": <date and option>, "tau_star", "sampler", "ema", "checkpoints": {key: sha256}}`. It refuses if the lock already exists, if the tree is not clean, or if the freeze does not verify. The launchers refuse to run unless `approved` is true and `freeze_sha256` matches the file's current hash. Commit it **before** any test frame is staged or read. Its existence is what unlocks the loader and evaluate.py.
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
- **Orchestration** (prepared 2026-11-15, mock-rehearsed, §11.2): `bash radar_ldm/scripts/ft_run.sh` after the lock is committed.
  - `ft_local.sh` checks everything **before any request**: clean tree, freeze verify, lock approved and bound to the freeze, no existing `results/final_test/eval` output. It then builds the code archive from HEAD (with `CODE_SHA256SUMS`, the freeze file and the lock) and re-checks the packed freeze, lock and frozen code hashes.
  - Reservation, zone and stop logic are copied unchanged from `batch_e_local.sh` (MAX_OPEN 1, no duplicate purpose, quote ≤ $6.75 or the session is closed at once).
  - The VM launcher's deadline is set from the broker deadline (minus 15 min); the local hard stop is the broker deadline minus 6 min.
  - Afterwards: `eval/`, `controls/` and the session logs are copied to `results/final_test/`. The VM launcher also persists them in the bucket under `final_test/`. The Tiny-L checkpoint is fetched (sha-checked) for later CPU reproduction only. Failures go to `results/failures.csv`. The session is stopped and ended_at is confirmed.
  - `run_final_test_cpu.sh` (Claim C, B0, analysis) starts **only** if the session completed with `FT_DONE` and no `ABORT`. No capacity, a pre-flight abort or a VM abort stops the run; there is no automatic fallback to option C.
- **Preconditions checked (no test access):** all 52 sequences are in the bucket with the local per-sequence file counts (upload log), and the bucket mask directory has 54 objects, as locally. The test predictions (~8 GB) go to `/home`, which has 3.3 TB free.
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

## 11. End-to-end dry run of the test chain (2026-11-15, CPU, $0, no test access)
**Command:** `MODE=dry OUT=<scratch> FIG_DIR=<scratch> DRY_N=64 bash radar_ldm/scripts/run_final_test_cpu.sh`
- **Inputs:** the 64-frame validation subset (evaluate.py `--subset` rule), all frozen local checkpoints, and local SD2 weights.
- **Not covered:** Tiny-L (bucket-only, so it is skipped and reported as "not tested"), and the TPU path (MODE=vm). The VM path uses the same command lines plus the staging and sha steps of the earlier, proven session launchers.

**Run:**
- **Integrity:** freeze verify 37/37 files OK.
- **Evaluations:** 14 runs (7 model evaluations including SD2 on CPU, and 7 control runs), all EVAL_RC 0. Each checkpoint passed its sha check against the freeze.
- **Claim C:** 9 runs, all RC 0.
- **B0:** frozen detector 0.08 / 0.5 / az, RC 0.
- **Analysis:** F25T, F26T, F27T and F28T all built. Captions read "TEST SPLIT …"; the outputs use the T ids and never touched figures/.

**Checks:**
- **(a) Claim C default path:** validation, 128 frames, identical to the committed outputs (maximum difference 0).
- **(b) Evaluation without the latent cache** (the test path): matches the committed CPU validation outputs on the same frames to 4e-5. That is the difference between separate CPU runs; the cache is not used by the metrics.
- **(c) Claim C on the subset:** every metric column equals the committed full-run rows. Only `frame_index` (the position in the list) and the cleared `in_sel512` differ.
- **(d) F27T table:** its value equals the direct per-frame mean at the frozen τ.
- **(e) Tiny-L absent:** F28T reports A3 "not tested" instead of failing.

**Defects found and fixed by the dry run:**
1. Manifest paths assumed every output lies inside the repo. Fixed in `common._rel`; the committed manifests are unchanged.
2. The dry run used different frame subsets for different tools, which the strict frame-set checks rejected. Fixed with `claim_c_cpu.py --subset` (evaluate.py semantics, default off) and by filtering B0 to the evaluated frames in dry mode only. On test, every tool scores all test frames.

### 11.2 Mock rehearsal of the option-T session (2026-11-15, $0, no TPU, no test access)
**Set-up:** `ft_local.sh` / `ft_run.sh` / `run_final_test_vm.sh` (MODE=vm) unmodified, run against mocks in a scratch directory:
- a broker CLI shim (state file; per-zone 409 / provisioning failure / success; configurable quote);
- `ssh` / `scp` / `rsync` shims that map the VM to a scratch home and `/mnt/group` to a scratch bucket;
- a stub VM Python that records the command lines of `evaluate.py`, `stage_data.py` and `mem_monitor.py` and opens no dataset file;
- a scratch bucket with symlinks to the real frozen checkpoints and autoencoder, a placeholder Tiny-L file (so its sha does not match) and a small SD2 directory with its own `SHA256SUMS_ALL`;
- a mock `TEST_LOCK.json` that exists only in the scratch repo copy. The real repo has none; `write_test_lock.py` was run only to check its refusals (no `--approval`; uncommitted changes).

**Results (17 scenarios, all as specified):**

| Scenario | Outcome |
|---|---|
| Normal: zone 1 refuses (409), zone 2 succeeds | 409 record closed with ended_at; session in zone 2; lock, code checksums (50 files) and 6 checkpoint shas OK; Tiny-L placeholder → `CKPT_SHA_MISMATCH`, not evaluated, logged; 14 runs, each once; outputs in `results/final_test/` and the bucket copy (with lock, freeze, pip freeze); session stopped, ended_at recorded; CPU step started |
| No lock / lock with another freeze sha / lock not approved | abort before any request |
| `results/final_test/eval` already has outputs | abort before any request |
| Quote $7.50 | session closed at once, exit 2 |
| Both zones 409 | both records closed; exit 1; CPU step not started |
| Another reservation open | abort, the other session untouched |
| Zone 1 provisioning failure | closed, zone 2 used |
| SD2 sha mismatch on the VM / staging failure | VM abort before any evaluation; logs retrieved; failure logged; session stopped; CPU step not started |
| One evaluation crashes | `EVAL_RC=1` logged in failures.csv, not retried; the other 13 runs continue |
| 0.3 h session | every run `EVAL_SKIPPED reason=time` (logged); no partial runs |

**VM command lines recorded by the stub (match §1-4):**
- each model: `--split test --device xla --taus 0.5,0.7 --radar correct`, with `--configs regression` (Regression-S), `ddim1,ddim5` (Tiny-S / Tiny-L) or `single` (SD2);
- controls: deployed configuration only, `--radar zero,shuffle --subset 960`;
- staging: `--splits test --allow_test`.

**Not covered by any rehearsal:**
- real TPU execution of the test-split evaluations (the same evaluate.py code ran the validation numbers on TPU, with the latent cache);
- the real bucket and broker;
- the VM's `setup_tpu_vm.sh` and pip step (unchanged from `run_c3.sh`, which ran in production).
