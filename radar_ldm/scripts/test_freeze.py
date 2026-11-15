"""Frozen final-test configuration: build the freeze manifest and verify it (CPU, no test access).

  python radar_ldm/scripts/test_freeze.py build    # writes review/FINAL_TEST_FREEZE.json (hashes computed from files)
  python radar_ldm/scripts/test_freeze.py verify   # re-hashes every local file; exit 1 on any mismatch

The manifest is NOT the test lock: evaluate.py unlocks the test split only when TEST_LOCK.json exists at the repo root,
and nothing here creates it. FINAL_TEST_PROTOCOL.md §7 describes how TEST_LOCK.json is written, after approval, from
this manifest. Nothing here reads test frames, labels, predictions or metrics: only checkpoint/code/metadata files are
hashed (splits.json is hashed as a file, its test list is not read).
Checkpoints that exist only in the group bucket (reachable only from a TPU VM) are recorded with the sha256 that the
training session logged when it kept the file ("KEPT ... <sha>"); `verify` reports them as bucket-only and the test
launcher must sha-verify them on the VM before use.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "review" / "FINAL_TEST_FREEZE.json"
DATA = Path("/home/yt250/datasets/zjufast/coloradar_cascade_full_power_doppler_sync60ms")
MASKS = Path("/home/yt250/datasets/zjufast/coloradar_cascade_obsmask_v1")
SD2_LOCAL = Path("/home/yt250/Lotus-range-aware-v2/outputs/radar2lidar_range_token_v3_15k/final")
TAU_GRID = [round(0.30 + 0.05 * i, 2) for i in range(9)]

# (key, label, run, local path or None, bucket path, sha256 source if bucket-only, mode, config(s), tau* source key)
MODELS = [
    ("regs_s0", "Regression-S seed 0", "j6_regs_s0", "results/ckpt_local/runs/j6_regs_s0/ckpt_final.pt",
     "runs/j6_regs_s0/ckpt_final.pt", None, "regression", ["regression"], ("F25", "0", "regs")),
    ("regs_s1", "Regression-S seed 1", "j6_regs_s1", "results/ckpt_local/runs/j6_regs_s1/ckpt_final.pt",
     "runs/j6_regs_s1/ckpt_final.pt", None, "regression", ["regression"], ("F25", "1", "regs")),
    ("regs_s2", "Regression-S seed 2", "j6_regs_s2", "results/ckpt_local/runs/j6_regs_s2/ckpt_final.pt",
     "runs/j6_regs_s2/ckpt_final.pt", None, "regression", ["regression"], ("F25", "2", "regs")),
    ("tinys_s0", "Tiny-S (x0, cosine) seed 0", "j4_tinys_x0cos_s0", "results/c3_cpu/inputs/ckpt_step30000.pt",
     "runs/j4_tinys_x0cos_s0/ckpt_step30000.pt", None, "diffusion", ["ddim1", "ddim5"], ("F25", "0", "tiny_ddim1")),
    ("tinys_s1", "Tiny-S (x0, cosine) seed 1", "j4_tinys_x0cos_s1", "results/ckpt_local/runs/j4_tinys_x0cos_s1/ckpt_final.pt",
     "runs/j4_tinys_x0cos_s1/ckpt_final.pt", None, "diffusion", ["ddim1", "ddim5"], ("F25", "1", "tiny_ddim1")),
    ("tinys_s2", "Tiny-S (x0, cosine) seed 2", "j4_tinys_x0cos_s2", "results/ckpt_local/runs/j4_tinys_x0cos_s2/ckpt_final.pt",
     "runs/j4_tinys_x0cos_s2/ckpt_final.pt", None, "diffusion", ["ddim1", "ddim5"], ("F25", "2", "tiny_ddim1")),
    ("tinyl_s0", "Tiny-L (x0, cosine) seed 0", "j8_tinyl_x0cos_s0", None, "runs/j8_tinyl_x0cos_s0/ckpt_final.pt",
     "results/batch_d2/session/bd.log: KEPT j8_tinyl_x0cos_s0 ckpt_final.pt <sha> (Batch D2 session, written when the file was kept in the bucket)",
     "diffusion", ["ddim1", "ddim5"], ("F24", None, "tinyl_ddim1")),
]
BUCKET_ONLY_SHA = {"tinyl_s0": "3a314b3cda6dc3d82ff1c233aa184f3874b755551a5ec0e24198c5781bcc9842"}
CODE = ["radar_ldm/scripts/evaluate.py", "radar_ldm/scripts/claim_c_cpu.py", "radar_ldm/scripts/b0_cfar.py",
        "radar_ldm/radar_ldm/data.py", "radar_ldm/radar_ldm/metrics.py", "radar_ldm/radar_ldm/diffusion.py",
        "radar_ldm/radar_ldm/models.py", "radar_ldm/radar_ldm/lidar_ae.py", "radar_ldm/radar_ldm/geometry.py",
        "radar_ldm/radar_ldm/obs_mask_io.py", "radar_ldm/radar_ldm/sd2_radar_large.py",
        "figures/scripts/F22_tinys_vs_sd2_validation.py", "figures/scripts/F25_claim_c_seeds_validation.py",
        "figures/scripts/F26_claim_c_full_validation.py", "figures/scripts/F27_final_validation_pareto.py",
        "figures/scripts/F28_criterion_a.py", "figures/split_mode.py", "figures/run_final_test_analysis.py",
        "radar_ldm/scripts/run_final_test_vm.sh", "radar_ldm/scripts/run_final_test_cpu.sh", "radar_ldm/scripts/ft_local.sh", "radar_ldm/scripts/ft_run.sh",
        "radar_ldm/scripts/write_test_lock.py",
        "review/CLAIM_C_PROTOCOL_ADDENDUM.md", "review/DATA_PROTOCOL.md", "review/REVISED_RESEARCH_PLAN.md"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def tau_star(src, seed, key):
    if src == "F25":
        return json.load(open(ROOT / "figures/data/F25_tau.json"))["tau"][seed][key]["tau_star"]
    return json.load(open(ROOT / "figures/data/F24_tau_star.json"))["tau_star"][key]


def build():
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    models = []
    for key, label, run, local, bucket, shasrc, mode, cfgs, (src, seed, tk) in MODELS:
        m = {"key": key, "label": label, "run": run, "mode": mode, "configs": cfgs, "bucket_path": bucket,
             "local_path": local, "weights": "EMA (ckpt['ema'], as in every validation evaluation)"}
        if local:
            m["sha256"] = sha(ROOT / local)
            m["sha256_source"] = "computed from the local copy (fetched and sha-verified against the bucket when kept)"
        else:
            m["sha256"] = BUCKET_ONLY_SHA[key]
            m["sha256_source"] = shasrc
        m["tau_star"] = {c: tau_star(src, seed, tk.replace("ddim1", c)) if mode == "diffusion" else tau_star(src, seed, tk)
                         for c in cfgs}
        models.append(m)
    sd2 = {"label": "SD2-Radar-Large (external reference, single step)", "local_dir": str(SD2_LOCAL),
           "bucket_dir": "sd2/final", "config": "single", "files": {}, "tau_star": {
               "single": json.load(open(ROOT / "figures/data/F24_tau_star.json"))["tau_star"]["sd2"]},
           "sha256sums_file": "results/sd2_radar_large/SHA256SUMS_ALL"}
    for line in open(ROOT / "results/sd2_radar_large/SHA256SUMS_ALL"):
        h, p = line.split()
        if p.startswith("./final/"):
            sd2["files"][p[len("./final/"):]] = h
    b0 = json.load(open(ROOT / "results/b0_cfar/summary.json"))
    freeze = {
        "status": "FROZEN for final test (validation-selected); NOT a test lock - TEST_LOCK.json does not exist",
        "frozen_at_git": head,
        "split": {"test_sequences": 8, "test_frames_before_duplicate_exclusion": 7882,
                  "splits_json_sha256": sha(DATA / "splits.json"),
                  "duplicate_report_sha256": sha(DATA / "duplicate_radar_report.json"),
                  "duplicate_rule": "duplicate radar blocks excluded inclusively (radar_ldm/radar_ldm/data.py), as for validation",
                  "data_dir": str(DATA), "mask_dir": str(MASKS)},
        "autoencoder": {"path": "results/runs/j2_ae_v1_s0/ae_v1_frozen.pt",
                        "sha256": sha(ROOT / "results/runs/j2_ae_v1_s0/ae_v1_frozen.pt")},
        "models": models, "sd2_reference": sd2,
        "b0": {"script": "radar_ldm/scripts/b0_cfar.py", "selected": b0.get("selected"), "detector": b0.get("detector"),
               "selection": "max mean OR-F on the 512 validation selection frames (B0_REPORT); no re-selection on test"},
        "sampler": {"deployed": "DDIM-1 (eta 0, trailing spacing: the single step is t = 999), EMA weights",
                    "secondary": "DDIM-5 (eta 0), reported, never used for selection",
                    "noise_seed": 1234, "noise": "one torch.Generator(seed 1234) per evaluation run, same draw order as "
                                                 "validation (evaluate.py)", "batch": 32},
        "threshold": {"grid": TAU_GRID, "rule": "per model/sampler/seed tau* = argmax mean OR-F@0.25 on the 512 validation "
                      "selection frames (ties -> closest to 0.5); frozen; tau 0.5 also reported; NEVER re-selected on test; "
                      "zero/shuffle controls use the same tau*", "note": "tau* = 0.70 for every model = upper edge of the "
                      "pre-registered grid; the grid is not extended (disclosed limitation)"},
        "controls": {"radar": ["zero", "shuffle"], "donor_seed": 0, "frames": "every 8th test frame (pre-registered subset, "
                     "REVISED_RESEARCH_PLAN §6.11)"},
        "claim_c": {"protocol": "review/CLAIM_C_PROTOCOL_ADDENDUM.md (frozen at 4ff4b46)", "script": "radar_ldm/scripts/claim_c_cpu.py",
                    "tiny": "--k 8 --steps 1 (uncertainty arm + boundary) and --k 1 --steps 5", "regression": "default"},
        "code_sha256": {c: sha(ROOT / c) for c in CODE},
    }
    OUT.write_text(json.dumps(freeze, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")


def verify():
    f = json.load(open(OUT))
    bad, bucket_only, ok = [], [], 0
    def chk(path, want, what):
        nonlocal ok
        p = Path(path) if Path(path).is_absolute() else ROOT / path
        if not p.exists():
            bad.append(f"MISSING {what}: {p}")
        elif sha(p) != want:
            bad.append(f"SHA MISMATCH {what}: {p}")
        else:
            ok += 1
    for m in f["models"]:
        if m["local_path"]:
            chk(m["local_path"], m["sha256"], m["key"])
        else:
            bucket_only.append(f"{m['key']}: bucket-only {m['bucket_path']} expected sha256 {m['sha256']} (verify on the VM)")
    chk(f["autoencoder"]["path"], f["autoencoder"]["sha256"], "autoencoder")
    for rel, h in f["sd2_reference"]["files"].items():
        chk(Path(f["sd2_reference"]["local_dir"]) / rel, h, f"sd2 {rel}")
    chk(DATA / "splits.json", f["split"]["splits_json_sha256"], "splits.json")
    chk(DATA / "duplicate_radar_report.json", f["split"]["duplicate_report_sha256"], "duplicate report")
    for c, h in f["code_sha256"].items():
        chk(c, h, f"code {c}")
    lock = ROOT / "TEST_LOCK.json"
    print(f"verified {ok} files; {len(bad)} problem(s); {len(bucket_only)} bucket-only; TEST_LOCK.json exists: {lock.exists()}")
    for b in bad + bucket_only:
        print("  " + b)
    return 1 if bad else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    sys.exit(build() if cmd == "build" else verify())
