"""Stage selected splits of the dataset + obsmask_v1 from the bucket mount to local disk (parallel, verified).

  python stage_data.py --src /mnt/group/datasets --dst ~/data --splits train,validation
The test split is refused unless --allow_test (only after TEST_LOCK). Prints a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DS = "coloradar_cascade_full_power_doppler_sync60ms"
MK = "coloradar_cascade_obsmask_v1"
META = ["manifest.json", "splits.json", "duplicate_radar_report.json", "pose_alignment_report.json", "sequence_report.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/mnt/group/datasets")
    ap.add_argument("--dst", default=str(Path.home() / "data"))
    ap.add_argument("--splits", default="train,validation")
    ap.add_argument("--threads", type=int, default=64)
    ap.add_argument("--allow_test", action="store_true")
    a = ap.parse_args()
    splits = a.splits.split(",")
    if "test" in splits and not a.allow_test:
        raise SystemExit("test split is locked until TEST_LOCK.json")
    src, dst = Path(a.src), Path(a.dst).expanduser()
    (dst / DS).mkdir(parents=True, exist_ok=True)
    (dst / MK).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for m in META:
        if (src / DS / m).exists():
            shutil.copyfile(src / DS / m, dst / DS / m)
    seqs = sorted({s for sp in splits for s in json.load(open(dst / DS / "splits.json"))["sequences"][sp]})
    man = json.load(open(dst / DS / "manifest.json"))
    expected = {s: sum(1 for e in man if e["sequence"] == s) for s in seqs}
    jobs = []
    for s in seqs:
        (dst / DS / s / "range_image_pairs").mkdir(parents=True, exist_ok=True)
        for f in (src / DS / s / "range_image_pairs").iterdir():
            jobs.append((f, dst / DS / s / "range_image_pairs" / f.name))
        if (src / DS / s / "radar_poses.npz").exists():
            jobs.append((src / DS / s / "radar_poses.npz", dst / DS / s / "radar_poses.npz"))
        jobs.append((src / MK / f"{s}.npz", dst / MK / f"{s}.npz"))
    for m in ("static_fov.npz", "obs_mask_manifest.json"):
        jobs.append((src / MK / m, dst / MK / m))

    def cp(job):
        s, d = job
        if d.exists() and d.stat().st_size == s.stat().st_size:
            return d.stat().st_size
        shutil.copyfile(s, d)
        return d.stat().st_size
    with ThreadPoolExecutor(a.threads) as ex:
        nbytes = sum(ex.map(cp, jobs))
    got = {s: len(list((dst / DS / s / "range_image_pairs").glob("*.npz"))) for s in seqs}
    bad = {s: (got[s], expected[s]) for s in seqs if got[s] != expected[s]}
    dt = time.time() - t0
    print(json.dumps({"splits": splits, "sequences": len(seqs), "files": len(jobs), "GB": nbytes / 1e9,
                      "seconds": round(dt, 1), "MBps": nbytes / 1e6 / dt, "count_mismatch": bad}))
    if bad:
        raise SystemExit(f"staging incomplete: {bad}")


if __name__ == "__main__":
    main()
