"""Replay real train_log.jsonl files through the memory guard versions v1, v1-ema and v2 (CPU, no torch).

Each log is split into process segments (fresh start or resume; the XLA compile counter restarts per process). The
guard sees exactly what the trainer saw at every logged step: (step, host_mem_avail_GB, compiles_total). A stop
event whose training record was never written (HOST_MEMORY_DECLINE is checked before the record is logged) is
replayed as a synthetic record with the event's avail_GB and an unknown compile counter (treated as a new compile).

Usage: python radar_ldm/scripts/replay_mem_guard.py [--out results/guard_v2_tests] [log ...]
Writes <out>/replay.csv (one row per segment x version) and prints a table. Columns: first = provisional (v2) or the
only (v1, v1-ema) baseline; final = frozen v2 baseline; rs = raises; wait = steps from the target to the first
baseline; minDecl = min over logged steps of avail - (baseline - 30) once a baseline exists (negative = trip);
minFloor = min avail - 20. actual = guard the run used (n/a: segment copied from an earlier batch, run_meta elsewhere).
"v2-draft" = the first-draft raise rule (raise to any no-compile reading), shown for comparison only.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mem_guard as MG  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOGS = [
    "results/batch_e1r/runs/j4_tinys_x0cos_s1/train_log.jsonl",
    "results/batch_e2/runs/j6_regs_s2/train_log.jsonl",
    "results/batch_e2/runs/j4_tinys_x0cos_s2/train_log.jsonl",
    "results/batch_e1r/runs/j6_regs_s1/train_log.jsonl",
    "results/batch_d2/runs/j6_regs_s0/train_log.jsonl",
    "results/batch_d2/runs/j8_tinyl_x0cos_s0/train_log.jsonl",
    "results/runs/j4_tinys_x0cos_s0/train_log.jsonl",
    "results/batch_d/runs/j6_regs_s0/train_log.jsonl",
    "results/batch_e1/runs/j6_regs_s1/train_log.jsonl",
]
STOPS = ("HOST_MEMORY_DECLINE", "HOST_MEMORY_LOW", "GUARD_BASELINE_NOT_STABLE", "NON_FINITE")
VERSIONS = [("v1", "held_pair"), ("v1-ema", "held_pair"), ("v2", "held_pair"), ("v2-draft", "max_nocompile")]


def run_meta(run_dir, start):
    p = run_dir / ("run_meta.json" if start == 0 else f"run_meta_resume{start}.json")
    return json.loads(p.read_text()).get("config", {}) if p.exists() else {}


def segments(log):
    run_dir = log.parent
    resumes = sorted(int(m.group(1)) for p in run_dir.glob("run_meta_resume*.json")
                     if (m := re.match(r"run_meta_resume(\d+)\.json", p.name)))
    segs, cur, last = [], None, -1
    for line in log.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        s = r.get("step")
        if "event" in r:
            if cur is not None:
                cur["events"].append(r)
                if r["event"] in STOPS:
                    cur["stop"] = r
                    if "avail_GB" in r and (not cur["mem"] or cur["mem"][-1]["step"] != s):
                        cur["mem"].append({"step": s, "avail": r["avail_GB"], "compiles": None, "synthetic": True})
            continue
        if "loss" not in r:  # validation / final records
            continue
        if cur is None or s <= last or any(last <= R < s for R in resumes):
            start = 0 if cur is None and s <= 1 else max([R for R in resumes if R < s], default=0)
            cur = {"start": start, "mem": [], "events": [], "stop": None, "first": s}
            segs.append(cur)
        last = s
        if "host_mem_avail_GB" in r:
            cur["mem"].append({"step": s, "avail": r["host_mem_avail_GB"], "compiles": r.get("compiles_total"),
                               "rss_main": r.get("rss_main_GB"), "rss_workers": r.get("rss_workers_GB"),
                               "procs": r.get("host_procs"), "synthetic": False})
    return segs


def replay(seg, version, raise_rule, ema_start):
    g = MG.MemGuard("v2" if version.startswith("v2") else version, seg["start"], ema_start, raise_rule=raise_rule)
    out = {"stop_event": "", "stop_step": "", "min_decline_margin_GB": None, "min_decline_margin_step": "",
           "min_floor_margin_GB": None, "min_floor_margin_step": "", "n_xla_compile_events": 0}
    for m in seg["mem"]:
        evs, stop = g.update(m["step"], m["avail"], m["compiles"], m.get("rss_main"), m.get("rss_workers"), m.get("procs"))
        out["n_xla_compile_events"] += sum(e["event"] == "xla_compile" for e in evs)
        if g.baseline is not None:
            dm = round(m["avail"] - (g.baseline - MG.DECLINE_GB), 2)
            if out["min_decline_margin_GB"] is None or dm < out["min_decline_margin_GB"]:
                out["min_decline_margin_GB"], out["min_decline_margin_step"] = dm, m["step"]
        fm = round(m["avail"] - MG.FLOOR_GB, 2)
        if out["min_floor_margin_GB"] is None or fm < out["min_floor_margin_GB"]:
            out["min_floor_margin_GB"], out["min_floor_margin_step"] = fm, m["step"]
        if stop is None:
            stop = MG.floor_stop(m["step"], m["avail"])
        if stop is not None:
            out["stop_event"], out["stop_step"] = stop["event"], stop["step"]
            break
    log_ = g.baseline_log
    first = log_[0] if log_ else None
    fin = next(((s, v) for s, v, k in log_ if k == "final"), None)
    out.update(
        baseline_first_step=first[0] if first else "", baseline_first_GB=first[1] if first else "",
        baseline_final_step=(fin[0] if fin else (first[0] if first and version in ("v1", "v1-ema") else "")),
        baseline_final_GB=(fin[1] if fin else (g.baseline if version in ("v1", "v1-ema") else "")),
        baseline_last_GB=g.baseline if g.baseline is not None else "", guard_state_at_end=g.state, target=g.target,
        wait_after_target=first[0] - g.target if first else "",
        n_raises=sum(k == "raise" for _, _, k in log_))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "guard_v2_tests"))
    ap.add_argument("logs", nargs="*")
    a = ap.parse_args()
    logs = [Path(p) for p in a.logs] or [ROOT / p for p in DEFAULT_LOGS]
    rows = []
    for log in logs:
        if not log.exists():
            print("missing:", log)
            continue
        name = str(log.parent.relative_to(ROOT / "results")) if ROOT / "results" in log.parents else str(log.parent)
        for i, seg in enumerate(segments(log)):
            cfg = run_meta(log.parent, seg["start"])
            ema_start = cfg.get("ema_start", 1000)
            actual_guard = "v1-ema" if cfg.get("guard_baseline_after_ema") else ("v1" if cfg else "n/a")
            act_set = next((e for e in seg["events"] if e["event"] == "mem_baseline_set"), None)
            base = {"run": name, "segment": i, "start_step": seg["start"], "first_logged": seg["first"],
                    "last_logged": seg["mem"][-1]["step"] if seg["mem"] else "", "n_mem_records": len(seg["mem"]),
                    "ema_start": ema_start, "actual_guard": actual_guard,
                    "actual_baseline_step": act_set["step"] if act_set else "",
                    "actual_baseline_GB": act_set["baseline_GB"] if act_set else "",
                    "actual_stop": f"{seg['stop']['event']}@{seg['stop']['step']}" if seg["stop"] else ""}
            if not seg["mem"]:
                rows.append({**base, "version": "-", "note": "no memory telemetry in this segment (older code)"})
                continue
            for v, rr in VERSIONS:
                res = replay(seg, v, rr, ema_start)
                note = ""
                if v == actual_guard and act_set and (res["baseline_first_step"], res["baseline_first_GB"]) != \
                        (act_set["step"], act_set["baseline_GB"]):
                    note = "REPLAY MISMATCH vs logged mem_baseline_set"
                elif v == actual_guard and act_set:
                    note = "replay == logged baseline"
                rows.append({**base, "version": v, **res, "note": note})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "replay.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    hdr = f"{'run':28s} {'seg':>3s} {'start':>6s} {'last':>6s} {'ver':8s} {'first(step,GB)':>16s} {'final(step,GB)':>16s} " \
          f"{'rs':>2s} {'wait':>4s} {'minDecl(step)':>15s} {'minFloor(step)':>15s} {'stop':>26s}  actual / note"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r["version"] == "-":
            print(f"{r['run']:28s} {r['segment']:>3} {r['start_step']:>6} {'':>6} {'-':8s} {r['note']}")
            continue
        fb = f"{r['baseline_first_step']},{r['baseline_first_GB']}" if r["baseline_first_step"] != "" else "-"
        fn = f"{r['baseline_final_step']},{r['baseline_final_GB']}" if r["baseline_final_step"] != "" else "-"
        md = f"{r['min_decline_margin_GB']}({r['min_decline_margin_step']})" if r["min_decline_margin_GB"] is not None else "-"
        mf = f"{r['min_floor_margin_GB']}({r['min_floor_margin_step']})"
        st = f"{r['stop_event']}@{r['stop_step']}" if r["stop_event"] else "none"
        print(f"{r['run']:28s} {r['segment']:>3} {r['start_step']:>6} {r['last_logged']:>6} {r['version']:8s} {fb:>16s} "
              f"{fn:>16s} {r['n_raises']:>2} {r['wait_after_target']:>4} {md:>15s} {mf:>15s} {st:>26s}  {r['actual_guard']} {r['actual_stop']} {r['note']}")
    print("wrote", out / "replay.csv")


if __name__ == "__main__":
    main()
