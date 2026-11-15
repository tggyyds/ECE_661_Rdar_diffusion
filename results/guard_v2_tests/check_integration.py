"""Check the XLA-CPU integration runs (run_integration.sh) and write integration_summary.json next to this file.

* H / L (v2): exit code, guard events in order, and an offline re-run of MemGuard (same shortened constants) on the
  training records each run logged -> must reproduce exactly the guard events the trainer logged.
* DN vs DO (default, no flag) and EN vs EO (--guard_baseline_after_ema): new code vs pre-v2 code (f1256be) with the
  same arguments -> same exit code, same (step, event) sequence, same training records apart from timing/RSS fields.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "radar_ldm" / "scripts"))
import mem_guard as MG  # noqa: E402

D = HERE / "integration"
GUARD_EVENTS = {"xla_compile", "mem_init_trace", "mem_baseline_provisional", "mem_baseline_raise", "mem_baseline_final",
                "mem_baseline_set", "HOST_MEMORY_DECLINE", "HOST_MEMORY_LOW", "GUARD_BASELINE_NOT_STABLE"}
VOLATILE = {"s_per_step", "elapsed_h", "rss_main_GB", "rss_workers_GB", "host_procs", "phases", "t", "val_seconds",
            "train_hours", "cache_counters", "host_mem_avail_GB"}


def load(name):
    p = D / name
    recs = [json.loads(l) for l in (p / "train_log.jsonl").read_text().splitlines()] if (p / "train_log.jsonl").exists() else []
    rc = (p / "rc.txt").read_text().strip() if (p / "rc.txt").exists() else "missing"
    listing = (p / "run_dir_listing.txt").read_text() if (p / "run_dir_listing.txt").exists() else ""
    return recs, rc, listing


def strip(r):
    return {k: (strip(v) if isinstance(v, dict) else v) for k, v in r.items() if k not in VOLATILE}


def offline(recs):
    MG.BASELINE_WARMUP_STEPS, MG.BASELINE_EMA_DELAY, MG.V2_SETTLE_STEPS = 5, 40, 40
    g = MG.MemGuard("v2", 0, 20)
    out = []
    for r in recs:
        if "loss" in r and "host_mem_avail_GB" in r:
            evs, stop = g.update(r["step"], r["host_mem_avail_GB"], r["compiles_total"], r["rss_main_GB"],
                                 r["rss_workers_GB"], r["host_procs"])
            out += evs + ([stop] if stop else [])
            if stop:
                break
    # a decline stop is checked before the step's training record is logged: feed that record from the stop event
    return out, g


def main():
    summ = {}
    for name in ("H", "L"):
        recs, rc, listing = load(name)
        logged = [r for r in recs if r.get("event") in GUARD_EVENTS]
        train = [r for r in recs if "loss" in r]
        stop = next((r for r in recs if r.get("event") in ("HOST_MEMORY_DECLINE", "GUARD_BASELINE_NOT_STABLE")), None)
        if stop is not None:  # the record of the stop step is not logged; rebuild its guard input from the events
            comp_ev = [r for r in recs if r.get("event") == "xla_compile" and r["step"] == stop["step"]]
            comp = comp_ev[-1]["compiles_total"] if comp_ev else [r for r in train if r["step"] < stop["step"]][-1]["compiles_total"]
            train.append({"step": stop["step"], "loss": 0, "host_mem_avail_GB": stop["avail_GB"], "compiles_total": comp,
                          "rss_main_GB": None, "rss_workers_GB": None, "host_procs": stop.get("procs")})
        off, g = offline(train)
        ign = {"rss_main_GB", "rss_workers_GB"}
        same = [{k: v for k, v in e.items() if k not in ign} for e in off] == \
               [{k: v for k, v in e.items() if k not in ign} for e in logged]
        summ[name] = {"rc": rc, "guard_events": [(e["step"], e["event"]) for e in logged if e["event"] != "mem_init_trace"],
                      "n_mem_init_trace": sum(e["event"] == "mem_init_trace" for e in logged),
                      "baseline_log": g.baseline_log, "offline_replay_identical": same,
                      "ckpt_latest_written": "ckpt_latest.pt" in listing,
                      "xla_compile": [{k: e[k] for k in ("step", "delta", "compiles_total", "avail_GB", "rss_main_GB",
                                                         "rss_workers_GB", "guard_state", "baseline_GB")}
                                      for e in logged if e["event"] == "xla_compile"],
                      "stop": stop}
    for new, old in (("DN", "DO"), ("EN", "EO")):
        rn, rcn, _ = load(new)
        ro, rco, _ = load(old)
        seq_n = [(r.get("step"), r["event"]) for r in rn if "event" in r]
        seq_o = [(r.get("step"), r["event"]) for r in ro if "event" in r]
        tn = [strip(r) for r in rn if "loss" in r]
        to = [strip(r) for r in ro if "loss" in r]
        gn = [strip(r) for r in rn if r.get("event") in GUARD_EVENTS]
        go = [strip(r) for r in ro if r.get("event") in GUARD_EVENTS]
        summ[f"{new}_vs_{old}"] = {"rc": [rcn, rco], "event_sequence_identical": seq_n == seq_o, "events_new": seq_n,
                                    "training_records_identical_excl_timing": tn == to, "n_training_records": [len(tn), len(to)],
                                    "guard_events_identical": gn == go, "guard_events_new": gn,
                                    "v2_events_in_new": [e for e in seq_n if e[1] in ("xla_compile", "mem_baseline_provisional",
                                                                                     "mem_baseline_raise", "mem_baseline_final")]}
    (HERE / "integration_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
