"""CPU unit tests for the host-memory guard (radar_ldm/scripts/mem_guard.py). No torch / torch_xla needed.

Run: python radar_ldm/tests/test_mem_guard.py      (or: python -m pytest -q radar_ldm/tests/test_mem_guard.py)

Synthetic traces use the trainer's logging cadence (steps 1, 10, 50, then every 100) and the shape of the real
E1R/E2 logs: ~145 GB steady state, EMA-start compile at step 1001 holding ~32 GB until ~1500, first validation
at 2500 adding ~24 compiles and leaving ~7 GB in use.
"""
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mem_guard as MG  # noqa: E402

STEADY = 145.0


def logged_steps(start, end):
    s = [x for x in (1, 10, 50) if start < x <= end]
    return s + list(range((start // 100 + 1) * 100, end + 1, 100))


def wiggle(step):
    """Deterministic +-0.5 GB noise, like the real logs."""
    return ((step * 37) % 11 - 5) / 10.0


def held_compile_trace(end=30000, start=0, held=113.0, release=1500, val=True):
    """[(step, avail, compiles)]: EMA compile at 1001 holding memory until `release`; validation at 2500."""
    tr = []
    for s in logged_steps(start, end):
        c = 10 if s == 1 else 12
        if s >= 1100:
            c = 13
        if val and s >= 2600:
            c = 37
        if s < 100:
            a = 93.4
        elif s < 1100 or s >= release:
            a = STEADY + wiggle(s)
        else:
            a = held + wiggle(s) * 0.4
        if val and s >= 2600:
            a -= 7.0
        tr.append((s, round(a, 2), c))
    return tr


def run(version, trace, start=0, ema_start=1000, raise_rule="held_pair"):
    """Feed a trace through MemGuard + floor in the trainer's order. Returns a result dict."""
    g = MG.MemGuard(version, start, ema_start, raise_rule=raise_rule)
    events, stop, bseq = [], None, []
    for s, a, c in trace:
        evs, st = g.update(s, a, c, 10.0, 31.0, 13)
        events += evs
        bseq.append(g.baseline)
        if st is None:
            st = MG.floor_stop(s, a, 13)  # logged after the training record, as in train_ldm.py
        if st is not None:
            stop = st
            break
    check_invariants(g, bseq)
    return {"guard": g, "events": events, "stop": stop, "bseq": bseq}


def check_invariants(g, bseq):
    vals = [b for b in bseq if b is not None]
    assert all(b2 >= b1 for b1, b2 in zip(vals, vals[1:])), "baseline decreased"
    kinds = [k for _, _, k in g.baseline_log]
    if g.version == "v2":
        assert kinds.count("provisional") <= 1 and kinds.count("final") <= 1
        if kinds:
            assert kinds[0] == "provisional" and set(kinds[1:-1]) <= {"raise"}
        if "final" in kinds:
            assert kinds[-1] == "final"
            fstep = g.baseline_log[-1][0]
            assert all(b == g.baseline for (s, _, _), b in zip(g.hist, bseq) if s >= fstep), "changed after freeze"
    else:
        assert kinds in ([], ["set"])
    # the baseline can only appear (from None) once
    seen = [b is not None for b in bseq]
    assert seen == sorted(seen)


def first(events, name):
    return next((e for e in events if e["event"] == name), None)


def first_below(trace, thr, after=0):
    return next(s for s, a, _ in trace if s > after and a < thr)


# --- tests ---------------------------------------------------------------------------------------------------------
def test_held_compile_pattern():
    tr = held_compile_trace()
    r2, re, r1 = run("v2", tr), run("v1-ema", tr), run("v1", tr)
    for r in (r2, re):
        assert r["stop"] is None
    # v1 (baseline 145 at 1000) false-trips on the held EMA compile at 1100, as the real Batch E1 Regression-S s1 did
    assert r1["stop"]["event"] == "HOST_MEMORY_DECLINE" and r1["stop"]["step"] == 1100
    assert run("v1", held_compile_trace(held=120.0))["stop"] is None  # (held drop < 30 GB: v1 does not trip)
    g = r2["guard"]
    prov = first(r2["events"], "mem_baseline_provisional")
    assert prov["step"] == 1400 and abs(prov["baseline_GB"] - 113) < 1  # 3 stable intervals 1100-1400 (held memory)
    rz = first(r2["events"], "mem_baseline_raise")
    assert rz["step"] == 1600 and rz["new_GB"] > 144  # first stable interval after the release (1500 -> 1600)
    fin = first(r2["events"], "mem_baseline_final")
    assert fin["step"] == 3400 and abs(fin["baseline_GB"] - STEADY) <= 0.6
    assert abs(g.baseline - STEADY) <= 0.6
    # v1-ema reproduces the defect: baseline ~113 at 1200 (32 GB less sensitive)
    st = first(re["events"], "mem_baseline_set")
    assert st["step"] == 1200 and abs(st["baseline_GB"] - 113) < 1
    assert g.baseline - re["guard"].baseline > 30
    # v1: start+1000
    assert first(r1["events"], "mem_baseline_set")["step"] == 1000
    # validation compile (2600) inside the settling window: logged, no raise on that interval
    comp = [e for e in r2["events"] if e["event"] == "xla_compile"]
    assert [e["step"] for e in comp] == [1, 10, 1100, 2600] and comp[-1]["delta"] == 24
    assert all(e["step"] != 2600 for e in r2["events"] if e["event"] == "mem_baseline_raise")


def test_leak_after_freeze():
    base = held_compile_trace(end=30000, val=False)
    tr = [(s, round(a - max(0, s - 5000) / 100.0, 2), c) for s, a, c in base]  # -1 GB / 100 steps from 5000
    r2, re = run("v2", tr), run("v1-ema", tr)
    b2, be = r2["guard"].baseline, re["guard"].baseline
    assert r2["stop"]["event"] == "HOST_MEMORY_DECLINE" and r2["guard"].state == "final"
    assert r2["stop"]["step"] == first_below(tr, b2 - 30, after=3400)
    assert re["stop"]["event"] == "HOST_MEMORY_DECLINE"
    assert re["stop"]["step"] == first_below(tr, be - 30, after=1200)
    lag = re["stop"]["step"] - r2["stop"]["step"]
    assert 3000 <= lag <= 3400, lag  # v1-ema trips ~32 GB (= ~3200 steps of this leak) later


def test_leak_inside_settling_window():
    base = held_compile_trace(end=30000, val=False)
    # -1.9 GB / 100 steps from 1500 (each interval still 'stable', <= 2 GB): trips before the window ends (3400)
    tr = [(s, round(a - 1.9 * max(0, s - 1500) / 100.0, 2) if s >= 1500 else a, c) for s, a, c in base]
    r2 = run("v2", tr)
    raises = [e for e in r2["events"] if e["event"] == "mem_baseline_raise"]
    assert len(raises) == 1 and raises[0]["step"] == 1600  # the level held at 1500/1600, then never again
    assert r2["guard"].baseline == raises[0]["new_GB"]
    assert r2["stop"]["event"] == "HOST_MEMORY_DECLINE" and r2["guard"].state == "settling"
    assert r2["stop"]["step"] == first_below(tr, raises[0]["new_GB"] - 30, after=1600)
    # leak that starts during the held phase (no release): never raised, trips vs the provisional baseline
    tr2 = [(s, round(a - max(0, s - 1400) / 100.0, 2), c) for s, a, c in held_compile_trace(release=10 ** 9, val=False)]
    r = run("v2", tr2)
    assert not [e for e in r["events"] if e["event"] == "mem_baseline_raise"]
    assert r["stop"]["event"] == "HOST_MEMORY_DECLINE"
    assert r["stop"]["step"] == first_below(tr2, r["guard"].baseline - 30, after=1400)
    # fast leak (> 2 GB per interval: every interval unstable) inside the window: no raise either
    tr3 = [(s, round(a - 3.0 * max(0, s - 1600) / 100.0, 2), c) for s, a, c in base]
    r = run("v2", tr3)
    assert [e["step"] for e in r["events"] if e["event"] == "mem_baseline_raise"] == [1600]
    assert r["stop"]["event"] == "HOST_MEMORY_DECLINE"


def test_floor_before_baseline_and_after_freeze():
    tr = [(s, 15.0 if s == 50 else a, c) for s, a, c in held_compile_trace()]
    for v in ("v1", "v1-ema", "v2"):
        r = run(v, tr)
        assert r["stop"]["event"] == "HOST_MEMORY_LOW" and r["stop"]["step"] == 50 and r["guard"].baseline is None
    # small host: steady 45 GB -> decline threshold ~15 GB; avail 19 GB after the freeze -> the floor stops it
    small = [(s, round(a - 100.0, 2), c) for s, a, c in held_compile_trace(held=113.0 + 0.0, val=False)]
    small = [(s, max(a, 21.0), c) for s, a, c in small]  # keep the warm-up above the floor
    small = [(s, 19.0 if s == 6000 else a, c) for s, a, c in small]
    r = run("v2", small)
    assert r["guard"].state == "final" and r["guard"].baseline - 30 < 19.0
    assert r["stop"]["event"] == "HOST_MEMORY_LOW" and r["stop"]["step"] == 6000


def test_never_stable():
    tr = [(s, STEADY + (3.0 if (s // 100) % 2 else -3.0), 12) for s in logged_steps(0, 5000)]
    for v in ("v1-ema", "v2"):
        r = run(v, tr)
        assert r["stop"]["event"] == "GUARD_BASELINE_NOT_STABLE" and r["stop"]["step"] == 2200
        assert r["guard"].baseline is None
    # isolated stable intervals (never 3 in a row): v1-ema sets, v2 does not
    pat = {0: 0.0, 1: 0.5, 2: 4.0}
    tr = [(s, STEADY + pat[(s // 100) % 3], 12) for s in logged_steps(0, 5000)]
    assert run("v1-ema", tr)["stop"] is None
    r = run("v2", tr)
    assert r["stop"]["event"] == "GUARD_BASELINE_NOT_STABLE" and r["stop"]["step"] == 2200
    # a compile at every logged step: never stable
    tr = [(s, STEADY, 12 + i) for i, s in enumerate(logged_steps(0, 5000))]
    assert run("v2", tr)["stop"]["event"] == "GUARD_BASELINE_NOT_STABLE"


def test_recovery_transient_dip_and_compile_after_freeze():
    tr = held_compile_trace()
    # transient 18 GB dip right after the first validation (on top of the 7 GB it retains), recovered next step
    dip = [(s, round(a - 18.0, 2) if s == 2600 else a, c) for s, a, c in tr]
    r = run("v2", dip)
    assert r["stop"] is None
    # a compile after the freeze (like the Batch D step-6212 compile), memory dips 5 GB and recovers
    tr2 = [(s, a - 5.0 if s == 6300 else a, 38 if s >= 6300 else c) for s, a, c in tr]
    r = run("v2", tr2)
    assert r["stop"] is None
    ev = [e for e in r["events"] if e["event"] == "xla_compile" and e["step"] == 6300]
    assert len(ev) == 1 and ev[0]["delta"] == 1 and ev[0]["guard_state"] == "final"
    assert ev[0]["baseline_GB"] == r["guard"].baseline  # unchanged by the compile
    # the same compile with the real Batch D spike (avail 109 GB): v2 still stops (true positive)
    tr3 = [(s, 109.1 if s == 6300 else a, 38 if s >= 6300 else c) for s, a, c in tr]
    r = run("v2", tr3)
    assert r["stop"]["event"] == "HOST_MEMORY_DECLINE" and r["stop"]["step"] == 6300
    assert run("v1-ema", tr3)["stop"] is None  # v1-ema (baseline ~113) would not have


def test_resumed_targets():
    for start, target in ((1100, 2100), (6300, 7300)):
        tr = [(s, STEADY + wiggle(s), 14) for s in logged_steps(start, start + 4000)]
        for v in ("v1", "v1-ema", "v2"):
            g = run(v, tr, start=start)["guard"]
            assert g.target == target
        assert run("v1", tr, start=start)["guard"].baseline_log[0][0] == target
        assert run("v1-ema", tr, start=start)["guard"].baseline_log[0][0] == target
        r = run("v2", tr, start=start)
        assert r["guard"].baseline_log[0][:1] == (target,) and r["guard"].baseline_log[0][2] == "provisional"
        assert first(r["events"], "mem_baseline_final")["step"] == target + 2000
        assert r["events"][0]["event"] == "xla_compile" and r["events"][0]["prev_step"] == start  # resume compile
    # ema_start dominates for a fresh run with a late EMA
    assert MG.MemGuard("v2", 0, 3000).target == 3200 and MG.MemGuard("v1", 0, 3000).target == 1000


def test_v1_default_is_start_plus_1000():
    tr = held_compile_trace(held=120.0)
    r = run("v1", tr)
    assert r["guard"].baseline_log == [(1000, tr[[s for s, _, _ in tr].index(1000)][1], "set")]
    assert [e["event"] for e in r["events"]] == ["mem_baseline_set"]  # no new events on the default path
    r = run("v1", [(s, STEADY, 12) for s in logged_steps(0, 999)])
    assert r["guard"].baseline is None


def test_baseline_decision_moved_verbatim():
    """mem_guard.baseline_decision and its constants are byte-identical (AST) to the pre-v2 train_ldm.py."""
    try:
        old = subprocess.run(["git", "-C", str(ROOT), "show", "f1256be:radar_ldm/scripts/train_ldm.py"],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        print("  (skip: git history not available)")
        return
    new = (ROOT / "scripts" / "mem_guard.py").read_text()

    def pick(src):
        t = ast.parse(src)
        f = next(n for n in t.body if isinstance(n, ast.FunctionDef) and n.name == "baseline_decision")
        c = {n.targets[0].id: ast.literal_eval(n.value) for n in t.body if isinstance(n, ast.Assign)
             and isinstance(n.targets[0], ast.Name) and n.targets[0].id.startswith("BASELINE_")}
        return ast.dump(f), c
    assert pick(old) == pick(new)
    # and the old inline guard block (v1 / v1-ema) is unchanged apart from the v2 branch around it
    cur = (ROOT / "scripts" / "train_ldm.py").read_text()
    for line in ('log({"step": step, "event": "mem_baseline_set", "baseline_GB": rec["host_mem_avail_GB"], **binfo})',
                 'log({"step": step, "event": "HOST_MEMORY_DECLINE", "baseline_GB": early["mem_baseline_GB"],',
                 'if rec["host_mem_avail_GB"] < 20:  # never get SIGKILLed again'):
        assert line in old and line in cur


def test_resolve_guard_version():
    assert MG.resolve_guard_version(None, False) == "v1"
    assert MG.resolve_guard_version(None, True) == "v1-ema"
    assert MG.resolve_guard_version("v1-ema", True) == "v1-ema"
    assert MG.resolve_guard_version("v2", False) == "v2"
    for v in ("v1", "v2"):
        try:
            MG.resolve_guard_version(v, True)
            raise AssertionError("conflict not detected")
        except SystemExit:
            pass


def test_cli_flags():
    """--guard_version / --guard_baseline_after_ema parsing in train_ldm.get_args (needs torch; skipped otherwise)."""
    try:
        import train_ldm as T
    except ImportError as e:
        print("  (skip: train_ldm not importable here:", e, ")")
        return
    base = ["train_ldm.py", "--data", "d", "--masks", "m", "--ae", "a", "--out", "o", "--device", "cpu",
            "--batch", "32", "--val_subset", "32"]
    argv0 = sys.argv
    try:
        for extra, want in (([], ("v1", False)), (["--guard_baseline_after_ema"], ("v1-ema", True)),
                            (["--guard_version", "v1-ema"], ("v1-ema", True)), (["--guard_version", "v2"], ("v2", False)),
                            (["--guard_version", "v1"], ("v1", False))):
            sys.argv = base + extra
            a = T.get_args()
            assert (a.guard_version, a.guard_baseline_after_ema) == want, (extra, a.guard_version)
        sys.argv = base + ["--guard_version", "v2", "--guard_baseline_after_ema"]
        try:
            T.get_args()
            raise AssertionError("conflict not detected")
        except SystemExit:
            pass
    finally:
        sys.argv = argv0
    assert T.LOG_EVERY == 100


def test_event_fields_and_counts():
    r = run("v2", held_compile_trace())
    names = [e["event"] for e in r["events"]]
    assert names.count("mem_baseline_provisional") == 1 and names.count("mem_baseline_final") == 1
    for e in r["events"]:
        if e["event"] == "xla_compile":
            assert {"step", "delta", "avail_GB", "rss_main_GB", "rss_workers_GB", "compiles_total"} <= set(e)
        if e["event"] == "mem_baseline_raise":
            assert e["new_GB"] > e["old_GB"]


def test_thresholds_unchanged():
    assert (MG.DECLINE_GB, MG.FLOOR_GB, MG.BASELINE_STABLE_GB, MG.BASELINE_MAX_WAIT_STEPS) == (30.0, 20.0, 2.0, 1000)
    assert (MG.V2_STABLE_INTERVALS, MG.V2_SETTLE_STEPS) == (3, 2000)


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, repr(e))
    print(f"{fails} failed")
    sys.exit(1 if fails else 0)
