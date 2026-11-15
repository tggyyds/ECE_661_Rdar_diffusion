"""Host-memory guard logic for train_ldm.py (pure Python, no torch; unit-tested on CPU in tests/test_mem_guard.py).

The guard sees one sample per *logged* training step: (step, MemAvailable GB, XLA compiles_total).

Guards common to every version (thresholds unchanged since Batch C/D):
  * floor   : HOST_MEMORY_LOW  if avail < 20 GB, every logged step from step 1 (checkpoint + stop)
  * decline : HOST_MEMORY_DECLINE if avail < baseline - 30 GB, once a baseline exists (checkpoint + stop)
  * (NaN/inf guard stays in train_ldm.py)

Baseline versions (--guard_version):
  v1     : baseline = avail at the first logged step >= start+1000 (original rule; default).
  v1-ema : (= --guard_baseline_after_ema, Batch E1R/E2) baseline set once at the first logged step >= target =
           max(start+1000, ema_start+200) whose last interval had no new compile and |d avail| <= 2 GB;
           GUARD_BASELINE_NOT_STABLE stop if that has not happened by target+1000.
           Defect (E1R/E2 logs): the EMA-start compile (step ~1001) keeps ~32 GB of host memory held until ~1500 and
           RAM is flat meanwhile, so the baseline is set at ~113-115 GB instead of the ~145 GB steady state.
  v2     : (opt-in, 2026-11-15)
           1. provisional baseline at the first logged step >= target at which the last V2_STABLE_INTERVALS (3)
              consecutive logged intervals were all stable (no new compile, |d avail| <= 2 GB); value = max avail
              over those 4 readings. The decline check is active from this step on.
           2. settling window of V2_SETTLE_STEPS (2000) steps after the provisional step: on a stable interval the
              baseline may RISE to min(avail_prev, avail_now) (a level held at two consecutive logged steps, so a
              single-reading spike is never adopted); intervals with a new compile never change it.
           3. at the end of the window the baseline is frozen (mem_baseline_final) and never changes again.
           The baseline never decreases. Not stable by target+1000 -> GUARD_BASELINE_NOT_STABLE (as v1-ema).
           Every increase of compiles_total between logged steps is reported as an `xla_compile` event.
"""
from __future__ import annotations

DECLINE_GB = 30.0             # relative-decline threshold (unchanged)
FLOOR_GB = 20.0               # absolute floor on MemAvailable (unchanged)
BASELINE_STABLE_GB = 2.0      # --guard_baseline_after_ema: max |delta avail| over the last log interval
BASELINE_MAX_WAIT_STEPS = 1000
BASELINE_WARMUP_STEPS = 1000  # start + 1000 (as the original rule)
BASELINE_EMA_DELAY = 200      # ema_start + 200 (= step 1200 for a fresh run)
V2_STABLE_INTERVALS = 3       # v2: consecutive stable logged intervals before the provisional baseline
V2_SETTLE_STEPS = 2000        # v2: raise-only window after the provisional baseline, then frozen

GUARD_VERSIONS = ("v1", "v1-ema", "v2")


def resolve_guard_version(guard_version, guard_baseline_after_ema):
    """--guard_version (None if not given) and the legacy alias flag -> 'v1' | 'v1-ema' | 'v2'."""
    if guard_baseline_after_ema:
        if guard_version not in (None, "v1-ema"):
            raise SystemExit(f"--guard_baseline_after_ema is an alias for --guard_version v1-ema; "
                             f"it conflicts with --guard_version {guard_version}")
        return "v1-ema"
    return guard_version or "v1"


def baseline_decision(step, start_step, ema_start, hist, after_ema):
    """Memory-guard baseline timing. hist: [(step, avail_GB, compiles_total), ...] of logged steps (last = current).
    Returns (action, info): action in {"wait", "set", "unstable"}. Original rule when after_ema is False."""
    if not after_ema:
        return ("set", {"rule": "start+1000", "target": start_step + 1000}) if step >= start_step + 1000 else ("wait", {})
    target = max(start_step + BASELINE_WARMUP_STEPS, ema_start + BASELINE_EMA_DELAY)
    if step < target:
        return "wait", {}
    info = {"rule": "after_ema", "target": target}
    if len(hist) >= 2:
        (s0, a0, c0), (s1, a1, c1) = hist[-2], hist[-1]
        info.update(prev_step=s0, compiles_prev=c0, compiles_now=c1, avail_prev=a0, avail_now=a1)
        if c1 == c0 and abs(a1 - a0) <= BASELINE_STABLE_GB:
            return "set", info
    if step >= target + BASELINE_MAX_WAIT_STEPS:
        return "unstable", info
    return "wait", info


def floor_stop(step, avail, procs=None):
    """The absolute floor (all versions, every logged step). Returns the HOST_MEMORY_LOW event or None."""
    if avail < FLOOR_GB:
        return {"step": step, "event": "HOST_MEMORY_LOW", "avail_GB": avail, "procs": procs}
    return None


class MemGuard:
    """Baseline + decline guard for one training process (one run segment).

    update() is called once per logged step, BEFORE the training record is logged (same place as the original
    decline check); it returns (events, stop): `events` are dicts to log, `stop` is None or the event dict of a
    stop (GUARD_BASELINE_NOT_STABLE or HOST_MEMORY_DECLINE) that the caller must log after checkpoint("latest").
    The floor is checked separately (floor_stop) after the record is logged, exactly as before.

    v1 / v1-ema reproduce the inline logic of train_ldm.py (used by the replay and the tests; train_ldm.py keeps
    its original inline code for those versions). raise_rule is a replay-only option: "held_pair" (v2 rule) or
    "max_nocompile" (raise to max(baseline, avail) on every interval without a new compile; the first draft).
    compiles=None means "unknown" and is treated as a new compile (replay of a stop record that has no counter).
    """

    def __init__(self, version, start_step, ema_start, raise_rule="held_pair"):
        if version not in GUARD_VERSIONS:
            raise ValueError(version)
        self.version, self.start, self.ema_start, self.raise_rule = version, start_step, ema_start, raise_rule
        self.target = (start_step + BASELINE_WARMUP_STEPS if version == "v1"
                       else max(start_step + BASELINE_WARMUP_STEPS, ema_start + BASELINE_EMA_DELAY))
        self.trace_from = start_step + BASELINE_WARMUP_STEPS - 100
        self.k, self.settle_steps = V2_STABLE_INTERVALS, V2_SETTLE_STEPS
        self.hist = []                    # [(step, avail, compiles)] of logged steps
        self.baseline = None
        self.state = "wait"               # v2: wait -> settling -> final; v1/v1-ema: wait -> set
        self.baseline_log = []            # [(step, value, kind)] kind in set|provisional|raise|final
        self.settle_until = None
        self._compiles_prev = (start_step, 0)  # the XLA compile counter starts at 0 in every process

    # --- helpers -------------------------------------------------------------------------------------------------
    @staticmethod
    def _stable(a, b):
        (_, a0, c0), (_, a1, c1) = a, b
        return c0 is not None and c1 is not None and c1 == c0 and abs(a1 - a0) <= BASELINE_STABLE_GB

    def _stable_run(self):
        """Number of consecutive stable intervals ending at the current logged step."""
        n = 0
        for i in range(len(self.hist) - 1, 0, -1):
            if not self._stable(self.hist[i - 1], self.hist[i]):
                break
            n += 1
        return n

    def _decline(self, step, avail, procs):
        if self.baseline is not None and avail < self.baseline - DECLINE_GB:
            ev = {"step": step, "event": "HOST_MEMORY_DECLINE", "baseline_GB": self.baseline, "avail_GB": avail,
                  "procs": procs}
            if self.version == "v2":
                ev.update(guard="v2", guard_state=self.state)
            return ev
        return None

    # --- main entry ------------------------------------------------------------------------------------------------
    def update(self, step, avail, compiles, rss_main=None, rss_workers=None, procs=None):
        self.hist.append((step, avail, compiles))
        if self.version == "v2":
            return self._update_v2(step, avail, compiles, rss_main, rss_workers, procs)
        return self._update_v1(step, avail, compiles, rss_main, rss_workers, procs)

    def _update_v1(self, step, avail, compiles, rss_main, rss_workers, procs):
        """Same decisions and events (order and fields) as the inline v1 / v1-ema code in train_ldm.py."""
        evs, after_ema = [], self.version == "v1-ema"
        if self.baseline is None:
            act, binfo = baseline_decision(step, self.start, self.ema_start, self.hist, after_ema)
            if after_ema and step >= self.trace_from:
                evs.append({"step": step, "event": "mem_init_trace", "decision": act, "avail_GB": avail,
                            "rss_main_GB": rss_main, "rss_workers_GB": rss_workers, "procs": procs,
                            "compiles_total": compiles, **binfo})
            if act == "set":
                self.baseline, self.state = avail, "set"
                self.baseline_log.append((step, avail, "set"))
                evs.append({"step": step, "event": "mem_baseline_set", "baseline_GB": avail, **binfo})
            elif act == "unstable":
                return evs, {"step": step, "event": "GUARD_BASELINE_NOT_STABLE", "avail_GB": avail, **binfo}
        return evs, self._decline(step, avail, procs)

    def _update_v2(self, step, avail, compiles, rss_main, rss_workers, procs):
        evs = []
        p_step, p_comp = self._compiles_prev
        new_compile = compiles is None or p_comp is None or compiles > p_comp
        if new_compile:
            evs.append({"step": step, "event": "xla_compile", "prev_step": p_step, "compiles_prev": p_comp,
                        "compiles_total": compiles,
                        "delta": None if compiles is None or p_comp is None else compiles - p_comp,
                        "avail_GB": avail, "avail_prev_GB": self.hist[-2][1] if len(self.hist) >= 2 else None,
                        "rss_main_GB": rss_main, "rss_workers_GB": rss_workers, "procs": procs,
                        "guard_state": self.state, "baseline_GB": self.baseline})
        self._compiles_prev = (step, compiles)
        base = {"target": self.target, "rule": "v2"}

        if self.state == "wait":
            act, n = "wait", self._stable_run()
            if step >= self.target and n >= self.k:
                act = "set"
            elif step >= self.target + BASELINE_MAX_WAIT_STEPS:
                act = "unstable"
            if step >= self.trace_from:
                evs.append({"step": step, "event": "mem_init_trace", "decision": act, "avail_GB": avail,
                            "rss_main_GB": rss_main, "rss_workers_GB": rss_workers, "procs": procs,
                            "compiles_total": compiles, "stable_intervals": n, **base})
            if act == "set":
                window = self.hist[-(self.k + 1):]
                self.baseline = max(a for _, a, _ in window)
                self.state, self.settle_until = "settling", step + self.settle_steps
                self.baseline_log.append((step, self.baseline, "provisional"))
                evs.append({"step": step, "event": "mem_baseline_provisional", "baseline_GB": self.baseline,
                            "window": [[s, a, c] for s, a, c in window], "settle_until": self.settle_until, **base})
            elif act == "unstable":
                return evs, {"step": step, "event": "GUARD_BASELINE_NOT_STABLE", "avail_GB": avail,
                             "stable_intervals": n, "need_intervals": self.k, **base}
        elif self.state == "settling":
            prev = self.hist[-2]
            if self.raise_rule == "held_pair":
                cand = min(prev[1], avail) if self._stable(prev, self.hist[-1]) else None
            else:  # "max_nocompile" (first draft, replay comparison only)
                cand = avail if not new_compile else None
            if cand is not None and cand > self.baseline:
                evs.append({"step": step, "event": "mem_baseline_raise", "old_GB": self.baseline, "new_GB": cand,
                            "prev_step": prev[0], "avail_prev_GB": prev[1], "avail_GB": avail,
                            "compiles_total": compiles, "settle_until": self.settle_until})
                self.baseline = cand
                self.baseline_log.append((step, cand, "raise"))
            if step >= self.settle_until:
                self.state = "final"
                prov = next(v for _, v, k in self.baseline_log if k == "provisional")
                self.baseline_log.append((step, self.baseline, "final"))
                evs.append({"step": step, "event": "mem_baseline_final", "baseline_GB": self.baseline,
                            "provisional_GB": prov, "raises": sum(k == "raise" for _, _, k in self.baseline_log),
                            "decline_threshold_GB": round(self.baseline - DECLINE_GB, 2)})
        # state "final": nothing changes, ever (a compile is reported above and ignored here)
        return evs, self._decline(step, avail, procs)
