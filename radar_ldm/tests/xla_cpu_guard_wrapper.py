"""CPU integration harness for the memory guard (not collected by pytest). Runs the REAL train_ldm.main() (XLA-CPU)
with only step constants shortened, so the EMA-start compile, the v2 provisional/raise/final sequence and a stop fit
in ~120 steps (~20 s per step on CPU). The training code itself is unmodified.

Env:
  TRAIN_DIR  scripts dir holding train_ldm.py (default: this repo; the pre-v2 HEAD copy for the old-vs-new check)
  SHORT=1    warm-up 5, EMA delay 40 (target = ema_start + 40), v2 settling window 40 steps
  LOG10=1    training-record cadence every 10 steps instead of 100 (train_ldm.LOG_EVERY; v2 code only)
  MEM        host_mem() override by training step: real (default) | const (140 GB) | held | leak
             held: 145 GB, then 113 GB from step 30 to 69 (memory held after the EMA compile at ~21), 145 GB from 70
             leak: as held, then -1.6 GB per step from step 100 (decline trip expected at the first logged step
                   below baseline - 30)
Usage: python xla_cpu_guard_wrapper.py <train_ldm.py args...>
"""
import os
import sys
from pathlib import Path

TRAIN_DIR = os.environ.get("TRAIN_DIR", str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, TRAIN_DIR)
import train_ldm as T  # noqa: E402

if os.environ.get("LOG10") == "1":
    T.LOG_EVERY = 10
if os.environ.get("SHORT") == "1":
    try:
        import mem_guard as MG
        MG.BASELINE_WARMUP_STEPS, MG.BASELINE_EMA_DELAY, MG.V2_SETTLE_STEPS = 5, 40, 40
    except ImportError:  # pre-v2 code: constants live in train_ldm
        T.BASELINE_WARMUP_STEPS, T.BASELINE_EMA_DELAY = 5, 40


def _step():
    f = sys._getframe(1)
    while f is not None:
        if f.f_code.co_name == "main" and "step" in f.f_locals:
            return f.f_locals["step"]
        f = f.f_back
    return 0


def _noise(s):
    return ((s * 37) % 11 - 5) / 20.0


def _profile(s, mode):
    if mode == "const":
        return 140.0
    a = 113.0 if 30 <= s < 70 else 145.0
    if mode == "leak" and s >= 100:
        a -= 1.6 * (s - 100)
    return round(a + _noise(s), 2)


MODE = os.environ.get("MEM", "real")
if MODE != "real":
    _orig = T.host_mem

    def fake_host_mem():
        _, n = _orig()
        return _profile(_step(), MODE), n
    T.host_mem = fake_host_mem

T.main()
