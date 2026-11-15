"""Validation / test switch for the analysis scripts (FINAL_TEST_PROTOCOL.md §6-7).

Default: validation, and nothing changes; every validation figure is built exactly as before.
ECE661_SPLIT=test: the same statistics are applied to the one-time test outputs.
  - Inputs come from FINAL_TEST_DIR (default results/final_test).
  - Thresholds and samplers are FROZEN from review/FINAL_TEST_FREEZE.json and never re-selected; all test frames are scored.
  - Figure ids get a "T" suffix (F25 -> F25T), so validation data, figures, manifests and captions are never overwritten.
  - Captions are rewritten from "validation" to "test" wording; every phrase that is replaced must exist, so a
    caption that changed without updating its test wording fails loudly instead of mislabelling.
FIG_DIR=<dir> redirects figures/{data,out,manifests,captions} (used by the CPU dry run, so it never writes into the
committed figure folders).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import common

SPLIT = os.environ.get("ECE661_SPLIT", "validation")
if SPLIT not in ("validation", "test"):
    raise SystemExit(f"ECE661_SPLIT must be validation or test, not {SPLIT!r}")
TEST = SPLIT == "test"
RT = Path(os.environ.get("FINAL_TEST_DIR", common.ROOT / "results" / "final_test"))
FREEZE = common.ROOT / "review" / "FINAL_TEST_FREEZE.json"

if os.environ.get("FIG_DIR"):
    _d = Path(os.environ["FIG_DIR"])
    common.DATA, common.OUT, common.MAN, common.CAP = _d / "data", _d / "out", _d / "manifests", _d / "captions"
    for _p in (common.DATA, common.OUT, common.MAN, common.CAP):
        _p.mkdir(parents=True, exist_ok=True)


def fig_id(fid):
    return fid + "T" if TEST else fid


def data(name):
    """figures/data/<name>, with the F-number given the T suffix in test mode (F25_x.csv -> F25T_x.csv)."""
    if TEST and name[0] == "F" and "_" in name:
        head, tail = name.split("_", 1)
        name = f"{head}T_{tail}"
    return common.DATA / name


def frozen():
    return json.load(open(FREEZE))


def frozen_tau(model_key, cfg):
    """Frozen tau* for a model key of the freeze file (regs_s0 ... tinyl_s0, or 'sd2') and a sampler config."""
    f = frozen()
    if model_key == "sd2":
        return float(f["sd2_reference"]["tau_star"][cfg])
    m = next(x for x in f["models"] if x["key"] == model_key)
    return float(m["tau_star"][cfg])


def caption(cap, replacements):
    if not TEST:
        return cap
    for a, b in replacements:
        if a not in cap:
            raise RuntimeError(f"test caption: phrase {a!r} not found; update the test wording")
        cap = cap.replace(a, b)
    return "TEST SPLIT (one-time run; checkpoints, samplers and thresholds frozen on validation). " + cap
