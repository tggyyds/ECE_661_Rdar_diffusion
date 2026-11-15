"""One-pass analysis of the one-time final test (FINAL_TEST_PROTOCOL.md §5-7): F25T, F26T, F27T, F28T.

  python figures/run_final_test_analysis.py                     # real test outputs in results/final_test (needs TEST_LOCK.json)
  FINAL_TEST_DIR=<dir> FIG_DIR=<dir> python figures/run_final_test_analysis.py   # CPU dry run on validation-derived outputs

Same code as the validation figures (split_mode.py switches inputs, frozen thresholds and output names). Validation
figures, data and FIGURE_REGISTRY.csv are never touched; a report is written next to the test data.
"""
import importlib.util
import json
import os
import sys
import traceback
from pathlib import Path

os.environ["ECE661_SPLIT"] = "test"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import split_mode as SM  # noqa: E402
import style  # noqa: E402

DEFAULT_RT = common.ROOT / "results" / "final_test"
if SM.RT.resolve() == DEFAULT_RT.resolve() and not (common.ROOT / "TEST_LOCK.json").exists():
    raise SystemExit("results/final_test is analysed only after TEST_LOCK.json exists (approved test run)")
if SM.RT.resolve() != DEFAULT_RT.resolve() and not os.environ.get("FIG_DIR"):
    raise SystemExit("a non-default FINAL_TEST_DIR (dry run) needs FIG_DIR, so committed figure folders are not written")


def main():
    style.apply()
    report = []
    for fn in ("F25_claim_c_seeds_validation.py", "F26_claim_c_full_validation.py", "F27_final_validation_pareto.py",
               "F28_criterion_a.py"):
        spec = importlib.util.spec_from_file_location(fn[:3], HERE / "scripts" / fn)
        mod = importlib.util.module_from_spec(spec)
        row = {"script": fn}
        try:
            spec.loader.exec_module(mod)
            row["id"] = mod.FIG["id"]
            mod.build()
            man = mod.plot()
            row.update(status="ok", outputs=man["outputs"], data=list(man["data_files"]))
        except Exception as e:  # visible failure; later steps still run (each is independent of a failed figure's plot)
            row.update(status="FAILED", error=repr(e), trace=traceback.format_exc()[-600:])
        report.append(row)
        print(f"{row.get('id', fn):5s} {row['status']}", flush=True)
    out = common.DATA.parent / "final_test_analysis_report.json"
    out.write_text(json.dumps({"final_test_dir": str(SM.RT), "freeze": str(SM.FREEZE), "figures": report}, indent=2))
    print(f"report: {out}")
    sys.exit(0 if all(r["status"] == "ok" for r in report) else 1)


if __name__ == "__main__":
    main()
