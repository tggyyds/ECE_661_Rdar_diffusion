"""Regenerate every figure from saved plotting data.

  python figures/regenerate_all.py            # plot only (styling changes; no training / inference)
  python figures/regenerate_all.py --build    # rebuild plotting data from saved experiment outputs first
  python figures/regenerate_all.py --only F08,F15

A figure whose data or sources are missing is reported PENDING; nothing is faked. Writes figures/regen_report.json
and updates review/FIGURE_REGISTRY.csv.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import style  # noqa: E402


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    style.apply()
    only = set(a.only.split(",")) if a.only else None
    report = []
    for script in sorted((HERE / "scripts").glob("F*.py")):
        fid = script.stem.split("_")[0]
        if only and fid not in only:
            continue
        mod = load(script)
        meta = mod.FIG
        row = {"id": fid, "title": meta["title"], "script": f"figures/scripts/{script.name}", "kind": meta["kind"]}
        try:
            if a.build:
                mod.build()
            man = mod.plot()
            missing = [o for o in man["outputs"] if not (common.ROOT / o).exists()]
            row.update(status=meta.get("status", "final") if not missing else "FAILED", outputs=man["outputs"],
                       data=list(man["data_files"]), sources=meta.get("sources", []),
                       validation="outputs present; data hashed in manifest" if not missing else f"missing {missing}")
        except common.MissingData as e:
            row.update(status="PENDING", outputs=[], data=[], sources=meta.get("sources", []), validation=str(e))
        except Exception as e:  # visible failure, never a placeholder
            row.update(status="FAILED", outputs=[], data=[], sources=meta.get("sources", []),
                       validation=repr(e) + " | " + traceback.format_exc()[-300:])
        report.append(row)
        print(f"{fid:5s} {row['status']:9s} {meta['title']}")
    if only and (HERE / "regen_report.json").exists():  # --only: merge, never drop figures that were not re-run
        prev = {r["id"]: r for r in json.loads((HERE / "regen_report.json").read_text())}
        prev.update({r["id"]: r for r in report})
        report = [prev[k] for k in sorted(prev)]
    (HERE / "regen_report.json").write_text(json.dumps(report, indent=2))
    reg = common.ROOT / "review" / "FIGURE_REGISTRY.csv"
    with open(reg, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["figure_id", "title", "kind", "status", "source_runs", "data_files", "plot_script",
                    "pdf", "svg", "png", "validation"])
        for r in report:
            outs = {o.rsplit(".", 1)[-1]: o for o in r["outputs"]}
            w.writerow([r["id"], r["title"], r["kind"], r["status"], ";".join(r["sources"]), ";".join(r["data"]),
                        r["script"], outs.get("pdf", ""), outs.get("svg", ""), outs.get("png", ""), r["validation"][:300]])


if __name__ == "__main__":
    main()
