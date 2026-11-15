"""Shared helpers: paths, export (PDF+SVG+PNG), manifest and caption writers, provenance hashing.

Contract for every figure script figures/scripts/FXX_<slug>.py:
  FIG = {"id", "slug", "title", "kind" (measured|calculated|simulated|conceptual), "status", "sources": [...]}
  build() -> writes figures/data/FXX_<slug>.<csv|json|npz> from saved experiment outputs (never from typed numbers)
  plot()  -> reads ONLY the data file(s), writes figures/out/FXX_<slug>.{pdf,svg,png}, manifest and caption
If a source is missing, build() raises MissingData; regenerate_all reports it as PENDING (no placeholder figure).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # ~/ece661
FIG = ROOT / "figures"
DATA, OUT, MAN, CAP = FIG / "data", FIG / "out", FIG / "manifests", FIG / "captions"


class MissingData(RuntimeError):
    """Raised when the experiment outputs a figure needs do not exist yet."""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise MissingData("missing source(s): " + ", ".join(missing))
    return [Path(p) for p in paths]


def git_sha():
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _rel(p):
    """Repo-relative path (unchanged for the committed figure folders); absolute for a redirected dry-run folder."""
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def export(fig, meta, data_files, caption, params=None):
    """Save PDF/SVG/PNG + manifest + caption for a finished matplotlib figure."""
    stem = f"{meta['id']}_{meta['slug']}"
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight")
    MAN.mkdir(parents=True, exist_ok=True)
    CAP.mkdir(parents=True, exist_ok=True)
    manifest = {
        "id": meta["id"], "title": meta["title"], "kind": meta["kind"], "status": meta.get("status", "final"),
        "sources": meta.get("sources", []),
        "data_files": {_rel(p): sha256(p) for p in data_files},
        "outputs": [_rel(OUT / f"{stem}.{e}") for e in ("pdf", "svg", "png")],
        "script": f"figures/scripts/{stem}.py", "plot_params": params or {},
        "git_sha": git_sha(), "created_utc": dt.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (MAN / f"{meta['id']}.json").write_text(json.dumps(manifest, indent=2))
    (CAP / f"{meta['id']}.md").write_text(f"**{meta['id']} — {meta['title']}** ({meta['kind']}). {caption}\n")
    return manifest
