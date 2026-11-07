# figures/ — reproducible, editable figures

Every figure = one script `scripts/FXX_<slug>.py` with:
- `FIG` metadata (id, title, kind: measured | calculated | simulated | conceptual, status, sources)
- `build()`: saved experiment outputs → `data/FXX_*.csv|json|npz` (never typed numbers)
- `plot()`: reads only `data/` → `out/FXX_*.{pdf,svg,png}` + `manifests/FXX.json` (data hashes, git sha, sources) + `captions/FXX.md`

Commands (from `~/ece661`):
```bash
python figures/regenerate_all.py            # restyle / re-plot everything from saved data (no training, no inference)
python figures/regenerate_all.py --build    # rebuild plotting data from saved results first
python figures/regenerate_all.py --only F06
```
Missing inputs → status PENDING (no placeholder figure). Results land in `figures/regen_report.json` and
`review/FIGURE_REGISTRY.csv`. Global style (fonts, colours per model, point-cloud camera): `style.py`.
