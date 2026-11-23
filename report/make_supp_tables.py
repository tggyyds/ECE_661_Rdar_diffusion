"""Generate LaTeX tables for the supplementary material directly from the frozen data files (no number typed by hand).
  T_test_per_seed.tex    : figures/data/F27T_final_table.csv (one-time test, per model and seed, 95 % sequence CIs)
  T_claimc_per_seed.tex  : figures/data/F26T_tests.csv (Claim C tests per seed / pooled, incl. sensitivity and DDIM-5)
  T_pt_sampling.tex      : figures/data/PT01_sampling_budgets.csv (POST-TEST, validation only) if present
  T_criterion.tex        : proposal comparison table; test columns from frozen F27T_*, validation columns from PT01/PT03
Run: python report/make_supp_tables.py
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "figures/data"
OUT = ROOT / "report/supp_tables"
OUT.mkdir(exist_ok=True)


def f(x, n=3):
    return f"{float(x):.{n}f}".replace("-", "$-$")


def ci(r, k, n=3):
    return f"{f(r[k], n)} [{f(r[k + '_lo'], n)}, {f(r[k + '_hi'], n)}]"


def test_per_seed():
    rows = [r for r in csv.DictReader(open(D / "F27T_final_table.csv")) if r["tau"] == "" or abs(float(r["tau"]) - 0.7) < 1e-6]
    lines = [r"\begin{tabular}{llllll}", r"\toprule",
             r"Model & seed & OR-CD (m) & OR-F@0.25 & OR-HD95 (m) & Range MAE (m) \\", r"\midrule"]
    for r in rows:
        mae = ci(r, 'range_MAE_m') if r['range_MAE_m'] else '--'
        lines.append(f"{r['label']} & {r['seed']} & {ci(r, 'OR_CD')} & {ci(r, 'OR_F')} & {ci(r, 'OR_HD95')} & {mae} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "T_test_per_seed.tex").write_text("\n".join(lines) + "\n")
    lines = [r"\begin{tabular}{lllllll}", r"\toprule",
             r"Model & seed & OR-IoU & UPF & empty & Unm.\ CD (m) & Unm.\ F \\", r"\midrule"]
    for r in rows:
        oc = f(r["orig_CD"]) if r.get("orig_CD") else "--"
        of = f(r["orig_F"]) if r.get("orig_F") else "--"
        lines.append(f"{r['label']} & {r['seed']} & {f(r['OR_IoU'])} & {ci(r, 'UPF') if r['UPF'] else '--'} & {f(r['OR_failure']) if r['OR_failure'] else '--'} & {oc} & {of} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "T_test_per_seed_b.tex").write_text("\n".join(lines) + "\n")


def claimc():
    rows = list(csv.DictReader(open(D / "F26T_tests.csv")))
    name = {"OR_CD": "OR-CD", "OR_HD95": "OR-HD95", "BR_MAE_d0.5": r"BR-MAE $\delta$=0.5", "BR_MAE_d0.25": r"BR-MAE $\delta$=0.25",
            "BR_MAE_d1": r"BR-MAE $\delta$=1"}
    lines = [r"\begin{tabular}{lllll}", r"\toprule", r"Metric & Tiny-S sampler & scope & difference [95\,\% CI] (m) & $p$ \\", r"\midrule"]
    for r in rows:
        if r["metric"] in ("OR_CD", "OR_HD95") and r.get("rule") != "tau_star_from_val512:heldout":
            continue
        lines.append(f"{name[r['metric']]} & {'DDIM-1' if r['compared'] == 'tinys_ddim1' else 'DDIM-5'} & {r['scope']} & "
                     f"{f(r['diff'], 4)} [{f(r['lo'], 4)}, {f(r['hi'], 4)}] & {float(r['p_two_sided']):.4g} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "T_claimc_per_seed.tex").write_text("\n".join(lines) + "\n")


def pt_sampling():
    p = D / "PT01_sampling_budgets.csv"
    if not p.exists():
        (OUT / "T_pt_sampling.tex").write_text(r"\emph{(post-test sampling run not finished)}" + "\n")
        (OUT / "T_pt_sampling_meta.tex").write_text("\\newcommand{\\ptmeta}{run not finished}\n")
        return
    rows = list(csv.DictReader(open(p)))
    meta = json.load(open(D / "PT01_sampling_budgets.json"))
    scope = "pooled" if any(r["scope"] == "pooled" for r in rows) else "seed 0"
    lat = meta["latency_ms_TPU_batch1"]
    names = {"ddim1": "DDIM-1", "ddim2": "DDIM-2", "ddim5": "DDIM-5", "ddim10": "DDIM-10", "ddim50": "DDIM-50", "ddpm1000": "DDPM-1000"}
    lines = [r"\setlength{\tabcolsep}{3pt}\begin{tabular}{lllllll}", r"\toprule",
             r"Sampler & OR-CD (m) & $\Delta$OR-CD & OR-F & $\Delta$OR-F & MAE (m) & Lat.\textsuperscript{M} \\", r"\midrule"]
    for c in names:
        g = lambda m: [r for r in rows if r["config"] == c and r["metric"] == m and r["scope"] == scope and abs(float(r["tau"]) - 0.7) < 1e-6][0]  # noqa: E731
        cd, fs, mae = g("OR_CD"), g("OR_F"), g("range_MAE_m")
        dcd = "--" if c == "ddim1" else f"{f(cd['diff_vs_ddim1'], 4)} [{f(cd['diff_lo'], 4)}, {f(cd['diff_hi'], 4)}]"
        dfs = "--" if c == "ddim1" else f"{f(fs['diff_vs_ddim1'])} [{f(fs['diff_lo'])}, {f(fs['diff_hi'])}]"
        la = lat.get(c)
        lines.append(f"{names[c]} & {f(cd['mean'])} & {dcd} & {f(fs['mean'])} & {dfs} & {f(mae['mean'])} & "
                     f"{('%.1f ms' % la) if la else 'not measured'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "T_pt_sampling.tex").write_text("\n".join(lines) + "\n")
    (OUT / "T_pt_sampling_meta.tex").write_text(
        "\\newcommand{\\ptmeta}{" + f"{scope}, {meta['heldout_frames']} held-out validation frames, seeds {', '.join(map(str, meta['seeds']))}" + "}\n")


def pt_new():
    """T_pt_new.tex: eps-prediction and linear schedule vs frozen x0/cosine Tiny-S seed 1 (POST-TEST, validation only)."""
    p = D / "PT03_new_models.csv"
    if not p.exists():
        (OUT / "T_pt_new.tex").write_text(r"\emph{(not run)}" + "\n")
        return
    rows = list(csv.DictReader(open(p)))
    names = {"ddim1": "DDIM-1", "ddim2": "DDIM-2", "ddim5": "DDIM-5", "ddim10": "DDIM-10", "ddim50": "DDIM-50", "ddpm1000": "DDPM-1000"}
    mets = [("OR_CD", "OR-CD (m) $\\downarrow$", 3), ("OR_F", "OR-F $\\uparrow$", 3), ("range_MAE_m", "Range MAE (m) $\\downarrow$", 3)]
    lines = [r"\setlength{\tabcolsep}{3pt}\begin{tabular}{llllll}", r"\toprule",
             r"Sampler & $x_0$, cosine & $\epsilon$, cosine & $\Delta$ ($\epsilon - x_0$) & $x_0$, linear & $\Delta$ (linear $-$ cosine) \\"]
    for m, lab, n in mets:
        lines += [r"\midrule", r"\multicolumn{6}{l}{\textit{" + lab + r"}} \\"]
        for c, nm in names.items():
            g = {r["comparison"].split(" - ")[0]: r for r in rows if r["config"] == c and r["metric"] == m and r["comparison"].endswith("x0_cos (s1)")}
            e, li = g["eps_cos"], g["x0_lin"]
            lines.append(f"{nm} & {f(e['ref_mean'], n)} & {f(e['new_mean'], n)} & {f(e['diff'], n)} [{f(e['lo'], n)}, {f(e['hi'], n)}] & "
                         f"{f(li['new_mean'], n)} & {f(li['diff'], n)} [{f(li['lo'], n)}, {f(li['hi'], n)}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "T_pt_new.tex").write_text("\n".join(lines) + "\n")


def pt_tmp(tag="temporal", outname="T_pt_tmp.tex", model_label="temporal, aligned (1\\,395 steps)"):
    """T_pt_tmp.tex: temporal model (undertrained, 1 395 steps) - inference-input ablations (POST-TEST, validation only).
    T_pt_tmpi.tex (tag "temporal-input"): the input-space temporal model of the full run (PT-E)."""
    p = D / "PT03_new_models.csv"
    rows = [r for r in csv.DictReader(open(p))] if p.exists() else []
    rows = [r for r in rows if r["comparison"].startswith(f"{tag} aligned - ") and "tertile" not in r["comparison"]]
    if not rows:
        (OUT / outname).write_text(r"\emph{(not run)}" + "\n")
        return
    lab = {"temporal model, noalign input": "past frames not warped", "temporal model, single input": "past frames dropped",
           "single-frame Tiny-S s1 (frozen)": "single-frame Tiny-S s1 (frozen, 30k)"}
    lines = [r"\setlength{\tabcolsep}{3pt}\begin{tabular}{llllll}", r"\toprule",
             r"Sampler & Reference & Ref.\ OR-CD & $\Delta$OR-CD (aligned $-$ ref.) & Ref.\ OR-F & $\Delta$OR-F \\", r"\midrule"]
    for c, nm in (("ddim1", "DDIM-1"), ("ddim5", "DDIM-5")):
        al = None
        for other in ("temporal model, noalign input", "temporal model, single input", "single-frame Tiny-S s1 (frozen)"):
            g = {r["metric"]: r for r in rows if r["config"] == c and r["comparison"] == f"{tag} aligned - {other}"}
            cd, fs = g["OR_CD"], g["OR_F"]
            al = (cd["new_mean"], fs["new_mean"])
            lines.append(f"{nm} & {lab[other]} & {f(cd['ref_mean'])} & {f(cd['diff'])} [{f(cd['lo'])}, {f(cd['hi'])}] & "
                         f"{f(fs['ref_mean'])} & {f(fs['diff'])} [{f(fs['lo'])}, {f(fs['hi'])}] \\\\")
        lines.append(f"{nm} & \\textit{{{model_label}}} & {f(al[0])} & -- & {f(al[1])} & -- \\\\")
        if c == "ddim1":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / outname).write_text("\n".join(lines) + "\n")


def criterion_table():
    """T_criterion.tex: the proposal's comparison of sampler budgets, parameterisations and schedules, assembled from
    existing files only. Test columns: the frozen one-time test (F27T_*; DDIM-1/5 of x0/cosine only). Validation columns:
    POST-TEST runs on the 4 664 held-out validation frames (PT01, PT03). No new test access; nothing recomputed."""
    if not (D / "PT01_sampling_budgets.csv").exists() or not (D / "PT03_new_models.csv").exists():
        (OUT / "T_criterion.tex").write_text(r"\emph{(post-test runs missing)}" + "\n")
        return
    T = {r["model"]: r for r in csv.DictReader(open(D / "F27T_across_seeds.csv"))}
    TS = {(r["model"], r["seed"]): r for r in csv.DictReader(open(D / "F27T_final_table.csv")) if r["tau"] and float(r["tau"]) == 0.7}
    V = list(csv.DictReader(open(D / "PT01_sampling_budgets.csv")))
    N = list(csv.DictReader(open(D / "PT03_new_models.csv")))
    names = {"ddim1": "DDIM-1", "ddim2": "DDIM-2", "ddim5": "DDIM-5", "ddim10": "DDIM-10", "ddim50": "DDIM-50", "ddpm1000": "DDPM-1000"}
    na = r"\textemdash"

    def vpool(c, m):
        return [r for r in V if r["config"] == c and r["metric"] == m and r["scope"] == "pooled" and float(r["tau"]) == 0.7][0]["mean"]

    def tpool(c, m):
        r = T.get(f"tiny_{c}")
        return f"{f(r[m + '_mean'])} [{f(r[m + '_min'])}, {f(r[m + '_max'])}]" if r else na

    lines = [r"\setlength{\tabcolsep}{4pt}\begin{tabular}{lllll}", r"\toprule",
             r" & \multicolumn{2}{l}{Test (frozen one-time run, 7\,368 frames)} & \multicolumn{2}{l}{Validation (post-test, 4\,664 frames)} \\",
             r"Configuration & OR-CD (m) $\downarrow$ & OR-F $\uparrow$ & OR-CD (m) $\downarrow$ & OR-F $\uparrow$ \\", r"\midrule",
             r"\multicolumn{5}{l}{\textit{Sampler budget: Tiny-S, $x_0$, cosine; mean over seeds 0--2 (test: [min, max] over seeds)}} \\"]
    for c, nm in names.items():
        lines.append(f"{nm} & {tpool(c, 'OR_CD')} & {tpool(c, 'OR_F')} & {f(vpool(c, 'OR_CD'))} & {f(vpool(c, 'OR_F'))} \\\\")
    lines += [r"\midrule", r"\multicolumn{5}{l}{\textit{Parameterisation and noise schedule: Tiny-S, training seed 1}} \\"]
    for key, lab in (("ref", r"$x_0$, cosine (frozen)"), ("eps_cos", r"$\epsilon$, cosine"), ("x0_lin", r"$x_0$, linear")):
        for c in ("ddim1", "ddim5", "ddpm1000"):
            src = "eps_cos" if key == "ref" else key
            g = {m: [r for r in N if r["config"] == c and r["metric"] == m and r["comparison"] == f"{src} - x0_cos (s1)"][0] for m in ("OR_CD", "OR_F")}
            v = {m: g[m]["ref_mean" if key == "ref" else "new_mean"] for m in g}
            t = TS.get((f"tiny_{c}", "1")) if key == "ref" else None
            tc, tf = (f(t["OR_CD"]), f(t["OR_F"])) if t else (na, na)
            lines.append(f"{lab}, {names[c]} & {tc} & {tf} & {f(v['OR_CD'])} & {f(v['OR_F'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "T_criterion.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    test_per_seed()
    claimc()
    pt_sampling()
    pt_new()
    criterion_table()
    pt_tmp()
    _m = json.load(open(D / "PT03_new_models.json")) if (D / "PT03_new_models.json").exists() else {}
    _st = (_m.get("train:pt_tinys_tmp3i_full_s1") or {}).get("step")
    _n = f"{_st:,}".replace(",", "\\,") if _st else None
    pt_tmp("temporal-input", "T_pt_tmpi.tex", f"temporal, input-aligned ({_n} steps)" if _n else "temporal, input-aligned")
    print(sorted(p.name for p in OUT.iterdir()))
