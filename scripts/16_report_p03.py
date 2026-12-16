"""Pilot 03 report (login node): paired tables per split, mask sweep, learning curves, decoder diagnostic,
resource ledger and run manifest.

    python -I scripts/16_report_p03.py

Reads results/03_fixed_pc_targets/{metrics,runs,decision,diagnostic,checks,gpu_ledger.*}; writes summary.md,
run_manifest.json, seed_metrics_<split>.csv, learning_curves_val.csv and figures/. Validation and test are
reported separately; test sections appear only after the locked test stage.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eo_pca_mae.config import load_config, provenance, read_json, results_path, write_json  # noqa: E402

CONFIG = "configs/pilot03.yaml"
# dataviz reference palette, categorical slots 1-6 in fixed order (identity follows the arm, never its rank)
COLORS = {"A": "#257de0", "D1": "#f47230", "D2": "#00b894", "D3": "#f2a600", "D4": "#ee7fac", "D5": "#008a17"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def fmt(x, nd=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def md(df: pd.DataFrame, index: bool = True, nd: int = 2) -> str:
    """Markdown table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return "" if not np.isfinite(x) else f"{x:.{nd}f}"
        return str(x)
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    return "\n".join([head, sep] + ["| " + " | ".join(cell(x) for x in row) + " |" for row in d.itertuples(index=False)])


def style(ax, xl, yl):
    ax.set_xlabel(xl, color=TEXT)
    ax.set_ylabel(yl, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def seed_metrics(df: pd.DataFrame, epoch: int) -> pd.DataFrame:
    d = df[df["epoch"] == epoch].copy()
    d["budget"] = d["budget"].astype(str)
    full = d[d["budget"] == "full"].set_index(["arm", "seed"])[["macro_f1", "accuracy"]]
    few = d[d["budget"] != "full"].groupby(["arm", "seed", "budget"])["macro_f1"].mean().unstack("budget")
    few.columns = [f"f1_{c}shot" for c in few.columns]
    return full.join(few).reset_index()


def split_table(sm: pd.DataFrame, arms: list[str], seeds: list[int], times: dict, name: str) -> list[str]:
    a = sm[sm["arm"] == "A"].set_index("seed")
    out = [f"| Arm | Mean F1 (%) | Δ42 | Δ43 | Δ44 | Mean Δ ± SD | 10-shot F1 | 100-shot F1 | Mean train seconds |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        r = sm[sm["arm"] == arm].set_index("seed")
        label = {"A": "A", "D2": "D2 · Primary"}.get(arm, arm)
        if r.empty:
            out.append(f"| {label} | unrun | unrun | unrun | unrun | unrun | unrun | unrun | unrun |")
            continue
        ds = {s: (r.loc[s, "macro_f1"] - a.loc[s, "macro_f1"]) if s in r.index and s in a.index else None
              for s in seeds}
        vals = [v for v in ds.values() if v is not None]
        t = np.mean([times[(arm, s)] for s in r.index if (arm, s) in times]) if times else float("nan")
        if arm == "A":
            dcols = "— | — | — | —"
        else:
            sd = np.std(vals, ddof=1) if len(vals) > 1 else float("nan")
            dcols = " | ".join(fmt(ds[s], sign=True) if ds[s] is not None else "unrun" for s in seeds) + \
                    f" | {fmt(np.mean(vals), sign=True)} ± {fmt(sd)}"
        out.append(f"| {label} | {fmt(r['macro_f1'].mean())} | {dcols} | {fmt(r['f1_10shot'].mean())} | "
                   f"{fmt(r['f1_100shot'].mean())} | {fmt(t, 1)} |")
    abs_a = ", ".join(f"s{s} {fmt(a.loc[s, 'macro_f1'])}" for s in seeds if s in a.index)
    out.append("")
    out.append(f"Baseline A absolute all-label macro-F1 ({name}, epoch 100): {abs_a}. Accuracy: "
               + ", ".join(f"s{s} {fmt(a.loc[s, 'accuracy'])}" for s in seeds if s in a.index) + ".")
    return out


def curves_figure(val: pd.DataFrame, arms: list[str], path) -> pd.DataFrame:
    d = val[val["budget"].astype(str) == "full"]
    lc = d.groupby(["arm", "epoch"]).agg(macro_f1=("macro_f1", "mean"), sd=("macro_f1", "std"),
                                         train_time_s=("train_time_s", "mean"), n=("seed", "nunique")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    for ax, x, xl in ((axes[0], "epoch", "Pretraining epoch"), (axes[1], "train_time_s", "Measured training time (s)")):
        for arm in arms:
            c = lc[lc["arm"] == arm]
            if c.empty:
                continue
            for s, g in d[d["arm"] == arm].groupby("seed"):
                ax.plot(g.sort_values("epoch")[x], g.sort_values("epoch")["macro_f1"], color=COLORS[arm],
                        linewidth=1, alpha=0.3)
            lw = 2.6 if arm in ("A", "D2") else 1.6
            ax.plot(c[x], c["macro_f1"], color=COLORS[arm], linewidth=lw, marker="o", markersize=4,
                    label=f"{arm} (mean of {int(c['n'].max())} seeds)")
        style(ax, xl, "Validation all-label macro-F1 (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Pilot 03: frozen linear probe on validation (thin lines = single seeds)", color=TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return lc


def main() -> int:
    cfg = load_config(CONFIG)
    R = cfg["paths"]["results"]
    arms, seeds = list(cfg["arms"]), cfg["train"]["seeds"]
    E = cfg["decision"]["epoch"]
    metas = {p.parent.name: read_json(p) for p in sorted((R / "runs").glob("*/run_meta.json"))}
    metas = {k: v for k, v in metas.items() if v.get("complete")}
    times = {(m["arm"], m["seed"]): m["train_time_s"] for m in metas.values()}
    L: list[str] = ["# Pilot 03 summary: fixed spectral PCs removed from the MAE target", "",
                    "Written by a Claude agent (Claude Code), generated by `scripts/16_report_p03.py`. "
                    "All F1 values are macro-F1 in %, differences in percentage points (pp), epoch 100 unless noted.", ""]
    vpath, tpath = R / "decision" / "validation_verdict.json", R / "decision" / "test_check.json"
    v = read_json(vpath) if vpath.exists() else None
    t = read_json(tpath) if tpath.exists() else None
    if v:
        p = v["primary"]
        L += ["## Primary result: D2 − A (validation)", "",
              "| Seed | " + " | ".join(str(s) for s in seeds) + " | Mean ± SD | Verdict |",
              "|---|" + "---:|" * len(seeds) + "---:|---|",
              "| D2 − A | " + " | ".join(fmt(p["by_seed"].get(str(s), p["by_seed"].get(s)), sign=True) for s in seeds)
              + f" | {fmt(p['mean'], sign=True)} ± {fmt(p['sd'])} | **{v['verdict']}** |", "",
              f"Validity: {v['validity']}. Verdict saved {v['provenance']['time_utc']} "
              f"(config sha256 `{v['config_sha256'][:16]}`, rules sha256 `{v['decision_rules_sha256'][:16]}`).", ""]
        if t:
            tp = t["primary"]
            L += [f"Geographic check (test): D2 − A " + ", ".join(f"s{s} {fmt(x, sign=True)}" for s, x in tp["by_seed"].items())
                  + f"; mean {fmt(tp['mean'], sign=True)} ± {fmt(tp['sd'])}. **Final verdict: {t['final_verdict']}** "
                  f"({tp['reason']}).", ""]
        cands = [a for a, c in v["exploratory_candidates"].items() if c]
        L += [f"Exploratory candidates for replication (mean ≥ 1.0 pp and all seeds positive): "
              f"{', '.join(cands) if cands else 'none'}.", ""]
    for split in ("val", "test"):
        f = results_path(cfg, "metrics", f"probe_{split}.csv")
        if not f.exists():
            L += [f"## {split}: not yet available", ""]
            continue
        df = pd.read_csv(f)
        sm = seed_metrics(df, E)
        sm.to_csv(results_path(cfg, f"seed_metrics_{split}.csv"), index=False)
        L += [f"## {'Validation' if split == 'val' else 'Test'} (epoch 100, paired against A)", ""]
        L += split_table(sm, arms, seeds, times, split)
        d53 = [sm[(sm.arm == "D5") & (sm.seed == s)]["macro_f1"].sum() - sm[(sm.arm == "D3") & (sm.seed == s)]["macro_f1"].sum()
               for s in seeds if ((sm.arm == "D5") & (sm.seed == s)).any() and ((sm.arm == "D3") & (sm.seed == s)).any()]
        L += ["", f"D5 − D3 (exploratory, PC9–10 removed in addition): "
              + (", ".join(fmt(x, sign=True) for x in d53) + f"; mean {fmt(np.mean(d53), sign=True)}" if d53 else "unrun"), ""]
        pc = pd.read_csv(results_path(cfg, "metrics", f"per_class_{split}.csv"))
        pc = pc[pc["epoch"] == E].groupby(["class", "arm"])["f1"].mean().unstack("arm")
        L += [f"Per-class F1 ({split}, mean over seeds):", "", md(pc), ""]
        cm = pd.read_csv(results_path(cfg, "metrics", f"confusion_{split}.csv"))
        cm[cm["epoch"] == E].to_csv(results_path(cfg, f"confusion_e100_{split}.csv"), index=False)
        if split == "val":
            lc = curves_figure(df, arms, results_path(cfg, "figures", "curves_val.png"))
            lc.to_csv(results_path(cfg, "learning_curves_val.csv"), index=False)
            piv = lc.pivot_table(index="arm", columns="epoch", values="macro_f1")
            L += ["Learning curve (validation all-label macro-F1, mean over seeds):", "", md(piv), "",
                  "![curves](figures/curves_val.png)", ""]
    if v:
        r = v["reproducibility_vs_pilot02"]
        L += ["## Fresh A vs pilot 02 A (reproducibility)", "",
              f"Max |difference| in validation all-label macro-F1 over epochs 0/10/25/50/100: "
              f"{fmt(r['max_abs_full_diff_pp'], 3)} pp; flagged at epoch 100: {len(r['flagged'])}. "
              f"Embeddings bit-identical to pilot 02: "
              + ", ".join(f"{n} {all(x.values())}" for n, x in r["embeddings_bit_identical_to_pilot02"].items()) + ".", ""]
    dpath = R / "diagnostic" / "decoder_diagnostic.json"
    if dpath.exists():
        dj = read_json(dpath)
        pp = pd.read_csv(R / "diagnostic" / "per_pc.csv")
        r2 = pp[pp["retained"]].groupby(["arm", "pc"])["r2"].mean().unstack("pc")
        rm = pp[~pp["retained"]].groupby(["arm", "pc"])["removed_pred_energy_ratio"].mean().unstack("pc")
        L += ["## What did the decoder learn? (validation, epoch 100, mask seed 303)", "",
              "R² of hidden-pixel PC scores, retained PCs only (mean over seeds; compare only PCs retained by both arms):", "",
              md(r2, nd=3), "",
              "Removed PCs: predicted energy / original energy, Σẑ² / Σz² (mean over seeds):", "", md(rm, nd=4), ""]
        a_runs = [x for x in dj["per_run"].values() if x["arm"] == "A"]
        if a_runs:
            L += [f"Fraction of A's squared reconstruction error lying in PC4–10: "
                  + ", ".join(f"s{x['seed']} {100 * x['original_error_fraction_in_pc4_10']:.1f}%" for x in a_runs)
                  + f" (those PCs hold {100 * a_runs[0]['target_variance_fraction_in_pc4_10']:.2f}% of the hidden-pixel variance).", ""]
        loss = pd.DataFrame(dj["per_run"].values()).groupby("arm")["val_normalized_loss_own_target"].mean()
        L += ["Normalized validation loss against each arm's own target (mean over seeds): "
              + ", ".join(f"{a} {x:.3f}" for a, x in loss.items()) + ".", ""]
    led = R / "gpu_ledger.json"
    if led.exists():
        lj = read_json(led)
        rs = pd.DataFrame([{"run": n, "train_s": m["train_time_s"], "peak_gib": m["peak_allocated_gib"],
                            "img_per_s": m["images_per_s_mean"], "extract_s": m["extract_seconds"]}
                           for n, m in metas.items()])
        L += ["## Resources", "", f"GPU-hours used {lj['gpu_hours_used']:.3f} of {lj['gpu_hours_budget']} "
              f"({lj['n_gpu_jobs']} GPU jobs; SLURM allocation time, failed jobs included; queue time excluded).", ""]
        if not rs.empty:
            L += [md(rs, index=False), ""]
        gl = pd.read_csv(R / "gpu_ledger.csv")
        L += [md(gl[["job_id", "name", "partition", "state", "elapsed_s", "gpu_hours"]], index=False, nd=3), ""]
    (R / "summary.md").write_text("\n".join(L) + "\n")
    write_json(results_path(cfg, "run_manifest.json"),
               {"runs": {n: {"arm": m["arm"], "seed": m["seed"], "removed_pcs": m.get("removed_pcs"),
                             "run_dir": m["run_dir"], "energy": m["energy"], "train_time_s": m["train_time_s"],
                             "peak_allocated_gib": m["peak_allocated_gib"], "images_per_s": m["images_per_s_mean"],
                             "slurm_job": m["provenance"]["device"].get("slurm_job_id"),
                             "git": m["provenance"]["git"]["commit"], "init_fingerprints": m["init_fingerprints"],
                             "checkpoint_epochs": m["checkpoint_epochs"]} for n, m in metas.items()},
                "unrun": [f"{a}_s{s}" for a in arms for s in seeds if f"{a}_s{s}" not in metas],
                "provenance": provenance(cfg)})
    print((R / "summary.md").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
