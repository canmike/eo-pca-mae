"""Step 9 (login node): summary tables, matched differences and figures from the measured results.

    python -I scripts/09_report.py

Reads results/01_pilot/{metrics,runs,spectral,diagnostic,decision,gpu_ledger.json} and writes:
    results/01_pilot/summary_val.csv / summary_test.csv   (plan Section 8 table, measured values only)
    results/01_pilot/matched_differences.csv              (per seed and epoch: X - A and B - C, val and test)
    results/01_pilot/learning_curves.csv                  (full-label val macro-F1 by epoch and training time)
    results/01_pilot/summary.md                           (the tables in Markdown)
    results/01_pilot/figures/*.png                        (learning curves, explained variance, loss curves)
Validation and test are kept in separate tables. Unrun arms are listed as "not run".

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from eo_pca_mae.config import load_config, read_json, results_path  # noqa: E402

ARMS = {"A": "A · Raw", "B": "B · PCA-3", "C": "C · Random-3", "D": "D · Residual-7"}
# Reference categorical palette (dataviz skill, light mode), fixed order by arm; untrained = neutral gray.
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}
MARKERS = {42: "o", 43: "s", 44: "^"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def fewshot_stats(df: pd.DataFrame, arm: str, seeds: list[int], epoch: int, k: str) -> tuple[float, float] | None:
    r = df[(df["arm"] == arm) & (df["seed"].isin(seeds)) & (df["epoch"] == epoch) & (df["budget"] == k)]
    if r.empty:
        return None
    per_seed = r.groupby("seed")["macro_f1"]
    # Mean over pretraining seeds of the per-seed mean over the 5 label draws; SD = mean of per-seed draw SDs.
    return float(per_seed.mean().mean()), float(per_seed.std(ddof=1).mean())


def summary_table(df: pd.DataFrame, metas: dict, final: int, split: str) -> pd.DataFrame:
    rows = []
    full = df[df["budget"] == "full"]
    a_seeds = sorted(full[(full["arm"] == "A") & (full["epoch"] == final)]["seed"].unique())

    def fmt_fs(x):
        return "" if x is None else f"{x[0]:.2f} ± {x[1]:.2f}"

    # Untrained: epoch-0 encoder (shared body, identical for every arm within a seed), A's rows.
    u = full[(full["arm"] == "A") & (full["epoch"] == 0)]
    if not u.empty:
        seeds = sorted(u["seed"].unique())
        rows.append({"Arm": "Untrained", "Paired seeds": ",".join(map(str, seeds)),
                     "10-shot F1": fmt_fs(fewshot_stats(df, "A", seeds, 0, "10")),
                     "100-shot F1": fmt_fs(fewshot_stats(df, "A", seeds, 0, "100")),
                     "Full F1": f"{u['macro_f1'].mean():.2f}", "Δ vs A (pp)": "",
                     "Accuracy": f"{u['accuracy'].mean():.2f}", "Train time": "0 s", "Peak VRAM": ""})
    for arm, label in ARMS.items():
        r = full[(full["arm"] == arm) & (full["epoch"] == final)]
        if r.empty:
            rows.append({"Arm": label, "Paired seeds": "not run"})
            continue
        seeds = sorted(r["seed"].unique())
        paired = [s for s in seeds if s in a_seeds]
        fa = full[(full["arm"] == "A") & (full["epoch"] == final) & (full["seed"].isin(paired))].set_index("seed")
        fx = r.set_index("seed")
        delta = "" if arm == "A" else f"{(fx.loc[paired, 'macro_f1'] - fa.loc[paired, 'macro_f1']).mean():+.2f}"
        tt = [metas[f"{arm}_s{s}"]["train_time_s"] for s in seeds if f"{arm}_s{s}" in metas]
        vr = [metas[f"{arm}_s{s}"]["peak_allocated_gib"] for s in seeds if f"{arm}_s{s}" in metas]
        rows.append({"Arm": label, "Paired seeds": ",".join(map(str, paired)),
                     "10-shot F1": fmt_fs(fewshot_stats(df, arm, seeds, final, "10")),
                     "100-shot F1": fmt_fs(fewshot_stats(df, arm, seeds, final, "100")),
                     "Full F1": f"{r['macro_f1'].mean():.2f}", "Δ vs A (pp)": delta,
                     "Accuracy": f"{r['accuracy'].mean():.2f}",
                     "Train time": f"{np.mean(tt):.0f} s" if tt else "",
                     "Peak VRAM": f"{np.mean(vr):.2f} GiB" if vr else ""})
    return pd.DataFrame(rows).fillna("")


def matched(df: pd.DataFrame, split: str) -> pd.DataFrame:
    full = df[df["budget"] == "full"].set_index(["arm", "seed", "epoch"])
    rows = []
    for (arm, seed, epoch), r in full.iterrows():
        if arm == "A":
            continue
        for ref in ("A", "C"):
            if ref == arm or (ref == "C" and arm != "B") or (ref, seed, epoch) not in full.index:
                continue
            q = full.loc[(ref, seed, epoch)]
            rows.append({"split": split, "seed": seed, "epoch": epoch, "comparison": f"{arm}-{ref}",
                         "macro_f1_diff_pp": r["macro_f1"] - q["macro_f1"],
                         "accuracy_diff_pp": r["accuracy"] - q["accuracy"]})
    return pd.DataFrame(rows)


def style(ax, xlabel: str, ylabel: str) -> None:
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def learning_curves(df: pd.DataFrame, path) -> None:
    full = df[df["budget"] == "full"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, xcol, xlabel in ((axes[0], "epoch", "Pretraining epoch"),
                             (axes[1], "train_time_s", "Measured training time (s)")):
        u = full[(full["arm"] == "A") & (full["epoch"] == 0)]["macro_f1"]
        if len(u):
            ax.axhline(u.mean(), color=MUTED, linestyle="--", linewidth=1.5)
            ax.annotate("untrained encoder (epoch 0)", (1.0, u.mean()), xycoords=("axes fraction", "data"),
                        xytext=(-4, 3), textcoords="offset points", ha="right", va="bottom", color=MUTED,
                        fontsize=8)
        for arm in ARMS:
            for seed in sorted(full[full["arm"] == arm]["seed"].unique()):
                c = full[(full["arm"] == arm) & (full["seed"] == seed)].sort_values("epoch")
                ax.plot(c[xcol], c["macro_f1"], color=COLORS[arm], linewidth=2, marker=MARKERS.get(seed, "o"),
                        markersize=6, markeredgecolor="white", markeredgewidth=1.2,
                        label=f"{ARMS[arm]} (seed {seed})", alpha=1.0 if seed == 42 else 0.6)
        style(ax, xlabel, "Validation macro-F1 (%)" if ax is axes[0] else "")
    axes[0].set_title("Full-label linear probe, frozen encoder", color=TEXT, loc="left", fontsize=10)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=min(4, len(lab)), frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1 + 0.04 * (len(lab) > 4), 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def explained_variance(fit: dict, path) -> None:
    ev = np.asarray(fit["explained_variance_ratio"]) * 100
    cum = np.asarray(fit["cumulative_explained_variance"]) * 100
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    k = np.arange(1, len(ev) + 1)
    axes[0].bar(k, ev, color=["#257de0"] * 3 + ["#84b9f3"] * (len(ev) - 3), width=0.7)
    for i in range(3):
        axes[0].text(k[i], ev[i] + 1, f"{ev[i]:.1f}", ha="center", fontsize=8, color=TEXT)
    style(axes[0], "Principal component", "Explained variance (%)")
    axes[0].set_xticks(k)
    axes[1].plot(k, cum, color="#257de0", linewidth=2, marker="o", markersize=6, markeredgecolor="white")
    axes[1].annotate(f"PC1–3: {cum[2]:.2f}%", (3, cum[2]), textcoords="offset points", xytext=(10, -14),
                     fontsize=8, color=TEXT)
    style(axes[1], "Number of components", "Cumulative (%)")
    axes[1].set_xticks(k)
    fig.suptitle("Spectral PCA of standardized training pixels (10 bands, ~1.04 M spectra)", color=TEXT,
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def loss_curves(cfg: dict, path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for p in sorted((cfg["paths"]["results"] / "runs").glob("*/train_log.csv")):
        arm, seed = p.parent.name.split("_s")
        h = pd.read_csv(p)
        ax.plot(h["epoch"], h["loss"], color=COLORS[arm], linewidth=2 if seed == "42" else 1,
                alpha=1.0 if seed == "42" else 0.6, label=f"{ARMS[arm]} (seed {seed})")
    style(ax, "Epoch", "Normalized masked loss")
    ax.set_title("Training loss (each arm normalized by its own target energy; not comparable across arms)",
                 color=TEXT, loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" if c == "Arm" else "---:" for c in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> int:
    cfg = load_config()
    R = cfg["paths"]["results"]
    final = cfg["eval"]["primary_epoch"]
    metas = {p.parent.name: read_json(p) for p in sorted((R / "runs").glob("*/run_meta.json"))}
    figs = R / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    md = ["# Pilot 01 summary (generated by scripts/09_report.py; measured values only)", ""]
    diffs = []
    for split in ("val", "test"):
        f = R / "metrics" / f"probe_{split}.csv"
        if not f.exists():
            md += [f"## {split}", "", "not evaluated yet", ""]
            continue
        df = pd.read_csv(f)
        t = summary_table(df, metas, final, split)
        t.to_csv(results_path(cfg, f"summary_{split}.csv"), index=False)
        md += [f"## {'Validation' if split == 'val' else 'Test'} (epoch {final}, frozen encoder)", "",
               "Few-shot: mean ± SD over the five label draws (sample seeds 101–105); the SD measures label "
               "sampling, not pretraining variability. Δ vs A: matched pretraining seeds, full-label macro-F1.",
               "", md_table(t), ""]
        diffs.append(matched(df, split))
        if split == "val":
            full = df[df["budget"] == "full"][["arm", "seed", "epoch", "train_time_s", "macro_f1", "accuracy"]]
            full.sort_values(["arm", "seed", "epoch"]).to_csv(results_path(cfg, "learning_curves.csv"), index=False)
            learning_curves(df, figs / "learning_curves_val.png")
            fs = df[df["budget"] != "full"].groupby(["arm", "seed", "epoch", "budget"])["macro_f1"].agg(
                ["mean", "std"]).reset_index()
            fs.to_csv(results_path(cfg, "fewshot_val_summary.csv"), index=False)
    if diffs:
        pd.concat(diffs).to_csv(results_path(cfg, "matched_differences.csv"), index=False)
    fit = read_json(R / "spectral" / "spectral_fit.json")
    explained_variance(fit, figs / "explained_variance.png")
    if metas:
        loss_curves(cfg, figs / "loss_curves.png")
    led = R / "gpu_ledger.json"
    if led.exists():
        g = read_json(led)
        md += ["## GPU ledger", "", f"{g['gpu_hours_used']:.3f} of {g['gpu_hours_budget']} GPU-hours used "
               f"({g['n_gpu_jobs']} GPU jobs; see gpu_ledger.csv).", ""]
    results_path(cfg, "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
