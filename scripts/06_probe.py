"""Step 6 (CPU): frozen linear probes on cached embeddings (plan Section 6).

    jobs/submit.sh --job-name=p01-probe-val jobs/cpu.sbatch scripts/06_probe.py --split val
    jobs/submit.sh --job-name=p01-probe-test jobs/cpu.sbatch scripts/06_probe.py --split test   # after the verdict

For every completed run and every checkpoint with embeddings: the all-label probe (all training labels) and the
10-/100-shot probes for sample seeds 101-105 (manifest results/01_pilot/data/fewshot.csv, identical IDs for all
arms and checkpoints). Fixed settings from configs/pilot.yaml; never tuned per arm. The test split is refused
until results/01_pilot/decision/validation_verdict.json exists, and then only the epochs it lists are probed.

Writes results/01_pilot/metrics/probe_<split>.csv (one row per arm, seed, epoch, budget, sample seed),
per_class_<split>.csv and confusion_<split>.csv (full-label probes), predictions_<split>.csv.gz.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eo_pca_mae.config import add_config_arg, load_config, provenance, read_json, results_path, write_json
from eo_pca_mae.data import load_split
from eo_pca_mae.probe import fit_probe


def task(run: str, arm: str, seed: int, epoch: int, budget: str, sample_seed: int, emb_dir: str,
         split: str, train_idx: np.ndarray | None, y_train: np.ndarray, y_eval: np.ndarray, n_classes: int,
         probe_cfg: dict) -> dict:
    xtr = np.load(os.path.join(emb_dir, f"e{epoch:03d}_train.npy"))
    xev = np.load(os.path.join(emb_dir, f"e{epoch:03d}_{split}.npy"))
    if train_idx is not None:
        xtr, ytr = xtr[train_idx], y_train[train_idx]
    else:
        ytr = y_train
    r = fit_probe(xtr, ytr, xev, y_eval, n_classes, probe_cfg)
    r.update(run=run, arm=arm, seed=seed, epoch=epoch, budget=budget, sample_seed=sample_seed)
    return r


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)))
    add_config_arg(ap)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    classes = cfg["data"]["classes"]
    cache = cfg["paths"]["cache_dir"]
    tr = load_split(cache, "train")
    allowed_epochs = None
    locked_runs = None
    if args.split == "test":
        vpath = results_path(cfg, "decision", "validation_verdict.json")
        if not vpath.exists():
            raise SystemExit("refusing to touch test: save the validation verdict first (scripts/07_decide.py verdict)")
        v = read_json(vpath)
        allowed_epochs = {r: set(e) for r, e in v["test_plan"]["epochs_by_run"].items()}
        locked_runs = set(allowed_epochs)
    ev = load_split(cache, args.split)
    # Few-shot manifest: the reference pilot's (identical label draws across pilots), else this pilot's own.
    ref = cfg.get("reference_results_dir")
    fs = pd.read_csv((cfg["paths"]["results"].parent.parent / ref / "data" / "fewshot.csv") if ref
                     else results_path(cfg, "data", "fewshot.csv"))
    tasks, times = [], {}
    runs_root = cfg["paths"]["results"] / "runs"
    for meta_path in sorted(runs_root.glob("*/run_meta.json")):
        meta = read_json(meta_path)
        if not meta.get("complete"):
            continue
        run, arm, seed = meta_path.parent.name, meta["arm"], int(meta["seed"])
        if locked_runs is not None and run not in locked_runs:
            continue
        emb_dir = os.path.join(meta["run_dir"], "emb")
        for e_str, t in meta["checkpoint_train_time_s"].items():
            e = int(e_str)
            if allowed_epochs is not None and e not in allowed_epochs[run]:
                continue
            if not os.path.exists(os.path.join(emb_dir, f"e{e:03d}_{args.split}.npy")):
                raise SystemExit(f"missing embeddings {run} e{e} {args.split}")
            times[(run, e)] = float(t)
            common = dict(run=run, arm=arm, seed=seed, epoch=e, emb_dir=emb_dir, split=args.split,
                          y_train=tr.y, y_eval=ev.y, n_classes=len(classes), probe_cfg=cfg["eval"]["probe"])
            tasks.append(dict(budget="full", sample_seed=-1, train_idx=None, **common))
            for k in cfg["eval"]["fewshot_shots"]:
                for s in cfg["eval"]["fewshot_seeds"]:
                    idx = fs[(fs["sample_seed"] == s) & (fs["shots"] == k)]["index"].to_numpy()
                    assert len(idx) == k * len(classes)
                    tasks.append(dict(budget=str(k), sample_seed=s, train_idx=idx, **common))
    print(f"{len(tasks)} probe fits on {len(times)} checkpoints ({args.split}), {args.jobs} workers", flush=True)
    results = Parallel(n_jobs=args.jobs, verbose=0)(delayed(task)(**t) for t in tasks)

    rows, pcs, cms, preds = [], [], [], []
    for r in results:
        rows.append({"arm": r["arm"], "seed": r["seed"], "run": r["run"], "epoch": r["epoch"],
                     "train_time_s": times[(r["run"], r["epoch"])], "split": args.split, "budget": r["budget"],
                     "sample_seed": r["sample_seed"], "n_train": r["n_train"], "accuracy": r["accuracy"],
                     "macro_f1": r["macro_f1"], "n_iter": r["n_iter"], "converged": r["converged"]})
        if r["budget"] == "full":
            for c, f in zip(classes, r["per_class_f1"]):
                pcs.append({"arm": r["arm"], "seed": r["seed"], "epoch": r["epoch"], "class": c, "f1": f})
            for i, ct in enumerate(classes):
                for j, cp in enumerate(classes):
                    cms.append({"arm": r["arm"], "seed": r["seed"], "epoch": r["epoch"], "true": ct, "pred": cp,
                                "count": int(r["confusion"][i, j])})
            preds.append(pd.DataFrame({"arm": r["arm"], "seed": r["seed"], "epoch": r["epoch"],
                                       "index": np.arange(len(ev.y)), "id": ev.ids, "label": ev.y,
                                       "pred": r["pred"]}))
    sort = ["arm", "seed", "epoch", "budget", "sample_seed"]
    df = pd.DataFrame(rows).sort_values(sort).reset_index(drop=True)
    df.to_csv(results_path(cfg, "metrics", f"probe_{args.split}.csv"), index=False)
    pd.DataFrame(pcs).sort_values(["arm", "seed", "epoch"]).to_csv(
        results_path(cfg, "metrics", f"per_class_{args.split}.csv"), index=False)
    pd.DataFrame(cms).sort_values(["arm", "seed", "epoch"]).to_csv(
        results_path(cfg, "metrics", f"confusion_{args.split}.csv"), index=False)
    pd.concat(preds).sort_values(["arm", "seed", "epoch", "index"]).to_csv(
        results_path(cfg, "metrics", f"predictions_{args.split}.csv.gz"), index=False)
    nonconv = df[~df["converged"]]
    write_json(results_path(cfg, "metrics", f"probe_{args.split}_meta.json"),
               {"n_fits": len(df), "non_converged": nonconv[sort].to_dict("records"),
                "max_n_iter": int(df["n_iter"].max()), "provenance": provenance(cfg, seconds=time.time() - t0)})
    full = df[df["budget"] == "full"].pivot_table(index=["arm", "seed"], columns="epoch", values="macro_f1")
    print(f"full-label {args.split} macro-F1 (%):\n{full.round(2).to_string()}")
    print(f"{len(nonconv)} non-converged fits; max iterations {df['n_iter'].max()}; {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
