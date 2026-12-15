"""Step 3 (CPU): inexpensive diagnostic (plan Section 4) on train and validation imagery only.

    python -I scripts/03_diagnostic.py

Per image, the spatial mean and standard deviation of each channel of six representations of the standardized
image (raw, PC1, PC1-3, PC1-5, PC4-10, Random-3), then the Section 6 full-label linear probe (train -> val).
It shows how much class information simple spectral summaries keep; it does not decide the MAE experiment and
never changes the fixed rank. Writes results/01_pilot/diagnostic/diagnostic.csv and .json.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import csv
import sys
import time

import numpy as np

from eo_pca_mae.config import load_config, provenance, results_path, write_json
from eo_pca_mae.data import load_split, standardize
from eo_pca_mae.probe import fit_probe, spatial_moments

REPRS = {"raw": "identity", "pc1": "pca_1-1", "pc1-3": "pca_1-3", "pc1-5": "pca_1-5", "pc4-10": "pca_4-10",
         "random3": "random3"}


def features(x: np.ndarray, mu, sigma, qs: dict[str, np.ndarray], chunk: int = 1024) -> dict[str, np.ndarray]:
    out = {k: [] for k in qs}
    for i in range(0, x.shape[0], chunk):
        xs = standardize(np.asarray(x[i:i + chunk]), mu, sigma).astype(np.float64)  # [b, 10, H, W]
        for k, q in qs.items():
            z = np.einsum("bchw,cd->bdhw", xs, q)
            out[k].append(spatial_moments(z))
    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> int:
    t0 = time.time()
    cfg = load_config()
    from eo_pca_mae.spectral import projection
    sp = np.load(cfg["paths"]["cache_dir"] / "spectral.npz")
    qs = {k: projection(v, sp["eigenvectors"], sp["random3"]) for k, v in REPRS.items()}
    assert [k for k in cfg["spectral"]["diagnostic_representations"]] == list(REPRS)
    tr = load_split(cfg["paths"]["cache_dir"], "train")
    va = load_split(cfg["paths"]["cache_dir"], "val")
    ftr = features(tr.x, sp["mu"], sp["sigma"], qs)
    fva = features(va.x, sp["mu"], sp["sigma"], qs)
    rows = []
    for k in REPRS:
        r = fit_probe(ftr[k], tr.y, fva[k], va.y, len(cfg["data"]["classes"]), cfg["eval"]["probe"])
        rows.append({"representation": k, "channels": qs[k].shape[1], "n_features": ftr[k].shape[1],
                     "val_macro_f1": r["macro_f1"], "val_accuracy": r["accuracy"], "n_iter": r["n_iter"],
                     "converged": r["converged"]})
        print(f"{k:8s} d={qs[k].shape[1]:2d} features={ftr[k].shape[1]:2d} val macro-F1 {r['macro_f1']:.2f} "
              f"acc {r['accuracy']:.2f} (iter {r['n_iter']}, converged {r['converged']})", flush=True)
    with open(results_path(cfg, "diagnostic", "diagnostic.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write_json(results_path(cfg, "diagnostic", "diagnostic.json"),
               {"rows": rows, "note": "train -> val, full labels; spatial mean+std per channel; not used to "
                                      "select a rank", "provenance": provenance(cfg, seconds=time.time() - t0)})
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
