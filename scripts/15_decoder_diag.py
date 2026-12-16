"""Pilot 03 step (CPU): what did the decoder learn? (plan Section 6, validation only, epoch 100).

    jobs/submit.sh --job-name=p03-decoder-diag --time=01:00:00 jobs/cpu.sbatch scripts/15_decoder_diag.py --config configs/pilot03.yaml

One deterministic 75% mask per validation image, identical for every arm and seed: a separate CPU generator
seeded at 303, torch.rand(N_val, 64) in manifest order, the 48 smallest per row are hidden. No augmentation.
Forward pass in FP32 (training used bf16 autocast; the diagnostic does not). On hidden pixels the predictions
y_hat and the original standardized spectra x are projected on the stored basis, z = U^T x, z_hat = U^T y_hat:
  retained PC i:  R^2_i = 1 - sum (z_hat_i - z_i)^2 / sum (z_i - mean z_i)^2
  removed PC i:   sum z_hat_i^2 / sum z_i^2   (the filtered target is constant zero)
plus each arm's normalized validation loss against its own target, the per-PC split of its squared error, and
for A the fraction of its squared reconstruction error that lies in PC4-10.
Writes results/03_fixed_pc_targets/diagnostic/{decoder_diagnostic.json, per_pc.csv}.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from eo_pca_mae.config import add_config_arg, load_config, provenance, read_json, results_path, sha256_array, write_json
from eo_pca_mae.data import load_split, standardize_chunked
from eo_pca_mae.model import patchify
from eo_pca_mae.train import ckpt_path, load_model


def diag_mask(n: int, num_patches: int, n_hidden: int, seed: int) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.rand(n, num_patches, generator=g)
    mask = torch.zeros(n, num_patches, dtype=torch.bool)
    mask.scatter_(1, torch.argsort(noise, dim=1)[:, :n_hidden], True)
    return mask


@torch.no_grad()
def accumulate(model, xp_all: torch.Tensor, mask: torch.Tensor, U: torch.Tensor, P: torch.Tensor,
               batch: int = 256) -> dict:
    """Float64 sums over hidden pixels of z, z^2, z_hat^2, (z_hat - z)^2 and (z_hat - U^T P x)^2 per PC."""
    acc = {k: torch.zeros(U.shape[1], dtype=torch.float64) for k in ("z", "zz", "zh", "zhzh", "res", "res_t")}
    n = 0
    for i in range(0, xp_all.shape[0], batch):
        xp, m = xp_all[i:i + batch], mask[i:i + batch]
        pred = model(xp, m).float()
        yh = pred[m].reshape(-1, U.shape[0]).double()
        x = xp[m].reshape(-1, U.shape[0]).double()
        z, zh, zt = x @ U, yh @ U, (x @ P) @ U
        acc["z"] += z.sum(0)
        acc["zz"] += (z ** 2).sum(0)
        acc["zh"] += zh.sum(0)
        acc["zhzh"] += (zh ** 2).sum(0)
        acc["res"] += ((zh - z) ** 2).sum(0)
        acc["res_t"] += ((zh - zt) ** 2).sum(0)
        n += x.shape[0]
    return {k: v.numpy() for k, v in acc.items()} | {"n": n}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    ap.set_defaults(config="configs/pilot03.yaml")
    args = ap.parse_args()
    t0 = time.time()
    torch.set_num_threads(len(os.sched_getaffinity(0)))
    cfg = load_config(args.config)
    mc, dc = cfg["model"], cfg["diagnostic"]
    E = int(dc["epoch"])
    sp = np.load(cfg["paths"]["cache_dir"] / "spectral.npz")
    proj = np.load(results_path(cfg, "checks", "projectors.npz"))
    U = torch.tensor(sp["eigenvectors"], dtype=torch.float64)
    ev = sp["eigenvalues"]
    va = load_split(cfg["paths"]["cache_dir"], "val")
    xp_all = patchify(torch.from_numpy(standardize_chunked(va.x, sp["mu"], sp["sigma"])), mc["patch_size"])
    L = xp_all.shape[1]
    mask = diag_mask(xp_all.shape[0], L, mc["mask_hidden"], int(dc["mask_seed"]))
    rows, per_run = [], {}
    for mp in sorted((cfg["paths"]["results"] / "runs").glob("*/run_meta.json")):
        meta = read_json(mp)
        if not meta.get("complete"):
            continue
        run, arm, seed = mp.parent.name, meta["arm"], int(meta["seed"])
        removed = cfg["arms"][arm]["removed_pcs"]
        P = torch.tensor(proj[arm], dtype=torch.float64)
        model, _ = load_model(cfg, ckpt_path(cfg["paths"]["runs_dir"] / run, E), "cpu")
        a = accumulate(model, xp_all, mask, U, P)
        n = a["n"]
        var = a["zz"] - a["z"] ** 2 / n
        energy = float(ev[[i for i in range(10) if i + 1 not in removed]].sum())
        res_t = a["res_t"]
        for i in range(10):
            pc = i + 1
            kept = pc not in removed
            rows.append({"arm": arm, "seed": seed, "pc": pc, "retained": kept,
                         "r2": float(1 - a["res"][i] / var[i]) if kept else None,
                         "removed_pred_energy_ratio": None if kept else float(a["zhzh"][i] / a["zz"][i]),
                         "sq_err_vs_own_target": float(res_t[i]), "sq_err_vs_original": float(a["res"][i]),
                         "target_var": float(var[i]), "n_pixels": n})
        per_run[run] = {"arm": arm, "seed": seed, "n_hidden_pixels": n,
                        "val_normalized_loss_own_target": float(res_t.sum() / (n * energy)),
                        "own_target_error_fraction_by_pc": (res_t / res_t.sum()).tolist(),
                        "original_error_fraction_in_pc4_10": float(a["res"][3:].sum() / a["res"].sum()),
                        "target_variance_fraction_in_pc4_10": float(var[3:].sum() / var.sum())}
        print(f"{run}: val loss {per_run[run]['val_normalized_loss_own_target']:.4f}, "
              f"R2 " + " ".join(f"{r['r2']:.3f}" if r["r2"] is not None else "  -  " for r in rows[-10:]),
              flush=True)
        del model
    df = pd.DataFrame(rows)
    df.to_csv(results_path(cfg, "diagnostic", "per_pc.csv"), index=False)
    write_json(results_path(cfg, "diagnostic", "decoder_diagnostic.json"),
               {"epoch": E, "mask_seed": dc["mask_seed"], "mask_sha256": sha256_array(mask.numpy()),
                "n_images": int(xp_all.shape[0]), "forward_dtype": "float32 (no autocast)", "per_run": per_run,
                "provenance": provenance(cfg, seconds=time.time() - t0)})
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
