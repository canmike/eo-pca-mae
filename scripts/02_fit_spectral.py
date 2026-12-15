"""Step 2 (CPU): fit the global spectral basis once, on a fixed pixel sample of the training split.

    python -I scripts/02_fit_spectral.py

64 pixels per training image, uniform without replacement (numpy default_rng(2026)), about one million
10-band spectra; float64, population moments. Saves mu, sigma, Sigma = E[x x^T] of standardized spectra,
eigenvalues/eigenvectors (descending, deterministic signs), cumulative explained variance for all ten
components, the Random-3 matrix (reduced QR, default_rng(31415)) and every arm's Q with its loss normalizer
tr(Q^T Sigma Q). The three-component choice stays fixed whatever the spectrum looks like.
    <data_root>/cache/spectral.npz                (arrays incl. the sampled pixel indices)
    results/01_pilot/spectral/spectral_fit.json   (all numbers, full precision, + provenance)

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import sys
import time

import numpy as np

from eo_pca_mae.config import load_config, provenance, results_path, sha256_array, write_json
from eo_pca_mae.data import load_split
from eo_pca_mae.spectral import (fit_basis, gather_spectra, projection, random_orthonormal, sample_pixel_indices,
                                 target_energy)


def main() -> int:
    t0 = time.time()
    cfg = load_config()
    sc = cfg["spectral"]
    tr = load_split(cfg["paths"]["cache_dir"], "train")
    n, c, h, w = tr.x.shape
    idx = sample_pixel_indices(n, h * w, sc["pixels_per_image"], sc["pixel_seed"])
    assert all(len(set(r)) == sc["pixels_per_image"] for r in idx[:100])
    spectra = gather_spectra(tr.x, idx)
    fit = fit_basis(spectra)
    r3 = random_orthonormal(c, 3, sc["random_projection_seed"])
    arms = {}
    for arm, a in cfg["arms"].items():
        q = projection(a["projection"], fit["eigenvectors"], r3)
        arms[arm] = {"name": a["name"], "projection": a["projection"], "channels": q.shape[1], "Q": q,
                     "QtQ_max_abs_err": float(np.abs(q.T @ q - np.eye(q.shape[1])).max()),
                     "energy_trace_QtSigmaQ": target_energy(q, fit["cov"])}
        assert q.shape[1] == a["channels"] and arms[arm]["QtQ_max_abs_err"] < 1e-10
    np.savez(cfg["paths"]["cache_dir"] / "spectral.npz", pixel_indices=idx, random3=r3,
             **{k: v for k, v in fit.items()})
    cum = fit["cumulative_explained_variance"]
    out = {
        "bands": cfg["data"]["bands"],
        "sampling": {"pixels_per_image": sc["pixels_per_image"], "seed": sc["pixel_seed"], "n_images": n,
                     "n_spectra": int(fit["n_spectra"]),
                     "recipe": "rng = numpy.random.default_rng(seed); for chunks of 1024 images in training "
                               "order: argsort(rng.random((chunk, 4096)), axis=1, kind='stable')[:, :64]; "
                               "flat index = row * 64 + col of the 64 x 64 image",
                     "pixel_indices_sha256": sha256_array(idx)},
        "standardization": {"mu": fit["mu"], "sigma": fit["sigma"], "ddof": 0},
        "covariance_standardized": fit["cov"], "trace_cov": float(np.trace(fit["cov"])),
        "standardized_mean_check": fit["x_mean_check"],
        "eigenvalues": fit["eigenvalues"], "eigenvectors_columns": fit["eigenvectors"],
        "explained_variance_ratio": fit["explained_variance_ratio"], "cumulative_explained_variance": cum,
        "random3": {"seed": sc["random_projection_seed"], "matrix": r3,
                    "recipe": "numpy.random.default_rng(seed).standard_normal((10, 3)); numpy.linalg.qr reduced; "
                              "columns multiplied by sign(diag(R))"},
        "arms": arms,
        "provenance": provenance(cfg, seconds=time.time() - t0),
    }
    write_json(results_path(cfg, "spectral", "spectral_fit.json"), out)
    print("eigenvalues:", np.round(fit["eigenvalues"], 4))
    print("cumulative explained variance:", np.round(cum, 5))
    print(f"PC1-3 explain {100 * cum[2]:.3f}% of standardized variance (n_target_components stays 3)")
    for arm, a in arms.items():
        print(f"arm {arm} ({a['name']}): d={a['channels']} energy tr(Q^T Sigma Q)={a['energy_trace_QtSigmaQ']:.5f}")
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
