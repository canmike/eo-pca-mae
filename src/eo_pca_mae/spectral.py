"""Global spectral basis: one standardization and band-axis PCA shared by every image and pixel.

Fitted once on a fixed pixel sample of the EuroSAT-Spatial training split (plan Section 4), in float64 with
population moments. Projections Q (10 x d, orthonormal columns) define the reconstruction targets y = Q^T x.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import numpy as np


def sample_pixel_indices(n_images: int, n_pixels: int, k: int, seed: int) -> np.ndarray:
    """k distinct flat pixel indices per image, uniform without replacement, numpy default_rng(seed).

    Recipe: argsort of a [n_images, n_pixels] float64 uniform draw, keep the first k columns.
    """
    rng = np.random.default_rng(seed)
    out = np.empty((n_images, k), dtype=np.int16 if n_pixels <= 32767 else np.int32)
    chunk = 1024
    for i in range(0, n_images, chunk):  # chunks consume the stream in the same order as one big draw
        u = rng.random((min(chunk, n_images - i), n_pixels))
        out[i:i + chunk] = np.argsort(u, axis=1, kind="stable")[:, :k]
    return out


def gather_spectra(x: np.ndarray, idx: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Spectra at sampled pixels: x [N, C, H, W], idx [N, k] flat indices -> float64 [N * k, C]."""
    n, c = x.shape[:2]
    out = np.empty((n * idx.shape[1], c), dtype=np.float64)
    k = idx.shape[1]
    for i in range(0, n, chunk):
        xb = np.asarray(x[i:i + chunk]).reshape(min(chunk, n - i), c, -1)  # [b, C, HW]
        ib = idx[i:i + chunk].astype(np.int64)
        s = np.take_along_axis(xb, ib[:, None, :], axis=2)  # [b, C, k]
        out[i * k:(i + xb.shape[0]) * k] = s.transpose(0, 2, 1).reshape(-1, c)
    return out


def fit_basis(spectra: np.ndarray) -> dict[str, np.ndarray]:
    """Band means/stds, covariance of standardized spectra, eigen-decomposition (descending), cumulative EV."""
    s = np.asarray(spectra, dtype=np.float64)
    mu = s.mean(axis=0)
    sigma = s.std(axis=0)  # population (ddof=0)
    x = (s - mu) / sigma
    cov = (x.T @ x) / x.shape[0]  # E[x x^T], population
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    # Deterministic signs: the largest-magnitude loading of each eigenvector is positive.
    signs = np.sign(evecs[np.argmax(np.abs(evecs), axis=0), np.arange(evecs.shape[1])])
    evecs = evecs * signs
    ev_ratio = evals / evals.sum()
    return {"mu": mu, "sigma": sigma, "cov": cov, "eigenvalues": evals, "eigenvectors": evecs,
            "explained_variance_ratio": ev_ratio, "cumulative_explained_variance": np.cumsum(ev_ratio),
            "x_mean_check": x.mean(axis=0), "n_spectra": np.array(x.shape[0])}


def random_orthonormal(n: int, k: int, seed: int) -> np.ndarray:
    """Reduced QR of an n x k standard normal matrix (numpy default_rng(seed)); signs make diag(R) > 0."""
    g = np.random.default_rng(seed).standard_normal((n, k))
    q, r = np.linalg.qr(g, mode="reduced")
    return q * np.sign(np.diag(r))


def projection(kind: str, eigenvectors: np.ndarray, random3: np.ndarray) -> np.ndarray:
    """Fixed projection Q (10 x d) for an arm's `projection` name in configs/pilot.yaml."""
    n = eigenvectors.shape[0]
    if kind == "identity":
        return np.eye(n)
    if kind == "pca_first3":
        return eigenvectors[:, :3].copy()
    if kind == "pca_last7":
        return eigenvectors[:, 3:].copy()
    if kind == "random3":
        return np.asarray(random3, dtype=np.float64).copy()
    if kind.startswith("pca_"):  # diagnostic ranges, e.g. pca_1-5 (1-based, inclusive)
        a, b = (int(v) for v in kind[4:].split("-"))
        return eigenvectors[:, a - 1:b].copy()
    raise ValueError(f"unknown projection {kind!r}")


def target_energy(q: np.ndarray, cov: np.ndarray) -> float:
    """tr(Q^T Sigma Q): expected squared norm of the target spectrum (the loss normalizer)."""
    return float(np.trace(q.T @ cov @ q))


# ----- Pilot 03 (docs/plans/03_fixed_pc_targets.md): fixed PC removal from the ten-band target -----

def pc_removal_projector(eigenvectors: np.ndarray, removed_pcs) -> np.ndarray:
    """P = U diag(m) U^T in float64 (10 x 10, symmetric, idempotent); `removed_pcs` are one-based PC indices.

    The target of a row-vector pixel x is x @ P (= (P x)^T since P is symmetric): the image with the removed
    PC scores zeroed and transformed back to band coordinates. No removed PCs -> exactly the identity."""
    U = np.asarray(eigenvectors, dtype=np.float64)
    n = U.shape[1]
    removed = sorted({int(i) for i in removed_pcs})
    if any(not 1 <= i <= n for i in removed):
        raise ValueError(f"PC indices must be in 1..{n}: {removed}")
    if not removed:
        return np.eye(U.shape[0])
    keep = np.ones(n, dtype=bool)
    keep[[i - 1 for i in removed]] = False
    P = U[:, keep] @ U[:, keep].T
    return 0.5 * (P + P.T)  # exact symmetry, so the FP32 copy is symmetric too


def arm_matrix(arm_cfg: dict, eigenvectors: np.ndarray, random3: np.ndarray) -> np.ndarray:
    """Target matrix of an arm: pilot-03 `pc_remove` projectors (10 x 10), else the legacy projection Q (10 x d).
    Either way the loss target of a row-vector pixel x is x @ matrix and the normalizer tr(M^T Sigma M)."""
    if arm_cfg["projection"] == "pc_remove":
        return pc_removal_projector(eigenvectors, arm_cfg["removed_pcs"])
    return projection(arm_cfg["projection"], eigenvectors, random3)


def projector_report(P: np.ndarray, eigenvectors: np.ndarray, cov: np.ndarray, removed_pcs) -> dict:
    """Plan Section 5 algebraic checks of a fixed projector (float64)."""
    U = np.asarray(eigenvectors, dtype=np.float64)
    n = U.shape[1]
    removed = sorted({int(i) for i in removed_pcs})
    retained = [i for i in range(1, n + 1) if i not in removed]
    # Image of each eigenvector under P: removed ones vanish, retained ones are unchanged.
    imgs = P @ U
    removed_norm = [float(np.linalg.norm(imgs[:, i - 1])) for i in removed]
    retained_err = [float(np.linalg.norm(imgs[:, i - 1] - U[:, i - 1])) for i in retained]
    energy = float(np.trace(P.T @ cov @ P))
    total = float(np.trace(cov))
    return {"removed_pcs": removed, "retained_pcs": retained,
            "symmetry_max_abs_err": float(np.abs(P - P.T).max()),
            "idempotence_max_abs_err": float(np.abs(P @ P - P).max()),
            "rank": int(np.linalg.matrix_rank(P, tol=1e-8)), "expected_rank": len(retained),
            "removed_eigvec_image_norm_max": max(removed_norm, default=0.0),
            "retained_eigvec_change_max": max(retained_err, default=0.0),
            "energy": energy, "retained_energy_fraction": energy / total,
            "energy_from_eigenvalues": float(sum(np.asarray(U[:, i - 1] @ cov @ U[:, i - 1]) for i in retained))}
