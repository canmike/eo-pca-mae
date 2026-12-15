"""EuroSAT-Spatial imagery: verified per-split caches, standardization and few-shot manifests.

Cache layout (written by scripts/01_prepare_data.py) in <data_root>/cache/:
    <split>_x.npy    uint16 [N, 10, 64, 64], bands in configs/pilot.yaml order
    <split>_y.npy    int64 [N], label index in the config's class order
    <split>_ids.txt  one sample ID (GeoTIFF stem, e.g. AnnualCrop_1) per line; line number = sample index

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Split:
    name: str
    x: np.ndarray        # uint16 [N, C, H, W] (memory map)
    y: np.ndarray        # int64 [N]
    ids: list[str]

    def __len__(self) -> int:
        return len(self.ids)


def cache_files(cache_dir: str | Path, split: str) -> dict[str, Path]:
    d = Path(cache_dir)
    return {"x": d / f"{split}_x.npy", "y": d / f"{split}_y.npy", "ids": d / f"{split}_ids.txt"}


def load_split(cache_dir: str | Path, split: str, mmap: bool = True) -> Split:
    f = cache_files(cache_dir, split)
    x = np.load(f["x"], mmap_mode="r" if mmap else None)
    y = np.load(f["y"])
    ids = f["ids"].read_text().split()
    if not (len(ids) == len(y) == x.shape[0]):
        raise ValueError(f"inconsistent cache for split {split}: {len(ids)} ids, {len(y)} labels, {x.shape}")
    return Split(split, x, y, ids)


def standardize(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """(s - mu) / sigma per band; x is [N, C, H, W] (any numeric dtype); returns float32."""
    mu = np.asarray(mu, dtype=np.float64).reshape(1, -1, 1, 1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(1, -1, 1, 1)
    return ((x.astype(np.float64) - mu) / sigma).astype(np.float32)


def standardize_chunked(x: np.ndarray, mu, sigma, chunk: int = 2048) -> np.ndarray:
    out = np.empty(x.shape, dtype=np.float32)
    for i in range(0, x.shape[0], chunk):
        out[i:i + chunk] = standardize(np.asarray(x[i:i + chunk]), mu, sigma)
    return out


def fewshot_indices(y: np.ndarray, n_classes: int, shots: list[int], seed: int) -> dict[int, np.ndarray]:
    """Nested few-shot subsets of the training set for one sample seed.

    One permutation per class (numpy default_rng(seed), classes in label order); a k-shot subset takes the
    first k of every class permutation, so smaller budgets are prefixes of larger ones.
    """
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(np.flatnonzero(y == c)) for c in range(n_classes)]
    out = {}
    for k in sorted(shots):
        if any(len(p) < k for p in perms):
            raise ValueError(f"a class has fewer than {k} training examples")
        out[k] = np.concatenate([p[:k] for p in perms])
    return out
