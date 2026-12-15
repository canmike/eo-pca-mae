"""Keyed random streams for paired runs (plan Section 5, "Pairing").

Every random choice is drawn on the CPU from its own stream, keyed by (pretraining seed, stream, key), so it
does not depend on the arm, the device or what was drawn before:
    body_init  (seed)          shared patch embedding / encoder / decoder body
    head_init  (seed, d)       prediction head; arms with the same width d (B and C) start identical
    order      (seed, epoch)   shuffled data order
    flip       (seed, epoch)   per-sample horizontal / vertical flips, indexed by sample index
    mask       (seed, epoch)   per-sample 48-of-64 hidden patches, indexed by sample index
Masks and flips are tables indexed by sample index, so a sample gets the same mask and flips in an epoch
whatever batch it lands in.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch

STREAMS = {"body_init": 1, "head_init": 2, "order": 3, "flip": 4, "mask": 5}


def stream_seed(seed: int, stream: str, key: int = 0) -> int:
    state = np.random.SeedSequence([int(seed), STREAMS[stream], int(key)]).generate_state(2, dtype=np.uint32)
    return int(state[0]) << 31 | int(state[1]) >> 1  # 63-bit non-negative


def generator(seed: int, stream: str, key: int = 0) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(stream_seed(seed, stream, key))
    return g


def epoch_plan(seed: int, epoch: int, n: int, num_patches: int = 64, n_hidden: int = 48,
               flip_p: float = 0.5) -> dict[str, torch.Tensor]:
    """Order [n], flips [n, 2] bool (horizontal, vertical) and mask [n, L] bool (True = hidden), on CPU."""
    order = torch.randperm(n, generator=generator(seed, "order", epoch))
    flips = torch.rand(n, 2, generator=generator(seed, "flip", epoch)) < flip_p
    noise = torch.rand(n, num_patches, generator=generator(seed, "mask", epoch))
    hidden = torch.argsort(noise, dim=1)[:, :n_hidden]
    mask = torch.zeros(n, num_patches, dtype=torch.bool)
    mask.scatter_(1, hidden, True)
    return {"order": order, "flips": flips, "mask": mask}


def batch_fingerprint(ids: torch.Tensor, flips: torch.Tensor, mask: torch.Tensor) -> str:
    """Short hash of a batch's sample indices, flips and masks (for cross-arm pairing checks)."""
    h = hashlib.sha256()
    for t in (ids, flips, mask):
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def tensor_fingerprint(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def state_fingerprint(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]
