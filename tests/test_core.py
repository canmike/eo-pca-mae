"""Unit tests for the pilot's patch layout, loss, spectral basis, pairing, schedule and few-shot manifests.

Run: python -m pytest   (CPU, a few seconds). The data-dependent versions of the plan's required checks run
on the real training data in scripts/04_checks.py.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
import math

import numpy as np
import pytest
import torch

from eo_pca_mae.config import load_config
from eo_pca_mae.data import fewshot_indices
from eo_pca_mae.model import masked_loss, param_groups, patchify, unpatchify
from eo_pca_mae.randomness import epoch_plan, state_fingerprint
from eo_pca_mae.spectral import (fit_basis, gather_spectra, projection, random_orthonormal, sample_pixel_indices,
                                 target_energy)
from eo_pca_mae.train import lr_at, make_model

CFG = load_config()


def numbered(b=2, c=10, h=64, w=64):
    return torch.arange(b * c * h * w, dtype=torch.float64).reshape(b, c, h, w)


def test_patchify_roundtrip_and_layout():
    x = numbered()
    xp = patchify(x, 8)
    assert xp.shape == (2, 64, 64, 10)
    assert torch.equal(unpatchify(xp, 8, 8, 8), x)
    for b, patch, pix, ch in [(0, 0, 0, 0), (1, 9, 17, 3), (0, 63, 63, 9), (1, 7, 56, 5)]:
        gy, gx, py, px = patch // 8, patch % 8, pix // 8, pix % 8
        assert xp[b, patch, pix, ch] == x[b, ch, gy * 8 + py, gx * 8 + px]


def test_masked_target_points_to_hidden_pixels():
    x = numbered()
    xp = patchify(x, 8)
    plan = epoch_plan(42, 1, 2)
    mask = plan["mask"]
    target = xp[mask].float() @ torch.eye(10)
    hidden = [(b, p) for b in range(2) for p in range(64) if mask[b, p]]
    assert target.shape == (len(hidden), 64, 10) and len(hidden) == 96
    for row, (b, p) in enumerate(hidden[::7]):
        r = hidden.index((b, p))
        gy, gx = p // 8, p % 8
        assert target[r, 9, 4] == x[b, 4, gy * 8 + 1, gx * 8 + 1]


def spd(c=10, seed=0):
    a = np.random.default_rng(seed).standard_normal((c, 4 * c))
    s = a @ a.T / (4 * c)
    d = np.sqrt(np.diag(s))
    return s / np.outer(d, d)  # correlation matrix, like Sigma of standardized spectra


def test_projections_orthonormal_and_error_equality():
    cov = spd()
    evals, evecs = np.linalg.eigh(cov)
    evecs = evecs[:, ::-1]
    r3 = random_orthonormal(10, 3, 31415)
    for kind in ["identity", "pca_first3", "pca_last7", "random3", "pca_1-5", "pca_4-10"]:
        q = projection(kind, evecs, r3)
        assert np.allclose(q.T @ q, np.eye(q.shape[1]), atol=1e-12)
    assert np.allclose(np.hstack([projection("pca_first3", evecs, r3), projection("pca_last7", evecs, r3)]), evecs)
    # Raw squared error equals full-rank PCA squared error for jointly projected predictions and targets.
    g = torch.Generator().manual_seed(0)
    pred, tgt = torch.randn(500, 10, generator=g, dtype=torch.float64), torch.randn(500, 10, generator=g,
                                                                                   dtype=torch.float64)
    v = torch.from_numpy(evecs.copy())
    assert torch.allclose(((pred - tgt) ** 2).sum(), (((pred - tgt) @ v) ** 2).sum())
    # Energy of the full basis is tr(Sigma); PCA-3 + residual-7 add up.
    assert math.isclose(target_energy(np.eye(10), cov), np.trace(cov))
    assert math.isclose(target_energy(evecs[:, :3], cov) + target_energy(evecs[:, 3:], cov), np.trace(cov))


def test_loss_zero_predictor_exact_target_and_visible_invariance():
    cov = spd(seed=1)
    evecs = np.linalg.eigh(cov)[1][:, ::-1]
    chol = torch.from_numpy(np.linalg.cholesky(cov)).float()
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(64, 64, 64, 10, generator=g) @ chol.T)  # [B, L, P, C] with E[x x^T] = cov
    mask = epoch_plan(0, 1, 64)["mask"]
    covt = torch.from_numpy(cov).float()
    for q_np in [np.eye(10), evecs[:, :3], evecs[:, 3:], random_orthonormal(10, 3, 31415)]:
        q = torch.from_numpy(q_np.copy()).float()
        d = q.shape[1]
        zero = torch.zeros(64, 64, 64 * d)
        assert abs(masked_loss(zero, x, mask, q, covt).item() - 1.0) < 0.05
        exact = (x @ q).reshape(64, 64, 64 * d)
        assert masked_loss(exact, x, mask, q, covt).item() < 1e-10
        noisy = exact + 0.3 * torch.randn(exact.shape, generator=g)
        perturbed = noisy.clone()
        perturbed[~mask] += 100.0  # visible positions only
        assert torch.equal(masked_loss(noisy, x, mask, q, covt), masked_loss(perturbed, x, mask, q, covt))


def test_epoch_plan_masks_flips_and_determinism():
    a, b = epoch_plan(42, 3, 1000), epoch_plan(42, 3, 1000)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert (a["mask"].sum(1) == 48).all()
    assert sorted(a["order"].tolist()) == list(range(1000))
    c = epoch_plan(42, 4, 1000)
    assert not torch.equal(a["mask"], c["mask"]) and not torch.equal(a["order"], c["order"])
    # Sample-keyed: the table for the first 500 samples does not depend on how many samples there are.
    assert not torch.equal(epoch_plan(43, 3, 1000)["mask"], a["mask"])
    assert 0.45 < a["flips"].float().mean().item() < 0.55


def test_pairing_shared_body_and_heads():
    a, b, c, d = (make_model(CFG, ch, 42) for ch in (10, 3, 3, 7))
    body = lambda m: {k: v for k, v in m.state_dict().items() if not k.startswith("head.")}  # noqa: E731
    head = lambda m: {k: v for k, v in m.state_dict().items() if k.startswith("head.")}  # noqa: E731
    assert state_fingerprint(body(a)) == state_fingerprint(body(b)) == state_fingerprint(body(c)) == \
        state_fingerprint(body(d))
    assert state_fingerprint(head(b)) == state_fingerprint(head(c))
    assert state_fingerprint(body(make_model(CFG, 10, 43))) != state_fingerprint(body(a))
    # Global RNG untouched by initialization.
    torch.manual_seed(0)
    r1 = torch.rand(1)
    torch.manual_seed(0)
    make_model(CFG, 3, 42)
    assert torch.equal(torch.rand(1), r1)


def test_model_shapes_visible_tokens_and_overfit():
    torch.manual_seed(0)
    m = make_model(CFG, 3, 42)
    x = torch.randn(4, 10, 64, 64)
    xp = patchify(x, 8)
    plan = epoch_plan(42, 1, 4)
    mask = plan["mask"]
    ids = m.visible_ids(mask)
    assert ids.shape == (4, 16) and not mask.gather(1, ids).any()
    assert (ids.diff(dim=1) > 0).all()
    pred = m(xp, mask)
    assert pred.shape == (4, 64, 64 * 3)
    assert m.embed(xp).shape == (4, 192)
    q = torch.from_numpy(random_orthonormal(10, 3, 0)).float()
    cov = torch.eye(10)
    opt = torch.optim.AdamW(param_groups(m, 0.05), lr=1e-3)
    losses = []
    for _ in range(30):
        loss = masked_loss(m(xp, mask), xp, mask, q, cov)
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.8 * losses[0]


def test_no_weight_decay_on_bias_and_norm():
    m = make_model(CFG, 10, 42)
    groups = param_groups(m, 0.05)
    names = {id(p): n for n, p in m.named_parameters()}
    nd = [names[id(p)] for p in groups[1]["params"]]
    assert all(n.endswith(".bias") or "norm" in n for n in nd)
    assert "mask_token" in [names[id(p)] for p in groups[0]["params"]]


def test_lr_schedule():
    total, warm, peak = 6300, 630, 1.5e-4
    lrs = [lr_at(s, total, warm, peak) for s in range(total)]
    assert lrs[0] == pytest.approx(peak / warm) and lrs[warm - 1] == pytest.approx(peak)
    assert max(lrs) == pytest.approx(peak) and lrs[-1] == pytest.approx(0.0, abs=1e-15)
    assert all(a >= b for a, b in zip(lrs[warm:], lrs[warm + 1:]))


def test_pixel_sampling_and_basis():
    idx = sample_pixel_indices(2100, 4096, 64, 2026)
    assert idx.shape == (2100, 64) and all(len(set(r)) == 64 for r in idx)
    one = np.argsort(np.random.default_rng(2026).random((2100, 4096)), axis=1, kind="stable")[:, :64]
    assert np.array_equal(idx, one)  # chunking does not change the draw
    rng = np.random.default_rng(0)
    x = rng.integers(0, 5000, size=(30, 10, 64, 64)).astype(np.uint16)
    sp = gather_spectra(x, idx[:30])
    assert sp.shape == (30 * 64, 10)
    assert sp[64 + 5, 3] == x[1, 3].reshape(-1)[idx[1, 5]]
    fit = fit_basis(sp)
    assert np.trace(fit["cov"]) == pytest.approx(10.0)
    assert np.all(np.diff(fit["eigenvalues"]) <= 0)
    assert np.allclose(fit["eigenvectors"].T @ fit["eigenvectors"], np.eye(10), atol=1e-12)
    assert fit["cumulative_explained_variance"][-1] == pytest.approx(1.0)


def test_fewshot_nested():
    y = np.repeat(np.arange(10), 150)
    s = fewshot_indices(y, 10, [10, 100], 101)
    assert len(s[10]) == 100 and len(s[100]) == 1000
    assert set(s[10]) <= set(s[100])
    assert all((y[s[10]] == c).sum() == 10 for c in range(10))
    assert np.array_equal(s[10], fewshot_indices(y, 10, [10, 100], 101)[10])
