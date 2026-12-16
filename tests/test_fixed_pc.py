"""Pilot 03 unit tests: fixed PC-removal projectors, the ten-band target and loss, pairing and decision rules.

Uses the committed training-only spectral fit (results/01_pilot/spectral/spectral_fit.json); CPU, seconds.
The same checks on real training batches run in scripts/13_checks_p03.py.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
import numpy as np
import pytest
import torch

from eo_pca_mae.config import REPO_ROOT, load_config, read_json
from eo_pca_mae.fixed_pc import is_candidate, primary_verdict
from eo_pca_mae.fixed_pc import test_check as geo_check
from eo_pca_mae.model import masked_loss, patchify
from eo_pca_mae.spectral import arm_matrix, pc_removal_projector, projection, projector_report
from eo_pca_mae.train import make_model

CFG = load_config("configs/pilot03.yaml")
FIT = read_json(REPO_ROOT / "results/01_pilot/spectral/spectral_fit.json")
U = np.asarray(FIT["eigenvectors_columns"], dtype=np.float64)
COV = np.asarray(FIT["covariance_standardized"], dtype=np.float64)
EV = np.asarray(FIT["eigenvalues"], dtype=np.float64)
R3 = np.asarray(FIT["random3"]["matrix"], dtype=np.float64)
ARMS = CFG["arms"]


def test_config_arms_and_inheritance():
    assert list(ARMS) == ["A", "D1", "D2", "D3", "D4", "D5"]
    assert CFG["train"]["checkpoint_epochs"] == [0, 10, 25, 50, 100]
    assert CFG["train"]["deterministic"] and CFG["train"]["seeds"] == [42, 43, 44]
    assert "arm_order_by_seed" not in CFG["train"]
    assert CFG["model"]["mask_hidden"] == 48 and CFG["train"]["batch_size"] == 256
    assert CFG["paths"]["runs_dir"].name == "03_fixed_pc_targets"


def test_eigen_order_and_bands():
    assert FIT["bands"] == ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
    assert np.all(np.diff(EV) < 0)
    assert np.allclose(U.T @ U, np.eye(10), atol=1e-12)


@pytest.mark.parametrize("arm", list(ARMS))
def test_projector_algebra_and_energy(arm):
    a = ARMS[arm]
    P = arm_matrix(a, U, R3)
    r = projector_report(P, U, COV, a["removed_pcs"])
    assert P.shape == (10, 10)
    assert r["symmetry_max_abs_err"] == 0.0
    assert r["idempotence_max_abs_err"] < 1e-12
    assert r["rank"] == r["expected_rank"] == 10 - len(a["removed_pcs"])
    assert r["removed_eigvec_image_norm_max"] < 1e-12 and r["retained_eigvec_change_max"] < 1e-12
    retained = [i for i in range(1, 11) if i not in a["removed_pcs"]]
    assert np.isclose(r["energy"], EV[[i - 1 for i in retained]].sum(), rtol=1e-10)
    assert abs(100 * r["retained_energy_fraction"] - a["expected_energy_pct"]) < 5e-4
    if arm == "A":
        assert np.array_equal(P, projection("identity", U, R3))  # legacy raw path, exactly


def test_specific_masks():
    P2 = pc_removal_projector(U, [1, 2])
    assert np.allclose(P2 @ U[:, 0], 0) and np.allclose(P2 @ U[:, 1], 0) and np.allclose(P2 @ U[:, 2], U[:, 2])
    P5 = pc_removal_projector(U, [1, 2, 3, 9, 10])
    kept = [i for i in range(10) if np.linalg.norm(P5 @ U[:, i] - U[:, i]) < 1e-12]
    assert kept == [3, 4, 5, 6, 7]  # zero-based: exactly PC4-8


def test_direct_projection_equals_explicit_pca_zero_inverse():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((500, 10)) @ np.linalg.cholesky(COV).T
    for arm, a in ARMS.items():
        P = arm_matrix(a, U, R3)
        z = x @ U
        z[:, [i - 1 for i in a["removed_pcs"]]] = 0.0
        assert np.allclose(x @ P, z @ U.T, atol=1e-12)
        zy = (x @ P) @ U
        assert np.abs(zy[:, [i - 1 for i in a["removed_pcs"]]]).max(initial=0) < 1e-12
        keep = [i - 1 for i in range(1, 11) if i not in a["removed_pcs"]]
        assert np.allclose(zy[:, keep], (x @ U)[:, keep], atol=1e-12)
        # FP32 copy as used in training
        Pf = torch.tensor(P, dtype=torch.float32)
        assert torch.allclose(torch.tensor(x, dtype=torch.float32) @ Pf, torch.tensor(x @ P, dtype=torch.float32),
                              atol=1e-5)


def test_target_alignment_after_flip_and_patchify():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 10, 64, 64, generator=g, dtype=torch.float64)
    P = torch.tensor(pc_removal_projector(U, [1, 2]))
    img_target = torch.einsum("bchw,cd->bdhw", x, P)  # project in image space first
    for flip in (lambda t: t, lambda t: t.flip(-1), lambda t: t.flip(-2)):
        assert torch.allclose(patchify(flip(x), 8) @ P, patchify(flip(img_target), 8), atol=1e-12)


def _batch(seed=0, b=4):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, 10, 64, 64, generator=g) * 0.5
    xp = patchify(x, 8)
    mask = torch.zeros(b, 64, dtype=torch.bool)
    for i in range(b):
        mask[i, torch.randperm(64, generator=g)[:48]] = True
    return xp, mask


def test_loss_full_objective_perturbations():
    xp, mask = _batch()
    cov = torch.tensor(COV, dtype=torch.float32)
    for arm, a in ARMS.items():
        P = torch.tensor(arm_matrix(a, U, R3), dtype=torch.float32)
        exact = (xp @ P).reshape(4, 64, 640)
        base = masked_loss(exact, xp, mask, P, cov)
        assert base.item() < 1e-10
        # Removed direction at one hidden pixel: loss must increase (prediction is not projected).
        b, q = map(int, torch.nonzero(mask)[0])
        for pc in a["removed_pcs"]:
            pert = exact.clone().reshape(4, 64, 64, 10)
            pert[b, q, 5] += 0.3 * torch.tensor(U[:, pc - 1], dtype=torch.float32)
            # exact increase: |0.3 u|^2 / (hidden pixels * energy)
            expected = 0.09 / (int(mask.sum()) * 64 * float(np.trace(P.double().T @ cov.double() @ P.double())))
            got = (masked_loss(pert.reshape(4, 64, 640), xp, mask, P, cov) - base).item()
            assert got == pytest.approx(expected, rel=1e-3)
        # Visible positions never matter.
        noisy = exact + 0.1 * torch.randn_like(exact)
        pert = noisy.clone()
        pert[~mask] += 25.0
        assert torch.equal(masked_loss(noisy, xp, mask, P, cov), masked_loss(pert, xp, mask, P, cov))


def test_identity_arm_matches_legacy_raw_target_loss_and_grads():
    xp, mask = _batch(3)
    cov = torch.tensor(COV, dtype=torch.float32)
    QA = torch.tensor(arm_matrix(ARMS["A"], U, R3), dtype=torch.float32)
    Qlegacy = torch.tensor(projection("identity", U, R3), dtype=torch.float32)
    grads = []
    for Q in (QA, Qlegacy):
        m = make_model(CFG, 10, 42)
        loss = masked_loss(m(xp, mask), xp, mask, Q, cov)
        loss.backward()
        grads.append((loss.detach(), [p.grad.clone() for p in m.parameters()]))
    assert torch.equal(grads[0][0], grads[1][0])
    assert all(torch.equal(a, b) for a, b in zip(grads[0][1], grads[1][1]))


def test_all_arms_share_shapes_init_and_first_prediction():
    xp, mask = _batch(5)
    models = {a: make_model(CFG, ARMS[a]["channels"], 42) for a in ARMS}
    shapes = {a: [tuple(p.shape) for p in m.parameters()] for a, m in models.items()}
    assert len({tuple(v) for v in shapes.values()}) == 1
    counts = {a: sum(p.numel() for p in m.parameters() if p.requires_grad) for a, m in models.items()}
    assert set(counts.values()) == {3_296_832}
    ref = models["A"].state_dict()
    with torch.no_grad():
        preds = {a: m(xp, mask) for a, m in models.items()}
    for a, m in models.items():
        assert all(torch.equal(ref[k], v) for k, v in m.state_dict().items())
        assert torch.equal(preds[a], preds["A"])


def test_projector_consumes_no_randomness():
    s_torch, s_np = torch.random.get_rng_state(), np.random.get_state()
    for a in ARMS.values():
        arm_matrix(a, U, R3)
    assert torch.equal(torch.random.get_rng_state(), s_torch)
    assert all(np.array_equal(x, y) if isinstance(x, np.ndarray) else x == y
               for x, y in zip(np.random.get_state(), s_np))


RULES = CFG["decision"]


@pytest.mark.parametrize("deltas,valid,expected", [
    ({42: 1.2, 43: 0.8, 44: 1.5}, True, "GO"),
    ({42: 2.5, 43: -0.1, 44: 1.0}, True, "REPLICATE"),     # mean >= 1 but one loss
    ({42: 0.6, 43: 0.5, 44: 0.4}, True, "REPLICATE"),      # mean 0.5
    ({42: 1.0, 43: 1.0, 44: -3.0}, True, "REPLICATE"),     # two seeds >= 1.0
    ({42: 0.4, 43: 0.3, 44: 0.2}, True, "NO-GO"),
    ({42: 0.99, 43: -0.5, 44: 0.2}, True, "NO-GO"),
    ({42: 3.0, 43: 3.0, 44: 3.0}, False, "INCONCLUSIVE"),
    ({42: 3.0, 43: 3.0}, True, "INCONCLUSIVE"),
])
def test_primary_verdict(deltas, valid, expected):
    assert primary_verdict(deltas, valid, RULES)["verdict"] == expected


def test_candidate_and_test_check():
    assert is_candidate({42: 1.1, 43: 0.2, 44: 1.8}, RULES)
    assert not is_candidate({42: 2.1, 43: -0.2, 44: 1.8}, RULES)
    assert geo_check("GO", {42: 0.8, 43: 0.9, 44: -0.1}, RULES)["final_verdict"] == "GO"
    assert geo_check("GO", {42: 0.4, 43: 0.4, 44: 0.4}, RULES)["final_verdict"] == "REPLICATE"
    assert geo_check("GO", {42: 2.0, 43: -0.1, 44: -0.1}, RULES)["final_verdict"] == "REPLICATE"
    assert geo_check("NO-GO", {42: 5.0, 43: 5.0, 44: 5.0}, RULES)["final_verdict"] == "NO-GO"
    assert geo_check("REPLICATE", {42: 5.0, 43: 5.0, 44: 5.0}, RULES)["final_verdict"] == "REPLICATE"
