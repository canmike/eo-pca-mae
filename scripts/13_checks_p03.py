"""Pilot 03 step (CPU, before any GPU): acceptance tests of the fixed PC-removal targets on real training data.

    jobs/submit.sh --job-name=p03-checks jobs/cpu.sbatch scripts/13_checks_p03.py

Plan Section 5 ("Acceptance tests before full training") and Section 8.1-8.2:
  0. inputs: caches, pixel sample, mu/sigma/covariance/eigenvectors identical to pilot 01's committed fit;
     band order and descending eigenvalues
  1. projector algebra per arm: P = P^T, P^2 = P, rank, retained energy (recomputed vs plan table), D2 keeps PC3,
     D5 keeps exactly PC4-8; A is the legacy identity
  2. direct projection == explicit PCA, zeroing, inverse PCA on real hidden pixels (float64 and FP32); removed
     scores ~0, retained scores unchanged; projection commutes with the shared flips and patchify
  3. loss: identity target == legacy raw target/loss/gradients; perturbing an exact prediction along a removed
     eigenvector at a hidden pixel raises the loss; visible perturbations change nothing; zero predictor ~1 on
     representative training batches; FP32 on-device normalizer vs float64
  4. per arm on one identical batch (seed-42 init, before any step): initial prediction energy, normalized loss,
     encoder gradient norm; identical first predictions, parameter shapes and counts
  5. fixed tiny batch: finite gradients and a decreasing loss (throwaway models, nothing reused)
  6. hashes of the initial full model and of the 100-epoch order/flip/mask schedules per seed
  7. figure: targets of the same training chips across arms, signed, one symmetric scale per chip
Writes results/03_fixed_pc_targets/checks/{checks.json, projectors.json, projectors.npz, arm_table.csv,
targets_visual.png} and the resolved config (results/03_fixed_pc_targets/config_resolved.json).

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from eo_pca_mae.config import (add_config_arg, load_config, provenance, read_json, results_path,  # noqa: E402
                               sha256_array, sha256_file, write_json)
from eo_pca_mae.data import load_split, standardize_chunked  # noqa: E402
from eo_pca_mae.model import masked_loss, param_groups, patchify  # noqa: E402
from eo_pca_mae.randomness import epoch_plan, state_fingerprint, tensor_fingerprint  # noqa: E402
from eo_pca_mae.spectral import arm_matrix, projection, projector_report  # noqa: E402
from eo_pca_mae.train import make_batch, make_model  # noqa: E402

ENCODER_PREFIXES = ("patch_embed.", "blocks.", "norm.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    ap.set_defaults(config="configs/pilot03.yaml")
    args = ap.parse_args()
    t_job = time.time()
    torch.set_num_threads(max(1, len(__import__("os").sched_getaffinity(0))))
    cfg = load_config(args.config)
    tc, mc = cfg["train"], cfg["model"]
    p, L, bs, n_hidden = mc["patch_size"], (mc["image_size"] // mc["patch_size"]) ** 2, tc["batch_size"], mc["mask_hidden"]
    write_json(results_path(cfg, "config_resolved.json"), provenance(cfg))
    checks: dict = {}
    ok = True

    def record(name: str, passed: bool, **info) -> None:
        nonlocal ok
        ok &= bool(passed)
        checks[name] = {"passed": bool(passed), **info}
        print(f"[{'PASS' if passed else 'FAIL'}] {name}", flush=True)

    # 0. Inputs identical to pilot 01's committed training-only fit.
    ref = cfg["paths"]["results"].parent.parent / cfg["reference_results_dir"]
    fit_path = ref / "spectral" / "spectral_fit.json"
    fit = read_json(fit_path)
    integ = read_json(ref / "data" / "integrity.json")["splits"]
    sp = np.load(cfg["paths"]["cache_dir"] / "spectral.npz")
    U = np.asarray(fit["eigenvectors_columns"], dtype=np.float64)
    cov = np.asarray(fit["covariance_standardized"], dtype=np.float64)
    ev = np.asarray(fit["eigenvalues"], dtype=np.float64)
    tr = load_split(cfg["paths"]["cache_dir"], "train")
    same = {"train_x": sha256_array(np.asarray(tr.x)) == integ["train"]["cache_x_sha256"],
            "train_y": sha256_array(tr.y) == integ["train"]["cache_y_sha256"],
            "pixel_indices": sha256_array(sp["pixel_indices"]) == fit["sampling"]["pixel_indices_sha256"],
            "n_spectra_1036800_from_16200_images": fit["sampling"]["n_spectra"] == 1_036_800
            and fit["sampling"]["n_images"] == 16_200,
            "cache_fit_equals_committed_fit": bool(
                np.array_equal(sp["mu"], np.array(fit["standardization"]["mu"]))
                and np.array_equal(sp["sigma"], np.array(fit["standardization"]["sigma"]))
                and np.array_equal(sp["cov"], cov) and np.array_equal(sp["eigenvectors"], U)
                and np.array_equal(sp["eigenvalues"], ev)),
            "band_order": fit["bands"] == cfg["data"]["bands"],
            "eigenvalues_descending": bool(np.all(np.diff(ev) < 0)),
            "eigenvectors_orthonormal": bool(np.abs(U.T @ U - np.eye(10)).max() < 1e-12)}
    record("inputs_identical_to_pilot01_fit", all(same.values()), spectral_fit=str(fit_path),
           spectral_fit_sha256=sha256_file(fit_path), **same)

    # 1. Projector algebra and energy.
    arms = cfg["arms"]
    P64 = {a: arm_matrix(v, U, np.asarray(fit["random3"]["matrix"])) for a, v in arms.items()}
    reports, table = {}, []
    alg_ok = True
    for a, v in arms.items():
        r = projector_report(P64[a], U, cov, v["removed_pcs"])
        reports[a] = r
        pct = 100 * r["retained_energy_fraction"]
        alg_ok &= (r["symmetry_max_abs_err"] == 0 and r["idempotence_max_abs_err"] < 1e-12
                   and r["rank"] == r["expected_rank"] and r["removed_eigvec_image_norm_max"] < 1e-12
                   and r["retained_eigvec_change_max"] < 1e-12 and abs(pct - v["expected_energy_pct"]) < 5e-4)
        table.append({"arm": a, "name": v["name"], "removed_pcs": " ".join(map(str, v["removed_pcs"])) or "none",
                      "retained_pcs": " ".join(map(str, r["retained_pcs"])), "rank": r["rank"],
                      "retained_energy": r["energy"], "retained_energy_pct": pct,
                      "plan_energy_pct": v["expected_energy_pct"]})
    keep = lambda a: [i for i in range(10) if np.linalg.norm(P64[a] @ U[:, i] - U[:, i]) < 1e-12]  # noqa: E731
    specific = {"A_is_legacy_identity": bool(np.array_equal(P64["A"], projection("identity", U, None))),
                "D2_removes_PC1_PC2_keeps_PC3": keep("D2") == list(range(2, 10)),
                "D5_keeps_exactly_PC4_8": keep("D5") == [3, 4, 5, 6, 7]}
    record("projector_symmetric_idempotent_rank_energy", alg_ok and all(specific.values()),
           per_arm=reports, **specific)
    pd.DataFrame(table).to_csv(results_path(cfg, "checks", "arm_table.csv"), index=False)
    np.savez(results_path(cfg, "checks", "projectors.npz"), **{a: P64[a] for a in arms})
    write_json(results_path(cfg, "checks", "projectors.json"),
               {"spectral_fit": str(fit_path), "eigenvalues": ev, "arms": {a: {**reports[a], "P": P64[a],
                "P_fp32_sha256": sha256_array(P64[a].astype(np.float32))} for a in arms}})

    # 2. Direct projection vs explicit PCA on real hidden pixels after flips and patchify.
    x_train = torch.from_numpy(standardize_chunked(tr.x[:4096], sp["mu"], sp["sigma"]))
    plan1 = epoch_plan(42, 1, tr.x.shape[0], L, n_hidden, tc["flip_p"])
    first = plan1["order"][:bs]
    first_small = first[first < 4096][:64]  # images available in the loaded subset, in epoch-1 order
    xp = make_batch(x_train, first_small, plan1["flips"][first_small], p).double()
    mk = plan1["mask"][first_small]
    Ut = torch.tensor(U)
    pca_ok, pca_info = True, {}
    for a, v in arms.items():
        P = torch.tensor(P64[a])
        hid = xp[mk]                                    # [N, 64, 10] hidden pixels
        direct = hid @ P
        z = hid @ Ut
        rm = [i - 1 for i in v["removed_pcs"]]
        kp = [i for i in range(10) if i not in rm]
        z0 = z.clone()
        z0[..., rm] = 0
        explicit = z0 @ Ut.T
        zy = direct @ Ut
        d32 = (hid.float() @ P.float()).double()
        info = {"direct_vs_explicit_f64": float((direct - explicit).abs().max()),
                "removed_scores_max_abs": float(zy[..., rm].abs().max()) if rm else 0.0,
                "retained_scores_change_max": float((zy[..., kp] - z[..., kp]).abs().max()),
                "fp32_vs_f64_max_abs": float((d32 - direct).abs().max())}
        # alignment: project the flipped image in image space, then patchify -> same as patchify -> project
        imgs = x_train[first_small].double()
        imgs = torch.where(plan1["flips"][first_small][:, 0, None, None, None], imgs.flip(-1), imgs)
        imgs = torch.where(plan1["flips"][first_small][:, 1, None, None, None], imgs.flip(-2), imgs)
        img_t = patchify(torch.einsum("bchw,cd->bdhw", imgs, P), p)[mk]
        info["image_space_alignment_max_abs"] = float((img_t - direct).abs().max())
        pca_ok &= (info["direct_vs_explicit_f64"] < 1e-10 and info["removed_scores_max_abs"] < 1e-10
                   and info["retained_scores_change_max"] < 1e-10 and info["fp32_vs_f64_max_abs"] < 1e-4
                   and info["image_space_alignment_max_abs"] < 1e-10)
        pca_info[a] = info
    record("direct_projection_equals_explicit_pca_and_alignment", pca_ok, n_hidden_pixels=int(mk.sum()) * 64,
           per_arm=pca_info)

    # 3. Loss checks.
    covt = torch.tensor(cov, dtype=torch.float32)
    Pt = {a: torch.tensor(P64[a], dtype=torch.float32) for a in arms}
    x32 = xp.float()
    energy_fp32 = {a: float((Pt[a].T @ covt @ Pt[a]).trace()) for a in arms}
    energy_rel = {a: abs(energy_fp32[a] - reports[a]["energy"]) / reports[a]["energy"] for a in arms}
    record("fp32_normalizer_matches_float64", max(energy_rel.values()) < 1e-5, relative_error=energy_rel,
           energy_fp32=energy_fp32)
    # Identity target == legacy raw path: loss and gradients on a fixed batch.
    Qlegacy = torch.tensor(projection("identity", U, None), dtype=torch.float32)
    res = []
    for Q in (Pt["A"], Qlegacy):
        m = make_model(cfg, 10, 42)
        loss = masked_loss(m(x32[:8], mk[:8]), x32[:8], mk[:8], Q, covt)
        loss.backward()
        res.append((loss.detach(), [q.grad.clone() for q in m.parameters()]))
    record("identity_target_equals_legacy_raw_loss_and_grads",
           torch.equal(res[0][0], res[1][0]) and all(torch.equal(g, h) for g, h in zip(res[0][1], res[1][1])),
           loss=float(res[0][0]))
    pert_ok, pert_info = True, {}
    b0, q0 = map(int, torch.nonzero(mk)[0])
    for a, v in arms.items():
        exact = (x32 @ Pt[a]).reshape(x32.shape[0], L, -1)
        base = masked_loss(exact, x32, mk, Pt[a], covt)
        ups = []
        for pc in v["removed_pcs"]:
            pert = exact.clone().reshape(x32.shape[0], L, 64, 10)
            pert[b0, q0, 17] += 0.5 * torch.tensor(U[:, pc - 1], dtype=torch.float32)
            ups.append(float(masked_loss(pert.reshape_as(exact), x32, mk, Pt[a], covt) - base))
        noisy = exact + 0.2 * torch.randn(exact.shape, generator=torch.Generator().manual_seed(0))
        pv = noisy.clone()
        pv[~mk] += 50.0
        vis = torch.equal(masked_loss(noisy, x32, mk, Pt[a], covt), masked_loss(pv, x32, mk, Pt[a], covt))
        pert_ok &= float(base) < 1e-10 and all(u > 0 for u in ups) and vis
        pert_info[a] = {"exact_loss": float(base), "removed_direction_increase": ups, "visible_unchanged": vis}
    record("perturbation_removed_direction_raises_visible_ignored", pert_ok, per_arm=pert_info)
    # Zero predictor on the first 10 real batches of epoch 1 (seed 42) - full training set needed.
    x_full = torch.from_numpy(standardize_chunked(tr.x, sp["mu"], sp["sigma"]))
    zero = {}
    for a in arms:
        vals = []
        for b in range(10):
            ids = plan1["order"][b * bs:(b + 1) * bs]
            xb = make_batch(x_full, ids, plan1["flips"][ids], p)
            vals.append(float(masked_loss(torch.zeros(bs, L, 640), xb, plan1["mask"][ids], Pt[a], covt)))
        zero[a] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
    record("zero_predictor_loss_near_1", all(0.8 < z["mean"] < 1.2 for z in zero.values()),
           zero_predictor_normalized_loss=zero)

    # 4. Identical first batch, seed-42 init: first predictions, initial prediction energy, loss, grad norm.
    ids = plan1["order"][:bs]
    xb, mb = make_batch(x_full, ids, plan1["flips"][ids], p), plan1["mask"][ids]
    init, shapes = {}, {}
    pred_fp = {}
    for a in arms:
        m = make_model(cfg, arms[a]["channels"], 42)
        shapes[a] = [(k, tuple(t.shape)) for k, t in m.named_parameters()]
        pred = m(xb, mb)
        pred_fp[a] = tensor_fingerprint(pred)
        loss = masked_loss(pred, xb, mb, Pt[a], covt)
        loss.backward()
        enc = torch.sqrt(sum((q.grad.double() ** 2).sum() for k, q in m.named_parameters()
                             if k.startswith(ENCODER_PREFIXES)))
        tot = torch.sqrt(sum((q.grad.double() ** 2).sum() for q in m.parameters()))
        ph = pred.detach()[mb].reshape(-1, 10)
        init[a] = {"normalized_loss": float(loss), "encoder_grad_norm": float(enc), "total_grad_norm": float(tot),
                   "pred_energy_per_pixel_hidden": float((ph ** 2).sum(-1).mean()),
                   "pred_energy_in_retained_subspace": float(((ph @ Pt[a]) ** 2).sum(-1).mean()),
                   "target_energy_per_pixel_hidden": float(((xb[mb].reshape(-1, 10) @ Pt[a]) ** 2).sum(-1).mean()),
                   "full_model_fingerprint": state_fingerprint(m.state_dict()),
                   "trainable_params": sum(q.numel() for q in m.parameters() if q.requires_grad)}
        del m
    record("identical_shapes_init_and_first_predictions",
           len({str(v) for v in shapes.values()}) == 1 and len(set(pred_fp.values())) == 1
           and len({v["full_model_fingerprint"] for v in init.values()}) == 1
           and {v["trainable_params"] for v in init.values()} == {3_296_832},
           first_prediction_fp=pred_fp, initial_state_per_arm=init)

    # 5. Fixed tiny batch: finite gradients, decreasing loss (throwaway models; global RNG untouched).
    tiny = {}
    rng_before = torch.random.get_rng_state()
    for a in arms:
        m = make_model(cfg, 10, 42)
        opt = torch.optim.AdamW(param_groups(m, tc["weight_decay"]), lr=1e-3, betas=tuple(tc["betas"]))
        xs, ms = xb[:16], mb[:16]
        losses, finite = [], True
        for _ in range(100):
            loss = masked_loss(m(xs, ms), xs, ms, Pt[a], covt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            finite &= all(bool(torch.isfinite(q.grad).all()) for q in m.parameters() if q.grad is not None)
            opt.step()
            losses.append(float(loss))
        tiny[a] = {"first": losses[0], "last": losses[-1], "finite_grads": finite}
        del m, opt
    record("tiny_batch_finite_grads_and_loss_decreases",
           all(v["finite_grads"] and v["last"] < 0.7 * v["first"] for v in tiny.values())
           and torch.equal(rng_before, torch.random.get_rng_state()), tiny_batch=tiny)

    # 6. Initial model and schedule hashes per seed (all arms share them).
    sched = {}
    for seed in tc["seeds"]:
        h = hashlib.sha256()
        for e in range(1, tc["epochs"] + 1):
            pl = epoch_plan(seed, e, tr.x.shape[0], L, n_hidden, tc["flip_p"])
            for t in (pl["order"], pl["flips"], pl["mask"]):
                h.update(t.numpy().tobytes())
        m = make_model(cfg, 10, seed)
        sched[str(seed)] = {"schedule_sha256": h.hexdigest(), "initial_full_model": state_fingerprint(m.state_dict()),
                            "initial_body": state_fingerprint({k: v for k, v in m.state_dict().items()
                                                               if not k.startswith("head.")})}
    record("schedules_and_initial_models_hashed", True, by_seed=sched)

    # 7. Visual check: targets of the same training chips across arms (signed, std units).
    chips = first_small[:3]
    xc = x_train[chips].double()
    bands = cfg["data"]["bands"]
    show = [bands.index("B04"), bands.index("B08"), bands.index("B11")]
    fig, axes = plt.subplots(len(chips) * len(show), len(arms) + 1, figsize=(2.1 * (len(arms) + 1),
                                                                             2.0 * len(chips) * len(show)))
    for ci in range(len(chips)):
        tgt = {a: torch.einsum("chw,cd->dhw", xc[ci], torch.tensor(P64[a])).numpy() for a in arms}
        for bi, band in enumerate(show):
            row = ci * len(show) + bi
            ax = axes[row, 0]
            ax.imshow(xc[ci, band].numpy(), cmap="RdBu_r", vmin=-3, vmax=3)
            ax.set_ylabel(f"chip {int(chips[ci])}\n{bands[band]}", fontsize=7)
            if row == 0:
                ax.set_title("input x (±3)", fontsize=8)
            # one symmetric scale per chip and band across all D arms (A shown on the same scale as x)
            vmax = max(np.abs(tgt[a][band]).max() for a in arms if a != "A")
            for j, a in enumerate(arms):
                axx = axes[row, j + 1]
                lim = 3 if a == "A" else vmax
                axx.imshow(tgt[a][band], cmap="RdBu_r", vmin=-lim, vmax=lim)
                if row == 0:
                    axx.set_title(f"{a} target", fontsize=8)
                axx.set_xlabel(f"±{lim:.2f}", fontsize=6, labelpad=1)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Pilot 03 targets y = P x (standardized units, signed; colour limits under each panel)", fontsize=9)
    fig.tight_layout()
    fig.savefig(results_path(cfg, "checks", "targets_visual.png"), dpi=110)
    plt.close(fig)

    write_json(results_path(cfg, "checks", "checks.json"),
               {"all_passed": ok, "checks": checks, "provenance": provenance(cfg, seconds=time.time() - t_job)})
    print(f"all checks passed: {ok}; {time.time() - t_job:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
