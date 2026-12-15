"""Step 4 (GPU, short): the plan's required checks on real training data, then a throughput benchmark.

    jobs/submit.sh --job-name=p01-checks --partition=hpda2_testgpu --time=00:20:00 jobs/gpu.sbatch scripts/04_checks.py

Checks (plan Section 5, "Required checks before long runs"):
  1. patchify/unpatchify round trip of a numbered image; masked targets point to the right pixel and band
  2. Q^T Q = I for every arm; raw squared error == full-rank PCA squared error for jointly projected tensors
  3. zero predictor -> normalized loss ~1 on representative training batches (real flips and masks);
     exact targets -> 0; perturbing predictions at visible positions leaves the loss unchanged
  4. finite gradients and a decreasing loss on a fixed tiny batch with a fixed mask (throwaway model)
  5. pairing: identical shared-body init across arms, identical B/C heads, identical first batches
Benchmark: per arm, untimed warm-up then two timed epochs that follow the real schedule (epochs 1-2, real LR),
plus one embedding extraction of train+val; gives the cost estimate for the budget. Nothing here is reused by
the real runs (fresh models, fresh optimizers). Writes results/01_pilot/checks/{checks,benchmark}.json.

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch

from eo_pca_mae.config import add_config_arg, load_config, provenance, results_path, write_json
from eo_pca_mae.data import load_split, standardize_chunked
from eo_pca_mae.model import body_state, masked_loss, param_groups, patchify, unpatchify
from eo_pca_mae.randomness import batch_fingerprint, epoch_plan, state_fingerprint, tensor_fingerprint
from eo_pca_mae.spectral import projection
import copy
import shutil

from eo_pca_mae.config import read_json, sha256_array
from eo_pca_mae.train import configure_determinism, extract_embeddings, lr_at, make_batch, make_model, train_run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    args = ap.parse_args()
    t_job = time.time()
    cfg = load_config(args.config)
    determinism = configure_determinism(cfg)
    dev = torch.device("cuda")
    tc, mc = cfg["train"], cfg["model"]
    p, L, bs = mc["patch_size"], 64, tc["batch_size"]
    sp = np.load(cfg["paths"]["cache_dir"] / "spectral.npz")
    cov = sp["cov"]
    covt = torch.tensor(cov, dtype=torch.float32, device=dev)
    Qs = {a: projection(v["projection"], sp["eigenvectors"], sp["random3"]) for a, v in cfg["arms"].items()}
    t0 = time.time()
    tr = load_split(cfg["paths"]["cache_dir"], "train")
    va = load_split(cfg["paths"]["cache_dir"], "val")
    x_train = torch.from_numpy(standardize_chunked(tr.x, sp["mu"], sp["sigma"])).to(dev)
    x_val = torch.from_numpy(standardize_chunked(va.x, sp["mu"], sp["sigma"])).to(dev)
    load_s = time.time() - t0
    n = x_train.shape[0]
    checks: dict = {}
    ok = True

    def record(name: str, passed: bool, **info) -> None:
        nonlocal ok
        ok &= bool(passed)
        checks[name] = {"passed": bool(passed), **info}
        print(f"[{'PASS' if passed else 'FAIL'}] {name} {info if info else ''}", flush=True)

    # 0. Pilot 02+: inputs must be the reference pilot's inputs (no refit, no re-sampling).
    if cfg.get("reference_results_dir"):
        ref = cfg["paths"]["results"].parent.parent / cfg["reference_results_dir"]
        integ = read_json(ref / "data" / "integrity.json")["splits"]
        fit = read_json(ref / "spectral" / "spectral_fit.json")
        same = {"train_x": sha256_array(np.asarray(tr.x)) == integ["train"]["cache_x_sha256"],
                "val_x": sha256_array(np.asarray(va.x)) == integ["val"]["cache_x_sha256"],
                "train_y": sha256_array(tr.y) == integ["train"]["cache_y_sha256"],
                "val_y": sha256_array(va.y) == integ["val"]["cache_y_sha256"],
                "pixel_indices": sha256_array(sp["pixel_indices"]) == fit["sampling"]["pixel_indices_sha256"],
                "mu_sigma_cov_eig": bool(np.array_equal(sp["mu"], np.array(fit["standardization"]["mu"]))
                                         and np.array_equal(sp["sigma"], np.array(fit["standardization"]["sigma"]))
                                         and np.array_equal(sp["cov"], np.array(fit["covariance_standardized"]))
                                         and np.array_equal(sp["eigenvectors"], np.array(fit["eigenvectors_columns"]))
                                         and np.array_equal(sp["random3"], np.array(fit["random3"]["matrix"])))}
        record("inputs_identical_to_reference_pilot", all(same.values()), reference=str(ref), **same)

    # 1. Patch layout with a numbered image.
    num = torch.arange(2 * 10 * 64 * 64, dtype=torch.float64, device=dev).reshape(2, 10, 64, 64)
    xp = patchify(num, p)
    rt = torch.equal(unpatchify(xp, p, 8, 8), num)
    plan1 = epoch_plan(42, 1, n, L, mc["mask_hidden"], tc["flip_p"])
    m2 = plan1["mask"][:2].to(dev)
    tgt = xp[m2] @ torch.eye(10, dtype=torch.float64, device=dev)
    hidden = [(b, q) for b in range(2) for q in range(64) if m2[b, q]]
    good = all(tgt[r, pix, ch].item() == num[b, ch, (q // 8) * 8 + pix // 8, (q % 8) * 8 + pix % 8].item()
               for r, (b, q) in enumerate(hidden) for pix in (0, 9, 63) for ch in (0, 7, 9))
    record("patchify_roundtrip_and_masked_target_mapping", rt and good and len(hidden) == 96,
           hidden_per_image=[int(m2[0].sum()), int(m2[1].sum())])

    # 2. Orthonormality and error equality.
    qtq = {a: float(np.abs(q.T @ q - np.eye(q.shape[1])).max()) for a, q in Qs.items()}
    xb = patchify(x_train[:64], p).reshape(-1, 10).double()
    pr = xb + torch.randn_like(xb)
    V = torch.tensor(sp["eigenvectors"], dtype=torch.float64, device=dev)
    raw_se, pca_se = ((pr - xb) ** 2).sum().item(), (((pr - xb) @ V) ** 2).sum().item()
    record("QtQ_identity_and_raw_equals_fullrank_pca_error", max(qtq.values()) < 1e-10
           and abs(raw_se - pca_se) / raw_se < 1e-10, QtQ_max_abs_err=qtq, raw_se=raw_se, pca_se=pca_se)

    # 3. Loss behaviour on representative training batches (first 10 batches of epoch 1, real flips/masks).
    order, flips, mask = plan1["order"].to(dev), plan1["flips"].to(dev), plan1["mask"].to(dev)
    zero_losses, exact_ok, visible_ok = {}, True, True
    for a, q in Qs.items():
        qt = torch.tensor(q, dtype=torch.float32, device=dev)
        d = q.shape[1]
        vals = []
        for b in range(10):
            ids = order[b * bs:(b + 1) * bs]
            xpb, mb = make_batch(x_train, ids, flips[ids], p), mask[ids]
            vals.append(masked_loss(torch.zeros(bs, L, 64 * d, device=dev), xpb, mb, qt, covt).item())
            exact = (xpb @ qt).reshape(bs, L, 64 * d)
            exact_ok &= masked_loss(exact, xpb, mb, qt, covt).item() < 1e-8
            noisy = exact + 0.5 * torch.randn_like(exact)
            pert = noisy.clone()
            pert[~mb] += 50.0
            visible_ok &= torch.equal(masked_loss(noisy, xpb, mb, qt, covt), masked_loss(pert, xpb, mb, qt, covt))
        zero_losses[a] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}
    record("zero_predictor_loss_near_1", all(0.8 < v["mean"] < 1.2 for v in zero_losses.values()),
           zero_predictor_normalized_loss=zero_losses)
    record("exact_targets_zero_loss", exact_ok)
    record("visible_perturbation_leaves_loss_unchanged", visible_ok)

    # 4. Fixed tiny batch, fixed mask: finite gradients and decreasing loss (throwaway model + optimizer).
    tiny = {}
    for a in ("A", "B"):
        qt = torch.tensor(Qs[a], dtype=torch.float32, device=dev)
        m = make_model(cfg, Qs[a].shape[1], 42).to(dev).train()
        opt = torch.optim.AdamW(param_groups(m, tc["weight_decay"]), lr=1e-3, betas=tuple(tc["betas"]), fused=True)
        ids = order[:32]
        xpb, mb = make_batch(x_train, ids, flips[ids], p), mask[ids]
        losses, finite = [], True
        for _ in range(150):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = m(xpb, mb)
            loss = masked_loss(pred, xpb, mb, qt, covt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            finite &= all(bool(torch.isfinite(g.grad).all()) for g in m.parameters() if g.grad is not None)
            opt.step()
            losses.append(loss.item())
        tiny[a] = {"first": losses[0], "last": losses[-1], "finite_grads": finite}
        del m, opt
    record("tiny_batch_finite_grads_and_loss_decreases",
           all(v["finite_grads"] and v["last"] < 0.7 * v["first"] for v in tiny.values()), tiny_batch=tiny)

    # 5. Pairing.
    models = {a: make_model(cfg, q.shape[1], 42) for a, q in Qs.items()}
    bodies = {a: state_fingerprint(body_state(m)) for a, m in models.items()}
    heads = {a: state_fingerprint({k: v for k, v in m.state_dict().items() if k.startswith("head.")})
             for a, m in models.items()}
    fb = {a: batch_fingerprint(plan1["order"][:bs], plan1["flips"][plan1["order"][:bs]],
                               plan1["mask"][plan1["order"][:bs]]) for a in Qs}
    fin = {a: tensor_fingerprint(make_batch(x_train, order[:bs], flips[order[:bs]], p)) for a in Qs}
    params = {a: sum(t.numel() for t in m.parameters()) for a, m in models.items()}
    record("pairing_shared_body_heads_and_first_batch", len(set(bodies.values())) == 1 and heads["B"] == heads["C"]
           and len(set(fb.values())) == 1 and len(set(fin.values())) == 1,
           body=bodies, head=heads, first_batch=fb, first_input=fin, trainable_params=params)
    del models

    # Benchmark: warm-up, then 2 timed epochs on the real schedule, per arm; then one extraction pass.
    spe = n // bs
    total, warm = tc["epochs"] * spe, tc["warmup_epochs"] * spe
    bench = {}
    for a, q in Qs.items():
        qt = torch.tensor(q, dtype=torch.float32, device=dev)
        m = make_model(cfg, q.shape[1], 42).to(dev).train()
        opt = torch.optim.AdamW(param_groups(m, tc["weight_decay"]), lr=0.0, betas=tuple(tc["betas"]), fused=True)

        def step(ids, msk, fl, lr):
            for g in opt.param_groups:
                g["lr"] = lr
            xpb = make_batch(x_train, ids, fl[ids], p)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = m(xpb, msk[ids])
            masked_loss(pred, xpb, msk[ids], qt, covt).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)

        for i in range(tc["untimed_warmup_steps"]):
            step(order[i * bs:(i + 1) * bs], mask, flips, 0.0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        s, t1 = 0, time.perf_counter()
        for e in (1, 2):
            pl = epoch_plan(42, e, n, L, mc["mask_hidden"], tc["flip_p"])
            o, f, mk = pl["order"].to(dev), pl["flips"].to(dev), pl["mask"].to(dev)
            for b in range(spe):
                step(o[b * bs:(b + 1) * bs], mk, f, lr_at(s, total, warm, tc["lr_peak"]))
                s += 1
        torch.cuda.synchronize()
        dt = time.perf_counter() - t1
        t2 = time.perf_counter()
        extract_embeddings(m, x_train, p)
        extract_embeddings(m, x_val, p)
        torch.cuda.synchronize()
        ext = time.perf_counter() - t2
        bench[a] = {"timed_steps": s, "seconds": dt, "step_ms": 1000 * dt / s, "images_per_s": s * bs / dt,
                    "est_train_100ep_s": dt / 2 * tc["epochs"], "extract_train_val_s": ext,
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "trainable_params": sum(t.numel() for t in m.parameters())}
        print(f"bench {a}: {bench[a]['images_per_s']:,.0f} img/s, {bench[a]['step_ms']:.2f} ms/step, "
              f"est. 100 epochs {bench[a]['est_train_100ep_s']:.0f}s, extraction {ext:.1f}s", flush=True)
        del m, opt
    n_ckpt = len(tc["checkpoint_epochs"])
    overhead_s = 180.0  # estimate: job start, env check, imports, data to GPU, checkpoint I/O
    est = {a: b["est_train_100ep_s"] + n_ckpt * b["extract_train_val_s"] + 4 * tc["untimed_warmup_steps"]
           * b["step_ms"] / 1000 for a, b in bench.items()}
    per_seed = (sum(est.values()) + overhead_s) / 3600
    estimate = {"per_arm_seconds_estimate": est, "job_overhead_seconds_estimate": overhead_s,
                "pair_AB_gpu_hours_estimate": (est["A"] + est["B"] + overhead_s) / 3600,
                "arm_C_gpu_hours_estimate": (est["C"] + overhead_s) / 3600,
                "all_arms_one_seed_gpu_hours_estimate": per_seed,
                "all_arms_all_seeds_gpu_hours_estimate": per_seed * len(tc["seeds"]),
                "fits_100_epoch_schedule": (est["A"] + est["B"] + overhead_s) / 3600 < 0.5 * cfg["budget"]["gpu_hours"],
                "note": "estimates from 2 timed epochs per arm; run times are measured in the real runs"}

    # Pilot 02+: bit-identical reruns under deterministic algorithms, and their throughput cost.
    if tc.get("deterministic"):
        dcfg = copy.deepcopy(cfg)
        dcfg["train"].update(epochs=2, checkpoint_epochs=[0, 2], latest_every_epochs=1, untimed_warmup_steps=0)
        tmp = cfg["paths"]["runs_dir"] / "_determinism_check"
        shutil.rmtree(tmp, ignore_errors=True)
        states = []
        for rep_i in range(2):
            train_run(dcfg, "B", 42, x_train[:4096], Qs["B"], cov, tmp / f"rep{rep_i}", dev, log=lambda m: None)
            states.append(torch.load(tmp / f"rep{rep_i}" / "ckpt_e002.pt", map_location="cpu")["model"])
        identical = all(torch.equal(states[0][k], states[1][k]) for k in states[0])
        shutil.rmtree(tmp, ignore_errors=True)
        record("deterministic_rerun_bit_identical", identical, **determinism)
        ref_bench = cfg["paths"]["results"].parent.parent / cfg.get("reference_results_dir", "") / "checks" / "benchmark.json"
        if ref_bench.is_file():
            rb = read_json(ref_bench)["bench"]
            ratio = {a: bench[a]["images_per_s"] / rb[a]["images_per_s"] for a in bench if a in rb}
            record("deterministic_throughput_within_limit",
                   min(ratio.values()) >= 1 - tc.get("deterministic_max_slowdown", 0.3),
                   throughput_ratio_vs_reference=ratio)
    write_json(results_path(cfg, "checks", "checks.json"),
               {"all_passed": ok, "checks": checks, "data_load_s": load_s,
                "provenance": provenance(cfg, seconds=time.time() - t_job)})
    write_json(results_path(cfg, "checks", "benchmark.json"),
               {"bench": bench, "estimate": estimate, "provenance": provenance(cfg, seconds=time.time() - t_job)})
    print("estimate:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in estimate.items()
                        if k != "per_arm_seconds_estimate"})
    print(f"all checks passed: {ok}; job {time.time() - t_job:.0f}s")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
