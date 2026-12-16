"""Step 5 (GPU): paired MAE pretraining for one seed, then train/val embeddings at every checkpoint.

    jobs/submit.sh --job-name=p01-pretrain-s42-AB --time=00:30:00 jobs/gpu.sbatch scripts/05_pretrain.py --seed 42 --arms A B
    ... scripts/05_pretrain.py --seed 43 44 --arms C          # several seeds: seed-major order

Arms in one call run one after the other in the same job, on the same GPU, with the same GPU-resident data
cache (same hardware and caching conditions). Each arm resumes from <run>/latest.pt if present (resume = run the
same command again), and is skipped when its final checkpoint and embeddings exist. Test embeddings are never
written here (scripts/08_extract_test.py, after the validation verdict is saved).

Outputs: <data_root>/runs/<arm>_s<seed>/{ckpt_e*.pt, latest.pt, emb/e<EEE>_{train,val}.npy}
         results/01_pilot/runs/<arm>_s<seed>/{train_log.csv, run_meta.json}

Written by a Claude agent (Claude Code), 2026-12-15.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch

from eo_pca_mae.config import add_config_arg, load_config, provenance, read_json, results_path, sha256_array, write_json
from eo_pca_mae.data import load_split, standardize_chunked
from eo_pca_mae.spectral import arm_matrix
from eo_pca_mae.train import configure_determinism, ckpt_path, extract_embeddings, load_model, run_name, train_run, write_history_csv


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, nargs="+", required=True)
    ap.add_argument("--arms", nargs="+", required=True, help="arm names of the config (pilot 03: A, D1-D5)")
    ap.add_argument("--epochs", type=int, default=None, help="default: train.epochs in configs/pilot.yaml")
    add_config_arg(ap)
    args = ap.parse_args()
    t_job = time.time()
    cfg = load_config(args.config)
    if not set(args.seed) <= set(cfg["train"]["seeds"]):
        raise SystemExit(f"seeds {args.seed} must be among the configured pretraining seeds {cfg['train']['seeds']}")
    if not set(args.arms) <= set(cfg["arms"]):
        raise SystemExit(f"arms {args.arms} must be among the configured arms {sorted(cfg['arms'])}")
    epochs = args.epochs or cfg["train"]["epochs"]
    determinism = configure_determinism(cfg)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda":
        raise SystemExit("no CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = False  # FP32 means FP32 (target projection, loss, extraction)
    p = cfg["model"]["patch_size"]
    sp = np.load(cfg["paths"]["cache_dir"] / "spectral.npz")

    t0 = time.time()
    tr = load_split(cfg["paths"]["cache_dir"], "train")
    va = load_split(cfg["paths"]["cache_dir"], "val")
    x_train = torch.from_numpy(standardize_chunked(tr.x, sp["mu"], sp["sigma"])).to(dev)
    x_val = torch.from_numpy(standardize_chunked(va.x, sp["mu"], sp["sigma"])).to(dev)
    torch.cuda.synchronize()
    load_s = time.time() - t0
    print(f"data on GPU: train {tuple(x_train.shape)}, val {tuple(x_val.shape)} in {load_s:.1f}s", flush=True)

    # Seed-major order. Pilot 03 rotates the arm order by seed (timing balance only; runs are deterministic).
    def arms_for(i: int) -> list[str]:
        if cfg["train"].get("job_groups") is None:
            return list(args.arms)
        k = i % len(args.arms)
        return list(args.arms[k:]) + list(args.arms[:k])
    order = [(s, a) for i, s in enumerate(args.seed) for a in arms_for(i)]
    print("run order:", [f"{a}_s{s}" for s, a in order], flush=True)
    for seed, arm in order:
        name = run_name(arm, seed)
        run_dir = cfg["paths"]["runs_dir"] / name
        emb_dir = run_dir / "emb"
        meta_path = results_path(cfg, "runs", name, "run_meta.json")
        ckpts = [e for e in cfg["train"]["checkpoint_epochs"] if e <= epochs]
        done = meta_path.exists() and all((emb_dir / f"e{e:03d}_{s}.npy").exists() for e in ckpts
                                          for s in ("train", "val"))
        if done and read_json(meta_path).get("complete"):
            print(f"[{name}] complete, skipping", flush=True)
            continue
        Q = arm_matrix(cfg["arms"][arm], sp["eigenvectors"], sp["random3"])
        summary = train_run(cfg, arm, seed, x_train, Q, sp["cov"], run_dir, dev, epochs=epochs,
                            log=lambda s: print(s, flush=True))
        if not summary["complete_training"]:
            raise RuntimeError(f"[{name}] training stopped before epoch {epochs}")
        # Embeddings at every checkpoint (eval mode, FP32, all 64 patches, no augmentation).
        emb_dir.mkdir(parents=True, exist_ok=True)
        t_e = time.time()
        emb_hash = {}
        for e in ckpts:
            model, ck = load_model(cfg, ckpt_path(run_dir, e), dev)
            for split, xs in (("train", x_train), ("val", x_val)):
                z = extract_embeddings(model, xs, p)
                if not np.isfinite(z).all():
                    raise FloatingPointError(f"non-finite embeddings {name} e{e} {split}")
                np.save(emb_dir / f"e{e:03d}_{split}.npy", z)
                emb_hash[f"e{e:03d}_{split}"] = sha256_array(z)
            del model
        torch.cuda.synchronize()
        extract_s = time.time() - t_e
        write_history_csv(summary["history"], results_path(cfg, "runs", name, "train_log.csv"))
        meta = {k: v for k, v in summary.items() if k != "history"}
        meta.update(complete=True, run_dir=str(run_dir), projection=cfg["arms"][arm]["projection"],
                    Q=Q, energy=float(np.trace(Q.T @ sp["cov"] @ Q)), extract_seconds=extract_s,
                    embedding_sha256=emb_hash, data_load_seconds=load_s, determinism=determinism,
                    removed_pcs=cfg["arms"][arm].get("removed_pcs"), run_order_in_job=[f"{a}_s{s}" for s, a in order],
                    arm_order_in_job=[a for s_, a in order if s_ == seed],
                    final_loss=summary["history"][-1]["loss"] if summary["history"] else None,
                    provenance=provenance(cfg))
        write_json(meta_path, meta)
        print(f"[{name}] train {summary['train_time_s']:.1f}s, peak {summary['peak_allocated_gib']:.2f} GiB, "
              f"{summary['images_per_s_mean']:,.0f} img/s, extraction {extract_s:.1f}s", flush=True)
    print(f"job done in {time.time() - t_job:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
