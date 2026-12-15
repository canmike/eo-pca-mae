"""Step 8 (GPU, once): test embeddings for the frozen runs and epochs of the validation verdict's test plan.

    jobs/submit.sh --job-name=p01-extract-test --time=00:15:00 jobs/gpu.sbatch scripts/08_extract_test.py

Refuses to run before <results_dir>/decision/validation_verdict.json exists. Test images are standardized
with the training mu/sigma; nothing is fitted on them.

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
from eo_pca_mae.train import configure_determinism, ckpt_path, extract_embeddings, load_model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(ap)
    args = ap.parse_args()
    t0 = time.time()
    cfg = load_config(args.config)
    vpath = results_path(cfg, "decision", "validation_verdict.json")
    if not vpath.exists():
        raise SystemExit("refusing to touch test: save the validation verdict first")
    plan = read_json(vpath)["test_plan"]["epochs_by_run"]
    torch.backends.cuda.matmul.allow_tf32 = False
    configure_determinism(cfg)
    dev = torch.device("cuda")
    sp = np.load(cfg["paths"]["cache_dir"] / "spectral.npz")
    te = load_split(cfg["paths"]["cache_dir"], "test")
    x_test = torch.from_numpy(standardize_chunked(te.x, sp["mu"], sp["sigma"])).to(dev)
    hashes = {}
    for run, epochs in plan.items():
        run_dir = cfg["paths"]["runs_dir"] / run
        for e in epochs:
            model, _ = load_model(cfg, ckpt_path(run_dir, e), dev)
            z = extract_embeddings(model, x_test, cfg["model"]["patch_size"])
            assert np.isfinite(z).all()
            np.save(run_dir / "emb" / f"e{e:03d}_test.npy", z)
            hashes[f"{run}/e{e:03d}"] = sha256_array(z)
            print(f"{run} e{e}: {z.shape}", flush=True)
    write_json(results_path(cfg, "decision", "test_extraction.json"),
               {"embedding_sha256": hashes, "provenance": provenance(cfg, seconds=time.time() - t0)})
    print(f"done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
