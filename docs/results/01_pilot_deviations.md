# Pilot 01: deviations and implementation choices

Everything the plan ([docs/plans/01_pilot.md](../plans/01_pilot.md)) leaves open or that differs from its
letter, with the reason. Research question, endpoints, seeds, thresholds and decision rules are unchanged.

Written by a Claude agent (Claude Code), 2026-12-15.

| # | Topic | What was done | Why |
|---|---|---|---|
| 1 | Probe regularization | `LogisticRegression(alpha=1.0, solver="lbfgs", max_iter=2000)` | scikit-learn 1.10 deprecates `C`; its documented replacement is `alpha = 1/C`, so this is exactly the plan's `C=1` (same objective). |
| 2 | GPU partition | All GPU jobs ran on `hpda2_testgpu` (A100-SXM4-80GB, ≤ 2 h jobs), not `hpda2_compute_gpu` | `hpda2_compute_gpu` was fully allocated on 2026-12-15; `sbatch --test-only` predicted a start on 2026-12-18 for a new job (2026-12-16 03:48 for the first submission). The plan asks to try available alternatives when GPU access is blocked. Same GPU model and driver; every job is far below the 2 h limit; one GPU at a time. Two pending submissions to `hpda2_compute_gpu` were cancelled before they started (0 GPU time). `run_pilot.py` picks the partition by `sbatch --test-only` estimate. |
| 3 | Untimed warm-up | 20 throwaway optimizer steps on a copy of the model before each arm's timed training | Excludes CUDA/cuBLAS start-up from the measured training time ("sustained throughput after warmup"). The real model and optimizer are untouched; the GPU time is in the ledger. |
| 4 | LR schedule detail | update `s` (0-based): `peak·(s+1)/W` for `s < W`, then `peak·½(1+cos(π(s−W+1)/(T−W)))`; `W = 10·63`, `T = 100·63` | "Linear warmup for 10 epochs, cosine decay to zero, step per optimizer update": the first update is non-zero and the last update has LR exactly 0. |
| 5 | Weight decay groups | No decay for every bias and every LayerNorm weight (all 1-D parameters); the mask token and all matrices are decayed | Plan: "exclude bias and normalization parameters from decay". |
| 6 | Visible-token order | Visible patches enter the encoder in ascending spatial order (with their fixed positions) instead of MAE's shuffled order | Equivalent for a non-causal transformer; makes the computation independent of the noise order. |
| 7 | FP32 paths | TF32 matmuls disabled; target projection, loss and embedding extraction run in FP32 | "FP32 loss"; extraction of probe features is not subject to BF16/TF32 rounding. |
| 8 | Embedding extraction | Train/val embeddings of all checkpoints are extracted in the pretraining job right after training (timed separately) | Saves a second GPU allocation; extraction time is logged separately from training time. |
| 9 | Code revision on compute nodes | Compute nodes have no `git`; `jobs/submit.sh` exports the commit and dirty files at submission, and the provenance also records HEAD read from `.git` at run time | Every output keeps its code revision. |
| 10 | Pixel sampling recipe | `numpy.random.default_rng(2026)`, per image `argsort` of 4096 uniforms, first 64 (chunks of 1024 images, same stream as one draw) | Plan fixes the seed and "uniform without replacement"; recipe and index hash are in `spectral_fit.json`. |
| 11 | Eigenvector signs / Random-3 signs | Largest-magnitude loading of each eigenvector positive; Random-3 columns multiplied by `sign(diag(R))` | Makes the bases unique across LAPACK builds; signs do not change any loss or probe. |
| 12 | Diagnostic "raw" | Spatial mean/std of the standardized bands | The probe's StandardScaler makes this identical to raw reflectance statistics up to per-feature affine scaling. |
| 13 | Saturated / zero pixels | Kept as delivered (training range 0–28,002 DN; 1st–99th percentiles are 29–5,445 DN) | The plan specifies no clipping; the same standardized input feeds every arm. |
| 14 | Pre-pilot GPU time | The environment check (job 15994306, 40 s) is counted in the ledger | Conservative budget accounting. |
