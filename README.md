# eo-pca-mae

Spectral PCA reconstruction targets for masked autoencoder (MAE) pretraining on Sentinel-2 imagery.

## Result: PCA reconstruction did not beat the raw-band baseline

The question: an MAE sees all ten Sentinel-2 bands. Does it learn a better frozen encoder, or learn it faster, if
it reconstructs **three globally fitted spectral principal components (PCA-3)** instead of the **raw bands**?

**No.** Across two pre-registered pilots (EuroSAT-Spatial, three pretraining seeds), the PCA-3 target matched
the raw-band baseline to within noise on every endpoint:
- final accuracy;
- few-shot accuracy;
- learning speed;
- wall-clock time.

It never showed a consistent advantage, and it was no better than reconstructing three *random* spectral
directions. The research question is closed for this formulation.

### Final accuracy

Mean of seeds 42–44. Frozen encoder at epoch 100, linear probe, macro-F1 (%) unless noted:

| Target | Val all labels | Val 100-shot | Val 10-shot | Val accuracy | Test all labels | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Untrained encoder (reference) | 77.19 | — | — | — | 74.88 | — |
| **A · Raw bands (baseline)** | **81.98** | **73.75** | **63.17** | **86.38** | **77.86** | **81.40** |
| B · PCA-3 | 81.21 | 73.59 | 64.46 | 86.22 | 77.99 | 81.85 |
| C · Random-3 (control) | 81.77 | 73.88 | 63.72 | 86.52 | 76.09 | 79.83 |

- **Final accuracy.** B − A on validation was −0.43, +0.27 and −2.13 pp across the three seeds (mean −0.76).
  On test it was +0.40, −0.51 and +0.50 pp (mean +0.13). The difference changes sign from seed to seed, and the
  mean never reached the +0.5 pp screening threshold.
- **Few-shot.** B's 100-shot lead in pilot 01 (+1.6 pp, seed 42) did not replicate on seeds 43 and 44.

### Learning speed

The primary endpoint of pilot 02 is the mean validation macro-F1 over epochs 0–50 (early learning-curve area,
from checkpoints every 5 epochs). B − A per seed:

| | Seed 42 | Seed 43 | Seed 44 | Mean |
|---|---:|---:|---:|---:|
| Validation | −0.63 pp | −0.64 pp | −0.90 pp | **−0.72 pp** |
| Test | +1.12 pp | −0.17 pp | +0.84 pp | +0.60 pp |

- On validation, PCA-3 learned slightly *slower* on every seed.
- On test the sign flips, so any speed difference is under about 1 pp, and its direction depends on the
  held-out region.
- Reaching A's final score − 0.5 pp took A 40, 40 and 45 epochs. B took 35, 70 and never (within 100 epochs).
- Every arm needed 130–140 s of training per 100 epochs on an A100. The smaller prediction head saves no time.

![learning curves](results/02_efficiency/figures/curves_val.png)

### Why it did not help (interpretation)

- **The two objectives are nearly identical.** With bands standardized and the loss normalized per target,
  97.9% of the raw-band target's variance already lies in the PC1–3 subspace. Removing the remaining 2.1% barely
  changes what the MAE optimizes.
- **The removed variance carries class information.** Per-image statistics of PC4–10 alone separated the classes
  better than PC1–3 (validation macro-F1 62.2 vs 58.5), and three random directions did as well as PC1–3
  (58.6).
- **Limits.** These are screening results: three seeds, one dataset with within-dataset geographic transfer, and a
  ~3 M-parameter MAE. They do not cover other datasets, larger models or longer pretraining. Testing a setup
  where the targets genuinely differ would be a new research question.

## Studies

| Study | Question | Verdict | Plan | Memo | Evidence |
|---|---|---|---|---|---|
| Pilot 01 | Does PCA-3 improve frozen-encoder accuracy or speed? (paired screen, seed 42) | NO-GO (Δ −0.43 pp; no speed signal) | [plan](docs/plans/01_pilot.md) | [memo](docs/results/01_pilot.md), [deviations](docs/results/01_pilot_deviations.md) | [`results/01_pilot/`](results/01_pilot/) |
| Pilot 02 | Does PCA-3 learn faster? (dense curves, seeds 42–44, random control) | NO-GO on speed; pilot 01's rules on three seeds: REPLICATE (sign flips) | [plan](docs/plans/02_efficiency.md) | [memo](docs/results/02_efficiency.md) | [`results/02_efficiency/`](results/02_efficiency/) |
| Pilot 03 | Does removing dominant spectral PCs (PC1–2) from the ten-band target improve transfer? (mask sweep D1–D5, seeds 42–44) | NO-GO (val Δ +0.22 pp, sign flips; test −1.18 pp) | [plan](docs/plans/03_fixed_pc_targets.md) | [memo](docs/results/03_fixed_pc_targets.md) | [`results/03_fixed_pc_targets/`](results/03_fixed_pc_targets/) |

Shared setup for both pilots:
- **Data.** EuroSAT multispectral from TorchGeo, longitude split: 16,200 train, 5,400 validation and 5,400 test
  images of 64 × 64 pixels. Ten bands: B02–B08, B8A, B11, B12.
- **Spectral basis.** One global PCA, fitted on about 1.04 M training pixels. PC1–3 explain 97.86% of the
  standardized variance.
- **Model.** A small ViT-MAE (6-block encoder of width 192, 2-block decoder), 75% masking, 100 epochs.
- **Evaluation.** A linear probe on mean-pooled frozen tokens.
- **Protocol.** Decision rules were fixed before training, and the test split was opened only after each
  validation verdict was saved.
- **Compute.** Total GPU use was **0.53 GPU-hours** (budgets: 5 and 1).

## Reproduce

Run all commands from the repo root on a terrabyte login node. Environment details: [docs/SETUP.md](docs/SETUP.md).

```bash
# Environment (once; Python 3.12.12, packages pinned in uv.lock)
source jobs/env.sh && uv sync --locked && source jobs/env.sh
python -m pytest                              # unit tests, CPU, ~2 min

# Data download (login node has internet; ~2 GB, checksums verified)
python -I scripts/01_prepare_data.py --download --workers 1

# Each pilot, end to end: submits SLURM jobs one at a time and waits (run inside tmux)
python scripts/run_pilot.py                   # pilot 01: prep, checks, screen, verdict, test, report
python scripts/run_pilot02.py                 # pilot 02 (needs pilot 01's prep stage)
python scripts/run_pilot03.py                 # pilot 03 (needs pilot 01's prep stage)
```

- **Re-running.** Both entry points skip finished stages, so running them again continues after an interruption.
  Add `--dry-run` to see what would be submitted.
- **Fidelity.** Every pilot-02 run uses deterministic GPU kernels. Its seed-42 runs reproduced pilot 01's scores
  exactly, so the same commands give the same numbers.
- **Individual steps.** Each step can run on its own with `jobs/submit.sh [sbatch options] jobs/<cpu|gpu>.sbatch
  scripts/<NN_step>.py [--config configs/pilot02.yaml] [args]`. Each script's docstring has its exact command.
- **Resume.** Pretraining resumes from `latest.pt` when the same command is submitted again.

## Layout

```
configs/                 pilot.yaml (pilot 01: every setting + decision rules), pilot02.yaml (inherits, overrides), data.yaml
src/eo_pca_mae/          data, spectral basis, MAE + loss, training loop, probes, decision rules (decision.py, efficiency.py)
scripts/                 01-12 numbered steps; run_pilot.py, run_pilot02.py (entry points)
jobs/                    cpu.sbatch, gpu.sbatch, submit.sh (records the git revision), env.sh
tests/                   pytest unit tests
results/01_pilot/        committed evidence: manifests, spectral fit, checks, training logs, metrics, decisions, GPU ledger, figures
results/02_efficiency/   the same for pilot 02
docs/                    SETUP.md, plans/, results/ (decision memos)
```

Data, checkpoints and embeddings live outside the repo, in `$SCRATCH_DLR/eo-pca-mae-data` (see
`configs/data.yaml`), and are rebuilt by the scripts.

Written by a Claude agent (Claude Code), 2026-12-15.

