# eo-pca-mae
Investigating spectral PCA reconstruction targets for efficient masked autoencoder pretraining in Earth observation.

**Pilot 01** ([plan](docs/plans/01_pilot.md), [decision memo](docs/results/01_pilot.md), [deviations](docs/results/01_pilot_deviations.md)): with identical 10-band
Sentinel-2 inputs (EuroSAT-Spatial, longitude split) and the same pretraining budget, does reconstructing three
globally fitted spectral principal components (arm B) instead of the raw bands (arm A) improve the accuracy or
learning speed of a frozen MAE encoder? Arm C (three random orthonormal directions) controls for target size.

**Result (2026-12-15): NO-GO for this formulation, provisional (one paired seed).** Validation macro-F1 at epoch
100: A 81.36 %, B 80.94 % (Δ −0.43 pp), no learning-speed advantage; test +0.40 pp. The spend order stopped after
the paired screen (C, repeats and D not triggered). 0.105 of 5 GPU-hours used. Details in the memo.

**Pilot 02** ([plan](docs/plans/02_efficiency.md), [memo](docs/results/02_efficiency.md)): learning speed with dense
checkpoints, three seeds, random control. **NO-GO**: B's early learning-curve area was below A's on every seed
(mean −0.72 pp on validation; test +0.60 pp, so any difference is < 1 pp and its sign depends on the region).
Pilot 01's rules on three seeds give REPLICATE (differences flip sign). Seed 42 reproduced pilot 01 exactly.
0.425 of 1 GPU-hour. Reproduce: `python scripts/run_pilot02.py` (after pilot 01's `prep` stage).

Written by a Claude agent (Claude Code), 2026-12-15.

## Reproduce the pilot

All commands run from the repo root on a terrabyte login node. Environment details: [docs/SETUP.md](docs/SETUP.md).

```bash
# 0. Environment (once; Python 3.12.12 + packages pinned in uv.lock)
source jobs/env.sh            # first time: reports that .venv is missing
uv sync --locked
source jobs/env.sh            # in every new shell
python -m pytest              # unit tests (CPU, ~2 min)

# 1. Download EuroSAT (all 13 bands) + the TorchGeo longitude-split manifests (login node has internet, ~2 GB)
python -I scripts/01_prepare_data.py --download --workers 1   # or only download here and let step 2 verify/cache

# 2. Everything else, staged, one SLURM job at a time (run inside tmux; it waits for each job)
python scripts/run_pilot.py               # stages: prep checks screen followup d verdict test report
python scripts/run_pilot.py --dry-run     # show what would be submitted
```

`run_pilot.py` skips stages whose outputs exist, so re-running it after an interruption continues where it
stopped. It applies the plan's spend order automatically (`scripts/07_decide.py screen`), checks the GPU ledger
against the 5 GPU-hour budget before every GPU job, writes the validation verdict before any test embedding exists,
and then runs the single test pass.

### Individual steps

Submit with `jobs/submit.sh` (records the git revision for compute nodes, which have no `git`); CPU steps use
`jobs/cpu.sbatch` (`hpda2_compute`), GPU steps `jobs/gpu.sbatch` (one A100; add `--partition=hpda2_testgpu` for
the test partition, which the pilot used, see the memo).

| Step | Command (after `jobs/submit.sh ... jobs/<cpu or gpu>.sbatch`) | Output |
|---|---|---|
| 1 data | `scripts/01_prepare_data.py --workers 24` (CPU) | `<data_root>/cache/`, `results/01_pilot/data/` |
| 2 spectral fit | `scripts/02_fit_spectral.py` (CPU) | `results/01_pilot/spectral/spectral_fit.json` |
| 3 diagnostic | `scripts/03_diagnostic.py` (CPU) | `results/01_pilot/diagnostic/` |
| 4 checks + benchmark | `scripts/04_checks.py` (GPU, `--time=00:20:00`) | `results/01_pilot/checks/` |
| 5 pretrain | `scripts/05_pretrain.py --seed 42 --arms A B` (GPU, `--time=00:20:00`) | `<data_root>/runs/<arm>_s<seed>/`, `results/01_pilot/runs/` |
| 6 probes | `scripts/06_probe.py --split val` (CPU) | `results/01_pilot/metrics/probe_val.csv` |
| 7 decide | `python -I scripts/07_decide.py screen` / `verdict` (login node) | `results/01_pilot/decision/` |
| 8 test embeddings | `scripts/08_extract_test.py` (GPU, only after `verdict`) | `<data_root>/runs/*/emb/*_test.npy` |
| 6 test probes | `scripts/06_probe.py --split test` (CPU), then `07_decide.py test-check` | `results/01_pilot/metrics/probe_test.csv` |
| 9-10 report | `python -I scripts/10_gpu_ledger.py && python -I scripts/09_report.py` | `results/01_pilot/summary.md`, `figures/` |

Example: `jobs/submit.sh --job-name=p01-pretrain-s42-AB --partition=hpda2_testgpu --time=00:20:00 jobs/gpu.sbatch scripts/05_pretrain.py --seed 42 --arms A B`.

**Resume.** Pretraining saves `latest.pt` every 5 epochs and at checkpoints; submitting the same command again
resumes from it, and finished arms are skipped. Probes and decisions are cheap and deterministic: re-run them.

## Configuration and seeds

Every setting is in [`configs/pilot.yaml`](configs/pilot.yaml) (data, spectral fit, arms, model, training, probes,
decision rules, budget) and [`configs/data.yaml`](configs/data.yaml) (data location, default
`$SCRATCH_DLR/eo-pca-mae-data`). Seeds: pixel sample 2026, Random-3 projection 31415, pretraining 42 (43, 44 if
triggered), few-shot draws 101–105. Each pretraining seed derives independent CPU streams for body init, head
init (keyed by head width, so B and C start identically), data order, flips and masks (keyed by epoch and sample
index): see `src/eo_pca_mae/randomness.py`. Every output JSON carries the resolved config, package versions,
device and git revision.

Expected reproducibility: identical data caches, manifests, spectral fit, few-shot sets, masks and initial
weights (hashes recorded in `results/01_pilot`); probe scores from re-run pretraining agree to within GPU
non-determinism (BF16 autocast, fused attention), typically a few tenths of a point, not to the last digit.

## Layout

```
configs/            pilot.yaml (all fixed settings + decision rules), data.yaml (data location)
src/eo_pca_mae/     data, spectral basis, MAE model + loss, training loop, probes, decision rules
scripts/            01-10 numbered pipeline steps, run_pilot.py (single entry point)
jobs/               cpu.sbatch, gpu.sbatch, submit.sh, env.sh
tests/              pytest unit tests
results/01_pilot/   committed evidence: manifests, fits, checks, logs, metrics, decisions, GPU ledger, figures
docs/               SETUP.md, plans/, results/ (decision memos)
```
