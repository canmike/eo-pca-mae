# CLAUDE.md

Guidance for Claude Code agents working in this repository.

## Project

Investigating spectral PCA reconstruction targets for efficient masked autoencoder (MAE) pretraining on
Sentinel-2 imagery. Research plans live in `docs/plans/`; the current one is
[`docs/plans/01_pilot.md`](docs/plans/01_pilot.md) (EuroSAT-Spatial, paired MAE runs: raw bands vs. three
global spectral PCs, with a random-projection control). The plan is the specification: follow its defaults,
seeds, endpoints, budget and decision rules, and record every deviation with the reason.

## Autonomy

The user has authorized the agent to work through research plans independently. Without asking first, you may:

- Implement, test and run the steps of a plan in `docs/plans/`, including data downloads it requires.
- Submit, monitor and cancel your own SLURM jobs (`sbatch`, `squeue`, `sacct`, `scancel <own job id>`) within
  the plan's GPU budget.
- Make git commits on the working branch (small, descriptive commits; never commit data, checkpoints, logs or
  secrets).

Still ask before: pushing to or rewriting history on the remote, deleting data or results you did not create
in the current task, exceeding a plan's GPU budget, changing a plan's research question, endpoints or decision
rules, or using a held-out test split before the plan allows it. Ask only when blocked (access problems or a
decision the plan leaves open); resolve routine engineering choices yourself.

## Environment (terrabyte, DLR/LRZ)

Details in [`docs/SETUP.md`](docs/SETUP.md).

- `source jobs/env.sh` in every shell and job: loads `module load uv/0.9.26`, sets `UV_CACHE_DIR` on scratch,
  activates `.venv` and checks it matches `uv.lock` offline.
- Use the uv module (0.9.x), not another uv on `PATH`; `pyproject.toml` enforces this. Python 3.12.12
  (uv-managed). Do not load `cuda`, `gdal` or `python` modules.
- Dependencies: `uv add <pkg>` on a login node, then commit `pyproject.toml` and `uv.lock` together. Jobs never
  run `uv sync`. Key packages: torch, timm, lightning, terratorch, torchgeo (provides `EuroSATSpatial`),
  scikit-learn, rasterio.
- Login nodes have internet; prefer downloading and preprocessing there or in CPU steps, not inside GPU jobs.
- GPU jobs: copy `jobs/gpu_template.sbatch`, submit from the repo root, logs go to `logs/` (git-ignored).
  Cluster `hpda2`; `hpda2_compute_gpu` (A100 80 GB, one GPU = 24 CPUs) or `hpda2_testgpu` (≤ 2 h, tests).
- Scratch (`$SCRATCH_DLR`) purges files older than ~30 days and has no backup: keep everything rebuildable from
  code + configs, and keep data outside the repo (e.g. `$SCRATCH_DLR/eo-pca-mae-data`).

## Conventions

Follow the layout of the sibling projects (`../eo-outer-context`, `../eo-pfn`):

- `src/eo_pca_mae/` library code; `scripts/NN_name.py` numbered pipeline steps; `configs/*.yaml`;
  `jobs/*.sbatch`; `tests/` (pytest, `python -m pytest`); `docs/` for setup, plans, results.
- Run Python with `python -I` in jobs. Seed everything explicitly; save resolved configs, package versions and
  the git revision with every run.
- Keep a GPU-hour ledger for each plan (all allocations count, including failed and smoke-test jobs).
- Report measured results only; label estimates as estimates; never substitute synthetic results.
- Mark files written by an agent with a short "Written by a Claude agent (Claude Code), <date>" note, as in the
  existing scripts.
