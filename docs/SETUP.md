# Setup on terrabyte

How to rebuild the environment on [terrabyte](https://docs.terrabyte.lrz.de/) (DLR/LRZ).

Written by a Claude agent (Claude Code), 2026-12-15.

## Storage

From terrabyte's [storage documentation](https://docs.terrabyte.lrz.de/services/data-storage/introduction/) (checked 2026-10-25):

| Area | Path | Limits | Policy |
|---|---|---|---|
| Home | `$HOME` (`/dss/dsshome1/...`) | 100 GB per user | Kept while the account exists; nightly snapshots, kept 7 days |
| Scratch | `$SCRATCH_DLR` (`/dss/dsstbyfs02/scratch/...`) | No stated per-user quota; keep under 1,000 files per directory | Files older than about 30 days are deleted daily (sooner if the filesystem fills up); no backup. The docs don't say which file timestamp counts. |
| Project storage (DSS container) | `/dss/dsstbyfs02/<project>/...` | A few TB per project, on request | Not purged; no automatic backup |

Everything in this project lives on scratch, so everything must be rebuildable:

| What | Where | If scratch deletes it |
|---|---|---|
| Repo | `$SCRATCH_DLR/eo-pca-mae` | Clone again from GitHub (push regularly) |
| Virtual environment | `<repo>/.venv` (~8 GB) | `uv sync --locked` (minutes) |
| uv cache | `$SCRATCH_DLR/.cache/uv` | uv downloads it again |
| Data | `$SCRATCH_DLR/eo-pca-mae-data` (to be set in `configs/data.yaml`) | Rerun the pipeline scripts |
| uv's Python | `~/.local/share/uv/python` (~200 MB, home) | Not purged |

The uv cache and the venv are on the same filesystem, so uv hardlinks files from the cache instead of copying them. Home and scratch are separate filesystems: a cache in home would be copied into the venv and fill the home quota.

## Software

| Item | Choice |
|---|---|
| uv | `module load uv/0.9.26` (done by `jobs/env.sh`). `pyproject.toml` requires uv 0.9.x, so another uv on your `PATH` can't rewrite `uv.lock`. |
| Python | CPython 3.12.12 built by uv (pinned in `.python-version`; `python-preference = "only-managed"`). Not the `python` modules. |
| Other modules | None. Don't load the `cuda`, `gdal` or `python` modules: the PyTorch wheels bundle the CUDA 13.2 runtime and the rasterio wheels bundle GDAL. The GPU nodes' NVIDIA driver (610.43.02 on 2026-10-26) supports CUDA 13; `jobs/env_check.sbatch` checks this. |
| Packages | `pyproject.toml`, pinned exactly in `uv.lock` (committed). |

## One-time setup

On a login node:

```bash
git clone https://github.com/canmike/eo-pca-mae.git $SCRATCH_DLR/eo-pca-mae
cd $SCRATCH_DLR/eo-pca-mae
source jobs/env.sh            # the first time it reports that .venv is missing
uv sync --locked              # installs Python 3.12.12 and .venv from uv.lock
source jobs/env.sh            # now activates .venv
python scripts/check_env.py   # versions, GDAL drivers, internet access
sbatch jobs/env_check.sbatch  # the same on a GPU node; output in logs/env-check-<job id>.out
```


## Daily use

- **Login nodes:** `source jobs/env.sh` in each new shell. It loads the uv module, puts the uv cache on scratch, activates `.venv` and checks offline that `.venv` matches `uv.lock`.
- **After `git pull` changes `uv.lock`**, or after a scratch purge: `uv sync --locked` on a login node.
- **Adding a package:** `uv add <package>`, then commit `pyproject.toml` and `uv.lock` together.
- **SLURM jobs:** copy `jobs/gpu_template.sbatch` and submit from the repo root with `sbatch jobs/<name>.sbatch`. Jobs only `source jobs/env.sh`; they never run `uv sync`, so many jobs can share one `.venv`. Logs go to `logs/`.
  - Cluster `hpda2`. Partitions: `hpda2_compute_gpu` (4 × A100 80 GB per node, up to 10 days) and `hpda2_testgpu` (2 hours, for short tests).
  - One GPU = a quarter node: `--gres=gpu:1 --cpus-per-task=24`. Memory comes with the CPUs (about 10.5 GB each, so about 250 GB).
  - CPU-only steps (data preparation, probes): partition `hpda2_compute` via `jobs/cpu.sbatch`. Login nodes have a single core.
  - Compute nodes have **no `git`**. Submit with `jobs/submit.sh` (it exports the commit and dirty files, which every output's provenance records).
  - On 2026-12-15, `hpda2_compute_gpu` was fully allocated (`sbatch --test-only` predicted starts days ahead), while `hpda2_testgpu` (same A100-SXM4-80GB) started jobs at once. Short jobs (≤ 2 h) can use it. `scripts/run_pilot.py` picks whichever partition `sbatch --test-only` expects to start first.
  - Do not edit code that a queued job will import: jobs read the working tree when they start, not when they are submitted.

