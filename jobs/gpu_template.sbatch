#!/bin/bash
# Template for GPU jobs on terrabyte: copy it, then set the job name, time and command.
# Submit from the repo root:  sbatch jobs/<name>.sbatch [arguments for the command]
# One GPU = a quarter of a node: 24 of 96 CPUs, and memory follows the CPUs (~10.5 GB each, ~250 GB).
# Written by a Claude agent (Claude Code), 2026-12-15. See docs/SETUP.md.
#SBATCH --job-name=eopm
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh

srun python -I scripts/check_env.py "$@"  # replace with the step to run
