#!/bin/bash
# Short GPU test of the environment (about 1 minute): sbatch jobs/env_check.sbatch
# Prints package versions, the GPU, a bf16 matmul and which services the node can reach.
# Written by a Claude agent (Claude Code), 2026-12-15. See docs/SETUP.md.
#SBATCH --job-name=env-check
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_testgpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh

nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
srun python -I scripts/check_env.py
