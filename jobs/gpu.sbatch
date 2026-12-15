#!/bin/bash
# GPU step of the pilot (one A100): sbatch --job-name=p01-<step> --time=HH:MM:SS jobs/gpu.sbatch scripts/<NN>.py [args]
# Every allocation counts toward the 5 GPU-hour pilot budget (scripts/11_gpu_ledger.py reads sacct for p01-*).
# For short tests add --partition=hpda2_testgpu (<= 2 h).
# Written by a Claude agent (Claude Code), 2026-12-15.
#SBATCH --job-name=p01-gpu
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), $(date -u +%FT%TZ), git ${EOPM_GIT_COMMIT:-unknown}"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader
export OMP_NUM_THREADS=8
srun python -I "$@"
