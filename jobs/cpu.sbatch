#!/bin/bash
# CPU step of the pilot (no GPU): sbatch --job-name=p01-<step> jobs/cpu.sbatch scripts/<NN_step>.py [args]
# Data preparation, spectral fit, diagnostic and linear probes run here (hpda2_compute; login nodes have 1 core).
# Written by a Claude agent (Claude Code), 2026-12-15.
#SBATCH --job-name=p01-cpu
#SBATCH --clusters=hpda2
#SBATCH --partition=hpda2_compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source jobs/env.sh
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), $(date -u +%FT%TZ), git ${EOPM_GIT_COMMIT:-unknown}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
srun python -I "$@"
