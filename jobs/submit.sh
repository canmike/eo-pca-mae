#!/bin/bash
# Submit a pilot job from the repo root, recording the code revision for nodes without git:
#   jobs/submit.sh [sbatch options] jobs/<cpu|gpu>.sbatch scripts/<NN_step>.py [args]
# Exports EOPM_GIT_COMMIT / EOPM_GIT_DIRTY_FILES (read by eo_pca_mae.config.git_revision) and prints the job id.
# Written by a Claude agent (Claude Code), 2026-12-15.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export EOPM_GIT_COMMIT="$(git rev-parse HEAD)"
export EOPM_GIT_DIRTY_FILES="$(git status --porcelain --untracked-files=no | awk '{print $2}' | paste -sd';')"
sbatch --parsable "$@"
