#!/bin/bash
# =====================================================
#  HTCondor wrapper for preprocessing jobs
# =====================================================

set -euo pipefail

MANIFEST_PATH="$1"
PROJECT_DIR="$2"
shift 2
# Remaining arguments are Hydra overrides (e.g. experiment=... paths=...), forwarded to the job.
OVERRIDES=""
if [ "$#" -gt 0 ]; then OVERRIDES=$(printf "%q " "$@"); fi  # printf with no args would emit ''

IMAGE=${PROJECT_DIR}/fm_testing.sif

echo "[`date`] Starting preprocessing job on $(hostname)"
echo "[`date`] Running as $(whoami)"
echo "Manifest path: ${MANIFEST_PATH}"
echo "Hydra overrides: ${OVERRIDES}"

cd ${PROJECT_DIR}

apptainer exec --cleanenv \
    --bind /eos:/eos \
    --writable-tmpfs \
    ${IMAGE} bash -lc "python src/preprocessing/preprocess_job.py --manifest-path ${MANIFEST_PATH} ${OVERRIDES}"

EXIT_CODE=$?
echo "[`date`] Job finished with exit code ${EXIT_CODE}"
exit ${EXIT_CODE}
