#!/bin/bash
# =============================================================================
# UCT HPC (hpc.uct.ac.za) SLURM SMOKE TEST -- ByT5-large Sesotho->English
# Quick pipeline validation before committing to a full run.
# Runs scripts/train.py with SMOKE_TEST=1 (a fast, tiny run), then evaluate.py.
#
# NOTE (Windows users): dos2unix submit_smoke_test.slurm  before submitting.
# =============================================================================

# ----- Job identity -----
#SBATCH --job-name=byt5_smoke

# ----- Account / partition (GPU) -----
# Confirmed 2026-07-20 via `sacctmgr show assoc user=$USER` (see full script).
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=l40s/
# Same model and optimizer as the real run, so the smoke test exercises the
# byt5-large memory footprint and the cached-model path rather than a cheaper
# stand-in. byt5-large is what this cluster is for.
export MODEL_NAME=google/byt5-large
export OPTIM=adafactor

# ----- Diagnostics -----
echo "Job:        $SLURM_JOB_NAME ($SLURM_JOB_ID)  [SMOKE TEST]"
echo "Host:       $(hostname)"
echo "Partition:  $SLURM_JOB_PARTITION"
nvidia-smi || echo "WARNING: nvidia-smi not available"

# ----- Run a quick train + evaluate -----
"$PY" -c 'import torch; print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")'
"$PY" scripts/train.py
"$PY" scripts/evaluate.py

echo "Smoke test done."
