#!/bin/bash
# =============================================================================
# UCT HPC (SLURM, L40S) -- re-score every trained cell under the decode config
# the val sweep picked (job 1126844, 2026-07-28).
#
# The sweep found GREEDY (num_beams=1, no_repeat_ngram_size=0) beats the
# production 4-beam decode by ~2.3 chrF on both base models, consistently across
# beams 4/5/8. length_penalty is inert (it is ignored entirely at num_beams=1),
# so the only change that matters is NUM_BEAMS 4 -> 1.
#
# NON-DESTRUCTIVE: every cell is written with a "-greedy" RUN_TAG suffix, so the
# existing 4-beam results/test_predictions_*.txt -- the currently reported
# numbers -- are left untouched for side-by-side comparison. MODEL_PATH is set
# explicitly because RUN_TAG normally drives the model dir as well, and here it
# must only drive the output filename.
#
#   sbatch --exclude=srvrocgpu014 hpc/uct/submit_regreedy_eval.slurm
#
# NOTE (Windows): dos2unix before submitting.
# =============================================================================

#SBATCH --job-name=regreedy_eval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=ALL
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
mkdir -p logs

module purge
module load python/miniconda3-py3.12
unset PYTHONPATH
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/$USER/envs/byt5
PY=/scratch/$USER/envs/byt5/bin/python
if [ ! -x "$PY" ]; then
    echo "ERROR: no interpreter at $PY -- run hpc/uct/setup_env.sh first" >&2
    exit 1
fi

export HF_HOME=/scratch/$USER/hf_cache
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1

# The whole point of this job:
export NUM_BEAMS=1

echo "Job:   $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "Host:  $(hostname)   Partition: $SLURM_JOB_PARTITION"
echo "Decode: num_beams=$NUM_BEAMS (greedy), no_repeat_ngram_size=0 (evaluate.py default)"
nvidia-smi || echo "WARNING: nvidia-smi not available"

# MODEL_NAME | MODEL_PATH | CONDITION | TAG
CELLS=(
  "google/byt5-base|outputs/byt5-base-finetuned-seed42/best||seed42"
  "google/byt5-base|outputs/byt5-base-finetuned-seed123/best||seed123"
  "google/byt5-base|outputs/byt5-base-finetuned-seed7/best||seed7"
  "masakhane/afri-byt5-base|outputs/afri-byt5-base-finetuned-seed42/best||seed42"
  "masakhane/afri-byt5-base|outputs/afri-byt5-base-finetuned-seed123/best||seed123"
  "masakhane/afri-byt5-base|outputs/afri-byt5-base-finetuned-seed7/best||seed7"
  "google/byt5-base|outputs/byt5-base-ft-autshumato-seed42/best|ft-autshumato|seed42"
  "masakhane/afri-byt5-base|outputs/afri-byt5-base-ft-autshumato-seed42/best|ft-autshumato|seed42"
  "google/byt5-base|outputs/byt5-base-finetuned-lr1e-4/best||lr1e-4"
  "google/byt5-base|outputs/byt5-base-finetuned-lr1e-3/best||lr1e-3"
  "google/byt5-base|outputs/byt5-base-finetuned-ls0.1/best||ls0.1"
)

# Fail fast rather than half-regenerating the matrix.
for cell in "${CELLS[@]}"; do
    IFS='|' read -r _mn mp _cond _tag <<< "$cell"
    if [ ! -d "$mp" ]; then
        echo "ERROR: no trained model at $mp" >&2
        exit 1
    fi
done

failed=0
for cell in "${CELLS[@]}"; do
    IFS='|' read -r mn mp cond tag <<< "$cell"
    echo ""
    echo "=============================================================="
    echo "cell: $mp   condition=${cond:-(in-domain)}   tag=${tag}-greedy"
    echo "=============================================================="
    # DATA_DIR stays `data` -- every condition is scored on the SAME frozen
    # CHILDES test split, whatever it trained on.
    if MODEL_NAME="$mn" MODEL_PATH="$mp" CONDITION="$cond" \
       RUN_TAG="${tag}-greedy" DATA_DIR=data \
       "$PY" scripts/evaluate.py; then
        echo "OK: $mp"
    else
        echo "FAILED: $mp" >&2
        failed=$((failed + 1))
    fi
done

echo ""
echo "=============================================================="
echo "greedy re-eval complete; $failed cell(s) failed"
ls -la results/ | grep -- "-greedy" || true
exit $failed
