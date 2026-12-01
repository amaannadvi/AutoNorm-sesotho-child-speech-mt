#!/bin/bash
# =============================================================================
# UCT HPC (SLURM, L40S) -- decoding-hyperparameter sweep.
#
# Scores TRAINED models on the CHILDES *val* split across a grid of decoding
# settings (num_beams x length_penalty x no_repeat_ngram_size) and reports chrF
# per config. Tuning the decode on val is what keeps the reported test numbers
# honest: the winning config is applied ONCE, at final test eval, and is never
# selected on test.
#
# Runs once in-domain training has finished -- all
# six in-domain cells (byt5-base and afri-base x seeds 42/123/7) completed
# 2026-07-25, so it is unblocked.
#
#   sbatch --exclude=srvrocgpu014 hpc/uct/submit_decode_sweep.slurm
#
# The exclude is ECC quarantine of srvrocgpu014 -- keep it until that
# node is confirmed healthy.
#
# Override models or grid via --export:
#   sbatch --export=ALL,MODEL_PATHS="outputs/byt5-base-finetuned-seed42/best",LIMIT=200 \
#          --exclude=srvrocgpu014 hpc/uct/submit_decode_sweep.slurm
#
# NOTE (Windows): dos2unix hpc/uct/submit_decode_sweep.slurm before submitting
#.
# =============================================================================

#SBATCH --job-name=decode_sweep
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=ALL
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
mkdir -p logs results/decode_sweep

# ----- Parameters (from --export; sensible defaults) -----
# Default sweeps the two primary in-domain seed-42 cells -- the models the
# headline RQ3 test numbers come from. The seed 123/7 replicates share their
# decode config; the point of the sweep is one decode per model, not per seed.
MODEL_PATHS="${MODEL_PATHS:-outputs/byt5-base-finetuned-seed42/best outputs/afri-byt5-base-finetuned-seed42/best}"
SPLIT="${SPLIT:-val}"
LIMIT="${LIMIT:-500}"
BEAMS="${BEAMS:-1,4,5,8}"
LENGTH_PENALTIES="${LENGTH_PENALTIES:-0.6,0.8,1.0,1.2}"
NO_REPEAT="${NO_REPEAT:-0,3}"

# ----- Modules / env (see submit_byt5.slurm for the rationale) -----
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

# ----- Diagnostics -----
echo "Job:        $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "Host:       $(hostname)   Partition: $SLURM_JOB_PARTITION"
echo "Split:      $SPLIT (limit $LIMIT)"
echo "Grid:       beams=$BEAMS  length_penalties=$LENGTH_PENALTIES  no_repeat=$NO_REPEAT"
nvidia-smi || echo "WARNING: nvidia-smi not available"
"$PY" -c 'import torch; print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")'

# ----- Fail fast on a missing model rather than half-sweeping -----
for MP in $MODEL_PATHS; do
    if [ ! -d "$MP" ]; then
        echo "ERROR: no trained model at $MP" >&2
        exit 1
    fi
done

# ----- Sweep each model, keeping a per-model transcript -----
# tee keeps the full per-config table next to the results instead of only in the
# SLURM log, which rotates with the job id and is easy to lose track of.
for MP in $MODEL_PATHS; do
    slug=$(basename "$(dirname "$MP")")
    out="results/decode_sweep/${slug}_${SPLIT}.txt"
    echo ""
    echo "=============================================================="
    echo "sweeping $MP"
    echo "  -> $out"
    echo "=============================================================="
    "$PY" scripts/decode_sweep.py \
        --model-path "$MP" \
        --data-dir data \
        --split "$SPLIT" \
        --limit "$LIMIT" \
        --beams "$BEAMS" \
        --length-penalties "$LENGTH_PENALTIES" \
        --no-repeat "$NO_REPEAT" \
        | tee "$out"
done

echo ""
echo "Done. Per-model transcripts in results/decode_sweep/"
