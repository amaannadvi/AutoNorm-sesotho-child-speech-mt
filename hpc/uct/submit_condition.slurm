#!/bin/bash
# =============================================================================
# UCT HPC (SLURM, L40S) -- parameterised RQ3 run: any base model x condition.
# Full run: scripts/train.py then scripts/evaluate.py.
#
# Pass the cell via `sbatch --export`:
#
#   # byt5-base, in-domain CHILDES:
#   sbatch --export=ALL,MODEL_NAME=google/byt5-base hpc/uct/submit_condition.slurm
#
#   # afri-byt5-base, adult->child transfer (train on Autshumato, eval on CHILDES):
#   sbatch --export=ALL,MODEL_NAME=masakhane/afri-byt5-base,CONDITION=ft-autshumato,TRAIN_DATA=data/autshumato hpc/uct/submit_condition.slurm
#
# Model must be pre-cached by setup_env.sh (compute nodes run offline). byt5-base
# and afri-byt5-base are cached by default per supervisor direction (base first).
#
# NOTE (Windows): dos2unix hpc/uct/submit_condition.slurm before submitting.
# =============================================================================

#SBATCH --job-name=byt5_cond
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=ALL
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
mkdir -p logs

# ----- Parameters (from --export; sensible defaults) -----
# MODEL_NAME : hub id or staged path. Default byt5-base.
# CONDITION  : output-dir/results tag (empty => in-domain "-finetuned";
#              ft-autshumato => adult->child).
# TRAIN_DATA : corpus to TRAIN on. Eval is ALWAYS data/ (CHILDES test).
export MODEL_NAME="${MODEL_NAME:-google/byt5-base}"
export CONDITION="${CONDITION:-}"
TRAIN_DATA="${TRAIN_DATA:-data}"
export OPTIM="${OPTIM:-adafactor}"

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
echo "Model:      $MODEL_NAME"
echo "Condition:  ${CONDITION:-(in-domain)}   TrainData: $TRAIN_DATA   Eval: data/ (CHILDES)"
nvidia-smi || echo "WARNING: nvidia-smi not available"
"$PY" -c 'import torch; print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")'

# ----- Train on TRAIN_DATA, then evaluate ALWAYS on the CHILDES test set -----
DATA_DIR="$TRAIN_DATA" "$PY" scripts/train.py
DATA_DIR=data          "$PY" scripts/evaluate.py

echo "Done."
