#!/bin/bash
# =============================================================================
# UCT HPC (SLURM, L40S) — MULTI-CELL job: run several base-model RQ3
# cells sequentially in ONE allocation, to pay the queue wait once.
#
# Each cell is one pipe-delimited line of the MANIFEST:
#   MODEL|CONDITION|TRAIN_DATA|RUN_TAG|SEED|LEARNING_RATE|LABEL_SMOOTHING|MODEL_SLUG
#     MODEL      a hub id, OR a local checkpoint dir to warm-start from
#     CONDITION  empty => in-domain ('-finetuned'); ft-autshumato => adult->child
#     TRAIN_DATA empty => data (CHILDES); use data/autshumato for adult
#     RUN_TAG    tags the output dir + results file so seeds/sweeps never collide
#     SEED/LR/LABEL_SMOOTHING default to 42 / 3e-4 / 0.0 when blank
#     MODEL_SLUG optional run name; REQUIRED when MODEL is a local checkpoint,
#                whose last path component ('best') is not a usable run name.
#                Blank => derived from MODEL as before, so old manifests are
#                unaffected.
#   '#' and blank lines are ignored.
#
# Evaluation defaults to data/ (the frozen CHILDES test set). Override per JOB:
#   EVAL_DATA=<dir>   evaluate on a different corpus' test split
#   NUM_BEAMS=<n>     decode width (evaluate.py default 4; 1 = greedy)
#
# ** Contamination guard ** — a CHILDES-derived TRAIN_DATA must be evaluated on
# its OWN test split. data/childes_trimmed was built by pooling data/'s
# train+val+test and re-splitting, so 90.9% of data/test.st appears in
# childes_trimmed/train.st: training there and evaluating on data/ would be
# training on the test set. The job aborts if that combination is requested.
#
# Submit:  sbatch --export=ALL,MANIFEST=hpc/uct/manifests/<name>.txt hpc/uct/submit_multi.slurm
#
# SELF-RESUBMITTING: the job requeues itself at the end of every
# allocation until all cells have results, so a 3-seed manifest that overruns
# the 12h walltime finishes unattended. Completed cells are skipped and the
# interrupted cell auto-resumes from its checkpoint. The chain stops on
# its own if an allocation makes no progress, or after CHAIN_MAX links
# (default 6 = 72h). Manual resubmission with the same command still works.
# NOTE (Windows): dos2unix this file AND the manifest before submitting.
# =============================================================================
#SBATCH --job-name=byt5_multi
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

set -uo pipefail    # NOT -e: a failing cell must not abort the remaining cells
mkdir -p logs

: "${MANIFEST:?set MANIFEST=hpc/uct/manifests/<name>.txt via --export}"
[ -f "$MANIFEST" ] || { echo "FATAL: manifest '$MANIFEST' not found" >&2; exit 1; }

module purge
module load python/miniconda3-py3.12
unset PYTHONPATH
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/$USER/envs/byt5
PY=/scratch/$USER/envs/byt5/bin/python
[ -x "$PY" ] || { echo "ERROR: no interpreter at $PY -- run hpc/uct/setup_env.sh" >&2; exit 1; }

export HF_HOME=/scratch/$USER/hf_cache
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export OPTIM=adafactor

# Evaluation corpus + decode width for THIS job (see header). Defaults reproduce
# the original behaviour exactly, so existing manifests are unaffected.
EVAL_DATA="${EVAL_DATA:-data}"
export NUM_BEAMS="${NUM_BEAMS:-4}"
echo "Eval corpus: $EVAL_DATA | num_beams: $NUM_BEAMS"
# Base models fit batch 8 even on the long adult corpus at 48 GB, so no per-cell
# batch override is needed here (unlike the 16 GB V100 / 12 GB 3060).

echo "Job $SLURM_JOB_NAME ($SLURM_JOB_ID) on $(hostname) | manifest=$MANIFEST | $(date '+%F %T')"
"$PY" -c 'import torch; print("torch",torch.__version__,"| cuda",torch.cuda.is_available(),"|",(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU"))'

n=0
while IFS='|' read -r MODEL COND TRAINDATA RUNTAG SEED LR LS MSLUG || [ -n "${MODEL:-}" ]; do
  case "${MODEL:-}" in ''|\#*) continue;; esac
  n=$((n+1))
  TRAINDATA="${TRAINDATA:-data}"; SEED="${SEED:-42}"; LR="${LR:-3e-4}"; LS="${LS:-0.0}"
  MSLUG="$(echo "${MSLUG:-}" | tr -d '[:space:]')"

  # Skip a cell whose results already exist -> cheap resubmission after a kill.
  slug="${MSLUG:-${MODEL##*/}}"
  ctag=""; [ -n "$COND" ] && ctag="_$COND"
  rtag=""; [ -n "$RUNTAG" ] && rtag="-$RUNTAG"
  resfile="results/test_predictions_${slug}${ctag}${rtag}.txt"
  if [ -f "$resfile" ]; then echo ">>> CELL $n already complete ($resfile) -- skipping"; continue; fi

  echo ""
  echo "==================== CELL $n @ $(date '+%F %T') ===================="
  echo "model=$MODEL cond=${COND:-(in-domain)} train=$TRAINDATA tag=$RUNTAG seed=$SEED lr=$LR ls=$LS"

  # Contamination guard: a CHILDES-derived training set shares its item pool with
  # data/, so it may only be scored on its own test split. Adult (autshumato) is
  # a genuinely disjoint corpus and is exempt — that IS the transfer experiment.
  case "$TRAINDATA" in
    *autshumato*) ;;                                   # disjoint corpus, any eval ok
    *) if [ "$TRAINDATA" != "$EVAL_DATA" ]; then
         echo ">>> CELL $n ABORTED: train='$TRAINDATA' but eval='$EVAL_DATA'." >&2
         echo "    These share an item pool — evaluating there would test on training data." >&2
         echo "    Re-submit with EVAL_DATA=$TRAINDATA." >&2
         continue
       fi ;;
  esac

  # A local warm-start checkpoint must exist before we try to load it; a missing
  # path would otherwise be passed to from_pretrained as if it were a hub id and
  # fail confusingly under TRANSFORMERS_OFFLINE. Hub ids (no leading ./ or /,
  # and not under outputs/) are left alone.
  case "$MODEL" in
    ./*|/*|outputs/*)
      if [ ! -f "$MODEL/config.json" ]; then
        echo ">>> CELL $n ABORTED: warm-start '$MODEL' has no config.json." >&2
        continue
      fi
      if [ -z "$MSLUG" ]; then
        echo ">>> CELL $n ABORTED: local checkpoint needs field 8 (MODEL_SLUG)." >&2
        continue
      fi;;
  esac

  export MODEL_NAME="$MODEL" CONDITION="$COND" RUN_TAG="$RUNTAG" SEED="$SEED" LEARNING_RATE="$LR" LABEL_SMOOTHING="$LS"
  export MODEL_SLUG="$MSLUG"
  DATA_DIR="$TRAINDATA"  "$PY" scripts/train.py    || echo ">>> CELL $n TRAIN failed (continuing)"
  DATA_DIR="$EVAL_DATA"  "$PY" scripts/evaluate.py || echo ">>> CELL $n EVAL failed (continuing)"
  echo "-------------------- CELL $n done @ $(date '+%F %T') --------------------"
done < "$MANIFEST"

echo ""
echo "All $n cells processed. Job done @ $(date '+%F %T')."

# -----------------------------------------------------------------------------
# SELF-RESUBMISSION. A 3-seed manifest does not always fit one 12h allocation
# (job 1177731 was killed by the walltime at epoch 12), so the job requeues
# itself until every cell has produced its results file.
#
# Two independent stops, so a broken cell can never loop forever:
#   1. no progress  — if this allocation completed no NEW cell, resubmitting
#                     would just repeat the same failure. Stop and report.
#   2. CHAIN_MAX    — hard ceiling on links in the chain (default 6 = 72h).
# A cell killed mid-training still counts as progress via its checkpoints, so
# the "no progress" test uses results files AND the newest checkpoint step.
# -----------------------------------------------------------------------------
remaining=0
while IFS='|' read -r MODEL COND TRAINDATA RUNTAG SEED LR LS MSLUG || [ -n "${MODEL:-}" ]; do
  case "${MODEL:-}" in ''|\#*) continue;; esac
  MSLUG="$(echo "${MSLUG:-}" | tr -d '[:space:]')"
  slug="${MSLUG:-${MODEL##*/}}"
  ctag=""; [ -n "$COND" ] && ctag="_$COND"
  rtag=""; [ -n "$RUNTAG" ] && rtag="-$RUNTAG"
  [ -f "results/test_predictions_${slug}${ctag}${rtag}.txt" ] || remaining=$((remaining+1))
done < "$MANIFEST"

if [ "$remaining" -eq 0 ]; then
  echo "CHAIN: all cells complete — not resubmitting."
  exit 0
fi

CHAIN_DEPTH="${CHAIN_DEPTH:-1}"
CHAIN_MAX="${CHAIN_MAX:-6}"
progress=$(ls -1 results/test_predictions_*.txt 2>/dev/null | wc -l)
progress="$progress-$(ls -1d outputs/*/checkpoint-* 2>/dev/null | wc -l)"

if [ "$CHAIN_DEPTH" -ge "$CHAIN_MAX" ]; then
  echo "CHAIN: depth $CHAIN_DEPTH reached CHAIN_MAX=$CHAIN_MAX with $remaining cell(s)" \
       "outstanding — stopping. Raise CHAIN_MAX or investigate." >&2
  exit 1
fi
if [ "${CHAIN_PROGRESS:-}" = "$progress" ]; then
  echo "CHAIN: no new results or checkpoints since the previous link" \
       "($progress) — a cell is failing rather than running out of time." >&2
  echo "       Stopping instead of looping. Check the CELL errors above." >&2
  exit 1
fi

# NOT "$0": SLURM runs a spooled copy of this script, whose path disappears with
# the job. Resubmit the repo copy, from the submit directory the relative paths
# (results/, outputs/) are all resolved against.
SELF="${SLURM_SUBMIT_DIR:-$PWD}/hpc/uct/submit_multi.slurm"
[ -f "$SELF" ] || { echo "CHAIN: cannot find $SELF to resubmit" >&2; exit 1; }

echo "CHAIN: $remaining cell(s) outstanding — resubmitting (link $((CHAIN_DEPTH+1))/$CHAIN_MAX)."
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
sbatch --export="ALL,MANIFEST=$MANIFEST,EVAL_DATA=$EVAL_DATA,NUM_BEAMS=$NUM_BEAMS,CHAIN_DEPTH=$((CHAIN_DEPTH+1)),CHAIN_MAX=$CHAIN_MAX,CHAIN_PROGRESS=$progress" \
  "$SELF"
