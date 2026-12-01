#!/bin/bash
# =============================================================================
# UCT HPC (hpc.uct.ac.za) SLURM batch script -- ByT5-small Sesotho->English
# Full training run: scripts/train.py then scripts/evaluate.py
#
# This targets the UCT ICTS/eResearch HPC cluster (SLURM), NOT the national CHPC.
# See ../../chpc/submit_byt5.pbs for the PBS Pro (national CHPC) equivalent.
#
# NOTE (Windows users): if you edited this file on Windows, convert line endings
# before submitting:   dos2unix submit_byt5.slurm
# CRLF line endings can cause "bad interpreter" / "command not found" errors.
# =============================================================================

# ----- Job identity -----
#SBATCH --job-name=byt5_train

# ----- Account / partition (GPU) -----
# Confirmed 2026-07-20 via `sacctmgr show assoc user=$USER`:
#   compsci  -> ada
#   YOUR_ACCOUNT -> l40s   <-- the GPU allocation used here
# There is NO a100/ampere association on this account; a100 jobs are rejected.
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=l40s

# ----- GPU request (1 card) -----
# gres label must match the partition: l40s -> gpu:l40s:1
#SBATCH --gres=gpu:l40s:1

# ----- CPUs / memory / walltime -----
# l40s nodes have ~48 cores. 10 CPUs is plenty for dataloading.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
# Explicit: the cluster default MinMemoryCPU=10000M would otherwise turn 10 CPUs
# into a silent 100GB request, excluding any node with less free (srvrocgpu014
# had 52GB free on 2026-07-21) and inflating billing -- which fairshare usage is
# charged on -- for a 12h job. 32GB covers 4 dataloader workers, the tokenized
# corpus and the ~5GB model-load transient with room to spare. Raise it if the
# job is ever OOM-killed by the cgroup (check `seff <jobid>` after a run).
#SBATCH --mem=32G
#SBATCH --time=12:00:00                     # chosen from queue data -- see below
# MaxWall for YOUR_ACCOUNT/l40s is 1-00:00:00 (24h), NOT the 48h in UCT's public
# docs -- confirmed via `sacctmgr show assoc user=$USER format=MaxWall`.
#
# 12h is deliberate, from 7 weeks of l40s accounting data (7,588 jobs, analysed
# 2026-07-21). Mean queue wait by requested walltime, this account:
#     <=1h  1.7h      2-6h  3.2h      6-12h  2.9h      12-24h  11.4h
# The 12-24h bucket waits ~4x longer than anything shorter, so a 24h request is
# the worst option. Between 6h and 12h, 12h wins on every statistic except the
# median (where they tie) because it halves the number of queue waits incurred.
# train.py auto-resumes from the last checkpoint, so resubmit this script until
# training reports completion.
# If the run is still cut short, just resubmit: train.py auto-resumes from the
# highest-numbered checkpoint in the output directory.

# ----- Email notifications -----
#SBATCH --mail-user=you@example.com
#SBATCH --mail-type=ALL

# ----- Log files (created below via mkdir -p; %x=jobname %j=jobid) -----
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# Ensure the logs directory exists (SLURM will not create it for you).
mkdir -p logs

# ----- Software modules -----
# UCT uses Environment Modules. Verify current names with `module avail`.
module purge
module load python/miniconda3-py3.12        # confirmed 2026-07-21 via `module avail python`

# CRITICAL: the module exports PYTHONPATH pointing at the shared read-only
# site-packages, which is prepended to sys.path and would shadow this env's
# torch/transformers with whatever the cluster ships. Must be cleared.
unset PYTHONPATH
# There is NO cuda/* module on this cluster (confirmed 2026-07-21 via `module avail`;
# the only CUDA-bearing entries are application modules such as NAMD-*-CUDA).
# The CUDA runtime comes from the conda PyTorch wheels installed by setup_env.sh,
# against the driver present on the GPU node. Nothing to load here.

# ----- Activate the conda env created by setup_env.sh -----
source "$(conda info --base)/etc/profile.d/conda.sh"
# Env lives on scratch to keep home quota free. Adjust path if you put it elsewhere.
conda activate /scratch/$USER/envs/byt5

# Call the env's interpreter by absolute path rather than trusting PATH: if
# activation silently no-ops (observed on the login node 2026-07-21), bare
# `python` is the shared module install, which has no torch. Fail loudly here
# instead of confusingly later.
PY=/scratch/$USER/envs/byt5/bin/python
if [ ! -x "$PY" ]; then
    echo "ERROR: no interpreter at $PY -- run hpc/uct/setup_env.sh first" >&2
    exit 1
fi

# ----- HuggingFace cache on scratch (home volumes are small) -----
export HF_HOME=/scratch/$USER/hf_cache

# Compute-node internet access at UCT is NOT publicly documented (verify with
# UCT HPC support). We pre-download google/byt5-base in setup_env.sh so the job
# works whether or not the node has internet. Offline mode is enabled by default
# for reproducibility; comment these two lines out if nodes have internet and you
# prefer live downloads:
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
# (Datasets are loaded from local data/train.* and data/val.* files, so no
#  dataset download is required regardless.)

# ----- Model selection -----
# train.py/evaluate.py default to byt5-base; set explicitly so the log records
# what was run. Both scripts derive their output paths from this, so switching it
# writes to a separate outputs/<slug>-finetuned/ directory.
# byt5-large (1.23B) is the size that genuinely NEEDS this cluster: it wants
# ~20GB for weights+grads+optimizer, so it cannot run on a 12GB RTX 3060 or a
# 16GB V100, but fits comfortably on the 48GB L40S. byt5-base runs locally
# instead.
export MODEL_NAME=google/byt5-large

# Adafactor, not Adam. T5/ByT5 were pretrained with it, and it factors the
# second moment: for byt5-large that is a ~5GB checkpoint instead of ~14.7GB.
# With Adam this model cannot be checkpointed inside the 50GB scratch quota.
export OPTIM=adafactor

# ----- Diagnostics -----
echo "Job:        $SLURM_JOB_NAME ($SLURM_JOB_ID)"
echo "Host:       $(hostname)"
echo "Partition:  $SLURM_JOB_PARTITION"
echo "Working dir: $(pwd)"
nvidia-smi || echo "WARNING: nvidia-smi not available"

# ----- Run training then evaluation -----
"$PY" -c 'import torch; print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU")'
"$PY" scripts/train.py
"$PY" scripts/evaluate.py

echo "Done."
