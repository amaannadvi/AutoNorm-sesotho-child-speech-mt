#!/bin/bash
# =============================================================================
# UCT HPC (hpc.uct.ac.za) ONE-TIME ENVIRONMENT SETUP
# Run this ONCE on the LOGIN NODE (hpc.uct.ac.za) after transferring the project.
# It creates a conda env, installs requirements, and pre-downloads
# the ByT5 checkpoints into HF_HOME so the (possibly offline) compute nodes can
# train without internet access.
#
#   Usage:   cd /scratch/$USER/Translation     # wherever you rsync'd the project
#            bash hpc/uct/setup_env.sh
#
# NOTE (Windows users): dos2unix hpc/uct/setup_env.sh  before running, or you may
# see "bad interpreter: No such file or directory".
#
# Run this on the LOGIN NODE (which has internet), NOT inside an sbatch job.
# =============================================================================

set -euo pipefail

# ----- Configuration (edit if you prefer different locations) -----
ENV_PREFIX="/scratch/$USER/envs/byt5"
export HF_HOME="/scratch/$USER/hf_cache"
PYTHON_VERSION="3.12"                        # matches the local dev venv (3.12.10)
TORCH_VERSION="2.7.1"                        # matches local; must be >=2.6 (see below)

echo "==> Loading conda module"
module purge
module load python/miniconda3-py3.12          # confirmed 2026-07-21 via `module avail python`

# CRITICAL: the module exports
#   PYTHONPATH=/opt/exp_soft/miniconda3-py3.12/lib/python3.12/site-packages/
# which is *prepended* to sys.path, so the shared read-only install shadows this
# env's own site-packages. Symptoms: pip tries to upgrade the cluster's pip and
# dies with EPERM (observed 2026-07-21), and any package present in both places
# resolves to the shared copy rather than the one installed here.
unset PYTHONPATH

source "$(conda info --base)/etc/profile.d/conda.sh"

echo "==> Creating conda env at ${ENV_PREFIX} (python ${PYTHON_VERSION})"
if [ ! -d "${ENV_PREFIX}" ]; then
    conda create --yes --prefix "${ENV_PREFIX}" "python=${PYTHON_VERSION}"
else
    echo "    Env already exists, reusing it."
fi
conda activate "${ENV_PREFIX}"

# Do NOT rely on `conda activate` having rewritten PATH. On 2026-07-21 a run of
# this script reached here with `python` still resolving to the shared, read-only
# module install (/opt/exp_soft/miniconda3-py3.12), so `pip` tried to upgrade the
# cluster's pip and died with EPERM. Addressing the env's interpreter by absolute
# path cannot silently target the wrong installation.
PY="${ENV_PREFIX}/bin/python"
if [ ! -x "${PY}" ]; then
    echo "ERROR: no interpreter at ${PY} -- did conda create succeed?" >&2
    exit 1
fi
echo "==> Using interpreter: ${PY}"
"${PY}" -c 'import sys; print("    ", sys.version)'

echo "==> Upgrading pip"
"${PY}" -m pip install --upgrade pip

echo "==> Installing PyTorch ${TORCH_VERSION} (CUDA build)"
# torch is installed separately from requirements.txt because it needs a
# CUDA-specific index. The cluster has no cuda/* module (confirmed 2026-07-21),
# so the wheel must carry its own CUDA runtime; only the driver comes from the node.
#
# The version is pinned and the index matters: the cu121 index caps at torch
# 2.5.1, and transformers 5.x refuses to load .bin checkpoints (which is all
# google/byt5-base ships) on torch < 2.6 -- CVE-2025-32434. That combination
# failed outright on 2026-07-21. 2.7.1 matches the local dev environment.
"${PY}" -m pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cu126

echo "==> Installing project requirements"
# Assumes you run this from the project root (where requirements.txt lives).
"${PY}" -m pip install -r requirements.txt

echo "==> Installed versions (compare against your local env -- they should match)"
"${PY}" - <<'PYEOF'
import torch, transformers, datasets, accelerate, sacrebleu, numpy
for m in (torch, transformers, datasets, accelerate, sacrebleu, numpy):
    print(f"    {m.__name__:15s} {m.__version__}")
PYEOF

echo "==> Pre-downloading ByT5 checkpoints into HF_HOME=${HF_HOME}"
mkdir -p "${HF_HOME}"
# Download WITHOUT offline mode so the model + tokenizer land in the cache.
# The compute nodes run with TRANSFORMERS_OFFLINE=1, so anything not cached here
# is a job failure later.
#
# BASE MODELS, per supervisor direction (2026-07-23): prioritise more base-model
# results (CHILDES-vs-adult) before larger models. So cache google/byt5-base and
# masakhane/afri-byt5-base -- the two models the RQ3 ByT5-vs-AfriByT5 comparison
# needs. Disk is no longer the constraint it was: scratch is now 150GB (was 50GB),
# and base+afri cost ~4.4GB + ~4.6GB in the cache,
# well within budget alongside training peaks. byt5-large is deferred, not
# deleted -- uncomment its line below to also cache it when large runs resume.
"${PY}" - <<'PYEOF'
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
names = [
    "google/byt5-base",
    "masakhane/afri-byt5-base",
    # "google/byt5-large",   # deferred (supervisor: base first); uncomment to re-add
]
for name in names:
    print(f"Caching {name} into {os.environ.get('HF_HOME')} ...")
    AutoTokenizer.from_pretrained(name)
    AutoModelForSeq2SeqLM.from_pretrained(name)
    print(f"  {name}: cached.")
print("All models + tokenizers cached successfully.")
PYEOF

echo ""
echo "==> Setup complete."
echo "    Env:      ${ENV_PREFIX}"
echo "    HF cache: ${HF_HOME}"
echo "    Next: submit the smoke test ->  sbatch hpc/uct/submit_smoke_test.slurm"
