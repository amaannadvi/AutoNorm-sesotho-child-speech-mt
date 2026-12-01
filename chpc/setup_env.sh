#!/bin/bash
# =============================================================================
# CHPC Lengau ONE-TIME ENVIRONMENT SETUP  (OFFLINE)
#
# Lengau's login node has NO outbound internet -- not even DNS-resolvable hosts
# on port 443, verified 2026-07-21. So unlike the UCT equivalent, this script
# cannot download anything. Everything must be staged in first from a machine
# that does have internet:
#
#   1. Wheels     -> /mnt/lustre/users/$USER/wheels
#   2. Model      -> /mnt/lustre/users/$USER/models/byt5-base
#
#   Both are produced and uploaded by chpc/stage_offline.ps1 on the Windows box.
#
# Then, on the LOGIN NODE:
#   cd /mnt/lustre/users/$USER/Translation
#   bash chpc/setup_env.sh
#
# NOTE (Windows users): dos2unix chpc/setup_env.sh  before running.
# =============================================================================

set -euo pipefail

ENV_PREFIX="/mnt/lustre/users/$USER/envs/byt5"
WHEELS="/mnt/lustre/users/$USER/wheels"
MODEL_DIR="/mnt/lustre/users/$USER/models/byt5-base"
REQS="chpc/requirements-chpc.txt"

# Lengau is CentOS 7.9 / glibc 2.17, so only manylinux2014 wheels load, and the
# anaconda module already ships a usable torch. Rather than shipping ~500MB of
# torch wheels, the venv inherits the system torch via --system-site-packages.
BASE_PY="/home/apps/chpc/bio/anaconda3-2024.10.1/bin/python"

echo "==> Checking staged prerequisites"
for d in "$WHEELS" "$MODEL_DIR"; do
    if [ ! -d "$d" ]; then
        echo "ERROR: $d is missing. Run chpc/stage_offline.ps1 from Windows first." >&2
        exit 1
    fi
done
[ -f "$MODEL_DIR/pytorch_model.bin" ] || { echo "ERROR: no weights in $MODEL_DIR" >&2; exit 1; }

echo "==> Loading conda module (for the base interpreter only)"
module purge
module load chpc/python/anaconda/3-2024.10.1   # python 3.12.7, torch 2.6.0+cu124

# CRITICAL: module files commonly export PYTHONPATH pointing at a shared,
# read-only site-packages, PREPENDED to sys.path -- it shadows the env's own
# packages and makes pip try to write to a read-only install. This exact fault
# broke setup twice on the UCT cluster (2026-07-21).
unset PYTHONPATH

echo "==> Creating venv at ${ENV_PREFIX} (inherits system torch)"
if [ ! -d "${ENV_PREFIX}" ]; then
    "${BASE_PY}" -m venv --system-site-packages "${ENV_PREFIX}"
else
    echo "    Env already exists, reusing it."
fi

# Address the env interpreter by absolute path -- never trust PATH.
PY="${ENV_PREFIX}/bin/python"
[ -x "${PY}" ] || { echo "ERROR: no interpreter at ${PY}" >&2; exit 1; }
echo "==> Using interpreter: ${PY}"
"${PY}" -V

echo "==> Installing from staged wheels (no network)"
"${PY}" -m pip install --no-index --find-links="${WHEELS}" -r "${REQS}"

echo "==> Installed versions"
echo "    NOTE: these deliberately differ from the UCT environment -- glibc 2.17"
echo "    limits the compiled packages, and torch comes from the system module."
"${PY}" - <<'PYEOF'
import torch, transformers, datasets, accelerate, sacrebleu, numpy
for m in (torch, transformers, datasets, accelerate, sacrebleu, numpy):
    print(f"    {m.__name__:15s} {m.__version__}")
print(f"    torch CUDA build: {torch.version.cuda}")
PYEOF

echo "==> Verifying the model loads from ${MODEL_DIR}"
# The model is a plain directory, not a HuggingFace cache -- so no HF_HOME and no
# TRANSFORMERS_OFFLINE needed. The job scripts pass this path as MODEL_NAME, and
# train.py derives its output dir from the last path segment ("byt5-base").
MODEL_DIR="${MODEL_DIR}" "${PY}" - <<'PYEOF'
import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
d = os.environ["MODEL_DIR"]
m = AutoModelForSeq2SeqLM.from_pretrained(d)
AutoTokenizer.from_pretrained(d)
print(f"    OK: {sum(p.numel() for p in m.parameters())/1e6:.1f}M params")
PYEOF

# PBS will not create the log directory, and -o/-e point into it.
mkdir -p logs

echo ""
echo "==> Setup complete."
echo "    Env:   ${ENV_PREFIX}"
echo "    Model: ${MODEL_DIR}"
echo "    Next:  qsub chpc/submit_smoke_test.pbs"
