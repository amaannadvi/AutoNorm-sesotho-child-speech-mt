"""
Pre-flight check for the local GPU runs, printed before anything expensive
starts. Exits non-zero if the environment cannot train at all, so the run
scripts stop here rather than three hours in.

Run directly, or via local\\run_smoke_test.ps1 / local\\run_full.ps1.
"""
import os
import sys

import torch
import transformers

print(f"torch       : {torch.__version__}  (cuda {torch.version.cuda})")
print(f"transformers: {transformers.__version__}")
print(f"HF_HOME     : {os.environ.get('HF_HOME', '(default)')}")

if not torch.cuda.is_available():
    # Not fatal -- the pipeline is deliberately device-agnostic and a
    # CPU smoke test is a legitimate plumbing check -- but a full run on CPU
    # would take weeks, so it must never happen by accident.
    print("gpu         : NONE -- CPU only; a full run here would take weeks")
    sys.exit(0 if os.environ.get("SMOKE_TEST") == "1" else 1)

props = torch.cuda.get_device_properties(0)
free, total = torch.cuda.mem_get_info()
print(f"gpu         : {props.name}  ({props.major}.{props.minor})")
print(f"vram        : {total / 1024**3:.1f} GiB total, {free / 1024**3:.1f} GiB free")
print(f"bf16        : {torch.cuda.is_bf16_supported()}")

# byt5-base needs roughly 9-10 GiB in bf16 with Adafactor. Other processes hold
# VRAM too (a browser or a game can easily take 2 GiB), and the failure mode is
# a CUDA OOM partway through an epoch, so warn while it is still cheap to close
# something.
if free / 1024**3 < 10.5:
    print("WARNING     : under 10.5 GiB free -- close other GPU applications, "
          "or pass a smaller -BatchSize")
