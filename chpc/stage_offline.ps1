# =============================================================================
# Stage everything CHPC Lengau needs, from a machine that HAS internet.
#
# Lengau's login node has no outbound internet at all (verified 2026-07-21:
# even 8.8.8.8:53 is blocked), so nothing can be downloaded there. This script
# collects the pieces here and uploads them:
#
#   wheels -> /mnt/lustre/users/<user>/wheels
#   model  -> /mnt/lustre/users/<user>/models/byt5-base
#
# Then run chpc/setup_env.sh on the login node.
#
# Two constraints drive the odd choices below:
#   * Lengau is CentOS 7.9 / glibc 2.17 -> only manylinux2014 wheels load, hence
#     the --platform pin and the separate requirements-chpc.txt.
#   * The anaconda module already provides torch 2.6.0+cu124, so the torch wheel
#     (~500MB) is deliberately discarded and the venv inherits the system one.
#
# Usage:  powershell -File chpc/stage_offline.ps1
# =============================================================================
param(
    [string]$RemoteHost = "chpcscp",   # NOT lengau: CHPC policy forbids bulk transfer to the login node
    [string]$RemoteUser = "YOUR_USER",
    [string]$Model      = "google/byt5-base"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path $PSScriptRoot -Parent
$staging     = Join-Path $env:TEMP "chpc_staging"
$wheelDir    = Join-Path $staging "wheels"
# Slug-derived, NOT hardcoded: staging a second model (e.g. afri-byt5-base) must
# land in its own models/<slug> dir, or it silently overwrites byt5-base.
$slug        = ($Model -replace '.*/', '')
$modelDir    = Join-Path $staging $slug
$python      = Join-Path $projectRoot "byt5-env\Scripts\python.exe"
$remoteBase  = "/mnt/lustre/users/$RemoteUser"

New-Item -ItemType Directory -Force -Path $wheelDir, $modelDir | Out-Null

Write-Host "==> Downloading manylinux2014 wheels (glibc 2.17 compatible)"
& $python -m pip download -r (Join-Path $PSScriptRoot "requirements-chpc.txt") `
    --dest $wheelDir `
    --platform manylinux2014_x86_64 --python-version 3.12 `
    --implementation cp --only-binary=:all:
if ($LASTEXITCODE -ne 0) { throw "pip download failed" }

# accelerate depends on torch, so pip fetches it even though we never install it.
# The cluster's anaconda module supplies torch 2.6.0+cu124 instead.
Write-Host "==> Discarding torch/CUDA wheels (cluster provides torch)"
Remove-Item -Path (Join-Path $wheelDir "torch-*.whl"), `
                  (Join-Path $wheelDir "nvidia_*.whl"), `
                  (Join-Path $wheelDir "triton-*.whl") -ErrorAction SilentlyContinue
$wheelMB = [math]::Round((Get-ChildItem $wheelDir | Measure-Object Length -Sum).Sum / 1MB, 1)
Write-Host "    $((Get-ChildItem $wheelDir).Count) wheels, $wheelMB MB"

Write-Host "==> Downloading $Model weights"
# local_dir (not the HF cache): the cache uses symlinks, which Windows refuses
# without admin/Developer Mode. A flat directory also transfers cleanly and is
# loaded directly by path on the cluster -- no HF cache layout to reconstruct.
# byt5-base ships no safetensors, so this is a 2.3GB pytorch_model.bin.
& $python -c @"
from huggingface_hub import snapshot_download
snapshot_download('$Model', local_dir=r'$modelDir',
    allow_patterns=['config.json','generation_config.json','pytorch_model.bin',
                    'tokenizer_config.json','special_tokens_map.json'])
"@
if ($LASTEXITCODE -ne 0) { throw "model download failed" }
Remove-Item -Recurse -Force (Join-Path $modelDir ".cache") -ErrorAction SilentlyContinue

Write-Host "==> Uploading wheels to ${RemoteHost}:$remoteBase/wheels"
$wheelTar = Join-Path $env:TEMP "chpc_wheels.tar.gz"
tar -czf $wheelTar -C $wheelDir .
scp -q $wheelTar "${RemoteHost}:$remoteBase/"
ssh $RemoteHost "cd '$remoteBase' && rm -rf wheels && mkdir -p wheels && tar -xzf chpc_wheels.tar.gz -C wheels && rm chpc_wheels.tar.gz && ls wheels | wc -l"
if ($LASTEXITCODE -ne 0) { throw "wheel upload failed" }

Write-Host "==> Uploading model (~2.2GB -- this is the slow part)"
ssh $RemoteHost "mkdir -p '$remoteBase/models/$slug'"
scp -C "$modelDir\*" "${RemoteHost}:$remoteBase/models/$slug/"
if ($LASTEXITCODE -ne 0) { throw "model upload failed" }

Write-Host "==> Verifying sizes match"
ssh $RemoteHost "ls -l '$remoteBase/models/$slug/pytorch_model.bin'"
Write-Host ("    local: {0:N0} bytes" -f (Get-Item (Join-Path $modelDir "pytorch_model.bin")).Length)

Write-Host "==> Staging complete."
Write-Host "    Next: ssh $RemoteHost, then:"
Write-Host "      cd $remoteBase/Translation && bash chpc/setup_env.sh"
