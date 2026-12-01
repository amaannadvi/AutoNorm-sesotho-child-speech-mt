<#
.SYNOPSIS
    One-time local environment build for the RTX 3060 runs.

.DESCRIPTION
    Creates byt5-env\, installs the CUDA build of PyTorch and the pinned
    requirements, and pre-downloads google/byt5-base into the HuggingFace cache
    so the first training run does not stall on a 4.4GB download.

    Safe to re-run: pip skips what is already installed and the model download
    is a cache hit.

.EXAMPLE
    powershell -File local\setup_env.ps1
#>
[CmdletBinding()]
param(
    # torch is not in requirements.txt: it needs a CUDA-specific index URL.
    # cu118 is what this machine's driver was verified against; a
    # newer driver can use cu126 or cu128 instead.
    [string]$TorchIndex = 'https://download.pytorch.org/whl/cu118',
    [string]$TorchVersion = '2.7.1'
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

$python = 'byt5-env\Scripts\python.exe'

if (-not (Test-Path $python)) {
    Write-Host 'Creating byt5-env (Python 3.12)...' -ForegroundColor Cyan
    py -3.12 -m venv byt5-env
}

& $python -m pip install --upgrade pip
& $python -m pip install "torch==$TorchVersion" --index-url $TorchIndex
& $python -m pip install -r requirements.txt

. "$PSScriptRoot\_common.ps1"

Write-Host ''
Write-Host 'Pre-caching google/byt5-base...' -ForegroundColor Cyan
& $python "$PSScriptRoot\precache_model.py"
if ($LASTEXITCODE -ne 0) { throw 'Model pre-cache failed.' }

Enter-Byt5Env

Write-Host 'Environment ready. Next: powershell -File local\run_smoke_test.ps1' -ForegroundColor Green
