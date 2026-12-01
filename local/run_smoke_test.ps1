<#
.SYNOPSIS
    Local RTX 3060 smoke test -- byt5-base, 500 train / 50 val / 20 test.

.DESCRIPTION
    Validates the whole pipeline (load -> tokenize -> train -> generate ->
    decode -> score -> save) in minutes, before committing the GPU to a run of
    many hours. Writes to outputs/byt5-base-finetuned-smoke/ and
    results/test_predictions_byt5-base-smoke.txt, so it can never touch a real
    run's state.

    Smoke metrics are meaningless and must never be reported.

.EXAMPLE
    powershell -File local\run_smoke_test.ps1
#>
[CmdletBinding()]
param(
    # Batch size per step. The smoke test runs in fp32 (it validates
    # plumbing, and must work on CPU too), which is the heaviest configuration
    # this project ever puts on the card -- so if it fits here, the bf16 full
    # run fits. Drop to 4 if it OOMs.
    [int]$BatchSize = 8,

    # Keep the smoke-test output directory afterwards instead of deleting it.
    [switch]$KeepOutputs
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot\_common.ps1"

Enter-Byt5Env

$env:SMOKE_TEST       = '1'
$env:MODEL_NAME       = 'google/byt5-base'
$env:OPTIM            = 'adafactor'
$env:TRAIN_BATCH_SIZE = "$BatchSize"
$env:EVAL_BATCH_SIZE  = "$BatchSize"
$env:GRAD_ACCUM       = '4'
$env:NUM_WORKERS      = '0'

$log = Start-RunLog -Name 'smoke'
Write-Host "Logging to $log" -ForegroundColor Cyan

Invoke-Stage -Name 'train'    -Script 'scripts/train.py'    -Log $log
Invoke-Stage -Name 'evaluate' -Script 'scripts/evaluate.py' -Log $log

$smokeDir = 'outputs/byt5-base-finetuned-smoke'
if (-not $KeepOutputs -and (Test-Path $smokeDir)) {
    # Full-size checkpoints (~6.6GB) for a throwaway 500-sentence model. They
    # are of no use once the run has passed, and the equivalent leftovers on
    # the cluster were what put scratch over quota.
    Write-Host "Removing $smokeDir (pass -KeepOutputs to keep it)" -ForegroundColor DarkGray
    Remove-Item -Recurse -Force $smokeDir
}

Write-Host ''
Write-Host 'Smoke test passed. Full run: powershell -File local\run_full.ps1' -ForegroundColor Green
Write-Host "Log: $log" -ForegroundColor Green
