<#
.SYNOPSIS
    Local RTX 3060 full training run -- byt5-base on all 62,607 pairs.

.DESCRIPTION
    Trains google/byt5-base (582M) in bf16 with Adafactor, up to 20 epochs with
    early stopping on chrF, then scores the held-out test set. This is the run
    assigned to this machine: byt5-base fits 12GB, so it starts now rather
    than after a mean 11.4h cluster queue.

    The run is interruptible. train.py auto-resumes from the highest-numbered
    checkpoint in outputs/byt5-base-finetuned/, so closing the window,
    a reboot, or Ctrl+C costs at most the epoch in progress -- just run this
    script again. That also makes it safe to stop the run when the machine is
    needed for something else.

    Run local\run_smoke_test.ps1 first, after any change to the pipeline.

.EXAMPLE
    powershell -File local\run_full.ps1

.EXAMPLE
    # Score an already-trained model without training again
    powershell -File local\run_full.ps1 -EvaluateOnly
#>
[CmdletBinding()]
param(
    # Per-device batch. 8 is value and fits 12GB in bf16 with Adafactor.
    # If it OOMs -- most likely during beam-search evaluation, the memory peak --
    # halve it and double -GradAccum to keep the effective batch at 32, which is
    # what the 3e-4 learning rate was chosen for.
    [int]$BatchSize = 8,
    [int]$GradAccum = 4,

    # Evaluation is heavier per example than training (4-beam search over 256
    # byte targets), so it gets its own, smaller, batch.
    [int]$EvalBatchSize = 4,

    # Windows spawns dataloader workers rather than forking them, so each one
    # re-imports train.py and builds its own CUDA context worth ~2.4GB of VRAM.
    # Two of those overcommit a 12GB card and the driver pages the excess to
    # system RAM rather than failing -- an 8x slowdown that presents as a
    # perfectly busy GPU. 0 keeps loading in-process; collating byte-level
    # batches off tokenized arrow is cheap enough that nothing is lost.
    [int]$Workers = 0,

    # Epoch ceiling. 0 = leave train.py's default of 20. Set a lower number to
    # cap a run that has plateaued; on resume the loop stops at this epoch and
    # load_best_model_at_end still restores the best checkpoint, so capping can
    # never keep a worse model than an earlier epoch already produced.
    [int]$MaxEpochs = 0,

    [switch]$SkipEvaluate,
    [switch]$EvaluateOnly
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot\_common.ps1"

Enter-Byt5Env

$env:MODEL_NAME       = 'google/byt5-base'
$env:OPTIM            = 'adafactor'
$env:TRAIN_BATCH_SIZE = "$BatchSize"
$env:GRAD_ACCUM       = "$GradAccum"
$env:EVAL_BATCH_SIZE  = "$EvalBatchSize"
$env:NUM_WORKERS      = "$Workers"
if ($MaxEpochs -gt 0) { $env:MAX_EPOCHS = "$MaxEpochs" }
else { Remove-Item Env:\MAX_EPOCHS -ErrorAction SilentlyContinue }
Remove-Item Env:\SMOKE_TEST -ErrorAction SilentlyContinue

$outputDir = 'outputs/byt5-base-finetuned'

# Checkpoints are ~6.6GB each and save_total_limit=2 keeps two, plus the best
# one and the best/ copy -- call it ~27GB worst case. Refuse to start a run that
# will die of a full disk halfway through the night.
$drive = (Get-Item -LiteralPath '.').PSDrive
$freeGB = [math]::Round($drive.Free / 1GB, 1)
Write-Host "Free space on drive $($drive.Name): $freeGB GB (checkpoint rotation peaks near 27 GB)"
if ($freeGB -lt 30) {
    throw "Only $freeGB GB free -- checkpoint rotation needs ~30 GB. Free space or set OUTPUT_DIR to another drive."
}

# Auto-resume is silent by design, so say out loud which state is being
# continued: resuming the wrong directory is the failure that looks like success.
if (Test-Path $outputDir) {
    $checkpoints = Get-ChildItem $outputDir -Directory -Filter 'checkpoint-*' -ErrorAction SilentlyContinue
    if ($checkpoints) {
        $latest = $checkpoints | Sort-Object { [int]($_.Name -replace '\D') } | Select-Object -Last 1
        Write-Host "Resuming from $($latest.FullName)" -ForegroundColor Yellow
    }
}

$log = Start-RunLog -Name 'full'
Write-Host "Logging to $log" -ForegroundColor Cyan
Write-Host 'TensorBoard: byt5-env\Scripts\tensorboard.exe --logdir outputs/byt5-base-finetuned/runs' -ForegroundColor DarkGray

if (-not $EvaluateOnly) {
    Invoke-Stage -Name 'train' -Script 'scripts/train.py' -Log $log
}
if (-not $SkipEvaluate) {
    Invoke-Stage -Name 'evaluate' -Script 'scripts/evaluate.py' -Log $log
}

Write-Host ''
Write-Host 'Done.' -ForegroundColor Green
Write-Host "  best model  : $outputDir/best"
Write-Host '  predictions : results/test_predictions_byt5-base.txt'
Write-Host "  log         : $log"
