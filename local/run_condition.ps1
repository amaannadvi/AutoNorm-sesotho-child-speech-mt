<#
.SYNOPSIS
    Local RTX 3060 run for any RQ3 model x condition cell.

.DESCRIPTION
    Generalises run_full.ps1 (which is hardcoded to byt5-base in-domain) to the
    full RQ3 matrix. Fits any byt5-base-sized model in 12GB bf16 with Adafactor;
    byt5-large does NOT fit locally (use the UCT L40S).

    Three shapes:
      Fine-tune, in-domain (CHILDES):
        run_condition.ps1 -Model masakhane/afri-byt5-base
      Fine-tune, adult->child transfer (train on Autshumato, eval on CHILDES):
        run_condition.ps1 -Model masakhane/afri-byt5-base -Condition ft-autshumato -TrainData data/autshumato
      Zero-shot baseline (no training, score the raw pretrained model on CHILDES):
        run_condition.ps1 -Model google/byt5-base -Baseline

    Training always evaluates on the held-out CHILDES test set (data/test.*),
    whatever it trained on -- that is the shared RQ3 eval set. Interruptible:
    train.py auto-resumes from the highest checkpoint, so an eGPU drop
    costs at most the epoch in progress -- just run the same command again.

.EXAMPLE
    powershell -File local\run_condition.ps1 -Model masakhane/afri-byt5-base
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,

    # Condition tag -> output dir + results filename (train.py/evaluate.py).
    # Empty means the plain "-finetuned" dir, mirroring the existing byt5-base
    # in-domain run so the two are directly comparable.
    [string]$Condition = '',

    # Corpus to TRAIN on. Evaluation is always on data/ (CHILDES test), never
    # this. Use data/autshumato for the adult->child transfer condition.
    [string]$TrainData = 'data',

    # Zero-shot: skip training, score the raw hub model on the CHILDES test set.
    [switch]$Baseline,

    [int]$BatchSize = 8,
    [int]$GradAccum = 4,
    [int]$EvalBatchSize = 4,
    # 0, not 2: on Windows a dataloader worker is spawned, re-imports train.py
    # and builds its own CUDA context worth ~2.4GB of VRAM. On a 12GB card that
    # overcommits, and the driver pages the excess to system RAM instead of
    # failing -- an 8x slowdown that looks like a healthy 100% busy GPU.
    [int]$Workers = 0,
    [int]$MaxEpochs = 0,

    [switch]$SkipEvaluate,
    [switch]$EvaluateOnly
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
. "$PSScriptRoot\_common.ps1"

Enter-Byt5Env

$slug = $Model -replace '.*[/\\]', ''
$env:MODEL_NAME       = $Model
$env:OPTIM            = 'adafactor'
$env:TRAIN_BATCH_SIZE = "$BatchSize"
$env:GRAD_ACCUM       = "$GradAccum"
$env:EVAL_BATCH_SIZE  = "$EvalBatchSize"
$env:NUM_WORKERS      = "$Workers"
if ($MaxEpochs -gt 0) { $env:MAX_EPOCHS = "$MaxEpochs" }
else { Remove-Item Env:\MAX_EPOCHS -ErrorAction SilentlyContinue }
Remove-Item Env:\SMOKE_TEST -ErrorAction SilentlyContinue

# ----- Baseline (zero-shot) -----
if ($Baseline) {
    $env:CONDITION = 'baseline'
    $env:MODEL_PATH = $Model          # score the raw hub model, not a trained dir
    $env:DATA_DIR = 'data'            # CHILDES test
    $log = Start-RunLog -Name "baseline_$slug"
    Write-Host "Zero-shot baseline: $Model on CHILDES test (no training)" -ForegroundColor Cyan
    Write-Host "Logging to $log" -ForegroundColor Cyan
    Invoke-Stage -Name 'evaluate' -Script 'scripts/evaluate.py' -Log $log
    Write-Host ''
    Write-Host 'Done.' -ForegroundColor Green
    Write-Host "  predictions : results/test_predictions_${slug}_baseline.txt"
    return
}

# ----- Fine-tune -----
if ($Condition) { $env:CONDITION = $Condition; $condSuffix = "-$Condition" }
else { Remove-Item Env:\CONDITION -ErrorAction SilentlyContinue; $condSuffix = '-finetuned' }
# Let train/evaluate derive their own paths from slug+condition.
Remove-Item Env:\MODEL_PATH -ErrorAction SilentlyContinue
Remove-Item Env:\OUTPUT_DIR -ErrorAction SilentlyContinue

$outputDir = "outputs/$slug$condSuffix"
$resultsName = if ($Condition) { "test_predictions_${slug}_${Condition}.txt" } else { "test_predictions_${slug}.txt" }

# Checkpoints are ~6.6GB each for a byt5-base-sized model; save_total_limit=2
# plus best/ peaks near 27GB. Refuse to start a run that will die of a full disk
# overnight. (Skipped when only evaluating.)
if (-not $EvaluateOnly) {
    $drive = (Get-Item -LiteralPath '.').PSDrive
    $freeGB = [math]::Round($drive.Free / 1GB, 1)
    Write-Host "Free space on drive $($drive.Name): $freeGB GB (checkpoint rotation peaks near 27 GB)"
    if ($freeGB -lt 30) {
        throw "Only $freeGB GB free -- checkpoint rotation needs ~30 GB. Free space or set OUTPUT_DIR to another drive."
    }
}

# Auto-resume is silent; announce which state is continued (resuming the wrong
# directory is the failure that looks like success).
if (Test-Path $outputDir) {
    $checkpoints = Get-ChildItem $outputDir -Directory -Filter 'checkpoint-*' -ErrorAction SilentlyContinue
    if ($checkpoints) {
        $latest = $checkpoints | Sort-Object { [int]($_.Name -replace '\D') } | Select-Object -Last 1
        Write-Host "Resuming from $($latest.FullName)" -ForegroundColor Yellow
    }
}

$log = Start-RunLog -Name "$slug$condSuffix"
Write-Host "Model=$Model  Condition=$(if($Condition){$Condition}else{'(in-domain)'})  TrainData=$TrainData  Eval=data/ (CHILDES)" -ForegroundColor Cyan
Write-Host "Logging to $log" -ForegroundColor Cyan

if (-not $EvaluateOnly) {
    $env:DATA_DIR = $TrainData        # train on the chosen corpus
    Invoke-Stage -Name 'train' -Script 'scripts/train.py' -Log $log
}
if (-not $SkipEvaluate) {
    $env:DATA_DIR = 'data'            # ALWAYS evaluate on the CHILDES test set
    Invoke-Stage -Name 'evaluate' -Script 'scripts/evaluate.py' -Log $log
}

Write-Host ''
Write-Host 'Done.' -ForegroundColor Green
Write-Host "  best model  : $outputDir/best"
Write-Host "  predictions : results/$resultsName"
Write-Host "  log         : $log"
