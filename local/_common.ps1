<#
    Shared setup for the local RTX 3060 runs. Dot-sourced by run_smoke_test.ps1
    and run_full.ps1; not meant to be run directly.

    Everything here exists so that the two run scripts differ only in the
    knobs that actually matter (dataset size, epochs, precision), the same way
    submit_smoke_test.slurm differs from submit_byt5.slurm.
#>

# Where HuggingFace keeps downloaded models. Set explicitly rather than left to
# the default, so the cache does not move when a run is launched from a
# different shell, a scheduled task, or an IDE terminal with its own
# environment -- a moved cache means re-downloading 4.4GB of byt5-base.
if (-not $env:HF_HOME) {
    $env:HF_HOME = Join-Path $env:USERPROFILE '.cache\huggingface'
}

# Tokenized-dataset cache (see train.py). Project-local and gitignored.
if (-not $env:TOKENIZED_CACHE_DIR) {
    $env:TOKENIZED_CACHE_DIR = '.cache/tokenized'
}

# Windows console defaults to cp1252, which raises UnicodeEncodeError the
# moment a Sesotho line with a non-Latin-1 character is printed.
$env:PYTHONIOENCODING = 'utf-8'

# These runs are piped through Tee-Object, so stdout is not a TTY and train.py
# switches to its non-interactive logging profile. That profile was written for
# batch-scheduler .out files, where `info` is what makes a failed job
# diagnosable; locally it buries the loss curve under a full config dump per
# model load. train.py takes these as defaults, so setting them here wins.
$env:TRANSFORMERS_VERBOSITY = 'warning'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

$script:Python = Join-Path (Split-Path $PSScriptRoot -Parent) 'byt5-env\Scripts\python.exe'

function Enter-Byt5Env {
    <#  Verify the venv and the GPU before anything expensive happens. Failing
        here costs seconds; failing three hours into a run costs an evening. #>
    if (-not (Test-Path $script:Python)) {
        throw "No interpreter at $script:Python -- run local\setup_env.ps1 first."
    }

    & $script:Python (Join-Path $PSScriptRoot 'probe_env.py')
    if ($LASTEXITCODE -ne 0) { throw 'Environment probe failed -- see the output above.' }
    Write-Host ''
}

function Start-RunLog {
    <#  One timestamped log per run under logs/ (gitignored), mirroring the
        cluster's logs/%x_%j.out. Named, not overwritten, so a resumed run
        does not destroy the record of the chunk before it. #>
    param([Parameter(Mandatory)][string]$Name)

    New-Item -ItemType Directory -Force -Path 'logs' | Out-Null
    $stamp = Get-Date -Format 'yyyy-MM-dd_HHmmss'
    $path = "logs\local_${Name}_${stamp}.log"
    "=== $Name run started $(Get-Date -Format 's') ===" | Out-File -FilePath $path -Encoding utf8
    return $path
}

function Invoke-Stage {
    <#  Run one python script, streaming output to the console and the log at
        once, and stop the whole run if it fails -- an evaluate.py that scores
        a half-trained model because train.py crashed is worse than no output. #>
    param(
        [Parameter(Mandatory)][string]$Name,
        [Parameter(Mandatory)][string]$Script,
        [Parameter(Mandatory)][string]$Log
    )

    Write-Host ''
    Write-Host "--- $Name ($Script) ---" -ForegroundColor Cyan
    $started = Get-Date

    # PowerShell 5.1 wraps every stderr line from a native exe in an
    # ErrorRecord, which under `$ErrorActionPreference = 'Stop'` would abort
    # the run on the first HuggingFace warning. Relax it for the call and read
    # the real verdict from the exit code, and stringify the records so the log
    # holds plain text instead of PowerShell error formatting.
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        # -u is not optional here. Piping to Tee-Object makes Python's stdout
        # block-buffered, so a run that logs a loss line every 25 steps would
        # show nothing until it exited -- on a run of many hours, that is the
        # difference between watching progress and staring at a blank file.
        # Not Tee-Object: in PowerShell 5.1 it has no -Encoding parameter and
        # writes UTF-16, which would leave the only record of an overnight run
        # in a file that greps as garbage. Add-Content -Encoding utf8 keeps the
        # log plain text, and Write-Host keeps the console live.
        & $script:Python -u $Script 2>&1 |
            ForEach-Object {
                $text = if ($_ -is [System.Management.Automation.ErrorRecord]) { $_.Exception.Message }
                        else { [string]$_ }
                Write-Host $text
                Add-Content -Path $Log -Value $text -Encoding utf8
            }
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previous
    }

    $elapsed = (Get-Date) - $started
    $line = "--- $Name exited $code after $($elapsed.ToString('hh\:mm\:ss')) ---"
    Add-Content -Path $Log -Value $line -Encoding utf8

    if ($code -ne 0) {
        Write-Host $line -ForegroundColor Red
        throw "$Name failed with exit code $code -- see $Log"
    }
    Write-Host $line -ForegroundColor DarkGray
}
