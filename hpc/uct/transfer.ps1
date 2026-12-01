# =============================================================================
# Transfer the Translation project from this Windows machine to the UCT HPC.
# Uses Windows' built-in tar + scp (rsync is not available natively on Windows).
#
# Prerequisites:
#   - UCT VPN connected (hpc.uct.ac.za is only reachable from campus/VPN)
#   - SSH key access set up (Host "ucthpc" in ~/.ssh/config)
#
# Usage:
#   powershell -File hpc\uct\transfer.ps1
#   powershell -File hpc\uct\transfer.ps1 -RemoteDir /scratch/YOUR_USER/Translation
# =============================================================================
param(
    [string]$RemoteHost = "ucthpc",
    [string]$RemoteDir  = "/scratch/YOUR_USER/Translation"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$bundle = Join-Path $env:TEMP "translation_project.tar.gz"

Write-Host "==> Bundling project from $projectRoot"
# Only what the cluster needs: code, data, job scripts, docs, requirements.
tar -czf $bundle -C $projectRoot `
    --exclude "__pycache__" `
    data scripts hpc docs requirements.txt README.md
if ($LASTEXITCODE -ne 0) { throw "tar failed" }
Write-Host ("    Bundle: {0} ({1:N1} MB)" -f $bundle, ((Get-Item $bundle).Length / 1MB))

Write-Host "==> Creating $RemoteDir on $RemoteHost and uploading"
ssh $RemoteHost "mkdir -p '$RemoteDir'"
if ($LASTEXITCODE -ne 0) { throw "ssh mkdir failed (VPN connected? key installed?)" }
scp $bundle "${RemoteHost}:$RemoteDir/translation_project.tar.gz"
if ($LASTEXITCODE -ne 0) { throw "scp failed" }

Write-Host "==> Extracting remotely"
# Re-transfers must be idempotent. Two things get in the way:
#   * tar preserves the Windows-derived mode, which lands as read-only (r-xr-xr-x)
#     on directories -- so a second extract fails with "Cannot open: File exists".
#   * without --overwrite, tar refuses to replace existing files.
# chmod first, then extract with --overwrite --no-same-permissions.
# logs/ must exist BEFORE sbatch: SLURM opens --output/--error itself, before the
# job script runs, so the `mkdir -p logs` inside the .slurm files is too late to
# save the first submission. Create it here.
ssh $RemoteHost "cd '$RemoteDir' && chmod -R u+w . 2>/dev/null; tar -xzf translation_project.tar.gz --overwrite --no-same-permissions && rm translation_project.tar.gz && mkdir -p logs && ls -la"
if ($LASTEXITCODE -ne 0) { throw "remote extract failed" }

Write-Host "==> Done. Project is at ${RemoteHost}:$RemoteDir"
Write-Host "    Next: ssh $RemoteHost, then: cd $RemoteDir && bash hpc/uct/setup_env.sh"
