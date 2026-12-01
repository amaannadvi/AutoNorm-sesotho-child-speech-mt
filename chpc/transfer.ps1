# =============================================================================
# Transfer the Translation project from this Windows machine to CHPC Lengau.
# Uses Windows' built-in tar + scp (rsync is not available natively on Windows).
#
# Prerequisites:
#   - CHPC VPN connected (note: you cannot be on the UCT VPN at the same time)
#   - SSH key access set up (Host "lengau" in ~/.ssh/config)
#
# Usage:
#   powershell -File chpc/transfer.ps1
#   powershell -File chpc/transfer.ps1 -RemoteDir /mnt/lustre/users/YOUR_USER/Translation
# =============================================================================
param(
    # CHPC policy: "Please do not transfer files directly to lengau.chpc.ac.za.
    # It is a shared login node." All data transfer goes through the dedicated
    # scp node (scp.chpc.ac.za), which mounts the same /mnt/lustre.
    [string]$RemoteHost = "chpcscp",
    [string]$RemoteDir  = "/mnt/lustre/users/YOUR_USER/Translation"
)

$ErrorActionPreference = "Stop"
# chpc/ is ONE level below the project root (the UCT script lives in hpc/uct/,
# two levels down -- do not copy its double Split-Path here).
$projectRoot = Split-Path $PSScriptRoot -Parent
$bundle = Join-Path $env:TEMP "translation_project_chpc.tar.gz"

Write-Host "==> Bundling project from $projectRoot"
# Only what the cluster needs: code, data, job scripts, docs, requirements.
tar -czf $bundle -C $projectRoot `
    --exclude "__pycache__" `
    data scripts hpc chpc docs requirements.txt README.md
if ($LASTEXITCODE -ne 0) { throw "tar failed" }
Write-Host ("    Bundle: {0} ({1:N1} MB)" -f $bundle, ((Get-Item $bundle).Length / 1MB))

Write-Host "==> Creating $RemoteDir on $RemoteHost and uploading"
ssh $RemoteHost "mkdir -p '$RemoteDir'"
if ($LASTEXITCODE -ne 0) { throw "ssh mkdir failed (CHPC VPN connected? key installed?)" }
scp $bundle "${RemoteHost}:$RemoteDir/translation_project.tar.gz"
if ($LASTEXITCODE -ne 0) { throw "scp failed" }

Write-Host "==> Extracting remotely"
# Re-transfers must be idempotent: tar preserves the Windows-derived mode, which
# lands as read-only directories, and without --overwrite tar refuses to replace
# existing files. logs/ must exist before qsub -- PBS will not create it.
ssh $RemoteHost "cd '$RemoteDir' && chmod -R u+w . 2>/dev/null; tar -xzf translation_project.tar.gz --overwrite --no-same-permissions && rm translation_project.tar.gz && mkdir -p logs && dos2unix -q chpc/*.pbs chpc/*.sh 2>/dev/null; ls -la"
if ($LASTEXITCODE -ne 0) { throw "remote extract failed" }

Write-Host "==> Done. Project is at ${RemoteHost}:$RemoteDir"
Write-Host "    Next: ssh $RemoteHost, then: cd $RemoteDir && bash chpc/setup_env.sh"
