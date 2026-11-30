<#
.SYNOPSIS
  Windows launcher for the LLMServingSim simulator container
  (PowerShell counterpart of scripts/docker-sim.sh).

.DESCRIPTION
  Builds the image from scripts/Dockerfile.sim on first use, then keeps one
  persistent container ("servingsim_docker", same name as the Linux script)
  with the repo bind-mounted at /app/LLMServingSim.

  Windows-specific handling:
    * The ASTRA-Sim build directory lives on a Docker named volume
      (llmservingsim-astra-build). build.sh creates symlinks there, which an
      NTFS bind mount does not support reliably, and compiling on a Linux
      filesystem is much faster.
    * astra-sim/inputs/runs (per-iteration simulator inputs) lives on the
      named volume llmservingsim-astra-runs: small-file I/O on the NTFS bind
      mount made simulations ~8x slower.
    * Before compiling, CRLF line endings (git core.autocrlf=true) are
      stripped from the shell scripts the build runs. The top-level repo
      pins *.sh to LF via .gitattributes; the astra-sim submodule cannot, so
      its build scripts are fixed in place (git still sees them unmodified).

.EXAMPLE
  .\scripts\docker-sim.ps1 compile        # one-time: Chakra + ASTRA-Sim build
  .\scripts\docker-sim.ps1 run            # run serving/run.sh (example sim)
  .\scripts\docker-sim.ps1                # interactive bash in the container
  .\scripts\docker-sim.ps1 exec python -m serving --help
  .\scripts\docker-sim.ps1 rm             # remove container (build volume kept)

  If scripts are blocked, prefix with:
  powershell -ExecutionPolicy Bypass -File .\scripts\docker-sim.ps1 ...
#>
param(
    [Parameter(Position = 0)]
    [ValidateSet('shell', 'compile', 'run', 'exec', 'build', 'stop', 'rm', 'status')]
    [string]$Action = 'shell',

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

# Not 'Stop': Windows PowerShell 5.1 turns any native stderr line (docker
# build progress, "No such image") into a terminating error. Failures are
# detected via $LASTEXITCODE instead.
$ErrorActionPreference = 'Continue'

$Image     = 'llmservingsim-sim:latest'
$Container = 'servingsim_docker'
$Volume     = 'llmservingsim-astra-build'
$RunsVolume = 'llmservingsim-astra-runs'
$Workdir    = '/app/LLMServingSim'
$BuildDir   = "$Workdir/astra-sim/build/astra_analytical/build"
# Per-run ASTRA-Sim inputs (Chakra graphs etc., rewritten every iteration).
# On the NTFS bind mount this made a 3-session run 8x slower (420 s vs 53 s).
$RunsDir    = "$Workdir/astra-sim/inputs/runs"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot  = (Resolve-Path (Join-Path $ScriptDir '..')).Path

function Invoke-Docker {
    & docker @args
    if ($LASTEXITCODE -ne 0) { throw "docker $($args -join ' ') failed (exit $LASTEXITCODE)" }
}

function Test-ImageExists {
    $id = & docker images -q $Image
    return [bool]$id
}

function Get-ContainerState {
    $state = & docker ps -a --filter "name=^${Container}$" --format '{{.State}}'
    if (-not $state) { return 'missing' }
    return $state
}

function Build-Image {
    Write-Host "[docker-sim] building image $Image ..."
    Invoke-Docker build -t $Image -f (Join-Path $ScriptDir 'Dockerfile.sim') $ScriptDir
}

function Start-SimContainer {
    if (-not (Test-ImageExists)) { Build-Image }
    $state = Get-ContainerState
    if ($state -eq 'missing') {
        Write-Host "[docker-sim] creating container $Container (repo: $RepoRoot)"
        Invoke-Docker run -d --name $Container `
            -v "${RepoRoot}:$Workdir" `
            -v "${Volume}:$BuildDir" `
            -v "${RunsVolume}:$RunsDir" `
            -w $Workdir `
            $Image sleep infinity | Out-Null
        # Chakra lives in the container's site-packages (compile.sh installs it),
        # so a fresh container needs it again; the ASTRA-Sim build is on a volume.
        Write-Host "[docker-sim] installing Chakra into the new container"
        & docker exec -w $Workdir $Container pip3 install -q astra-sim/extern/graph_frontend/chakra
        if ($LASTEXITCODE -ne 0) { throw "Chakra install failed (exit $LASTEXITCODE)" }
    } elseif ($state -ne 'running') {
        Invoke-Docker start $Container | Out-Null
    }
}

function Invoke-InContainer([string]$Command, [switch]$Interactive) {
    if ($Interactive) {
        & docker exec -it -w $Workdir $Container bash -c $Command
    } else {
        & docker exec -w $Workdir $Container bash -c $Command
    }
    exit $LASTEXITCODE
}

# Strip CR from every shell script under the repo's own dirs and the
# astra-sim build scripts. Idempotent; a no-op on LF checkouts.
$FixCrlf = 'find scripts serving bench profiler workloads astra-sim/build -name ''*.sh'' -exec sed -i ''s/\r$//'' {} + 2>/dev/null; find . -maxdepth 1 -name ''*.sh'' -exec sed -i ''s/\r$//'' {} +'

switch ($Action) {
    'build'  { Build-Image; exit 0 }
    'status' {
        Write-Host "image:     $(if (Test-ImageExists) { 'present' } else { 'missing' })"
        Write-Host "container: $(Get-ContainerState)"
        exit 0
    }
    'stop'   { if ((Get-ContainerState) -eq 'running') { Invoke-Docker stop $Container | Out-Null }; exit 0 }
    'rm'     { if ((Get-ContainerState) -ne 'missing') { Invoke-Docker rm -f $Container | Out-Null }; exit 0 }
}

Start-SimContainer

switch ($Action) {
    'shell'   { Invoke-InContainer 'exec bash' -Interactive }
    'compile' { Invoke-InContainer "$FixCrlf; bash scripts/compile.sh" }
    'run'     { Invoke-InContainer "$FixCrlf; bash serving/run.sh" }
    'exec'    {
        if (-not $Rest) { throw "usage: docker-sim.ps1 exec <command ...>" }
        Invoke-InContainer ($Rest -join ' ')
    }
}
