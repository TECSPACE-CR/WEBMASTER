$ErrorActionPreference = "Stop"

$linuxHome = (& wsl.exe -d Ubuntu -- sh -lc 'printf %s "$HOME"').Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxHome) {
    throw "Could not determine the Ubuntu WSL home directory."
}

$linuxSource = (& wsl.exe -d Ubuntu -- wslpath -a "$PSScriptRoot").Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxSource) {
    throw "Could not resolve the OpenFOAM case source path in WSL."
}

$linuxCase = "$linuxHome/OpenFOAM/nozzle_case"
$command = "mkdir -p '$linuxCase' && cp -r '$linuxSource/0' '$linuxSource/constant' '$linuxSource/system' '$linuxCase/' && cd '$linuxCase' && export HWLOC_COMPONENTS=-gl && . /opt/openfoam13/etc/bashrc && blockMesh > blockMesh.log 2>&1 && checkMesh -allTopology -allGeometry > checkMesh.log 2>&1 && foamRun -solver shockFluid > solver.log 2>&1"

& wsl.exe -d Ubuntu -- bash -lc $command
$runStatus = $LASTEXITCODE
& wsl.exe -d Ubuntu -- tail -n 45 "$linuxCase/solver.log"

if ($runStatus -ne 0) {
    throw "OpenFOAM failed with exit code $runStatus. Case and logs are in $linuxCase."
}

Write-Output "OpenFOAM completed. Case and logs are in $linuxCase."
