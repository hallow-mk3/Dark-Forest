param(
    [switch]$CpuOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $RepoRoot

function Find-Vcvars64 {
    $vswhere = "C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $inst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($inst) {
            $cand = Join-Path $inst "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $cand) { return $cand }
        }
    }
    foreach ($p in @(
        "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    )) {
        if (Test-Path $p) { return $p }
    }
    return $null
}

try {
    $Vcvars = Find-Vcvars64
    $Features = if ($CpuOnly) { "python" } else { "python,cuda" }

    Write-Host "Building darkforest-py (features=$Features)..."
    if ($Vcvars) {
        cmd /c "`"$Vcvars`" >nul && cargo build --release -p darkforest-py --features $Features"
    } else {
        cargo build --release -p darkforest-py --features $Features
    }
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }

    $Dll = Join-Path $RepoRoot "target\release\darkforest_py.dll"
    $Pyd = Join-Path $RepoRoot "darkforest-py\python\darkforest\_darkforest_py.pyd"
    Copy-Item -Force $Dll $Pyd
    Write-Host "Installed Python extension: $Pyd"

    $env:PYTHONPATH = Join-Path $RepoRoot "darkforest-py\python"
    pytest -v (Join-Path $RepoRoot "darkforest-py\tests\test_qec_sdk.py")
    if ($LASTEXITCODE -ne 0) {
        throw "pytest failed with exit code $LASTEXITCODE"
    }
} finally {
    Pop-Location
}
