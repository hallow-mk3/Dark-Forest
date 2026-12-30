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
    $Version = "1.4.0"
    $BundleDir = Join-Path $RepoRoot "dist\darkforest-qec-$Version-win64"
    $Vcvars = Find-Vcvars64
    $CliFeatures = if ($CpuOnly) { "" } else { "--features cuda" }
    $PyFeatures = if ($CpuOnly) { "python" } else { "python,cuda" }

    Write-Host "=== Building Dark Forest Release Bundle v$Version (CpuOnly=$CpuOnly) ==="
    $BuildCmd = "cargo build --release -p darkforest-core --lib && cargo build --release -p darkforest-core $CliFeatures --bin darkforest_cli && cargo build --release -p darkforest-core --bin surface_code_self_healing && cargo build --release -p darkforest-py --features $PyFeatures"
    if ($Vcvars) {
        cmd /c "`"$Vcvars`" >nul && $BuildCmd"
    } else {
        cmd /c $BuildCmd
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Release build failed with exit code $LASTEXITCODE"
    }

    if (Test-Path $BundleDir) {
        Remove-Item -Recurse -Force $BundleDir
    }
    New-Item -ItemType Directory -Force -Path `
        (Join-Path $BundleDir "bin"), `
        (Join-Path $BundleDir "lib"), `
        (Join-Path $BundleDir "include"), `
        (Join-Path $BundleDir "examples"), `
        (Join-Path $BundleDir "python") | Out-Null

    $TargetRel = Join-Path $RepoRoot "target\release"
    Copy-Item -Force (Join-Path $TargetRel "darkforest_cli.exe") (Join-Path $BundleDir "bin\")
    Copy-Item -Force (Join-Path $TargetRel "surface_code_self_healing.exe") (Join-Path $BundleDir "bin\")
    Copy-Item -Force (Join-Path $TargetRel "darkforest_core.dll") (Join-Path $BundleDir "lib\")
    Copy-Item -Force (Join-Path $TargetRel "darkforest_core.dll.lib") (Join-Path $BundleDir "lib\")
    Copy-Item -Force (Join-Path $RepoRoot "darkforest-core\include\darkforest_qec.h") (Join-Path $BundleDir "include\")
    Copy-Item -Force (Join-Path $RepoRoot "darkforest-core\examples\c_qec_smoke.c") (Join-Path $BundleDir "examples\")
    Copy-Item -Force (Join-Path $RepoRoot "darkforest-core\CMakeLists.txt") $BundleDir
    Copy-Item -Force (Join-Path $RepoRoot "darkforest-core\darkforest_qec.pc.in") $BundleDir
    Copy-Item -Force (Join-Path $RepoRoot "LICENSE") $BundleDir
    Copy-Item -Force (Join-Path $RepoRoot "README.md") $BundleDir

    Copy-Item -Recurse -Force (Join-Path $RepoRoot "darkforest-py\python\darkforest") (Join-Path $BundleDir "python\darkforest")
    Copy-Item -Force (Join-Path $TargetRel "darkforest_py.dll") (Join-Path $BundleDir "python\darkforest\_darkforest_py.pyd")
    Copy-Item -Force (Join-Path $TargetRel "darkforest_py.dll") (Join-Path $RepoRoot "darkforest-py\python\darkforest\_darkforest_py.pyd")

    # Compute SHA-256 checksums for every file in the bundle
    $SumsPath = Join-Path $BundleDir "SHA256SUMS.txt"
    $Lines = Get-ChildItem -Recurse -File $BundleDir | Sort-Object FullName | ForEach-Object {
        $Rel = $_.FullName.Substring($BundleDir.Length + 1).Replace('\', '/')
        $Hash = (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLower()
        "$Hash  $Rel"
    }
    Set-Content -Path $SumsPath -Value $Lines -Encoding ascii

    # Verify bundled CLI
    & (Join-Path $BundleDir "bin\darkforest_cli.exe") --version
    if ($LASTEXITCODE -ne 0) { throw "Bundled CLI check failed" }

    # Verify bundled C99 shared library
    $SmokeObj = Join-Path $env:TEMP "df_bundle_smoke.obj"
    $SmokeExe = Join-Path $env:TEMP "df_bundle_smoke.exe"
    if ($Vcvars) {
        cmd /c "`"$Vcvars`" >nul && cl /nologo /TC /O2 /I`"$BundleDir\include`" `"$BundleDir\examples\c_qec_smoke.c`" /Fo:`"$SmokeObj`" /Fe:`"$SmokeExe`" /link `"$BundleDir\lib\darkforest_core.dll.lib`" && set `"PATH=$BundleDir\lib;%PATH%`" && `"$SmokeExe`""
    } else {
        cmd /c "cl /nologo /TC /O2 /I`"$BundleDir\include`" `"$BundleDir\examples\c_qec_smoke.c`" /Fo:`"$SmokeObj`" /Fe:`"$SmokeExe`" /link `"$BundleDir\lib\darkforest_core.dll.lib`" && set `"PATH=$BundleDir\lib;%PATH%`" && `"$SmokeExe`""
    }
    $cRc = $LASTEXITCODE
    Remove-Item -Force -ErrorAction SilentlyContinue $SmokeObj, $SmokeExe
    if ($cRc -ne 0) { throw "Bundled C99 smoke test failed" }

    # Verify bundled Python package
    $env:PYTHONPATH = Join-Path $BundleDir "python"
    pytest -v (Join-Path $RepoRoot "darkforest-py\tests\test_qec_sdk.py")
    if ($LASTEXITCODE -ne 0) { throw "Bundled Python SDK pytest failed" }

    Write-Host "=== SUCCESS: Release bundle verified at $BundleDir ==="
} finally {
    Pop-Location
}
