# Build portable Windows `PolarsGrid` bundle via PyInstaller, run smoke tests,
# and package a compressed `.zip` archive with SHA-256 checksum.
#
# Usage (from repository root on Windows PowerShell):
#   powershell -ExecutionPolicy Bypass -File packaging/windows/build_windows.ps1
#
# Optional environment variables:
#   POLARSGRID_RELEASE_VERSION  Override version label in output filename
#   POLARSGRID_WINDOWS_ARCH     Architecture label (default: x64)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
Set-Location $RepoRoot

$UseUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
function Invoke-Py {
    param([string[]]$ArgsList)
    if ($UseUv) {
        & uv run python @ArgsList
    } else {
        & python @ArgsList
    }
    if ($LASTEXITCODE -ne 0) {
        throw "Python command failed with exit code $LASTEXITCODE"
    }
}

function Invoke-PyInstaller {
    param([string[]]$ArgsList)
    if ($UseUv) {
        & uv run pyinstaller @ArgsList
    } else {
        & pyinstaller @ArgsList
    }
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }
}

$PyprojectVersion = (Invoke-Py @("-c", "import tomllib, pathlib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))['project']['version'])")).Trim()
$AppVersion = if ($env:POLARSGRID_RELEASE_VERSION) { $env:POLARSGRID_RELEASE_VERSION.Trim() } else { $PyprojectVersion }
$Arch = if ($env:POLARSGRID_WINDOWS_ARCH) { $env:POLARSGRID_WINDOWS_ARCH.Trim() } else { "x64" }

$DistDir = Join-Path $RepoRoot "dist"
$BundleDir = Join-Path $DistDir "PolarsGrid"
$AppExe = Join-Path $BundleDir "PolarsGrid.exe"
$ZipName = "PolarsGrid-$AppVersion-windows-$Arch.zip"
$ZipPath = Join-Path $DistDir $ZipName
$ShaPath = "$ZipPath.sha256"
$IconPath = Join-Path $ScriptDir "PolarsGrid.ico"

Write-Host "==> Building PolarsGrid $AppVersion for Windows ($Arch)"

# 1. Ensure .ico icon exists
if (-not (Test-Path $IconPath)) {
    Write-Host "==> Generating Windows icon..."
    Invoke-Py @((Join-Path $RepoRoot "packaging\macos\generate_icon.py"), "--ico", $IconPath)
}

# 2. Build portable PolarsGrid bundle with PyInstaller
foreach ($p in @($BundleDir, $ZipPath, $ShaPath)) {
    if (Test-Path $p) {
        Remove-Item -Recurse -Force $p
    }
}
Invoke-PyInstaller @("--noconfirm", "--clean", (Join-Path $ScriptDir "PolarsGrid.spec"))

if (-not (Test-Path $AppExe)) {
    throw "Expected executable not found at $AppExe"
}

# 3. Validate bundled locales
Write-Host "==> Validating bundle structure..."
$DeLocale = Get-ChildItem -Path $BundleDir -Recurse -Filter "de.json" | Select-Object -First 1
$EnLocale = Get-ChildItem -Path $BundleDir -Recurse -Filter "en.json" | Select-Object -First 1
if (-not $DeLocale -or -not $EnLocale) {
    throw "Bundled locales (de.json / en.json) not found inside $BundleDir"
}
Write-Host "    Found bundled locales at: $($DeLocale.DirectoryName)"

# 4. Smoke tests (headless recipe execution + offscreen GUI startup)
Write-Host "==> Running bundle smoke tests..."
$SmokeTmp = Join-Path ([System.IO.Path]::GetTempPath()) ("polarsgrid_smoke_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $SmokeTmp | Out-Null
try {
    $InCsv = Join-Path $SmokeTmp "in.csv"
    $OutCsv = Join-Path $SmokeTmp "out.csv"
    $RecipeJson = Join-Path $SmokeTmp "recipe.csvrecipe.json"

    Set-Content -Path $InCsv -Encoding UTF8 -Value "id;name`r`n1;alice`r`n2;bob"
    @'
{
  "version": 1,
  "name": "smoke",
  "source_name": "in.csv",
  "import_config": {"delimiter": ";", "encoding": "utf-8", "has_header": true},
  "export_config": {"delimiter": ";", "encoding": "utf-8", "include_header": true},
  "steps": [
    {"op": "transform_text", "params": {"col_names": ["name"], "mode": "upper"}}
  ]
}
'@ | Set-Content -Path $RecipeJson -Encoding UTF8

    $RecipeProc = Start-Process -FilePath $AppExe -ArgumentList @("run", $RecipeJson, "--input", $InCsv, "--output", $OutCsv) -Wait -PassThru -NoNewWindow
    if ($RecipeProc.ExitCode -ne 0) {
        throw "Headless recipe smoke test failed with exit code $($RecipeProc.ExitCode)"
    }
    if (-not (Test-Path $OutCsv) -or -not ((Get-Content -Raw -Path $OutCsv) -match "ALICE")) {
        throw "Headless recipe smoke test did not produce expected output at $OutCsv"
    }
    Write-Host "    Headless recipe smoke test passed."

    $PrevQpa = $env:QT_QPA_PLATFORM
    try {
        $env:QT_QPA_PLATFORM = "offscreen"
        $GuiProc = Start-Process -FilePath $AppExe -PassThru
        Start-Sleep -Seconds 3
        if (-not $GuiProc.HasExited) {
            Stop-Process -Id $GuiProc.Id -Force -ErrorAction SilentlyContinue
            Write-Host "    Offscreen GUI startup smoke test passed."
        } elseif ($GuiProc.ExitCode -ne 0) {
            throw "Offscreen GUI smoke test exited prematurely with code $($GuiProc.ExitCode)"
        }
    } finally {
        $env:QT_QPA_PLATFORM = $PrevQpa
    }
} finally {
    Remove-Item -Recurse -Force $SmokeTmp -ErrorAction SilentlyContinue
}

# 5. Create compressed .zip archive and SHA-256 checksum
Write-Host "==> Creating ZIP archive: $ZipPath"
Compress-Archive -Path $BundleDir -DestinationPath $ZipPath -CompressionLevel Optimal

$Hash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -Path $ShaPath -Encoding ASCII -Value "$Hash  $ZipName"
Write-Host "==> Done: $ZipPath"
Get-Content -Path $ShaPath
