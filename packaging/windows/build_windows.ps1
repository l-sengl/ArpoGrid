# Build portable Windows `ArpoGrid` bundle via PyInstaller, run smoke tests,
# and package a compressed `.zip` archive with SHA-256 checksum.
#
# Usage (from repository root on Windows PowerShell):
#   powershell -ExecutionPolicy Bypass -File packaging/windows/build_windows.ps1
#
# Optional environment variables:
#   ARPOGRID_RELEASE_VERSION  Override version label in output filename
#   ARPOGRID_WINDOWS_ARCH     Architecture label (default: x64)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
Set-Location $RepoRoot

$UseUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)
function Invoke-Py {
    param([string[]]$ArgsList)
    if ($UseUv) {
        & uv run --extra dev python @ArgsList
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
        & uv run --extra dev pyinstaller @ArgsList
    } else {
        & pyinstaller @ArgsList
    }
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed with exit code $LASTEXITCODE"
    }
}

$PyprojectVersion = (Invoke-Py @("-c", "import tomllib, pathlib; print(tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))['project']['version'])")).Trim()
$AppVersion = if ($env:ARPOGRID_RELEASE_VERSION) { $env:ARPOGRID_RELEASE_VERSION.Trim() } else { $PyprojectVersion }
$Arch = if ($env:ARPOGRID_WINDOWS_ARCH) { $env:ARPOGRID_WINDOWS_ARCH.Trim() } else { "x64" }

if ($AppVersion -notmatch '^[0-9A-Za-z._-]+$') {
    throw "Invalid ARPOGRID_RELEASE_VERSION '$AppVersion' (allowed: ^[0-9A-Za-z._-]+$)"
}
if ($Arch -notin @("x64", "x86", "arm64")) {
    throw "Unsupported ARPOGRID_WINDOWS_ARCH '$Arch' (allowed: x64, x86, arm64)"
}

$DistDir = Join-Path $RepoRoot "dist"
$BundleDir = Join-Path $DistDir "ArpoGrid"
$AppExe = Join-Path $BundleDir "ArpoGrid.exe"
$CliExe = Join-Path $BundleDir "ArpoGrid-cli.exe"
$ZipName = "ArpoGrid-$AppVersion-windows-$Arch.zip"
$ZipPath = Join-Path $DistDir $ZipName
$ShaPath = "$ZipPath.sha256"
$IconPath = Join-Path $ScriptDir "ArpoGrid.ico"

Write-Host "==> Building ArpoGrid $AppVersion for Windows ($Arch)"

# 1. Ensure .ico icon exists
if (-not (Test-Path -LiteralPath $IconPath)) {
    Write-Host "==> Generating Windows icon..."
    Invoke-Py @((Join-Path $RepoRoot "packaging\macos\generate_icon.py"), "--ico", $IconPath)
}

# 2. Build portable ArpoGrid bundle with PyInstaller (stamping release version if overridden)
foreach ($p in @($BundleDir, $ZipPath, $ShaPath)) {
    if (Test-Path -LiteralPath $p) {
        Remove-Item -LiteralPath $p -Recurse -Force
    }
}
$InitPyPath = Join-Path $RepoRoot "src\csv_editor\__init__.py"
$OrigInitPy = [System.IO.File]::ReadAllBytes($InitPyPath)
$InitPyStamped = $false
try {
    $InitPyText = [System.Text.Encoding]::UTF8.GetString($OrigInitPy)
    $UpdatedInitPy = [System.Text.RegularExpressions.Regex]::Replace(
        $InitPyText,
        '(?m)^__version__\s*=\s*"[^"]*"',
        "__version__ = `"$AppVersion`""
    )
    if ($UpdatedInitPy -ne $InitPyText) {
        [System.IO.File]::WriteAllText($InitPyPath, $UpdatedInitPy, [System.Text.UTF8Encoding]::new($false))
        $InitPyStamped = $true
    }
    Invoke-PyInstaller @("--noconfirm", "--clean", (Join-Path $ScriptDir "ArpoGrid.spec"))
} finally {
    if ($InitPyStamped) {
        [System.IO.File]::WriteAllBytes($InitPyPath, $OrigInitPy)
    }
}

if (-not (Test-Path -LiteralPath $AppExe)) {
    throw "Expected GUI executable not found at $AppExe"
}
if (-not (Test-Path -LiteralPath $CliExe)) {
    throw "Expected CLI executable not found at $CliExe"
}

# 3. Validate bundled locales
Write-Host "==> Validating bundle structure..."
$DeLocale = Get-ChildItem -LiteralPath $BundleDir -Recurse -Filter "de.json" | Select-Object -First 1
$EnLocale = Get-ChildItem -LiteralPath $BundleDir -Recurse -Filter "en.json" | Select-Object -First 1
if (-not $DeLocale -or -not $EnLocale) {
    throw "Bundled locales (de.json / en.json) not found inside $BundleDir"
}
Write-Host "    Found bundled locales at: $($DeLocale.DirectoryName)"

# 4. Smoke tests (headless recipe execution + offscreen GUI startup)
Write-Host "==> Running bundle smoke tests..."
$SmokeTmp = Join-Path ([System.IO.Path]::GetTempPath()) ("arpogrid_smoke_" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $SmokeTmp | Out-Null
try {
    $InCsv = Join-Path $SmokeTmp "in.csv"
    $OutCsv = Join-Path $SmokeTmp "out.csv"
    $RecipeJson = Join-Path $SmokeTmp "recipe.csvrecipe.json"
    $Utf8NoBom = [System.Text.UTF8Encoding]::new($false)

    [System.IO.File]::WriteAllText($InCsv, "id;name`r`n1;alice`r`n2;bob`r`n", $Utf8NoBom)
    $RecipeContent = @'
{
  "version": 1,
  "name": "smoke",
  "import_config": {"delimiter": ";", "encoding": "utf-8", "has_header": true},
  "export_config": {"delimiter": ";", "encoding": "utf-8", "include_header": true},
  "steps": [
    {"kind": "trim", "params": {"cols": ["name"], "mode": "upper"}, "label": "Uppercase name", "enabled": true}
  ]
}
'@
    [System.IO.File]::WriteAllText($RecipeJson, $RecipeContent, $Utf8NoBom)

    $VersionOut = (& $CliExe "--version" | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or $VersionOut -ne "ArpoGrid $AppVersion") {
        throw "CLI --version smoke test failed (exit=$LASTEXITCODE, expected='ArpoGrid $AppVersion', output='$VersionOut')"
    }
    Write-Host "    CLI --version smoke test passed: $VersionOut"

    & $CliExe "run" $RecipeJson "--input" $InCsv "--output" $OutCsv
    if ($LASTEXITCODE -ne 0) {
        throw "Headless recipe smoke test failed with exit code $LASTEXITCODE"
    }
    if (-not (Test-Path -LiteralPath $OutCsv) -or -not ((Get-Content -Raw -LiteralPath $OutCsv) -match "ALICE")) {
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
    Remove-Item -LiteralPath $SmokeTmp -Recurse -Force -ErrorAction SilentlyContinue
}

# 5. Create compressed .zip archive and SHA-256 checksum
Write-Host "==> Creating ZIP archive: $ZipPath"
Compress-Archive -LiteralPath $BundleDir -DestinationPath $ZipPath -CompressionLevel Optimal

$Hash = (Get-FileHash -LiteralPath $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
[System.IO.File]::WriteAllText($ShaPath, "$Hash  $ZipName`n", [System.Text.Encoding]::ASCII)
Write-Host "==> Done: $ZipPath"
Get-Content -LiteralPath $ShaPath
