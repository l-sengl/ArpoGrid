param(
    [switch]$NoConsole,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = "Stop"

$ScriptDir = $PSScriptRoot
$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"
$VenvPythonW = Join-Path $ScriptDir ".venv\Scripts\pythonw.exe"

if ($NoConsole) {
    if (-not (Test-Path -LiteralPath $VenvPythonW)) {
        [Console]::Error.WriteLine("Fehler: pythonw.exe nicht gefunden unter $VenvPythonW")
        [Console]::Error.WriteLine("Bitte zuerst installieren, z. B.: python -m venv .venv; .venv\Scripts\pip.exe install -e '.[dev]'")
        exit 1
    }
    $LaunchArgs = @("-m", "csv_editor.main")
    if ($AppArgs) {
        $LaunchArgs += $AppArgs
    }
    Start-Process -FilePath $VenvPythonW -ArgumentList $LaunchArgs | Out-Null
    exit 0
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    [Console]::Error.WriteLine("Fehler: Virtuelle Umgebung nicht gefunden unter $ScriptDir\.venv")
    [Console]::Error.WriteLine("Bitte zuerst installieren, z. B.: python -m venv .venv; .venv\Scripts\pip.exe install -e '.[dev]'")
    exit 1
}

& $VenvPython -m csv_editor.main @AppArgs
exit $LASTEXITCODE
