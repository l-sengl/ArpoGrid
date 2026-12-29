param(
    [switch]$NoConsole,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$AppArgs
)

$ErrorActionPreference = "Stop"

$ScriptDir = $PSScriptRoot
$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"
$VenvPythonW = Join-Path $ScriptDir ".venv\Scripts\pythonw.exe"

function Quote-WindowsArg {
    param([string]$Arg)
    if ($null -eq $Arg -or $Arg.Length -eq 0) {
        return '""'
    }
    if ($Arg -notmatch '[\s"]') {
        return $Arg
    }
    $escaped = [regex]::Replace($Arg, '(\\*)"', '$1$1\"')
    $escaped = [regex]::Replace($escaped, '(\\+)$', '$1$1')
    return '"' + $escaped + '"'
}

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
    $QuotedArgs = ($LaunchArgs | ForEach-Object { Quote-WindowsArg $_ }) -join " "
    Start-Process -FilePath $VenvPythonW -ArgumentList $QuotedArgs | Out-Null
    exit 0
}

if (-not (Test-Path -LiteralPath $VenvPython)) {
    [Console]::Error.WriteLine("Fehler: Virtuelle Umgebung nicht gefunden unter $ScriptDir\.venv")
    [Console]::Error.WriteLine("Bitte zuerst installieren, z. B.: python -m venv .venv; .venv\Scripts\pip.exe install -e '.[dev]'")
    exit 1
}

& $VenvPython -m csv_editor.main @AppArgs
exit $LASTEXITCODE
