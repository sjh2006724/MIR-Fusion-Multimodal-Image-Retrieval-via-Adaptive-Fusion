param(
    [ValidateSet('start', 'prepare', 'verify', 'reproduce')]
    [string]$Mode = 'start',
    [string]$PythonExecutable = '',
    [int]$Port = 8503,
    [switch]$Offline,
    [switch]$DataOnly
)

$ErrorActionPreference = 'Stop'
if (-not $PythonExecutable) {
    $venv = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    $PythonExecutable = if (Test-Path -LiteralPath $venv -PathType Leaf) { $venv } else { 'python' }
}

if ($Mode -ne 'start') {
    & (Join-Path $PSScriptRoot 'start_cuelens.ps1') -Mode $Mode -PythonExecutable $PythonExecutable -Offline:$Offline -DataOnly:$DataOnly
    exit $LASTEXITCODE
}

Push-Location -LiteralPath $PSScriptRoot
try {
    & $PythonExecutable -B -m streamlit run app_showcase.py --server.port $Port
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
