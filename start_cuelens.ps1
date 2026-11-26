param(
    [ValidateSet('demo','prepare','reproduce','verify')]
    [string]$Mode = 'demo',
    [string]$PythonExecutable = '',
    [int]$Port = 8502,
    [switch]$Offline,
    [switch]$DataOnly
)

$ErrorActionPreference = 'Stop'
$python = $PythonExecutable
if (-not $python) {
    $venv = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
    $python = if (Test-Path -LiteralPath $venv -PathType Leaf) { $venv } else { 'python' }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Mode -eq 'demo') {
        & $python -B -m streamlit run app.py --server.port $Port
    } else {
        $modeArgs = @('-B','-m','cuelens.cir',$Mode)
        if ($Offline) { $modeArgs += '--offline' }
        if ($DataOnly) { $modeArgs += '--data-only' }
        & $python @modeArgs
    }
    $runExit = $LASTEXITCODE
} finally { Pop-Location }
if ($runExit) { exit $runExit }
