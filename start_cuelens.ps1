param(
    [string]$PythonExecutable,
    [string]$SourceRoot,
    [ValidateSet('prepare', 'phase1', 'dev', 'test', 'efficiency')]
    [string]$Experiment,
    [ValidateSet('data','dev','qwen','qwen-native','freeze','test','efficiency')]
    [string]$Phase5,
    [string]$ResultsDirectory,
    [switch]$Smoke,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$source = if ($SourceRoot) { (Resolve-Path -LiteralPath $SourceRoot).Path } else {
    Join-Path (Split-Path -Parent $PSScriptRoot) 'VectoSearch-Multimodal-Semantic-Image-Retrieval-main'
}
if (-not $PythonExecutable) {
    $localPython = 'D:\Anaconda\envs\vectosearch\python.exe'
    $PythonExecutable = if (Test-Path -LiteralPath $localPython) { $localPython } else { 'python' }
}
$dependencyRoots = @(
    (Join-Path $PSScriptRoot '.deps')
    (Join-Path $source '.deps')
) | Where-Object { Test-Path -LiteralPath $_ -PathType Container }
if ($dependencyRoots) {
    $env:PYTHONPATH = (@($dependencyRoots) + @($env:PYTHONPATH) | Where-Object { $_ }) -join ';'
}
$flickr = Join-Path $source 'data_flickr30k'
if (-not $env:VECTO_DATA -and (Test-Path -LiteralPath $flickr -PathType Container)) {
    $env:VECTO_DATA = $flickr
}
if (-not $env:VECTO_LEGACY_ARTIFACTS -and (Test-Path -LiteralPath (Join-Path $source 'embeddings') -PathType Container)) {
    $env:VECTO_LEGACY_ARTIFACTS = $source
}
$weights = Join-Path $source '.model-cache'
if (Test-Path -LiteralPath $weights -PathType Container) {
    if (-not $env:VECTO_CHECKPOINT) {
        $clip = Join-Path $weights 'models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K'
        if (Test-Path -LiteralPath $clip -PathType Container) {
            $env:VECTO_CHECKPOINT = Get-ChildItem -LiteralPath $clip -File -Recurse -Filter 'open_clip_model.safetensors' |
                Select-Object -First 1 -ExpandProperty FullName
        }
    }
    foreach ($model in @(
        @('VECTO_GROUNDING_MODEL', 'models--IDEA-Research--grounding-dino-tiny'),
        @('VECTO_CAPTION_MODEL', 'models--Salesforce--blip-image-captioning-base')
    )) {
        $snapshots = Join-Path (Join-Path $weights $model[1]) 'snapshots'
        if (-not [Environment]::GetEnvironmentVariable($model[0]) -and (Test-Path -LiteralPath $snapshots)) {
            $snapshot = Get-ChildItem -LiteralPath $snapshots -Directory | Select-Object -First 1 -ExpandProperty FullName
            if ($snapshot) { [Environment]::SetEnvironmentVariable($model[0], $snapshot) }
        }
    }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    if ($Phase5) {
        if ($Phase5 -eq 'qwen' -and !$Smoke -and (Test-Path -LiteralPath 'results/cuelens-phase5/frozen.json')) {
            throw 'The Qwen baseline report is frozen. Use -Smoke for a separate check.'
        }
        if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = '1' }
        $phaseArgs = switch ($Phase5) {
            'data' { @('-B','-m','cuelens.phase5.prepare_data') }
            'dev' { @('-B','-m','cuelens.phase5.evaluate','dev') }
            'qwen' { @('-B','-m','cuelens.phase5.multimodal') }
            'qwen-native' {
                $nativeStage = if ($Smoke) { 'smoke' } else { 'all' }
                @('-B','-m','cuelens.phase5.qwen_native',$nativeStage)
            }
            default { @('-B','-m','cuelens.phase5.final',$Phase5) }
        }
        if ($Smoke -and $Phase5 -notin @('data','freeze','qwen-native')) { $phaseArgs += '--smoke' }
        if ($Resume -and $Phase5 -in @('dev','test','efficiency')) { $phaseArgs += '--resume' }
        & $PythonExecutable @phaseArgs
    } elseif ($Experiment) {
        if (-not $env:HF_HUB_OFFLINE) { $env:HF_HUB_OFFLINE = '1' }
        $experimentArgs = @('-B', '-m', 'cuelens.optimization', $Experiment)
        if ($ResultsDirectory) { $experimentArgs += @('--results-dir', $ResultsDirectory) }
        if ($Smoke) { $experimentArgs += '--smoke' }
        if ($Resume) { $experimentArgs += '--resume' }
        & $PythonExecutable @experimentArgs
    } else {
        & $PythonExecutable -B -m streamlit run app.py
    }
    $runExit = $LASTEXITCODE
} finally { Pop-Location }
if ($runExit) { exit $runExit }
