# Short entry point for the standard local LLM server on Windows.
#   .\llm.ps1                      start the server
#   .\llm.ps1 -DownloadModel       download the recommended model into .\models
#   .\llm.ps1 -Update              install the latest official llama.cpp release, smoke-test it, make it active
#   .\llm.ps1 -Update -Tag b13171  install a specific release
#   .\llm.ps1 -Stop                stop the running server on -Port when idle
#   .\llm.ps1 -Slot Save           save slot 0 to work\slot-cache\pi-session.bin
param(
    [switch]$ListDevices,
    [switch]$Update,
    [switch]$DownloadModel,
    [switch]$Stop,
    [ValidateSet('Save', 'Restore')][string]$Slot,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Name = 'pi-session',
    [ValidateSet('rocm', 'vulkan')][string]$Backend = 'rocm',
    [string]$Variant,
    [string]$Tag,
    [string]$Gfx = 'gfx1152',
    [switch]$SkipTest,
    [string]$Model,
    [ValidateSet(1,2,3,4,5,6)][int]$DraftTokens = 3,
    [ValidateSet('auto','mtp','off')][string]$Speculative = 'auto',
    [ValidateSet('f16','q8_0')][string]$KvCache = 'f16',
    [ValidateRange(32, 8192)][int]$MicroBatchSize = 1024,
    [ValidateRange(1, 65535)][int]$Port = 9931,
    [ValidateRange(1024, 1048576)][int]$Context = 163840,
    [string]$BackendDirectory
)
$ErrorActionPreference = 'Stop'

# File name of the model in .\models. Leave empty to auto-select the only model there.
$ModelName = 'Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'

if ($DownloadModel) {
    $dlArgs = @((Join-Path $PSScriptRoot 'outputs\download_model.py'))
    if ($Variant) { $dlArgs += @('--variant', $Variant) }
    & python @dlArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    return
}

if ($Stop) {
    if ($Backend -eq 'vulkan') {
        & python (Join-Path $PSScriptRoot 'llm.py') --stop --port $Port
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        $stopArgs = @{ Port = $Port }
        if ($BackendDirectory) { $stopArgs.BackendDirectory = $BackendDirectory }
        & (Join-Path $PSScriptRoot 'outputs\Stop-ROCmServer.ps1') @stopArgs
    }
    return
}

if ($Slot) {
    if ($Backend -eq 'vulkan') {
        & python (Join-Path $PSScriptRoot 'llm.py') --slot $Slot.ToLowerInvariant() --name $Name --port $Port
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        & (Join-Path $PSScriptRoot 'outputs\Manage-LLMSlot.ps1') -Action $Slot -Name $Name -Port $Port
    }
    return
}

$modelsDir = Join-Path $PSScriptRoot 'models'
$modelPath = $null
if ($Model) {
    $modelPath = [System.IO.Path]::GetFullPath($Model)
} elseif ($env:LLM_MODEL_PATH) {
    $modelPath = [System.IO.Path]::GetFullPath($env:LLM_MODEL_PATH)
} elseif ($ModelName) {
    $modelPath = Join-Path $modelsDir $ModelName
} else {
    $found = @(Get-ChildItem -LiteralPath $modelsDir -Filter *.gguf -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -notmatch '-\d{5}-of-\d{5}\.gguf$' -or $_.Name -match '-00001-of-\d{5}\.gguf$'
    })
    if ($found.Count -eq 1) { $modelPath = $found[0].FullName }
    elseif ($found.Count -gt 1) { throw "Several models in $modelsDir; pass -Model or set `$ModelName in llm.ps1." }
}

$haveModel = $false
if ($modelPath -and (Test-Path -LiteralPath $modelPath)) {
    $haveModel = $true
    if ([System.IO.Path]::GetFileName($modelPath) -match '^(?<stem>.+)-(?<idx>\d{5})-of-(?<total>\d{5})\.gguf$') {
        $totalShards = [int]$Matches.total
        $shardDir = Split-Path -Parent $modelPath
        for ($i = 1; $i -le $totalShards; $i++) {
            $shardName = '{0}-{1:D5}-of-{2:D5}.gguf' -f $Matches.stem, $i, $totalShards
            if (-not (Test-Path -LiteralPath (Join-Path $shardDir $shardName))) {
                $haveModel = $false
                break
            }
        }
    }
}

if ($Update) {
    $updateArgs = @((Join-Path $PSScriptRoot 'outputs\update_backend.py'), '--backend', $Backend, '--gfx', $Gfx)
    if ($Tag) { $updateArgs += @('--tag', $Tag) }
    if ($haveModel -and -not $SkipTest) { $updateArgs += @('--model', $modelPath) } else { $updateArgs += '--skip-test' }
    & python @updateArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    return
}

if (-not $ListDevices -and -not $haveModel) {
    throw "Complete model not found at '$modelPath' (or missing shards in $modelsDir).`nRun .\llm.ps1 -DownloadModel, or pass -Model <path>."
}

if ($Backend -eq 'vulkan') {
    $pyArgs = @(
        (Join-Path $PSScriptRoot 'llm.py'),
        '--backend', 'vulkan',
        '--port', "$Port",
        '--context', "$Context",
        '--kv-cache', $KvCache,
        '--speculative', $Speculative,
        '--draft-tokens', "$DraftTokens",
        '--micro-batch-size', "$MicroBatchSize"
    )
    if ($ListDevices) { $pyArgs += '--list-devices' } else { $pyArgs += @('--model', $modelPath) }
    if ($BackendDirectory) { $pyArgs += @('--backend-dir', $BackendDirectory) }
    & python @pyArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    return
}

$startArgs = @{
    ListDevices    = $ListDevices
    ModelPath      = $modelPath
    DraftTokens    = $DraftTokens
    Speculative    = $Speculative
    KvCache        = $KvCache
    MicroBatchSize = $MicroBatchSize
    Port           = $Port
    Context        = $Context
}
if ($BackendDirectory) { $startArgs.BackendDirectory = $BackendDirectory }
& (Join-Path $PSScriptRoot 'outputs\Start-ROCmServer.ps1') @startArgs
