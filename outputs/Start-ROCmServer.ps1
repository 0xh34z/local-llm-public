param(
    [switch]$ListDevices,
    [ValidateSet(1,2,3)][int]$DraftTokens = 2,
    # auto: use MTP speculative decoding only if the model file name contains 'MTP'.
    [ValidateSet('auto','mtp','off')][string]$Speculative = 'auto',
    [ValidateSet('f16','q8_0')][string]$KvCache = 'f16',
    [string]$BackendDirectory,
    [string]$LogPath,
    [ValidateRange(32,8192)][int]$BatchSize = 2048,
    [ValidateRange(32,8192)][int]$MicroBatchSize = 512,
    [ValidateRange(1,64)][int]$Threads = 8,
    [ValidateRange(1,64)][int]$BatchThreads = 8,
    [ValidateRange(0,64)][int]$DraftThreads = 0,
    [string]$SlotSavePath = (Join-Path (Split-Path -Parent $PSScriptRoot) 'work\slot-cache'),
    [ValidateRange(0,5)][int]$LogVerbosity = 3,
    [ValidateRange(1, 65535)][int]$Port = 9931,
    [string]$ModelPath,
    [ValidateRange(1024, 1048576)][int]$Context = 163840
)
$ErrorActionPreference = 'Stop'
$rocmWorkspace = Split-Path -Parent $PSScriptRoot
$rocmBackendDirectory = Join-Path $rocmWorkspace 'work\backends\llama-b11888-bin-win-rocm-10.0-x64'
# Active backend chosen by Update-Backend.ps1 (path relative to work\backends).
$rocmCurrentFile = Join-Path $rocmWorkspace 'work\backends\current.txt'
if (Test-Path -LiteralPath $rocmCurrentFile) {
    $rocmCurrent = (Get-Content -LiteralPath $rocmCurrentFile -Raw).Trim()
    if ($rocmCurrent) { $rocmBackendDirectory = Join-Path $rocmWorkspace "work\backends\$rocmCurrent" }
}
if ($BackendDirectory) { $rocmBackendDirectory = [IO.Path]::GetFullPath($BackendDirectory) }
$rocmExecutable = Join-Path $rocmBackendDirectory 'llama-server.exe'
$rocmCoreBin = Join-Path $rocmWorkspace 'work\rocm10-runtime\Lib\site-packages\_rocm_sdk_core\bin'
$rocmLibrariesBin = Join-Path $rocmWorkspace 'work\rocm10-runtime\Lib\site-packages\_rocm_sdk_libraries\bin'
$rocmModel = $ModelPath
if (-not $rocmModel) { $rocmModel = $env:LLM_MODEL_PATH }
if (-not $rocmModel) { $rocmModel = Join-Path $HOME 'Models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf' }
$rocmLog = Join-Path $PSScriptRoot 'rocm-server.log'
if ($LogPath) { $rocmLog = [System.IO.Path]::GetFullPath($LogPath) }
foreach ($rocmRequired in @($rocmExecutable, $rocmCoreBin, $rocmLibrariesBin)) {
    if (-not (Test-Path -LiteralPath $rocmRequired)) { throw "Required path missing: $rocmRequired" }
}
$rocmPreviousPath = $env:PATH
$rocmPreviousPreference = $ErrorActionPreference
$rocmDraftThreads = $DraftThreads
if ($rocmDraftThreads -eq 0) { $rocmDraftThreads = $Threads }
try {
    $env:PATH = "$rocmCoreBin;$rocmLibrariesBin;$rocmPreviousPath"
    if ($ListDevices) {
        $rocmLog = Join-Path $PSScriptRoot 'rocm-devices.log'
        $rocmArguments = @('-lv', '4', '--list-devices')
    } else {
        $rocmArguments = @(
            '-m', $rocmModel, '--device', 'ROCm0',
            '-c', "$Context", '-np', '1', '-ngl', '99', '-fa', 'on', '--jinja',
            '-ctk', $KvCache, '-ctv', $KvCache, '-b', "$BatchSize", '-ub', "$MicroBatchSize",
            '-t', "$Threads", '-tb', "$BatchThreads", '-td', "$rocmDraftThreads", '-tbd', "$BatchThreads",
            '--port', "$Port", '-lm', 'auto', '-lv', "$LogVerbosity"
        )
        $rocmHasEmbeddedMtp = $false
        try {
            $fs = [IO.File]::OpenRead($rocmModel)
            try {
                $buf = New-Object byte[] 65536
                $n = $fs.Read($buf, 0, $buf.Length)
                $ascii = [Text.Encoding]::ASCII.GetString($buf, 0, $n)
                $idx = $ascii.IndexOf('nextn_predict_layers', [StringComparison]::Ordinal)
                if ($idx -ge 0 -and ($idx + 28) -le $n) {
                    $vtype = [BitConverter]::ToUInt32($buf, $idx + 20)
                    if ($vtype -eq 4 -or $vtype -eq 5) {
                        $rocmHasEmbeddedMtp = ([BitConverter]::ToUInt32($buf, $idx + 24) -gt 0)
                    } elseif (($vtype -eq 10 -or $vtype -eq 11) -and ($idx + 32) -le $n) {
                        $rocmHasEmbeddedMtp = ([BitConverter]::ToUInt64($buf, $idx + 24) -gt 0)
                    }
                }
            } finally { $fs.Dispose() }
        } catch {}
        $rocmUseMtp = ($Speculative -eq 'mtp') -or ($Speculative -eq 'auto' -and (((Split-Path -Leaf $rocmModel) -match 'MTP') -or $rocmHasEmbeddedMtp))
        if ($rocmUseMtp) { $rocmArguments += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$DraftTokens") }
        if ($SlotSavePath) {
            $rocmSlotDirectory = [System.IO.Path]::GetFullPath($SlotSavePath)
            if (-not (Test-Path -LiteralPath $rocmSlotDirectory)) {
                New-Item -ItemType Directory -Path $rocmSlotDirectory -ErrorAction Stop | Out-Null
            }
            $rocmArguments += @('--slot-save-path', $rocmSlotDirectory)
        }
        Write-Host "ROCm0 server with isolated ROCm 10 libraries. Log: $rocmLog"
    }
    $ErrorActionPreference = 'Continue'
    & $rocmExecutable @rocmArguments 2>&1 |
        ForEach-Object { $_.ToString() } |
        Tee-Object -FilePath $rocmLog
    $rocmExitCode = $LASTEXITCODE
}
finally {
    $env:PATH = $rocmPreviousPath
    $ErrorActionPreference = $rocmPreviousPreference
}
if ($rocmExitCode -ne 0) { throw "ROCm server exited with code $rocmExitCode; see $rocmLog" }
