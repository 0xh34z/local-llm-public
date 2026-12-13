param(
    [switch]$ListDevices,
    [ValidateSet(1,2,3,4,5,6)][int]$DraftTokens = 3,
    # auto: use MTP speculative decoding if the model filename contains 'MTP' or GGUF metadata defines *.nextn_predict_layers > 0.
    [ValidateSet('auto','mtp','off')][string]$Speculative = 'auto',
    [ValidateSet('f16','q8_0')][string]$KvCache = 'f16',
    [string]$BackendDirectory,
    [string]$LogPath,
    [ValidateRange(32,8192)][int]$BatchSize = 2048,
    [ValidateRange(32,8192)][int]$MicroBatchSize = 1024,
    [ValidateRange(1,64)][int]$Threads = 8,
    [ValidateRange(1,64)][int]$BatchThreads = 8,
    [ValidateRange(0,64)][int]$DraftThreads = 0,
    [string]$SlotSavePath = (Join-Path (Split-Path -Parent $PSScriptRoot) 'work\slot-cache'),
    [ValidateRange(0,5)][int]$LogVerbosity = 3,
    [string]$HostAddress = '127.0.0.1',
    [ValidateRange(1, 65535)][int]$Port = 9931,
    [string]$ModelPath,
    [ValidateRange(1024, 1048576)][int]$Context = 163840
)
$ErrorActionPreference = 'Stop'

function Test-GgufEmbeddedMtp {
    param([string]$Path)
    if (-not $Path -or -not (Test-Path -LiteralPath $Path)) { return $false }
    $scalarSizes = @{ 0=1; 1=1; 2=2; 3=2; 4=4; 5=4; 6=4; 7=1; 10=8; 11=8; 12=8 }
    function Skip-GgufValue {
        param(
            [System.IO.BinaryReader]$Br,
            [System.IO.Stream]$Stream,
            [uint32]$ValType,
            [bool]$IsV1,
            [long]$FileSize,
            [int]$Depth
        )
        if ($Depth -gt 8) { throw 'GGUF array nesting too deep' }
        if ($scalarSizes.ContainsKey([int]$ValType)) {
            $null = $Stream.Seek([long]$scalarSizes[[int]$ValType], [System.IO.SeekOrigin]::Current)
            return
        }
        if ($ValType -eq 8) {
            $slen = if ($IsV1) { [long]$Br.ReadUInt32() } else { [long]$Br.ReadUInt64() }
            if ($slen -lt 0 -or $slen -gt $FileSize) { throw 'Invalid GGUF string length' }
            $null = $Stream.Seek($slen, [System.IO.SeekOrigin]::Current)
            return
        }
        if ($ValType -eq 9) {
            $elemType = $Br.ReadUInt32()
            $count = if ($IsV1) { [long]$Br.ReadUInt32() } else { [long]$Br.ReadUInt64() }
            if ($count -lt 0) { throw 'Invalid GGUF array count' }
            if ($scalarSizes.ContainsKey([int]$elemType)) {
                $skip = $count * [long]$scalarSizes[[int]$elemType]
                if ($skip -gt $FileSize) { throw 'Invalid GGUF array size' }
                $null = $Stream.Seek($skip, [System.IO.SeekOrigin]::Current)
                return
            }
            if ($elemType -eq 8) {
                for ($j = 0; $j -lt $count; $j++) {
                    $slen = if ($IsV1) { [long]$Br.ReadUInt32() } else { [long]$Br.ReadUInt64() }
                    if ($slen -lt 0 -or $slen -gt $FileSize) { throw 'Invalid GGUF array string length' }
                    $null = $Stream.Seek($slen, [System.IO.SeekOrigin]::Current)
                }
                return
            }
            for ($j = 0; $j -lt $count; $j++) {
                Skip-GgufValue -Br $Br -Stream $Stream -ValType $elemType -IsV1 $IsV1 -FileSize $FileSize -Depth ($Depth + 1)
            }
            return
        }
        throw "Unknown GGUF value type: $ValType"
    }
    try {
        $fs = [System.IO.File]::OpenRead($Path)
        try {
            $fileSize = $fs.Length
            $br = New-Object System.IO.BinaryReader($fs)
            $magic = [System.Text.Encoding]::ASCII.GetString($br.ReadBytes(4))
            if ($magic -ne 'GGUF') { return $false }
            $ver = $br.ReadUInt32()
            if ($ver -lt 1 -or $ver -gt 3) { return $false }
            $isV1 = ($ver -eq 1)
            $null = if ($isV1) { $br.ReadUInt32() } else { $br.ReadUInt64() }
            $kvCount = if ($isV1) { [long]$br.ReadUInt32() } else { [long]$br.ReadUInt64() }
            if ($kvCount -lt 0 -or $kvCount -gt 100000) { return $false }
            for ($i = 0; $i -lt $kvCount; $i++) {
                $klen = if ($isV1) { [int]$br.ReadUInt32() } else { [int]$br.ReadUInt64() }
                if ($klen -lt 0 -or $klen -gt 65536) { return $false }
                $key = [System.Text.Encoding]::UTF8.GetString($br.ReadBytes($klen))
                $vtype = $br.ReadUInt32()
                if ($key.EndsWith('.nextn_predict_layers', [StringComparison]::Ordinal)) {
                    switch ([int]$vtype) {
                        0  { return ($br.ReadByte() -gt 0) }
                        1  { return ($br.ReadSByte() -gt 0) }
                        2  { return ($br.ReadUInt16() -gt 0) }
                        3  { return ($br.ReadInt16() -gt 0) }
                        4  { return ($br.ReadUInt32() -gt 0) }
                        5  { return ($br.ReadInt32() -gt 0) }
                        10 { return ($br.ReadUInt64() -gt 0) }
                        11 { return ($br.ReadInt64() -gt 0) }
                    }
                }
                Skip-GgufValue -Br $br -Stream $fs -ValType $vtype -IsV1 $isV1 -FileSize $fileSize -Depth 0
                if ($fs.Position -gt $fileSize) { return $false }
            }
        } finally { $fs.Dispose() }
    } catch { return $false }
    return $false
}

$rocmWorkspace = Split-Path -Parent $PSScriptRoot
$rocmBackendDirectory = Join-Path $rocmWorkspace 'work\backends\llama-b11888-bin-win-rocm-10.0-x64'
# Active backend chosen by outputs/update_backend.py (path relative to work\backends).
$rocmCurrentFile = Join-Path $rocmWorkspace 'work\backends\current.txt'
if (Test-Path -LiteralPath $rocmCurrentFile) {
    $rocmCurrentRaw = Get-Content -LiteralPath $rocmCurrentFile -Raw
    if ($rocmCurrentRaw) {
        $rocmCurrent = $rocmCurrentRaw.Trim()
        if ($rocmCurrent) { $rocmBackendDirectory = Join-Path $rocmWorkspace "work\backends\$($rocmCurrent.Replace('/', '\'))" }
    }
}
if ($BackendDirectory) { $rocmBackendDirectory = [IO.Path]::GetFullPath($BackendDirectory) }
$rocmExecutable = Join-Path $rocmBackendDirectory 'llama-server.exe'
$rocmCoreBin = Join-Path $rocmWorkspace 'work\rocm10-runtime\Lib\site-packages\_rocm_sdk_core\bin'
$rocmLibrariesBin = Join-Path $rocmWorkspace 'work\rocm10-runtime\Lib\site-packages\_rocm_sdk_libraries\bin'

$rocmModel = $ModelPath
if (-not $rocmModel) { $rocmModel = $env:LLM_MODEL_PATH }
if (-not $rocmModel) {
    $repoModel = Join-Path $rocmWorkspace 'models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
    if (Test-Path -LiteralPath $repoModel) { $rocmModel = $repoModel }
    else { $rocmModel = Join-Path $HOME 'Models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf' }
}

$rocmLogDir = Join-Path $rocmWorkspace 'work\logs'
if ($LogPath) {
    $rocmLog = [System.IO.Path]::GetFullPath($LogPath)
} elseif ($ListDevices) {
    $rocmLog = Join-Path $rocmLogDir 'rocm-devices.log'
} else {
    $rocmLog = Join-Path $rocmLogDir 'rocm-server.log'
}
$rocmLogParent = Split-Path -Parent $rocmLog
if ($rocmLogParent -and -not (Test-Path -LiteralPath $rocmLogParent)) {
    New-Item -ItemType Directory -Path $rocmLogParent -Force | Out-Null
}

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
        $rocmArguments = @('-lv', '4', '--list-devices')
    } else {
        if (-not (Test-Path -LiteralPath $rocmModel)) {
            throw "Model file missing: $rocmModel"
        }
        if ((Split-Path -Leaf $rocmModel) -match '^(?<stem>.+)-(?<idx>\d{5})-of-(?<total>\d{5})\.gguf$') {
            $totalShards = [int]$Matches.total
            $shardDir = Split-Path -Parent $rocmModel
            for ($i = 1; $i -le $totalShards; $i++) {
                $shardName = '{0}-{1:D5}-of-{2:D5}.gguf' -f $Matches.stem, $i, $totalShards
                $shardPath = Join-Path $shardDir $shardName
                if (-not (Test-Path -LiteralPath $shardPath)) {
                    throw "Model is missing required shard: $shardPath. Run .\llm.ps1 -DownloadModel."
                }
            }
        }
        $rocmArguments = @(
            '-m', $rocmModel, '--device', 'ROCm0',
            '--host', $HostAddress, '--port', "$Port",
            '-c', "$Context", '-np', '1', '-ngl', '99', '-fa', 'on', '--jinja',
            '-ctk', $KvCache, '-ctv', $KvCache, '-b', "$BatchSize", '-ub', "$MicroBatchSize",
            '-t', "$Threads", '-tb', "$BatchThreads", '-td', "$rocmDraftThreads", '-tbd', "$BatchThreads",
            '-lm', 'auto', '-lv', "$LogVerbosity"
        )
        $rocmHasEmbeddedMtp = Test-GgufEmbeddedMtp -Path $rocmModel
        $rocmUseMtp = ($Speculative -eq 'mtp') -or ($Speculative -eq 'auto' -and (((Split-Path -Leaf $rocmModel) -match 'MTP') -or $rocmHasEmbeddedMtp))
        if ($rocmUseMtp) { $rocmArguments += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$DraftTokens") }
        if ($SlotSavePath) {
            $rocmSlotDirectory = [System.IO.Path]::GetFullPath($SlotSavePath)
            if (-not (Test-Path -LiteralPath $rocmSlotDirectory)) {
                New-Item -ItemType Directory -Path $rocmSlotDirectory -Force -ErrorAction Stop | Out-Null
            }
            $rocmArguments += @('--slot-save-path', $rocmSlotDirectory)
        }
        Write-Host "ROCm0 server with isolated ROCm 10 libraries (http://${HostAddress}:${Port}). Log: $rocmLog"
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
