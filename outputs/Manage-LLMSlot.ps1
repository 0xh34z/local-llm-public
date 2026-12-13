param(
    [Parameter(Mandatory=$true)][ValidateSet('Save','Restore')][string]$Action,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Name = 'pi-session',
    [ValidateRange(1, 65535)][int]$Port = 9931
)
$ErrorActionPreference = 'Stop'
$slotCacheDirectory = Join-Path (Split-Path -Parent $PSScriptRoot) 'work\slot-cache'
if (-not (Test-Path -LiteralPath $slotCacheDirectory)) {
    New-Item -ItemType Directory -Path $slotCacheDirectory -Force | Out-Null
}
$slotCacheFile = "$Name.bin"
$slotMetadataFile = Join-Path $slotCacheDirectory "$Name.json"
$slotBaseUrl = "http://127.0.0.1:$Port"
$slotStatus = Invoke-RestMethod -Uri "$slotBaseUrl/slots" -TimeoutSec 20
if (@($slotStatus).Count -ne 1 -or @($slotStatus | Where-Object { $_.is_processing }).Count -gt 0) {
    throw 'This helper requires one idle slot. Pause Pi before using it.'
}
$slotProcesses = @(Get-CimInstance Win32_Process -Filter "Name = 'llama-server.exe'" | Where-Object {
    $_.CommandLine -match "--port\s+$Port(?:\s|$)"
})
if ($slotProcesses.Count -ne 1) { throw "Cannot uniquely identify the local server on port $Port." }
$slotCommandLine = $slotProcesses[0].CommandLine
$slotPathMatch = [regex]::Match($slotCommandLine, '--slot-save-path\s+(?:"([^"]+)"|(\S+))')
if (-not $slotPathMatch.Success) { throw 'Launch the server with -SlotSavePath pointing to work\slot-cache first.' }
$slotActualDirectory = $slotPathMatch.Groups[1].Value
if (-not $slotActualDirectory) { $slotActualDirectory = $slotPathMatch.Groups[2].Value }
if ([IO.Path]::GetFullPath($slotActualDirectory).TrimEnd('\') -ne [IO.Path]::GetFullPath($slotCacheDirectory).TrimEnd('\')) {
    throw 'The running server uses a different slot-save directory.'
}
$slotProps = Invoke-RestMethod -Uri "$slotBaseUrl/props" -TimeoutSec 20
$slotWeights = Get-Item -LiteralPath $slotProps.model_path -ErrorAction Stop
$slotFlags = [ordered]@{}
foreach ($slotFlag in @('-ctk','-ctv','-b','-ub')) {
    $slotFlagMatch = [regex]::Match($slotCommandLine, '(?:^|\s)' + [regex]::Escape($slotFlag) + '\s+(\S+)')
    if (-not $slotFlagMatch.Success) { throw "Cannot verify server flag $slotFlag." }
    $slotFlags[$slotFlag] = $slotFlagMatch.Groups[1].Value
}
foreach ($slotOptionalFlag in @('--spec-type','--spec-draft-n-max')) {
    $slotFlagMatch = [regex]::Match($slotCommandLine, '(?:^|\s)' + [regex]::Escape($slotOptionalFlag) + '\s+(\S+)')
    $slotFlags[$slotOptionalFlag] = if ($slotFlagMatch.Success) { $slotFlagMatch.Groups[1].Value } else { $null }
}
$slotFingerprint = [ordered]@{
    ModelPath = $slotProps.model_path
    ModelBytes = $slotWeights.Length
    ModelModifiedUtc = $slotWeights.LastWriteTimeUtc.ToString('o')
    Build = $slotProps.build_info
    Context = $slotProps.default_generation_settings.n_ctx
}
foreach ($k in $slotFlags.Keys) { $slotFingerprint[$k] = $slotFlags[$k] }
$slotFingerprintJson = ConvertTo-Json -InputObject $slotFingerprint -Compress

if ($Action -eq 'Restore') {
    if (-not (Test-Path -LiteralPath $slotMetadataFile)) { throw "Snapshot metadata missing: $slotMetadataFile" }
    $slotSavedMetadata = Get-Content -LiteralPath $slotMetadataFile -Raw | ConvertFrom-Json
    if ($null -ne $slotSavedMetadata.Fingerprint) {
        if ($slotSavedMetadata.Fingerprint -ne $slotFingerprintJson) {
            throw 'Model/build/context/cache/draft/batch settings differ from the saved slot. Start the matching configuration.'
        }
    } elseif ($null -ne $slotSavedMetadata.fingerprint) {
        # Interop with llm.py --slot save snapshots
        $pyFp = $slotSavedMetadata.fingerprint
        $sameCore = ($pyFp.model_bytes -eq $slotWeights.Length) -and
                    ($pyFp.build_info -eq $slotProps.build_info) -and
                    ($pyFp.n_ctx -eq $slotProps.default_generation_settings.n_ctx)
        if (-not $sameCore) {
            throw 'Model, build, or context differs from the saved llm.py slot.'
        }
        if ($null -ne $pyFp.flags) {
            foreach ($k in $slotFlags.Keys) {
                $savedVal = $pyFp.flags.$k
                if ($savedVal -ne $slotFlags[$k]) {
                    throw "Server flag $k differs from the saved llm.py slot."
                }
            }
        }
    } else {
        throw "Unrecognized snapshot metadata format: $slotMetadataFile"
    }
}
$slotWatch = [Diagnostics.Stopwatch]::StartNew()
$slotResponse = Invoke-RestMethod -Method Post -Uri "$slotBaseUrl/slots/0?action=$($Action.ToLowerInvariant())" `
    -ContentType 'application/json' -Body (@{ filename = $slotCacheFile } | ConvertTo-Json) -TimeoutSec 600
$slotWatch.Stop()
if ($Action -eq 'Save') {
    [ordered]@{
        Fingerprint = $slotFingerprintJson
        SavedAtUtc = [DateTime]::UtcNow.ToString('o')
        Filename = $slotCacheFile
        ServerResponse = $slotResponse
    } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $slotMetadataFile -Encoding UTF8
}
[pscustomobject]@{
    Action = $Action
    Name = $Name
    Port = $Port
    Seconds = [Math]::Round($slotWatch.Elapsed.TotalSeconds,3)
    File = Join-Path $slotCacheDirectory $slotCacheFile
    Response = $slotResponse
} | ConvertTo-Json -Depth 5
