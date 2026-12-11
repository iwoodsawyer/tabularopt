<#
.SYNOPSIS
Test release archive import and installer preflight without downloads or MATLAB.
.DESCRIPTION
Creates isolated fixtures and a MATLAB command stub. Real inference is tested
separately by the installer's smoke checks, not simulated by this test.
#>
$ErrorActionPreference = 'Stop'
$source = Split-Path $PSScriptRoot -Parent
$stage = Join-Path ([System.IO.Path]::GetTempPath()) ('tabularopt-setup-test-' + [guid]::NewGuid().ToString('N'))
$script:fixtureStage = $stage
New-Item -ItemType Directory -Path (Join-Path $stage 'tools') -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $source 'tools\setup.ps1') -Destination (Join-Path $stage 'tools')
function Invoke-WebRequest {
    param([string]$Uri, [switch]$UseBasicParsing, [string]$OutFile)
    if ($Uri -notmatch '^https://www\.nuget\.org/api/v2/package/Microsoft\.ML\.OnnxRuntime(\.Gpu\.Windows)?/1\.32\.0$') {
        throw "Unexpected SDK download URL: $Uri"
    }
    $package = 'cpu'
    if ($Uri -match '\.Gpu\.Windows/') { $package = 'gpu' }
    Add-Content -LiteralPath (Join-Path $script:fixtureStage 'downloads.txt') -Value $package
    Copy-Item -LiteralPath (Join-Path $script:fixtureStage ($package + '-sdk.zip')) -Destination $OutFile
}
try {
    $matlab = Join-Path $stage 'matlab-stub.ps1'
    # Record discovery and device choices without launching MATLAB or downloading SDKs.
    @'
param([string]$batch)
$folder = $PSScriptRoot
if ($batch -match 'icl.findCUDA') {
    if ($batch -notmatch "writelines\('gpu','([^']+)'\)") { throw 'Missing discovery output path.' }
    $path = $Matches[1]
    $mode = 'cpu'
    if (Test-Path -LiteralPath (Join-Path $folder 'gpu-found.txt')) { $mode = 'gpu' }
    Set-Content -LiteralPath $path -Value $mode
    Add-Content -LiteralPath (Join-Path $folder 'calls.txt') -Value 'probe'
    $global:LASTEXITCODE = 0
    return
}
if ($batch -notmatch 'icl.predict' -or $batch -match 'python') {
    throw 'Unexpected installer MATLAB batch.'
}
$device = 'cpu'
if ($batch -match "strcmp\(actual,'gpu'\)") { $device = 'gpu' }
$sdk = 'onnxruntime-1.32.0'
if ($device -eq 'gpu') { $sdk = 'onnxruntime-gpu-1.32.0' }
$expected = (Join-Path $folder $sdk).Replace("'","''")
if (-not $batch.Contains("build_mex('$expected'")) {
    throw "Build did not use the project-root $device SDK."
}
Add-Content -LiteralPath (Join-Path $folder 'calls.txt') -Value $device
if ($device -eq 'gpu' -and (Test-Path -LiteralPath (Join-Path $folder 'gpu-fail.txt'))) {
    $global:LASTEXITCODE = 1
    return
}
$global:LASTEXITCODE = 0
'@ | Set-Content -LiteralPath $matlab
    foreach ($package in @('cpu','gpu')) {
        $sdk = Join-Path $stage ($package + '-sdk-fixture')
        $native = Join-Path $sdk 'runtimes\win-x64\native'
        New-Item -ItemType Directory -Path $native -Force | Out-Null
        foreach ($name in @('onnxruntime.dll','onnxruntime.lib')) {
            Set-Content -LiteralPath (Join-Path $native $name) -Value 'fixture'
        }
        $id = 'Microsoft.ML.OnnxRuntime'
        if ($package -eq 'cpu') {
            $include = Join-Path $sdk 'build\native\include'
            New-Item -ItemType Directory -Path $include -Force | Out-Null
            Set-Content -LiteralPath (Join-Path $include 'onnxruntime_cxx_api.h') -Value 'fixture'
        }
        else {
            $id += '.Gpu.Windows'
            foreach ($name in @('onnxruntime_providers_cuda.dll','onnxruntime_providers_shared.dll')) {
                Set-Content -LiteralPath (Join-Path $native $name) -Value 'fixture'
            }
        }
        Set-Content -LiteralPath (Join-Path $sdk ($id + '.nuspec')) -Value '<package><version>1.32.0</version></package>'
        Compress-Archive -Path (Join-Path $sdk '*') -DestinationPath (Join-Path $stage ($package + '-sdk.zip'))
    }
    $archives = @()
    foreach ($variant in @(
            'epicl-small','epicl-large','epicl-lat-small','epicl-lat-large','kumo-epi-small')) {
        $folder = Join-Path $stage ('fixture-' + $variant)
        New-Item -ItemType Directory -Path $folder | Out-Null
        Set-Content -LiteralPath (Join-Path $folder ($variant + '.onnx')) -Value 'model fixture'
        Set-Content -LiteralPath (Join-Path $folder ($variant + '.json')) -Value '{"n_estimators":1}'
        $zip = Join-Path $stage ($variant + '.zip')
        Compress-Archive -Path (Join-Path $folder '*') -DestinationPath $zip
        $archives += $zip
    }
    $setup = Join-Path $stage 'tools\setup.ps1'
    & $setup -Matlab $matlab -ModelsArchive $archives -CPUOnly
    if ((Get-Content -LiteralPath (Join-Path $stage 'calls.txt')) -ne 'cpu') {
        throw 'CPUOnly did not bypass GPU detection.'
    }
    if ((Get-ChildItem -LiteralPath (Join-Path $stage 'models') -File).Count -ne 10) {
        throw 'Release import did not install five model/metadata pairs.'
    }
    if ((Get-Content -LiteralPath (Join-Path $stage 'downloads.txt')) -ne 'cpu' -or
        -not (Test-Path -LiteralPath (Join-Path $stage 'onnxruntime-1.32.0\Microsoft.ML.OnnxRuntime.nuspec'))) {
        throw 'CPU SDK was not downloaded to the project root.'
    }
    $header = Join-Path $stage 'onnxruntime-1.32.0\build\native\include\onnxruntime_cxx_api.h'
    Remove-Item -LiteralPath $header
    $failed = $false
    try { & $setup -Matlab $matlab -CPUOnly } catch {
        if ($_.Exception.Message -notmatch 'SDK is incomplete') { throw }
        $failed = $true
    }
    if (-not $failed -or (Test-Path -LiteralPath $header)) {
        throw 'An incomplete SDK should fail without being overwritten.'
    }
    Copy-Item -LiteralPath (Join-Path $stage 'cpu-sdk-fixture\build\native\include\onnxruntime_cxx_api.h') -Destination $header
    # Incomplete and invalid archives must not replace previously installed assets.
    $before = (Get-FileHash -LiteralPath (Join-Path $stage 'models\epicl-small.onnx')).Hash
    $failed = $false
    try { & $setup -Matlab $matlab -ModelsArchive $archives[0] } catch {
        if ($_.Exception.Message -notmatch 'Missing release model file') { throw }
        $failed = $true
    }
    if (-not $failed) { throw 'Incomplete release was accepted.' }
    if ((Get-FileHash -LiteralPath (Join-Path $stage 'models\epicl-small.onnx')).Hash -ne $before) {
        throw 'An incomplete release changed installed models.'
    }
    Set-Content -LiteralPath (Join-Path $stage 'fixture-epicl-small\epicl-small.json') -Value '{"n_estimators":2}'
    $invalid = Join-Path $stage 'invalid-metadata.zip'
    Compress-Archive -Path (Join-Path $stage 'fixture-epicl-small\*') -DestinationPath $invalid
    $failed = $false
    try { & $setup -Matlab $matlab -ModelsArchive (@($invalid) + $archives[1..4]) } catch {
        if ($_.Exception.Message -notmatch 'Unsupported release metadata') { throw }
        $failed = $true
    }
    if (-not $failed) { throw 'Unsupported ensemble metadata was accepted.' }
    $metadata = Get-Content -LiteralPath (Join-Path $stage 'models\epicl-small.json') -Raw | ConvertFrom-Json
    if ($metadata.n_estimators -ne 1) { throw 'Invalid release metadata overwrote installed metadata.' }
    $failed = $false
    try { & $setup -Matlab $matlab -CPUOnly -CUDALibraryPath $stage } catch {
        if ($_.Exception.Message -notmatch 'cannot be combined') { throw }
        $failed = $true
    }
    if (-not $failed) { throw 'Conflicting CPU/GPU options were accepted.' }
    $failed = $false
    try { & $setup -Matlab $matlab -RunTests } catch {
        if ($_.Exception.Message -notmatch 'developer parity fixtures') { throw }
        $failed = $true
    }
    if (-not $failed) { throw 'Full tests were requested without parity fixtures.' }
    Remove-Item -LiteralPath (Join-Path $stage 'calls.txt')
    & $setup -Matlab $matlab -WarningVariable notices
    if ((@(Get-Content -LiteralPath (Join-Path $stage 'calls.txt')) -join ',') -ne 'probe,cpu' -or -not $notices) {
        throw 'Missing-library CPU fallback was not reported.'
    }
    # Exercise automatic GPU success, warned fallback and strict explicit GPU failure.
    Set-Content -LiteralPath (Join-Path $stage 'gpu-found.txt') -Value 'gpu'
    Remove-Item -LiteralPath (Join-Path $stage 'calls.txt')
    & $setup -Matlab $matlab
    if ((@(Get-Content -LiteralPath (Join-Path $stage 'calls.txt')) -join ',') -ne 'probe,gpu') {
        throw 'Automatic GPU setup did not require strict GPU inference.'
    }
    if ((@(Get-Content -LiteralPath (Join-Path $stage 'downloads.txt')) -join ',') -ne 'cpu,gpu' -or
        -not (Test-Path -LiteralPath (Join-Path $stage 'onnxruntime-gpu-1.32.0\Microsoft.ML.OnnxRuntime.Gpu.Windows.nuspec'))) {
        throw 'GPU SDK was not downloaded to the project root.'
    }
    Set-Content -LiteralPath (Join-Path $stage 'gpu-fail.txt') -Value 'fail'
    Remove-Item -LiteralPath (Join-Path $stage 'calls.txt')
    & $setup -Matlab $matlab -WarningVariable notices
    if ((@(Get-Content -LiteralPath (Join-Path $stage 'calls.txt')) -join ',') -ne 'probe,gpu,cpu' -or -not $notices) {
        throw 'GPU failure did not cause warned CPU rebuild in a new invocation.'
    }
    $failed = $false
    try { & $setup -Matlab $matlab -CUDALibraryPath $stage } catch {
        if ($_.Exception.Message -notmatch 'Explicit GPU') { throw }
        $failed = $true
    }
    if (-not $failed) { throw 'Explicit GPU failure was hidden by CPU fallback.' }
    Remove-Item -LiteralPath (Join-Path $stage 'gpu-fail.txt')
    foreach ($name in @('parity.mat','epicl-small-parity.mat','epicl-large-parity.mat',
            'epicl-lat-small-parity.mat','epicl-lat-large-parity.mat','kumo-epi-small-parity.mat')) {
        Set-Content -LiteralPath (Join-Path $stage ('models\' + $name)) -Value 'fixture'
    }
    # A developer test failure must propagate, not trigger another CPU installation.
    $failingMatlab = Join-Path $stage 'matlab-tests-fail.ps1'
    @'
param([string]$batch)
if ($batch -match 'run_tests') {
    $global:LASTEXITCODE = 1
    return
}
& (Join-Path $PSScriptRoot 'matlab-stub.ps1') -batch $batch
'@ | Set-Content -LiteralPath $failingMatlab
    $failed = $false
    try { & $setup -Matlab $failingMatlab -RunTests } catch {
        if ($_.Exception.Message -notmatch 'MATLAB tests failed') { throw }
        $failed = $true
    }
    if (-not $failed) { throw 'Developer test failure was hidden by fallback.' }
    if ((@(Get-Content -LiteralPath (Join-Path $stage 'downloads.txt')) -join ',') -ne 'cpu,gpu') {
        throw 'An existing SDK was downloaded again.'
    }
    if (Get-ChildItem -LiteralPath (Join-Path $stage '.dependencies') -Filter 'models-release-*') {
        throw 'Release extraction staging was not cleaned up.'
    }
    Write-Host 'Release installer fixture tests passed (archive import and preflight only).'
}
finally {
    Remove-Item -LiteralPath $stage -Recurse -Force
}
