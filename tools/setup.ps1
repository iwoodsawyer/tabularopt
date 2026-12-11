<#
.SYNOPSIS
Install release ONNX models and build the Windows MATLAB bridge without Python.
.DESCRIPTION
Uses models already extracted into models\, or imports a local release ZIP
whose root contains models\ or the model files directly. Downloads the pinned
ONNX Runtime SDK in the project folder only when absent. Automatically discovers CUDA 13/
cuDNN 9 libraries with MATLAB, tries GPU, and warns/falls back to CPU if setup
or real GPU inference fails. CPUOnly bypasses GPU discovery and installation.
.PARAMETER Matlab
MATLAB executable name or full path.
.PARAMETER ModelsArchive
Locally downloaded GitHub release ZIP(s), together containing all five ONNX/JSON pairs.
.PARAMETER CPUOnly
Explicitly request CPU. Cannot be combined with CUDALibraryPath.
.PARAMETER CUDALibraryPath
Explicit CUDA 13/cuDNN 9 DLL folder. Requires GPU success rather than fallback.
.PARAMETER RunTests
Also run the full developer suite; exported upstream parity MAT fixtures are required.
.EXAMPLE
.\tools\setup.ps1 -ModelsArchive C:\Downloads\tabularopt-models.zip
.EXAMPLE
.\tools\setup.ps1 -CUDALibraryPath C:\CUDA-DLLs
#>
[CmdletBinding()]
param(
    [string]$Matlab = 'matlab',
    [string[]]$ModelsArchive = @(),
    [switch]$CPUOnly,
    [string]$CUDALibraryPath = '',
    [switch]$RunTests
)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$variants = @(
    'epicl-small','epicl-large','epicl-lat-small','epicl-lat-large','kumo-epi-small'
)
if ($CPUOnly -and $CUDALibraryPath) {
    throw 'CPUOnly and CUDALibraryPath cannot be combined.'
}
if (-not (Get-Command $Matlab -ErrorAction SilentlyContinue)) {
    throw "MATLAB executable not found: $Matlab"
}

# Install the pinned CPU or GPU NuGet package into the shared SDK folder.
function Install-RuntimeSDK([string]$Package) {
    $sdk = Join-Path $root ($Package + '-1.32.0')
    $id = 'Microsoft.ML.OnnxRuntime'
    $required = @('runtimes\win-x64\native\onnxruntime.lib',
        'runtimes\win-x64\native\onnxruntime.dll')
    if ($Package -eq 'onnxruntime') {
        $required += 'build\native\include\onnxruntime_cxx_api.h'
    }
    else {
        $id += '.Gpu.Windows'
        $required += @('runtimes\win-x64\native\onnxruntime_providers_cuda.dll',
            'runtimes\win-x64\native\onnxruntime_providers_shared.dll')
    }
    $required += $id + '.nuspec'
    if (Test-Path -LiteralPath $sdk) {
        Test-RuntimeSDK $sdk $required $id
        return
    }
    $downloadStage = Join-Path ([System.IO.Path]::GetTempPath()) `
        ('tabularopt-sdk-' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $downloadStage | Out-Null
    $zip = Join-Path $downloadStage 'package.zip'
    $extracted = Join-Path $downloadStage 'sdk'
    try {
        Invoke-WebRequest "https://www.nuget.org/api/v2/package/$id/1.32.0" `
            -UseBasicParsing -OutFile $zip
        Expand-Archive -LiteralPath $zip -DestinationPath $extracted
        Test-RuntimeSDK $extracted $required $id
        if (Test-Path -LiteralPath $sdk) {
            throw "SDK folder appeared during download: $sdk"
        }
        Move-Item -LiteralPath $extracted -Destination $sdk
    }
    finally {
        if (Test-Path -LiteralPath $downloadStage) {
            Remove-Item -LiteralPath $downloadStage -Recurse -Force
        }
    }
}

function Test-RuntimeSDK([string]$Sdk, [string[]]$Required, [string]$PackageId) {
    foreach ($name in $Required) {
        if (-not (Test-Path -LiteralPath (Join-Path $Sdk $name) -PathType Leaf)) {
            throw "ONNX Runtime SDK is incomplete: $Sdk (missing $name)"
        }
    }
    $manifest = Get-Content -LiteralPath (Join-Path $Sdk ($PackageId + '.nuspec')) -Raw
    if ($manifest -notmatch '<version>\s*1\.32\.0\s*</version>') {
        throw "ONNX Runtime SDK must be version 1.32.0: $Sdk"
    }
}

# Require real inference on the requested device for every model variant.
function Get-SmokeBatch([string]$Device) {
    $batch = "for size={'small','large'}, for latent=[false true], "
    $batch += "o=icl.options('ModelSize',size{1},'Latent',latent); "
    $batch += "[m,e,a,actual]=icl.predict([0;1],[0;1],0.5,icl.modelFile(o),'$Device'); "
    $batch += "assert(all(isfinite([m e a])) && strcmp(actual,'$Device')); end; end; "
    $batch += "o=icl.options('SurrogateModel','kumo-epi'); "
    $batch += "[m,e,a,actual]=icl.predict([0;1],[0;1],0.5,icl.modelFile(o),'$Device'); "
    $batch += "assert(all(isfinite([m e a])) && strcmp(actual,'$Device')); "
    return $batch
}
Push-Location $root
$stage = $null
try {
    $modelSource = Join-Path $root 'models'
    if ($ModelsArchive) {
        $stage = Join-Path $root ('.dependencies\models-release-' + [guid]::NewGuid().ToString('N'))
        New-Item -ItemType Directory -Path $stage -Force | Out-Null
        foreach ($file in $ModelsArchive) {
            $archive = (Resolve-Path -LiteralPath $file).Path
            Expand-Archive -LiteralPath $archive -DestinationPath $stage -Force
        }
        $modelSource = $stage
        if (Test-Path -LiteralPath (Join-Path $stage 'models') -PathType Container) {
            $modelSource = Join-Path $stage 'models'
        }
    }
    # Validate the complete release before copying anything into models.
    foreach ($variant in $variants) {
        foreach ($extension in @('.onnx','.json')) {
            $file = Join-Path $modelSource ($variant + $extension)
            if (-not (Test-Path -LiteralPath $file -PathType Leaf) -or
                (Get-Item -LiteralPath $file).Length -eq 0) {
                throw "Missing release model file: $file. Download the model ZIP from the GitHub release."
            }
        }
        $metadata = Get-Content -LiteralPath (Join-Path $modelSource ($variant + '.json')) -Raw |
            ConvertFrom-Json
        if ($metadata.n_estimators -ne 1) {
            throw "Unsupported release metadata for $variant; one estimator is required."
        }
    }
    if ($ModelsArchive) {
        New-Item -ItemType Directory -Path 'models' -Force | Out-Null
        foreach ($variant in $variants) {
            foreach ($extension in @('.onnx','.json')) {
                Copy-Item -LiteralPath (Join-Path $modelSource ($variant + $extension)) `
                    -Destination (Join-Path $root ('models\' + $variant + $extension)) -Force
            }
        }
    }
    if ($RunTests) {
        foreach ($name in @('parity.mat') + ($variants | ForEach-Object { $_ + '-parity.mat' })) {
            if (-not (Test-Path -LiteralPath (Join-Path $root ('models\' + $name)))) {
                throw "Full tests require developer parity fixtures ($name). Run tools\export_models.ps1 first."
            }
        }
    }
    if ($CUDALibraryPath) {
        $CUDALibraryPath = (Resolve-Path -LiteralPath $CUDALibraryPath).Path
        if (-not (Test-Path -LiteralPath $CUDALibraryPath -PathType Container)) {
            throw 'CUDALibraryPath must be a directory.'
        }
    }
    Install-RuntimeSDK 'onnxruntime'
    $tryGPU = [bool]$CUDALibraryPath
    if (-not $CPUOnly -and -not $CUDALibraryPath) {
        $probe = [System.IO.Path]::GetTempFileName()
        try {
            $probePath = $probe.Replace("'","''")
            $batch = "[~,missing]=icl.findCUDA; if isempty(missing), writelines('gpu','$probePath'); "
            $batch += "else, writelines('cpu','$probePath'); fprintf('Missing CUDA DLLs: %s\n',strjoin(missing,', ')); end;"
            & $Matlab -batch $batch
            if ($LASTEXITCODE -ne 0) {
                Write-Warning 'MATLAB CUDA discovery failed. Installing CPU instead.'
            }
            elseif ((Get-Content -LiteralPath $probe -Raw).Trim() -eq 'gpu') {
                $tryGPU = $true
            }
            else {
                Write-Warning 'Compatible CUDA/cuDNN libraries were not found. Installing CPU instead.'
            }
        }
        finally {
            Remove-Item -LiteralPath $probe
        }
    }
    $device = 'cpu'
    # An explicit CUDA path is strict; automatic detection may fall back.
    if ($tryGPU) {
        try {
            Install-RuntimeSDK 'onnxruntime-gpu'
        }
        catch {
            if ($CUDALibraryPath) { throw }
            Write-Warning "GPU SDK installation failed: $($_.Exception.Message). Installing CPU instead."
            $tryGPU = $false
        }
    }
    if ($tryGPU) {
        $sdkPath = (Join-Path $root 'onnxruntime-gpu-1.32.0').Replace("'","''")
        $cudaPath = $CUDALibraryPath.Replace("'","''")
        & $Matlab -batch ("build_mex('$sdkPath','$cudaPath'); " + (Get-SmokeBatch 'gpu'))
        if ($LASTEXITCODE -eq 0) {
            $device = 'gpu'
        }
        elseif ($CUDALibraryPath) {
            throw 'Explicit GPU build or real-model smoke checks failed.'
        }
        else {
            Write-Warning 'GPU build or real-model smoke checks failed. Installing CPU in a fresh MATLAB process.'
        }
    }
    # Use a new MATLAB process so a failed GPU attempt cannot keep DLLs loaded.
    if ($device -eq 'cpu') {
        $sdkPath = (Join-Path $root 'onnxruntime-1.32.0').Replace("'","''")
        & $Matlab -batch ("build_mex('$sdkPath'); " + (Get-SmokeBatch 'cpu'))
        if ($LASTEXITCODE -ne 0) { throw 'CPU MEX build or real-model smoke checks failed.' }
    }
    if ($RunTests) {
        & $Matlab -batch ((Get-SmokeBatch $device) + 'run_tests;')
        if ($LASTEXITCODE -ne 0) { throw 'MATLAB tests failed; diagnostics are not converted into a CPU fallback.' }
    }
    Write-Host "Installation and all five model smoke checks succeeded ($device). No Python was used."
}
finally {
    if ($stage -and (Test-Path -LiteralPath $stage)) {
        Remove-Item -LiteralPath $stage -Recurse -Force
    }
    Pop-Location
}
