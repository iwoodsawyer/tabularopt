function build_mex(runtimeRoot,cudaRoot,outputRoot)
%BUILD_MEX Build and deploy the CPU/CUDA EpICL ONNX Runtime bridge.
%   BUILD_MEX(ROOT,CUDA) uses the extracted Microsoft.ML.OnnxRuntime NuGet package
%   at ROOT. A configured C++17 MEX compiler is required. Windows x64 only.
%   BUILD_MEX downloads the pinned CPU SDK and, for an NVIDIA GPU, the GPU
%   SDK into this folder. Existing complete SDKs are reused.
%
%   Input:
%       ROOT - Character vector or string directory containing
%           build/native/include and runtimes/win-x64/native from the official
%           ONNX Runtime 1.32.0 NuGet package. Versioned CPU and GPU SDK
%           folders are downloaded as needed.
%       CUDA - Folder containing CUDA 13/cuDNN 9 DLLs for a GPU build.
%           Default: discover private runtime, CUDA_PATH/CUDNN_PATH and
%           standard NVIDIA installation folders using icl.findCUDA.
%           No Python or MATLAB-bundled DLLs are used. Ignored for CPU SDKs.
%       OUTPUTROOT - Existing output directory. Default: this source folder.
%   Outputs:
%       No return value. Creates epicl_mex.mexw64 in OUTPUTROOT and deploys
%       epicl_onnxruntime.dll and GPU DLLs into its runtime/. The private core
%       DLL name avoids MATLAB collisions. A GPU SDK requires CUDA 13/cuDNN 9
%       DLLs supplied explicitly, deployed privately or discovered locally.
%   Automatic GPU builds download CUDA/cuDNN if local DLLs are missing.
%   Explicit GPU SDK builds fail if the required local DLLs are missing.

root = fileparts(mfilename('fullpath'));
version = '1.32.0';
if nargin<2
    cudaRoot = [];
end
if nargin<3 || isempty(outputRoot)
    outputRoot = root;
end
assert(isfolder(outputRoot),'tabularopt:BuildOutput', ...
    'Build output directory does not exist: %s',outputRoot);
assert(ispc && strcmp(computer('arch'), 'win64'), ...
    'tabularopt:Platform', 'This build script currently supports Windows x64.');
if nargin<1 || isempty(runtimeRoot)
    runtimeRoot = installSDK(root,['onnxruntime-' version],'Microsoft.ML.OnnxRuntime',version);
    command = ['powershell.exe -NoProfile -NonInteractive -Command "' ...
        '$ErrorActionPreference=''Stop''; ' ...
        'if (@(Get-CimInstance Win32_VideoController | Where-Object ' ...
        '{ $_.PNPDeviceID -match ''^PCI\\VEN_10DE'' }).Count -gt 0) ' ...
        '{ ''1'' } else { ''0'' }"'];
    [status,devices] = system(command);
    assert(status==0 && any(strcmp(strtrim(devices),{'0','1'})), ...
        'tabularopt:GPUDetection','NVIDIA GPU detection failed: %s',strtrim(devices));
    if strcmp(strtrim(devices),'1')
        gpuRoot = installSDK(root,['onnxruntime-gpu-' version],'Microsoft.ML.OnnxRuntime.Gpu.Windows',version);
        if isempty(cudaRoot)
            [~,missing] = icl.findCUDA;
        else
            names = icl.cudaLibraries;
            missing = names(~cellfun(@(name) isfile(fullfile(cudaRoot,name)),names));
        end
        if isempty(missing)
            runtimeRoot = gpuRoot;
        else
            fprintf('Missing CUDA/cuDNN DLLs: %s. Installing NVIDIA runtime libraries.\n', ...
                strjoin(missing,', '));
            cudaRoot = icl.installCUDA(root);
            runtimeRoot = gpuRoot;
        end
    end
end
include = fullfile(runtimeRoot, 'build', 'native', 'include');
if ~isfile(fullfile(include,'onnxruntime_cxx_api.h')) && ...
        isfile(fullfile(runtimeRoot,'runtimes','win-x64','native','onnxruntime_providers_cuda.dll'))
    % The GPU.Windows NuGet package contains binaries; the matching CPU
    % package supplies the common version-pinned C/C++ API headers.
    include = fullfile(fileparts(runtimeRoot),['onnxruntime-' version],'build','native','include');
    if ~isfile(fullfile(include,'onnxruntime_cxx_api.h'))
        include = fullfile(fileparts(runtimeRoot),'onnxruntime','build','native','include');
    end
    if ~isfile(fullfile(include,'onnxruntime_cxx_api.h'))
        include = fullfile(root,'.dependencies','onnxruntime','build','native','include');
    end
end
library = fullfile(runtimeRoot, 'runtimes', 'win-x64', 'native');
assert(isfile(fullfile(include, 'onnxruntime_cxx_api.h')) && ...
    isfile(fullfile(library, 'onnxruntime.lib')), ...
    'tabularopt:MissingSDK', 'Install the ONNX Runtime NuGet SDK first.');
hasCUDA = isfile(fullfile(library,'onnxruntime_providers_cuda.dll'));
if hasCUDA
    package = 'Microsoft.ML.OnnxRuntime.Gpu.Windows';
else
    package = 'Microsoft.ML.OnnxRuntime';
end
validateSDK(runtimeRoot,{[package '.nuspec']},version);
if hasCUDA
    validateSDK(fileparts(fileparts(fileparts(include))), ...
        {'Microsoft.ML.OnnxRuntime.nuspec'},version);
end
if hasCUDA
    required = icl.cudaLibraries;
    if isempty(cudaRoot)
        [cudaFiles,missing] = icl.findCUDA;
    else
        cudaFiles = cellfun(@(name) fullfile(cudaRoot,name),required,'UniformOutput',false);
        missing = required(~cellfun(@isfile,cudaFiles));
    end
    assert(isempty(missing),'tabularopt:MissingCUDA', ...
        'Missing CUDA 13/cuDNN 9 DLLs: %s. Supply a folder as the second argument.', ...
        strjoin(missing,', '));
end
mex('-R2018a', 'COMPFLAGS=$COMPFLAGS /std:c++17', ...
    ['-I' include], ...
    fullfile(root, 'native', 'epicl_mex.cpp'), '-outdir', outputRoot);
destination = fullfile(outputRoot,'runtime');
if ~isfolder(destination)
    mkdir(destination);
end
deployFile(fullfile(library, 'onnxruntime.dll'), fullfile(destination, 'epicl_onnxruntime.dll'));
if hasCUDA
    deployFile(fullfile(library,'onnxruntime_providers_cuda.dll'), ...
        fullfile(destination,'onnxruntime_providers_cuda.dll'));
    deployFile(fullfile(library,'onnxruntime_providers_shared.dll'), ...
        fullfile(destination,'onnxruntime_providers_shared.dll'));
    for k = 1:numel(required)
        deployFile(cudaFiles{k},fullfile(destination,required{k}));
    end
end
metadata = struct('HasCUDA',hasCUDA, ...
    'SDKPath',char(runtimeRoot),'Version',version);
file = fopen(fullfile(destination,'device-support.json'),'w');
assert(file~=-1,'tabularopt:RuntimeManifest','Cannot write runtime deployment metadata.');
restore = onCleanup(@() fclose(file));
fprintf(file,'%s',jsonencode(metadata));
end

function sdk = installSDK(root,folder,package,version)
%INSTALLSDK Download and extract a pinned NuGet SDK into a new directory.
sdk = fullfile(root,folder);
if strcmp(package,'Microsoft.ML.OnnxRuntime')
    required = {'build\native\include\onnxruntime_cxx_api.h', ...
        'runtimes\win-x64\native\onnxruntime.lib', ...
        'runtimes\win-x64\native\onnxruntime.dll'};
else
    required = {'runtimes\win-x64\native\onnxruntime.lib', ...
        'runtimes\win-x64\native\onnxruntime.dll', ...
        'runtimes\win-x64\native\onnxruntime_providers_cuda.dll', ...
        'runtimes\win-x64\native\onnxruntime_providers_shared.dll'};
end
required{end+1} = [package '.nuspec'];
if isfolder(sdk)
    validateSDK(sdk,required,version);
    return
end
stage = tempname;
mkdir(stage);
cleanup = onCleanup(@() rmdir(stage,'s'));
archive = fullfile(stage,'package.zip');
url = sprintf('https://www.nuget.org/api/v2/package/%s/%s',package,version);
fprintf('Downloading %s %s...\n',package,version);
websave(archive,url,weboptions('Timeout',1800));
extracted = fullfile(stage,'sdk');
unzip(archive,extracted);
validateSDK(extracted,required,version);
[ok,message] = movefile(extracted,sdk);
assert(ok,'tabularopt:BuildOutput','Cannot install SDK in %s: %s',sdk,message);
end

function validateSDK(sdk,required,version)
assert(all(cellfun(@(name) isfile(fullfile(sdk,name)),required)), ...
    'tabularopt:MissingSDK','SDK is incomplete: %s',sdk);
manifest = fileread(fullfile(sdk,required{end}));
pattern = ['<version>\s*' regexptranslate('escape',version) '\s*</version>'];
assert(~isempty(regexp(manifest,pattern,'once')), ...
    'tabularopt:MissingSDK','SDK must be ONNX Runtime %s: %s',version,sdk);
end

function deployFile(source,target)
%DEPLOYFILE Copy a runtime DLL only when its contents differ.
%   DEPLOYFILE(SOURCE,TARGET) skips identical DLLs using streamed SHA-256
%   digests. This permits rebuilding after CUDA has loaded a DLL that Windows
%   keeps locked. A changed locked DLL fails explicitly; restart MATLAB.
if isfile(target) && isequal(icl.fileDigest(source),icl.fileDigest(target))
    return
end
copyfile(source,target);
end
