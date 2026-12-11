function bin = installCUDA(root)
%INSTALLCUDA Install the pinned NVIDIA runtime libraries in the project.
%   BIN = icl.installCUDA(ROOT) downloads CUDA 13.5.1 and cuDNN 9.29.0
%   redistributables, verifies their SHA-256 hashes, and extracts only the
%   required DLLs and licenses. Existing complete installations are reused.

bundle = fullfile(root,'cuda-runtime-13.5.1');
bin = fullfile(bundle,'bin');
version = 'CUDA 13.5.1; cuDNN 9.29.0';
if isfolder(bundle)
    validateBundle(bundle,version);
    return
end

cuda = 'https://developer.download.nvidia.com/compute/cuda/redist/';
cudnn = 'https://developer.download.nvidia.com/compute/cudnn/redist/';
packages = { ...
    [cuda 'cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-13.5.76-archive.zip'], ...
    '63e35198e7eb0a07d109dd57806eeadc35df4234b18a0005e95243268a6309fa', ...
    {'cudart64_13.dll'},'cuda_cudart'; ...
    [cuda 'libcublas/windows-x86_64/libcublas-windows-x86_64-13.11.0.59-archive.zip'], ...
    '4519f1f5e6db7659b2b586cdfbdffa27a1f67366b47f62adbf31a41b8c088ee8', ...
    {'cublasLt64_13.dll','cublas64_13.dll'},'libcublas'; ...
    [cuda 'libcufft/windows-x86_64/libcufft-windows-x86_64-12.5.0.65-archive.zip'], ...
    '473c90ed27ae6602731632e68074c5ed46c45bdc714fb8636686d0385e69f5f9', ...
    {'cufft64_12.dll'},'libcufft'; ...
    [cuda 'libnvjitlink/windows-x86_64/libnvjitlink-windows-x86_64-13.5.79-archive.zip'], ...
    '2a729f00bcee33e10ed0951d27a1d3da93fab573d3b4a292f8b8fed9628546e2', ...
    {'nvJitLink_130_0.dll'},'libnvjitlink'; ...
    [cudnn 'cudnn/windows-x86_64/cudnn-windows-x86_64-9.29.0.40_cuda13-archive.zip'], ...
    '45ef0ef560be027d3d3febacf6c1025a055766ff029f585bdd80481ec6078e3a', ...
    {'cudnn64_9.dll','cudnn_ops64_9.dll','cudnn_graph64_9.dll', ...
     'cudnn_engines_precompiled64_9.dll','cudnn_heuristic64_9.dll', ...
     'cudnn_engines_runtime_compiled64_9.dll','cudnn_adv64_9.dll','cudnn_cnn64_9.dll', ...
     'cudnn_engines_tensor_ir64_9.dll','cudnn_ext64_9.dll'},'cudnn'};

stage = tempname(root);
mkdir(stage);
cleanup = onCleanup(@() rmdir(stage,'s'));
stagedBundle = fullfile(stage,'bundle');
mkdir(fullfile(stagedBundle,'bin'));
mkdir(fullfile(stagedBundle,'licenses'));
for k = 1:size(packages,1)
    archive = fullfile(stage,'package.zip');
    fprintf('Downloading NVIDIA %s...\n',packages{k,4});
    websave(archive,packages{k,1},weboptions('Timeout',1800));
    actual = reshape(dec2hex(icl.fileDigest(archive),2).',1,[]);
    assert(strcmpi(actual,packages{k,2}),'tabularopt:CUDADownload', ...
        'SHA-256 verification failed for NVIDIA %s.',packages{k,4});
    extractPackage(archive,stagedBundle,packages{k,3},packages{k,4});
    delete(archive);
end
file = fopen(fullfile(stagedBundle,'version.txt'),'w');
assert(file~=-1,'tabularopt:BuildOutput','Cannot write CUDA runtime version.');
fprintf(file,'%s',version);
fclose(file);
validateBundle(stagedBundle,version);
assert(~isfolder(bundle),'tabularopt:BuildOutput', ...
    'CUDA runtime directory appeared during download: %s',bundle);
[ok,message] = movefile(stagedBundle,bundle);
assert(ok,'tabularopt:BuildOutput','Cannot install CUDA runtime in %s: %s',bundle,message);
end

function validateBundle(bundle,version)
marker = fullfile(bundle,'version.txt');
assert(isfile(marker) && strcmp(strtrim(fileread(marker)),version), ...
    'tabularopt:MissingCUDA','Existing CUDA runtime has an invalid version: %s',bundle);
names = icl.cudaLibraries;
for k = 1:numel(names)
    file = fullfile(bundle,'bin',names{k});
    info = dir(file);
    assert(~isempty(info) && ~info.isdir && info.bytes>0, ...
        'tabularopt:MissingCUDA','CUDA runtime is incomplete: %s',file);
end
end

function extractPackage(archive,bundle,names,package)
zip = javaObject('java.util.zip.ZipFile',archive);
cleanup = onCleanup(@() zip.close());
entries = zip.entries();
found = false(size(names));
licenseFound = false;
while entries.hasMoreElements()
    entry = entries.nextElement();
    name = char(entry.getName());
    for k = 1:numel(names)
        pattern = ['(^|/)bin/(?:[^/]+/)*' regexptranslate('escape',names{k}) '$'];
        if ~isempty(regexp(name,pattern,'once'))
            assert(~found(k),'tabularopt:CUDADownload','Duplicate DLL in %s: %s',package,names{k});
            extractEntry(zip,entry,fullfile(bundle,'bin',names{k}));
            found(k) = true;
        end
    end
    if ~isempty(regexp(name,'^[^/]+/LICENSE(?:\.txt)?$','once'))
        assert(~licenseFound,'tabularopt:CUDADownload','Duplicate license in %s.',package);
        extractEntry(zip,entry,fullfile(bundle,'licenses',[package '.txt']));
        licenseFound = true;
    end
end
assert(all(found) && licenseFound,'tabularopt:CUDADownload', ...
    'NVIDIA %s archive is missing required DLLs or its license.',package);
end

function extractEntry(zip,entry,target)
stream = zip.getInputStream(entry);
cleanup = onCleanup(@() stream.close());
path = javaMethod('get','java.nio.file.Paths',target,javaArray('java.lang.String',0));
javaMethod('copy','java.nio.file.Files',stream,path,javaArray('java.nio.file.CopyOption',0));
end
