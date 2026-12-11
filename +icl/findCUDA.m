function [files,missing] = findCUDA(roots)
%FINDCUDA Locate private or installed CUDA 13/cuDNN 9 runtime libraries.
%   [FILES,MISSING] = icl.findCUDA searches the project's runtime first,
%   CUDA_PATH, CUDA_PATH_V13_* and CUDNN_PATH environment roots, then NVIDIA
%   CUDA v13.* and cuDNN v9.* installations under Program Files.
%   Searches each root, bin, bin\x64, and bin\13.*; does not search MATLAB's libraries,
%   Python environments or arbitrary PATH folders. No GPU is initialized.
%   CUDA Toolkit and cuDNN may be installed in separate folders.
%
%   [FILES,MISSING] = icl.findCUDA(ROOTS) searches only the supplied cellstr or
%   string vector of installation roots, in priority order (useful for tests).
%   FILES is a cell row aligned with icl.cudaLibraries, with empty entries for
%   absent DLLs. MISSING lists their names. The caller must check MISSING before
%   deployment. DLL basenames select required major versions; actual loading
%   and strict GPU inference must validate compatibility and driver support.
%   This helper does not install, copy or redistribute NVIDIA libraries.

if nargin==0
    root = fileparts(fileparts(mfilename('fullpath')));
    roots = {fullfile(root,'cuda-runtime-13.5.1'),fullfile(root,'runtime'), ...
        getenv('CUDA_PATH'),getenv('CUDNN_PATH')};
    environment = getenv;
    fields = fieldnames(environment);
    for k = 1:numel(fields)
        if startsWith(fields{k},'CUDA_PATH_V13_')
            roots{end+1} = environment.(fields{k}); %#ok<AGROW>
        end
    end
    programFiles = getenv('ProgramFiles');
    if ~isempty(programFiles)
        patterns = {fullfile(programFiles,'NVIDIA GPU Computing Toolkit','CUDA','v13.*'), ...
            fullfile(programFiles,'NVIDIA','CUDNN','v9.*')};
        for k = 1:numel(patterns)
            entries = dir(patterns{k});
            for j = numel(entries):-1:1
                if entries(j).isdir
                    roots{end+1} = fullfile(entries(j).folder,entries(j).name); %#ok<AGROW>
                end
            end
        end
    end
else
    assert((iscellstr(roots) || isstring(roots)) && (isempty(roots) || isvector(roots)), ...
        'tabularopt:CUDAPaths','CUDA roots must be a cellstr or string vector.');
    roots = cellstr(roots);
end
folders = {};
for k = 1:numel(roots)
    if isempty(roots{k}) || ~isfolder(roots{k})
        continue
    end
    folders = [folders,{roots{k},fullfile(roots{k},'bin'),fullfile(roots{k},'bin','x64')}]; %#ok<AGROW>
    entries = dir(fullfile(roots{k},'bin','13.*'));
    for j = numel(entries):-1:1
        if entries(j).isdir
            folders{end+1} = fullfile(entries(j).folder,entries(j).name); %#ok<AGROW>
        end
    end
end
folders = unique(folders,'stable');
names = icl.cudaLibraries;
files = cell(size(names));
for k = 1:numel(names)
    for j = 1:numel(folders)
        candidate = fullfile(folders{j},names{k});
        if isfile(candidate)
            info = dir(candidate);
            if info.bytes>0
                files{k} = candidate;
                break
            end
        end
    end
end
missing = names(cellfun(@isempty,files));
end
