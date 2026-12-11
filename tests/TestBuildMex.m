classdef TestBuildMex < matlab.unittest.TestCase
    methods (Test)
        function automaticDownloadsAndDeviceSelection(test)
            test.assumeTrue(ispc && strcmp(computer('arch'),'win64'));
            fixture = test.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            source = fileparts(fileparts(mfilename('fullpath')));
            work = fullfile(fixture.Folder,'work');
            mkdir(work);
            copyfile(fullfile(source,'build_mex.m'),work);
            mkdir(fullfile(work,'+icl'));
            copyfile(fullfile(source,'+icl','cudaLibraries.m'),fullfile(work,'+icl'));
            copyfile(fullfile(source,'+icl','findCUDA.m'),fullfile(work,'+icl'));
            copyfile(fullfile(source,'+icl','installCUDA.m'),fullfile(work,'+icl'));
            copyfile(fullfile(source,'+icl','fileDigest.m'),fullfile(work,'+icl'));

            cpu = fullfile(fixture.Folder,'cpu');
            gpu = fullfile(fixture.Folder,'gpu');
            makePackage(cpu,'Microsoft.ML.OnnxRuntime',false);
            makePackage(gpu,'Microsoft.ML.OnnxRuntime.Gpu.Windows',true);
            global buildMexTestDevice buildMexTestDownloads buildMexTestCPU buildMexTestGPU
            buildMexTestCPU = fullfile(fixture.Folder,'cpu.zip');
            buildMexTestGPU = fullfile(fixture.Folder,'gpu.zip');
            zip(buildMexTestCPU,{'build','runtimes','Microsoft.ML.OnnxRuntime.nuspec'},cpu);
            zip(buildMexTestGPU,{'runtimes','Microsoft.ML.OnnxRuntime.Gpu.Windows.nuspec'},gpu);
            buildMexTestDownloads = {};
            buildMexTestDevice = '0';
            writeText(fullfile(work,'system.m'),sprintf([ ...
                'function [status,result] = system(varargin)\n' ...
                'global buildMexTestDevice\nstatus = 0; result = buildMexTestDevice;\nend\n']));
            writeText(fullfile(work,'websave.m'),sprintf([ ...
                'function result = websave(filename,url,varargin)\n' ...
                'global buildMexTestDownloads buildMexTestCPU buildMexTestGPU\n' ...
                'buildMexTestDownloads{end+1} = url;\n' ...
                'if contains(url,''nvidia.com''), ' ...
                'f=fopen(filename,''w''); fprintf(f,''corrupt''); fclose(f); ' ...
                'elseif contains(url,''Gpu.Windows''), copyfile(buildMexTestGPU,filename); ' ...
                'else, copyfile(buildMexTestCPU,filename); end\n' ...
                'result = filename;\nend\n']));
            writeText(fullfile(work,'mex.m'),sprintf('function mex(varargin)\nend\n'));
            previous = pwd;
            cleanup = onCleanup(@() restore(previous));
            cd(work);
            clear build_mex
            cuda = fullfile(fixture.Folder,'cuda');
            mkdir(cuda);

            build_mex([],cuda);
            deployed = jsondecode(fileread(fullfile(work,'runtime','device-support.json')));
            test.verifyFalse(deployed.HasCUDA);
            test.verifyEqual(numel(buildMexTestDownloads),1);
            test.verifyTrue(isfile(fullfile(work,'onnxruntime-1.32.0','build','native','include','onnxruntime_cxx_api.h')));

            buildMexTestDevice = 'unexpected';
            test.verifyError(@() build_mex([],cuda),'tabularopt:GPUDetection');
            buildMexTestDevice = '1';
            test.verifyError(@() build_mex([],cuda),'tabularopt:CUDADownload');
            test.verifyFalse(isfolder(fullfile(work,'cuda-runtime-13.5.1')));
            test.verifyEqual(numel(buildMexTestDownloads),3);
            bundle = fullfile(work,'cuda-runtime-13.5.1');
            mkdir(fullfile(bundle,'bin'));
            writeText(fullfile(bundle,'version.txt'),'CUDA 13.5.1; cuDNN 9.29.0');
            names = icl.cudaLibraries;
            for k = 1:numel(names)
                writeText(fullfile(bundle,'bin',names{k}),'fixture');
            end
            build_mex([],cuda);
            deployed = jsondecode(fileread(fullfile(work,'runtime','device-support.json')));
            test.verifyTrue(deployed.HasCUDA);
            test.verifyEqual(numel(buildMexTestDownloads),3);
            test.verifyTrue(isfile(fullfile(work,'onnxruntime-gpu-1.32.0','runtimes','win-x64','native', ...
                'onnxruntime_providers_cuda.dll')));

            for k = 1:numel(names)
                writeText(fullfile(cuda,names{k}),'fixture');
            end
            build_mex([],cuda);
            deployed = jsondecode(fileread(fullfile(work,'runtime','device-support.json')));
            test.verifyTrue(deployed.HasCUDA);
            test.verifyEqual(deployed.SDKPath,fullfile(work,'onnxruntime-gpu-1.32.0'));
            test.verifyEqual(numel(buildMexTestDownloads),3);
            test.verifyTrue(isfile(fullfile(work,'runtime',names{end})));

            build_mex;
            test.verifyEqual(numel(buildMexTestDownloads),3);
            manifest = fullfile(work,'onnxruntime-1.32.0','Microsoft.ML.OnnxRuntime.nuspec');
            writeText(manifest,'<package><version>1.99.0</version></package>');
            test.verifyError(@() build_mex([],cuda),'tabularopt:MissingSDK');
            writeText(manifest,'<package><version>1.32.0</version></package>');
            delete(fullfile(work,'onnxruntime-1.32.0','build','native','include','onnxruntime_cxx_api.h'));
            test.verifyError(@() build_mex([],cuda),'tabularopt:MissingSDK');
            test.verifyEqual(numel(buildMexTestDownloads),3);

            legacy = fullfile(work,'.dependencies','onnxruntime','build','native','include');
            mkdir(legacy);
            copyfile(fullfile(cpu,'build','native','include','onnxruntime_cxx_api.h'),legacy);
            copyfile(fullfile(cpu,'Microsoft.ML.OnnxRuntime.nuspec'), ...
                fullfile(work,'.dependencies','onnxruntime'));
            build_mex(gpu,cuda);
            deployed = jsondecode(fileread(fullfile(work,'runtime','device-support.json')));
            test.verifyEqual(deployed.SDKPath,gpu);
        end
    end
end

function makePackage(folder,package,gpu)
files = {'runtimes\win-x64\native\onnxruntime.lib', ...
    'runtimes\win-x64\native\onnxruntime.dll'};
if gpu
    files = [files,{'runtimes\win-x64\native\onnxruntime_providers_cuda.dll', ...
        'runtimes\win-x64\native\onnxruntime_providers_shared.dll'}];
else
    files{end+1} = 'build\native\include\onnxruntime_cxx_api.h';
end
for k = 1:numel(files)
    filename = fullfile(folder,files{k});
    parent = fileparts(filename);
    if ~isfolder(parent)
        mkdir(parent);
    end
    writeText(filename,'fixture');
end
writeText(fullfile(folder,[package '.nuspec']),'<package><version>1.32.0</version></package>');
end

function writeText(filename,text)
file = fopen(filename,'w');
assert(file~=-1,'tabularopt:TestFixture','Cannot write test fixture: %s',filename);
cleanup = onCleanup(@() fclose(file));
fprintf(file,'%s',text);
end

function restore(folder)
cd(folder);
clear build_mex system websave mex
clear global buildMexTestDevice buildMexTestDownloads buildMexTestCPU buildMexTestGPU
end
