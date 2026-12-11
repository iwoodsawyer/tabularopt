classdef TestGPU < matlab.unittest.TestCase
    %TESTGPU Verify device selection, CUDA parity and explicit CPU fallback.
    %   Uses actual hardware when MATLAB reports an available GPU. Missing
    %   CUDA fallback is tested with a test-owned runtime copy. No shared DLL
    %   or GPU is reset.
    methods (Test)
        function installedLibraryDiscovery(test)
            %INSTALLEDLIBRARYDISCOVERY Find split CUDA/cuDNN installations safely.
            %   Use test-owned placeholder files, never load them. Check bin
            %   layouts, precedence, and explicit missing/empty-library reports.
            fixture = test.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            cuda = fullfile(fixture.Folder,'cuda');
            cudnn = fullfile(fixture.Folder,'cudnn');
            mkdir(fullfile(cuda,'bin','x64'));
            mkdir(fullfile(cudnn,'bin','13.5'));
            names = icl.cudaLibraries;
            expected = cell(size(names));
            for k = 1:numel(names)
                if startsWith(names{k},'cudnn')
                    expected{k} = fullfile(cudnn,'bin','13.5',names{k});
                else
                    expected{k} = fullfile(cuda,'bin','x64',names{k});
                end
                writeLibrary(expected{k},'fixture');
            end
            [files,missing] = icl.findCUDA(string({cuda,cudnn}));
            test.verifyEmpty(missing);
            test.verifyEqual(files,expected);
            preferred = fullfile(fixture.Folder,names{1});
            writeLibrary(preferred,'preferred');
            [files,missing] = icl.findCUDA({fixture.Folder,cuda,cudnn});
            test.verifyEmpty(missing);
            test.verifyEqual(files{1},preferred);
            writeLibrary(expected{end},'');
            [~,missing] = icl.findCUDA({cuda,cudnn});
            test.verifyEqual(missing,names(end));
            [files,missing] = icl.findCUDA({});
            test.verifyTrue(all(cellfun(@isempty,files)));
            test.verifyEqual(missing,names);
            test.verifyError(@() icl.findCUDA(1),'tabularopt:CUDAPaths');
        end

        function cudaExecutionAndMoments(test)
            %CUDAEXECUTIONANDMOMENTS Verify real CUDA operators and CPU/GPU moments.
            %   Profile execution and check MatMul assignment, then compare
            %   objective-unit mean/uncertainty and default auto device selection.
            root = fileparts(fileparts(mfilename('fullpath')));
            deployed = jsondecode(fileread(fullfile(root,'runtime','device-support.json')));
            if exist('gpuDeviceCount','file')==0 || gpuDeviceCount('available')==0 || ~deployed.HasCUDA
                [~,device] = epicl_mex(fullfile(root,'models','epicl-small.onnx'), ...
                    single([0;1]),single([0;1]),single(0.5),'cpu');
                test.verifyEqual(device,'cpu');
                return
            end
            test.applyFixture(matlab.unittest.fixtures.PathFixture(fullfile(root,'tools')));
            originalPath = path;
            report = verify_gpu;
            test.verifyEqual(path,originalPath);
            test.verifyGreaterThan(report.CUDAMatMulCount,0);
            test.verifyLessThan(report.HeadMaxError,3e-4);
            d = load(fullfile(root,'models','parity.mat'));
            model = fullfile(root,'models','epicl-small.onnx');
            [m,e,a,device] = icl.predict(d.xc,d.yc,d.xq,model,'gpu');
            [mc,ec,ac] = icl.predict(d.xc,d.yc,d.xq,model,'cpu');
            test.verifyEqual(device,'gpu');
            test.verifyEqual([m e a],[mc ec ac],'AbsTol',1e-4);
            [~,~,~,device] = icl.predict(d.xc,d.yc,d.xq,model);
            test.verifyEqual(device,'gpu');
        end

        function cpuFallbackAndStrictGPU(test)
            %CPUFALLBACKANDSTRICTGPU Ensure auto warns, CPU works and gpu fails clearly.
            %   Use an isolated MEX/runtime without CUDA libraries. Auto must
            %   warn and return CPU; explicit gpu must error.
            root = fileparts(fileparts(mfilename('fullpath')));
            fixture = test.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            mkdir(fullfile(fixture.Folder,'runtime'));
            copyfile(fullfile(root,['epicl_mex.' mexext]),fixture.Folder);
            copyfile(fullfile(root,'runtime','epicl_onnxruntime.dll'), ...
                fullfile(fixture.Folder,'runtime','epicl_onnxruntime.dll'));
            test.applyFixture(matlab.unittest.fixtures.PathFixture(root));
            originalFolder = pwd;
            restore = onCleanup(@() restoreFolder(originalFolder));
            clear epicl_mex
            cd(fixture.Folder);
            model = fullfile(root,'models','epicl-small.onnx');
            device = '';
            test.verifyWarning(@automatic,'tabularopt:GPUFallback');
            test.verifyEqual(device,'cpu');
            test.verifyError(@strictGPU,'tabularopt:OnnxRuntime');
            [head,device] = epicl_mex(model,single([0;1]),single([0;1]),single(0.5),'cpu');
            test.verifyEqual(device,'cpu'); test.verifySize(head,[3 130]);
            test.verifyError(@invalidMode,'tabularopt:MexInput');
            test.verifyError(@invalidProfile,'tabularopt:MexInput');
            function automatic()
                %AUTOMATIC Request automatic CUDA/CPU selection and capture device.
                [~,device] = epicl_mex(model,single([0;1]),single([0;1]),single(0.5),'auto');
            end
            function strictGPU()
                %STRICTGPU Require GPU without accepting a CPU-shaped fallback.
                head = epicl_mex(model,single([0;1]),single([0;1]),single(0.5),'gpu');
            end
            function invalidMode()
                %INVALIDMODE Pass an unsupported native execution selector.
                head = epicl_mex(model,single([0;1]),single([0;1]),single(0.5),'invalid');
            end
            function invalidProfile()
                %INVALIDPROFILE Pass a nonlogical profiling flag.
                head = epicl_mex(model,single([0;1]),single([0;1]),single(0.5),'cpu',1);
            end
        end
    end
end

function writeLibrary(filename,value)
%WRITELIBRARY Create an inert DLL-discovery fixture, not an executable library.
file = fopen(filename,'w');
assert(file~=-1,'tabularopt:TestFixture','Cannot create CUDA discovery fixture.');
restore = onCleanup(@() fclose(file));
fprintf(file,'%s',value);
end

function restoreFolder(folder)
clear epicl_mex
cd(folder);
end
