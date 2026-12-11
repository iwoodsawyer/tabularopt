function report = verify_gpu()
%VERIFY_GPU Verify real EpICL CUDA execution, accuracy and warm inference times.
%   REPORT = VERIFY_GPU uses exported official parity tensors and compares
%   CPU/CUDA neural outputs. It reads an ONNX Runtime execution profile and
%   requires actual CUDA MatMul nodes, not just GPU provider availability.
%   The returned scalar struct includes Device, HeadMaxError, CUDAKernelCount,
%   CUDAMatMulCount and median warm CPU/GPU durations (seconds, five runs).
%   Cold session creation is excluded from warm times. Profiling is disabled
%   for timing. The posterior is still computed on CPU by the optimizer.
%   Missing CUDA libraries/devices raise an error, not a successful report.
%   This does not reset the GPU or modify other MATLAB GPU workloads.
%   Add the tools folder to the MATLAB path before calling. The project root
%   is added temporarily to resolve the MEX, and the caller's path is restored.

root = fileparts(fileparts(mfilename('fullpath')));
originalPath = path;
restorePath = onCleanup(@() path(originalPath));
addpath(root);
model = fullfile(root,'models','epicl-small.onnx');
d = load(fullfile(root,'models','parity.mat'));
[cpu,cpuDevice] = epicl_mex(model,d.xc,d.yc,d.xq,'cpu');
[gpu,gpuDevice] = epicl_mex(model,d.xc,d.yc,d.xq,'gpu',true);
assert(strcmp(cpuDevice,'cpu') && strcmp(gpuDevice,'gpu'), ...
    'tabularopt:GPUVerification','Requested devices did not execute.');
error = max(abs(double(cpu(:))-double(gpu(:))));
assert(error<3e-4,'tabularopt:GPUParity','CPU/CUDA head parity failed.');
profile = epicl_mex('profile');
restore = onCleanup(@() delete(profile));
events = jsondecode(fileread(profile));
cudaCount = 0; matmulCount = 0;
for k = 1:numel(events)
    if iscell(events)
        event = events{k};
    else
        event = events(k);
    end
    if isfield(event,'args') && isfield(event.args,'provider') && ...
            strcmp(event.args.provider,'CUDAExecutionProvider')
        cudaCount = cudaCount+1;
        matmulCount = matmulCount+strcmp(event.args.op_name,'MatMul');
    end
end
assert(matmulCount>0,'tabularopt:GPUVerification','No MatMul kernels executed on CUDA.');
times = zeros(5,2);
for mode = 1:2
    devices = {'cpu','gpu'};
    head = epicl_mex(model,d.xc,d.yc,d.xq,devices{mode}); %#ok<NASGU>
    for k = 1:5
        timer = tic;
        head = epicl_mex(model,d.xc,d.yc,d.xq,devices{mode}); %#ok<NASGU>
        times(k,mode) = toc(timer);
    end
end
report = struct('Device',gpuDevice,'HeadMaxError',error, ...
    'CUDAKernelCount',cudaCount,'CUDAMatMulCount',matmulCount, ...
    'CPUWarmSeconds',median(times(:,1)),'GPUWarmSeconds',median(times(:,2)));
disp(report);
end
