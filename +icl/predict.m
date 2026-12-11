function [meanY, epistemicSD, aleatoricSD, device, details] = predict(xc, yc, xq, modelFile, execution, amplitudeScale, cache, expectedSurrogate)
%PREDICT Run a pretrained EpICL variant on CPU/CUDA and restore objective units.
%   [M,E,A,DEVICE,DETAILS] = icl.predict(XC,YC,XQ,MODELPATH,EXECUTION)
%   conditions the ONNX model on observations XC,YC and predicts XQ. The JSON
%   companion must share the model basename. Requires the compiled epicl_mex.
%
%   Inputs:
%       XC - N-by-D finite numeric context matrix; N >= 2.
%       YC - N-by-1 finite numeric objective labels in original units.
%       XQ - Q-by-D finite numeric query matrix; Q >= 1.
%       MODELPATH - Character vector or scalar string naming the ONNX file.
%           Its companion JSON describes a single-estimator EpICL model.
%           Model weights are loaded by ONNX Runtime, not MATLAB Python.
%       EXECUTION - 'cpu', 'gpu', or 'auto' (default). Auto attempts CUDA,
%           warns on initialization failure and uses CPU. Explicit gpu errors
%           rather than silently using CPU. Posterior algebra remains on CPU.
%   Outputs:
%       M, E, A - Q-by-1 double posterior mean, epistemic SD and noise SD,
%           restored to original objective units after context normalization.
%       DEVICE - Actual neural execution mode ('cpu' or 'gpu').
%       DETAILS - Optional struct with quadrature Nodes restored to original
%           objective units, Weights and posterior degrees of freedom Nu.
%           Latent models combine 32 fixed upstream draws, weighted by
%           context evidence, including between-component uncertainty.
%   Missing model/MEX and invalid metadata raise explicit errors.

if nargin<5
    execution = 'auto';
end
if nargin<6
    amplitudeScale = 1;
end
if nargin<7
    cache = [];
end
if nargin<8
    expectedSurrogate = '';
end
assert(isnumeric(amplitudeScale)&&isscalar(amplitudeScale)&&isreal(amplitudeScale)&&amplitudeScale>0, ...
    'tabularopt:AcquisitionScale','EpICL amplitude scale must be positive.');

assert(exist('epicl_mex', 'file') == 3, 'tabularopt:MissingMex', ...
    'Build epicl_mex using build_mex before running EpICL inference.');
assert(isfile(modelFile), 'tabularopt:MissingModel', ...
    'Model not found: %s. Run tools\\setup.ps1 or export this variant first.',modelFile);
[folder, name] = fileparts(modelFile);
metadataFile = fullfile(folder, [name '.json']);
assert(isfile(metadataFile), 'tabularopt:ModelConfig', ...
    'Model metadata not found: %s.',metadataFile);
config = jsondecode(fileread(metadataFile));
assert(config.n_estimators == 1, 'tabularopt:ModelConfig', ...
    'Only single-estimator EpICL exports are supported.');
isKumo = isfield(config,'marginal_model') && strcmp(config.marginal_model,'kumo');
assert(~isKumo || isempty(config.latent), 'tabularopt:ModelConfig', ...
    'Latent Kumo-Epi metadata is not supported.');
actualSurrogate = 'epicl';
if isKumo
    actualSurrogate = 'kumo-epi';
end
assert(isempty(expectedSurrogate) || strcmp(actualSurrogate,expectedSurrogate), ...
    'tabularopt:ModelConfig', ...
    'ModelFile metadata (%s) does not match SurrogateModel=''%s''.', ...
    actualSurrogate,expectedSurrogate);
yc = double(yc);
center = mean(yc);
scale = max(std(yc,1),1e-12);
y = (yc-center)/scale;
if isempty(config.latent)
    if isKumo
        ySingle = single(y);
        if isempty(cache)
            [head,device,kumoQuantiles] = epicl_mex( ...
                char(modelFile),single(xc),ySingle,single(xq),char(execution));
        else
            assert(isfield(cache,'KumoQuantiles'), 'tabularopt:ModelCache', ...
                'Kumo model cache does not contain marginal quantiles.');
            head = cache.Heads{1};
            kumoQuantiles = cache.KumoQuantiles;
            device = cache.Device;
        end
        yScale = max(std(ySingle,1),single(1e-3));
        scaledQuantiles = double(kumoQuantiles.*yScale + mean(ySingle));
        [~,~,~,copula] = icl.posterior(head,y,config,amplitudeScale,true);
        if nargout >= 5
            [m,e,a,details] = icl.kumoPosterior( ...
                scaledQuantiles,copula.FunctionShare,copula.Nu);
            details.Nodes = center + scale*details.Nodes;
            details.Cache = struct('Heads',{{head}},'KumoQuantiles',kumoQuantiles, ...
                'Device',device);
        else
            [m,e,a] = icl.kumoPosterior( ...
                scaledQuantiles,copula.FunctionShare,copula.Nu);
        end
    else
        if isempty(cache)
            [head,device] = epicl_mex(char(modelFile),single(xc),single(y),single(xq),char(execution));
        else
            head = cache.Heads{1};
            device = cache.Device;
        end
        if nargout >= 5
            [m,e,a,details] = icl.posterior(head,y,config,amplitudeScale);
            details.Nodes = center + scale*details.Nodes;
            details.Cache = struct('Heads',{{head}},'Device',device);
        else
            [m,e,a] = icl.posterior(head,y,config,amplitudeScale);
        end
    end
else
    assert(isfield(config,'latent_draws') && isfield(config.latent,'k') && ...
        isfield(config.latent,'z_dim'), 'tabularopt:ModelConfig', ...
        'Latent model metadata must contain its draw count, dimension and draws.');
    draws = config.latent_draws;
    assert(isequal(size(draws),[config.latent.k,config.latent.z_dim]) && ...
        all(isfinite(draws),'all'), 'tabularopt:ModelConfig','Invalid latent draws in model metadata.');
    k = size(draws,1);
    means = zeros(size(xq,1),k); epi2 = means; alea2 = means;
    evidence = zeros(1,k);
    if nargout>=5
        components = cell(1,k);
        heads = cell(1,k);
    end
    for j = 1:k
        if isempty(cache)
            [head,device] = epicl_mex(char(modelFile),single(xc),single(y),single(xq), ...
                char(execution),false,single(draws(j,:)'));
        else
            head = cache.Heads{j};
            device = cache.Device;
        end
        [mj,ej,aj,dj,evidence(j)] = icl.posterior(head,y,config,amplitudeScale);
        means(:,j) = mj; epi2(:,j) = ej.*ej; alea2(:,j) = aj.*aj;
        if nargout>=5
            components{j} = dj;
            heads{j} = head;
        end
    end
    % Subtract the maximum before exponentiation to stabilize mixture weights.
    weights = exp(evidence-max(evidence));
    weights = weights/sum(weights);
    m = means*weights';
    % Include variation between component means in epistemic uncertainty.
    e = sqrt(max(0,(epi2+means.*means)*weights'-(m.*m)));
    a = sqrt(max(0,alea2*weights'));
    if nargout>=5
        nodes = cellfun(@(d) d.Nodes,components,'UniformOutput',false);
        nodeWeights = cellfun(@(d,w) d.Weights*w,components,num2cell(weights),'UniformOutput',false);
        details = struct('Nodes',center+scale*horzcat(nodes{:}), ...
            'Weights',horzcat(nodeWeights{:}),'Nu',config.nu+numel(y));
        details.Cache = struct('Heads',{heads},'Device',device);
    end
end
meanY = center + scale*m;
epistemicSD = scale*e;
aleatoricSD = scale*a;
end
