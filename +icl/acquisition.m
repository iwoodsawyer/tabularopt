function score = acquisition(meanY, epistemicSD, noiseSD, best, options, seconds, details)
%ACQUISITION Score candidates using EpICL's function uncertainty, not noise.
%   SCORE = icl.acquisition(M,E,A,BEST,OPTIONS,SECONDS,DETAILS) is maximized.
%   When DETAILS provides EpICL posterior quadrature nodes/weights, EI and PI
%   are integrated directly over the warped Student-t conditional-mean
%   distribution, capturing heavy tails and spline skewness. Otherwise, a
%   Student-t moment match (or normal fallback) is used. Plus variants use
%   Bull amplitude inflation outside this formula. PI uses the observation
%   noise SD as an improvement margin. Per-second variants divide by the
%   position-dependent predicted evaluation duration.
%
%   Inputs:
%       M, E, A - Equal-length N-by-1 numeric mean, epistemic SD and noise SD
%           columns in objective units. Standard deviations are nonnegative.
%       BEST - Finite scalar incumbent objective to minimize.
%       OPTIONS - Validated TABULAROPT options struct. Uses AcquisitionFunctionName,
%           ExplorationRatio and IsObjectiveDeterministic.
%       SECONDS - Positive scalar mean objective duration in seconds.
%       DETAILS - Optional scalar struct with fields Nodes (N-by-K quadrature
%           values), Weights (1-by-K quadrature weights) and/or Nu (scalar > 2
%           degrees of freedom).
%   Output:
%       SCORE - N-by-1 numeric acquisition values; larger means preferable.
%           Zero epistemic variance uses the deterministic improvement limit.

if nargin < 7
    details = struct();
end
name = options.AcquisitionFunctionName;
margin = 0;
if strcmp(name,'probability-of-improvement')
    margin = noiseSD;
end
target = best - margin;
improvement = target - meanY;
hasQuadrature = isstruct(details) && isfield(details,'Nodes') && ...
    isfield(details,'Weights') && ~isempty(details.Nodes) && ...
    size(details.Nodes,1) == numel(meanY);
switch name
    case 'lower-confidence-bound'
        score = 2*epistemicSD - meanY;
    case 'probability-of-improvement'
        if hasQuadrature
            w = details.Weights(:);
            score = double(details.Nodes < target) * w;
        elseif isstruct(details) && isfield(details,'Nu') && details.Nu > 2
            nu = details.Nu;
            scale = max(epistemicSD * sqrt((nu-2)/nu), realmin);
            score = tcdf(improvement ./ scale, nu);
        else
            sd = max(epistemicSD, realmin);
            z = improvement ./ sd;
            score = 0.5*erfc(-z/sqrt(2));
        end
    otherwise
        if hasQuadrature
            w = details.Weights(:);
            score = max(0, target - details.Nodes) * w;
        elseif isstruct(details) && isfield(details,'Nu') && details.Nu > 2
            nu = details.Nu;
            scale = max(epistemicSD * sqrt((nu-2)/nu), realmin);
            z = improvement ./ scale;
            score = max(0, improvement .* tcdf(z, nu) + ...
                scale .* ((nu + z.*z)/(nu - 1)) .* tpdf(z, nu));
        else
            sd = max(epistemicSD, realmin);
            z = improvement ./ sd;
            score = max(0, improvement.*(0.5*erfc(-z/sqrt(2))) + ...
                sd.*exp(-0.5*z.*z)/sqrt(2*pi));
        end
end
zero = epistemicSD==0;
if strcmp(name,'probability-of-improvement')
    score(zero) = double(improvement(zero)>0);
elseif startsWith(name,'expected-improvement')
    score(zero) = max(0,improvement(zero));
end
if contains(name,'per-second')
    seconds = reshape(seconds,[],1);
    if isscalar(seconds)
        seconds = repmat(seconds,numel(meanY),1);
    end
    score = score./max(seconds,eps);
end
end
