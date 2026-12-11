function [meanY, epistemicSD, aleatoricSD, details, logEvidence] = posterior(head, labels, config, amplitudeScale, copulaOnly)
%POSTERIOR Condition EpICL's learned Student-t process and split uncertainty.
%   [M,E,A,DETAILS] = icl.posterior(HEAD,Y,CONFIG) returns predictive means,
%   epistemic standard deviations, noise standard deviations and optional
%   quadrature nodes/weights. HEAD rows are queries then context copies. Y is
%   in context-standardized units. CONFIG is the companion JSON exported with
%   the ONNX neural head. Marginal conditioning avoids a quadratic query
%   covariance allocation. The 32x32 Hermite / 32 scale quadrature follows
%   the official split.
%
%   Inputs:
%       HEAD - (T+N)-by-(3+rank+3*bins-1) numeric learned channels. First T
%           rows are queries; final N are copies of context inputs.
%       Y - N-by-1 finite labels in the units consumed by the learned head.
%           TABULAROPT standardizes them before calling this helper.
%       CONFIG - Scalar struct from export metadata. Required fields:
%           gp_rank, warp_bins, nu (prior degrees of freedom) and train_jitter.
%           Numerical jitter is relative to the mean covariance diagonal.
%   Outputs:
%       M, E, A - T-by-1 double mean, epistemic SD and observation-noise SD
%           in the same target units as Y. HYPOT(E,A) is total predictive SD.
%       DETAILS - Optional struct with fields Nodes (T-by-1024 conditional
%           mean quadrature nodes), Weights (1-by-1024 quadrature weights)
%           and Nu (scalar posterior degrees of freedom).
%       LOGEVIDENCE - Relative context log evidence for a latent component.
%   Context factorization errors are explicit; no replacement model is used.
%   Spline knots are prepared once per split and reused by all scale nodes.

head = double(head);
if nargin<4
    amplitudeScale = 1;
end
if nargin<5
    copulaOnly = false;
end
labels = double(labels(:));
n = numel(labels); t = size(head, 1) - n;
r = config.gp_rank; bins = config.warp_bins; hw = 3 + r;
assert(t >= 1 && size(head, 2) == hw + 3*bins-1, ...
    'tabularopt:HeadShape', 'Unexpected EpICL head dimensions.');
softplus = @(x) max(x, 0) + log1p(exp(-abs(x)));
% The head supplies a learned embedding and amplitude for each query/context row.
phi = head(:, 4:hw) / sqrt(r);
v = head(:, 3)*amplitudeScale;
kernel = @(a,b,va,vb) (va*vb').*exp(-0.5*max(0, ...
    sum(a.*a,2)+sum(b.*b,2)'-2*(a*b')));
pc = phi(t+1:end,:); vc = v(t+1:end);
kcc = kernel(pc, pc, vc, vc);
noiseC = (1e-3 + softplus(head(t+1:end, 2)));
noiseC = noiseC.*noiseC;
kcc = kcc + diag(noiseC);
jitter = config.train_jitter;
kcc = kcc + jitter * max(mean(diag(kcc)), 1) * eye(n);
[L, flag] = chol(kcc, 'lower');
assert(flag == 0, 'tabularopt:Covariance', 'Context covariance is not positive definite.');
isLatent = ~isempty(config.latent);
if isLatent
    [warped, logJacobian] = icl.warp(labels, head(t+1:end, hw+1:end), bins, false);
else
    warped = icl.warp(labels, head(t+1:end, hw+1:end), bins, false);
end
residual = warped - head(t+1:end, 1);
alpha = L' \ (L \ residual);
ktc = kernel(phi(1:t,:), pc, v(1:t), vc);
mu = head(1:t,1) + ktc*alpha;
% Only marginal query variances are needed; avoid a full query covariance.
projected = L \ ktc';
varianceF = max(0, v(1:t).*v(1:t) - sum(projected.*projected,1)');
factor = max(1e-3, (config.nu + residual'*alpha - 2)/(config.nu + n - 2));
if isLatent
    logEvidence = sum(logJacobian) - sum(log(diag(L))) ...
        - 0.5*(config.nu+n)*log1p((residual'*alpha)/(config.nu-2));
    varianceF = factor*varianceF;
    noiseTerm = 1e-3+softplus(head(1:t,2));
    noise = factor*noiseTerm.*noiseTerm;
else
    logEvidence = 0;
    mu = double(single(mu));
    scale = max(mean(varianceF), 1);
    varianceF = varianceF + 1e-8*scale;
    varianceF = varianceF + jitter*max(mean(varianceF), 1);
    % Match the official plain-head float32 round trips.
    features = double(single(double(single(sqrt(varianceF))) * sqrt(factor)));
    varianceF = features.*features;
    sigma = max((1e-3+softplus(head(1:t,2)))*sqrt(factor), 1e-3+1e-6);
    raw = sigma-1e-3;
    noise = 1e-3+softplus(double(single(raw+log(-expm1(-raw)))));
    noise = noise.*noise;
end
noise = noise + jitter*max(mean(varianceF+noise),1);
if copulaOnly
    meanY = zeros(t,0);
    epistemicSD = zeros(t,0);
    aleatoricSD = zeros(t,0);
    details = struct('Nu',config.nu+n, ...
        'FunctionShare',varianceF./max(varianceF+noise,realmin));
    return
end
if nargout>=4
    [meanY, epistemicSD, aleatoricSD, details] = splitMoments( ...
        mu, varianceF, noise, head(1:t,hw+1:end), config.nu+n, bins);
else
    [meanY, epistemicSD, aleatoricSD] = splitMoments( ...
        mu, varianceF, noise, head(1:t,hw+1:end), config.nu+n, bins);
end
end

function [m, e, a, details] = splitMoments(mu, vf, vn, parameters, nu, bins)
%SPLITMOMENTS Integrate inverse-warped means and the law of total variance.
%   Function uncertainty includes the Student-t scale; observation noise
%   is averaged out conditionally before computing epistemic variance.
%   [M,E,A,DETAILS] = SPLITMOMENTS(MU,VF,VN,P,NU,BINS) integrates T-by-1 latent
%   means MU, function/noise variances VF/VN, T-by-(3*BINS-1) spline channels P
%   and scalar posterior degrees of freedom NU. Returns T-by-1 moments
%   after inverse warping and quadrature nodes/weights in DETAILS.

persistent nodes weights
if isempty(nodes)
    % Gauss-Hermite nodes and weights for standard-normal expectations.
    [vectors, values] = eig(diag(sqrt(1:31),1)+diag(sqrt(1:31),-1));
    [nodes, order] = sort(diag(values));
    weights = vectors(1,order).*vectors(1,order);
end
scales = (nu-2)./chi2inv(((0:31)+0.5)/32, nu);
% Normalize the discrete Student-t scale rule to preserve its unit mean.
scales = scales/mean(scales);
z1 = reshape(nodes,1,32,1); z2 = reshape(nodes,1,1,32);
w1 = reshape(weights,1,32); w2 = reshape(weights,1,1,32);
m = zeros(size(mu)); second = m; alea = m;
wantDetails = nargout>=4;
if wantDetails
    conditionalNodes = zeros(numel(mu),32,32);
end
spline = icl.prepareWarp(parameters,bins);
for k = 1:32
    scale = scales(k);
    values = mu + sqrt(scale)*(sqrt(vf).*z1 + sqrt(vn).*z2);
    values = reshape(icl.warpPrepared(reshape(values, numel(mu), []), ...
        spline, true), numel(mu), 32, 32);
    % Integrate observation noise first, then split total variance by source.
    conditional = sum(values.*w2,3);
    if wantDetails
        conditionalNodes(:,:,k) = conditional;
    end
    m = m + sum(conditional.*w1,2)/32;
    second = second + sum((conditional.*conditional).*w1,2)/32;
    alea = alea + sum(max(0,sum((values.*values).*w2,3)-conditional.*conditional).*w1,2)/32;
end
e = sqrt(max(0,second-m.*m));
a = sqrt(max(0,alea));
if wantDetails
    details = struct('Nodes',reshape(conditionalNodes,numel(mu),[]), ...
        'Weights',repmat(weights(:)'/32,1,32),'Nu',nu, ...
        'FunctionShare',vf./max(vf+vn,realmin));
end
end
