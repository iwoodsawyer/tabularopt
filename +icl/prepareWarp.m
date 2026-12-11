function spline = prepareWarp(parameters,bins)
%PREPAREWARP Prepare per-row rational-quadratic spline knots and derivatives.
%   S = icl.prepareWarp(P,B) converts T-by-(3*B-1) learned channels P into
%   T-by-(B+1) input/output knots S.X/S.Y and positive derivatives S.D.
%   Reuse S with icl.warpPrepared for multiple value matrices with T rows.
%   Preparation uses the same parameter constraints as icl.warp. No global
%   cache is used; each spline belongs to its prediction's learned channels.

softplus = @(x) max(x, 0) + log1p(exp(-abs(x)));
softmax = @(x) exp(x - max(x, [], 2)) ./ sum(exp(x - max(x, [], 2)), 2);
w = 8 * (1e-3 + (1 - bins * 1e-3) * softmax(parameters(:, 1:bins)));
h = 8 * (1e-3 + (1 - bins * 1e-3) * softmax(parameters(:, bins+1:2*bins)));
d = [ones(size(w, 1), 1), 1e-3 + softplus( ...
    parameters(:, 2*bins+1:end) + log(expm1(1 - 1e-3))), ones(size(w, 1), 1)];
x = [zeros(size(w, 1), 1), cumsum(w, 2)] - 4;
y = [zeros(size(h, 1), 1), cumsum(h, 2)] - 4;
spline = struct('X',x,'Y',y,'D',d);
end
