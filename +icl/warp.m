function [out, logDerivative] = warp(values, parameters, bins, inverse)
%WARP Evaluate EpICL's learned monotone rational-quadratic spline.
%   OUT = icl.warp(VALUES, PARAMETERS, BINS, INVERSE) transforms each row of
%   VALUES using its own spline parameters. INVERSE selects z-to-y rather
%   than y-to-z. Outside [-4,4] the transformation is the identity.
%
%   Inputs:
%       VALUES - T-by-M real matrix of values in standardized target units.
%       PARAMETERS - T-by-(3*BINS-1) real matrix of learned width, height and
%           interior-slope channels, one parameter vector per row.
%       BINS - Positive integer number of spline bins (32 in EpICL-S).
%       INVERSE - Logical scalar; false maps labels y to latent z, true maps
%           latent z back to labels y. The learned map is monotone.
%   Output:
%       OUT - T-by-M transformed values, preserving matrix size.
%       LOGDERIVATIVE - Log derivative of the forward transform, or zero
%           outside the spline interval. Available only for forward warping.

spline = icl.prepareWarp(parameters,bins);
if nargout>1
    [out,logDerivative] = icl.warpPrepared(values,spline,inverse);
else
    out = icl.warpPrepared(values,spline,inverse);
end
end
