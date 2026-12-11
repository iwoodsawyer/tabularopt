function [out, logDerivative] = warpPrepared(values,spline,inverse)
%WARPPREPARED Evaluate a prepared per-row rational-quadratic spline.
%   OUT = icl.warpPrepared(V,S,INVERSE) applies knots/derivatives S from
%   icl.prepareWarp to a T-by-M value matrix V. INVERSE=true maps latent
%   values to standardized observations; false applies the forward map.
%   OUT preserves V's size and is identity outside the spline interval.
%   [OUT,LOGDERIVATIVE] also returns the forward log derivative, zero outside
%   the interval. Requesting a derivative of the inverse raises an error.
%   See also icl.warp, icl.prepareWarp.

x = spline.X; y = spline.Y; d = spline.D;
bins = size(x,2)-1;
source = x;
if inverse
    source = y;
end
index = ones(size(values));
for k = 2:bins
    index = index + (values > source(:, k));
end
rows = size(values, 1);
at = @(a, offset) a((1:rows)' + (index - 1 + offset) * rows);
x0 = at(x, 0); x1 = at(x, 1);
y0 = at(y, 0); y1 = at(y, 1);
d0 = at(d, 0); d1 = at(d, 1);
slope = (y1 - y0) ./ (x1 - x0);
if inverse
    dy = values - y0;
    a = (y1-y0).*(slope-d0) + dy.*(d1+d0-2*slope);
    b = (y1-y0).*d0 - dy.*(d1+d0-2*slope);
    c = -slope.*dy;
    % Use the stable quadratic root for the normalized position within a bin.
    xi = min(1, max(0, 2*c ./ (-b - sqrt(max(0, b.*b - 4*a.*c)))));
    out = x0 + xi.*(x1-x0);
else
    xi = min(1, max(0, (values-x0)./(x1-x0)));
    denominator = slope + (d1+d0-2*slope).*xi.*(1-xi);
    out = y0 + (y1-y0).*(slope.*xi.*xi+d0.*xi.*(1-xi))./denominator;
    if nargout>1
            logDerivative = 2*log(slope) + log(d1.*xi.*xi + ...
            2*slope.*xi.*(1-xi) + d0.*(1-xi).*(1-xi)) - 2*log(denominator);
    end
end
outside = values <= source(:, 1) | values >= source(:, end);
out(outside) = values(outside);
if nargout>1
    assert(~inverse,'tabularopt:WarpDerivative','Derivative is only available for forward warping.');
    logDerivative(outside) = 0;
end
end
