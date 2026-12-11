function [meanY, epistemicSD, aleatoricSD, details] = kumoPosterior(quantiles, functionShare, nu)
%KUMOPOSTERIOR Apply Kumo's quantile marginal and EpICL's t-copula split.
%   Quantiles are the 999 Kumo outputs in the target-standardized units used
%   by the shared EpICL trunk. FunctionShare and Nu come from EpICL's head.
%   Optional DETAILS exposes the t-copula conditional-mean quadrature nodes,
%   weights, and posterior degrees of freedom in standardized units.

quantiles = sort(double(quantiles),2);
assert(size(quantiles,2)==999 && all(isfinite(quantiles),'all'), ...
    'tabularopt:KumoQuantiles','Kumo must return 999 finite quantiles per query.');
functionShare = double(functionShare(:));
assert(numel(functionShare)==size(quantiles,1) && all(isfinite(functionShare)) && ...
    isnumeric(nu) && isscalar(nu) && isfinite(nu) && nu>2, ...
    'tabularopt:KumoPosterior','Invalid EpICL copula parameters.');
functionShare = min(1,max(0,functionShare));

count = size(quantiles,2);
levels = (1:count)/(count+1);
tailCount = min(20,floor(count/4));
leftSlope = regressionSlope(quantiles(:,1:tailCount),log(levels(1:tailCount)));
rightSlope = regressionSlope(quantiles(:,end-tailCount+1:end), ...
    log(1-levels(end-tailCount+1:end)));
leftSlope = min(100,max(0.01,abs(leftSlope)));
rightSlope = min(100,max(0.01,abs(rightSlope)));
leftLevel = levels(1);
rightLevel = levels(end);

meanY = leftLevel*(quantiles(:,1)-leftSlope) + ...
    sum(diff(levels).*(quantiles(:,1:end-1)+quantiles(:,2:end))/2,2) + ...
    (1-rightLevel)*(quantiles(:,end)+rightSlope);
secondMoment = leftLevel*(quantiles(:,1).^2-2*leftSlope.*quantiles(:,1)+2*leftSlope.^2) + ...
    sum(diff(levels).*(quantiles(:,1:end-1).^2 + ...
    quantiles(:,1:end-1).*quantiles(:,2:end) + quantiles(:,2:end).^2)/3,2) + ...
    (1-rightLevel)*(quantiles(:,end).^2 + ...
    2*rightSlope.*quantiles(:,end) + 2*rightSlope.^2);
variance = max(0,secondMoment-meanY.^2);

[z,weight] = normalQuadrature(20);
[scaleZ,scaleWeight] = normalQuadrature(8);
scaleWeight = scaleWeight(:);
scales = nu./chi2inv(normcdf(scaleZ),nu);
functionScores = reshape(z,1,[],1).*sqrt(functionShare) + ...
    reshape(z,1,1,[]).*reshape(sqrt(1-functionShare),[],1,1);
conditionalMeans = zeros(size(quantiles,1),numel(z),numel(scales));
aleatoricVariance = zeros(size(quantiles,1),1);
for k = 1:numel(scales)
    probabilities = tcdf(sqrt(scales(k))*functionScores,nu);
    values = quantileIcdf(quantiles,probabilities,leftSlope,rightSlope,levels);
    conditional = sum(values.*reshape(weight,1,1,[]),3);
    conditionalMeans(:,:,k) = conditional;
    conditionalNoise = sum((values-conditional).^2.*reshape(weight,1,1,[]),3);
    aleatoricVariance = aleatoricVariance + scaleWeight(k)* ...
        sum(conditionalNoise.*reshape(weight,1,[]),2);
end
rawNodes = reshape(conditionalMeans,size(quantiles,1),[]);
nodeWeights = reshape(weight(:)*scaleWeight(:)',1,[]);
nodeWeights = nodeWeights/sum(nodeWeights);
center = rawNodes*nodeWeights(:);
epistemicVariance = ((rawNodes-center).^2)*nodeWeights(:);
normalizer = variance./max(epistemicVariance+aleatoricVariance,realmin);
epistemicSD = sqrt(max(0,epistemicVariance.*normalizer));
aleatoricSD = sqrt(max(0,aleatoricVariance.*normalizer));
if nargout >= 4
    nodes = meanY + sqrt(max(0,normalizer)).*(rawNodes-center);
    details = struct('Nodes',nodes,'Weights',nodeWeights,'Nu',nu);
end
end

function slope = regressionSlope(values,levels)
centered = levels(:)-mean(levels);
slope = ((values-mean(values,2))*centered)/sum(centered.^2);
end

function values = quantileIcdf(quantiles,probabilities,leftSlope,rightSlope,levels)
%QUANTILEICDF Interpolate Kumo quantiles and extend the exponential tails.
rowCount = size(quantiles,1);
quantileCount = size(quantiles,2);
outputSize = size(probabilities);
probabilities = reshape(min(1-1e-6,max(1e-6,probabilities)),rowCount,[]);
row = repmat((1:rowCount)',1,size(probabilities,2));
index = min(quantileCount-1,max(1,floor(probabilities*(quantileCount+1))));
lower = quantiles(sub2ind(size(quantiles),row,index));
upper = quantiles(sub2ind(size(quantiles),row,index+1));
fraction = probabilities-index/(quantileCount+1);
middle = lower + fraction.*(upper-lower)*(quantileCount+1);
left = leftSlope.*log(probabilities) + ...
    quantiles(:,1)-leftSlope*log(levels(1));
right = -rightSlope.*log(1-probabilities) + ...
    quantiles(:,end)+rightSlope*log(1-levels(end));
values = middle;
isLeft = probabilities<levels(1);
isRight = probabilities>levels(end);
values(isLeft) = left(isLeft);
values(isRight) = right(isRight);
values = reshape(values,outputSize);
end

function [nodes,weights] = normalQuadrature(count)
%NORMALQUADRATURE Return unit-normal Gauss-Hermite nodes and weights.
persistent cachedNodes cachedWeights
if isempty(cachedNodes)
    cachedNodes = cell(1,20);
    cachedWeights = cell(1,20);
end
if isempty(cachedNodes{count})
    offDiagonal = sqrt(1:count-1);
    [vectors,eigenvalues] = eig(diag(offDiagonal,1)+diag(offDiagonal,-1));
    [nodes,order] = sort(diag(eigenvalues));
    weights = vectors(1,order).^2;
    weights = weights/sum(weights);
    cachedNodes{count} = nodes;
    cachedWeights{count} = weights;
end
nodes = cachedNodes{count};
weights = cachedWeights{count};
end
