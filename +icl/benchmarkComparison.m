function paired = benchmarkComparison(benchmark)
%BENCHMARKCOMPARISON Compare each method with BAYESOPT using matching seeds.
%   P = icl.benchmarkComparison(B) takes the per-run benchmark table and
%   returns paired mean and standard deviation of loss differences and
%   win/tie/loss counts. Negative differences favor the compared method.
methods = unique(benchmark.Method(benchmark.Method~="bayesopt"),'stable');
paired = table('Size',[numel(methods) 7], ...
    'VariableTypes',{'string','double','double','double','double','double','double'}, ...
    'VariableNames',{'Method','Pairs','MeanDifference','StdDifference','Wins','Ties','Losses'});
baseline = benchmark(benchmark.Method=="bayesopt",:);
assert(~isempty(baseline) && numel(unique(baseline.Seed))==height(baseline), ...
    'tabularopt:BenchmarkPairs','BAYESOPT must have exactly one result per seed.');
for k = 1:numel(methods)
    sample = benchmark(benchmark.Method==methods(k),:);
    % Pair by seed rather than relying on the order of benchmark rows.
    [matched,index] = ismember(sample.Seed,baseline.Seed);
    assert(all(matched) && height(sample)==height(baseline) && ...
        numel(unique(sample.Seed))==height(sample), ...
        'tabularopt:BenchmarkPairs','Every method must have one result per seed.');
    delta = sample.BestCVLoss-baseline.BestCVLoss(index);
    tolerance = 1e-12;
    paired(k,:) = table(methods(k),numel(delta),mean(delta),std(delta), ...
        sum(delta < -tolerance),sum(abs(delta)<=tolerance),sum(delta > tolerance));
end
end
