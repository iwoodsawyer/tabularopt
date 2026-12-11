function [benchmark,summary,paired,history] = benchmarkMilestones(options,defaults)
%BENCHMARKMILESTONES Compare baseline and refined pools on paired problems.
singleVariant = ~ismember('ModelSize',defaults) || ~ismember('Latent',defaults);
assert(~singleVariant || ismember('Variants',defaults),'tabularopt:BenchmarkVariants', ...
    'Variants cannot be combined with ModelSize or Latent.');
if singleVariant
    modelOptions = icl.options('ModelSize',options.ModelSize,'Latent',options.Latent);
    variant = modelOptions.ModelSize;
    if modelOptions.Latent
        variant = ['latent-' variant];
    end
    variants = {variant};
else
    variants = cellstr(options.Variants);
end
devices = cellstr(options.Devices);
noisy = strcmp(options.Problem,'noisy-constrained');
if noisy
    vars = [optimizableVariable('x',[0 1]),optimizableVariable('y',[0 1])];
    conditional = [];
    xConstraint = [];
else
    vars = [optimizableVariable('kind',{'rate','count'},'Type','categorical'), ...
        optimizableVariable('rate',[0.01 1],'Transform','log'), ...
        optimizableVariable('count',[1 8],'Type','integer')];
    conditional = @conditionalPoint;
    xConstraint = @mixedFeasible;
end
numInitial = 4;
count = numel(options.Seeds)*(2*numel(variants)*numel(devices)+1);
benchmark = table('Size',[count 9], ...
    'VariableTypes',{'double','string','string','double','double','double','double','double','double'}, ...
    'VariableNames',{'Seed','Method','Device','BestObservedFeasible','NoiseFreeAtBest', ...
    'FirstFeasibleSeconds','ProposalOverheadSeconds','WallSeconds','Evaluations'});
history = table('Size',[count*options.Budget 5], ...
    'VariableTypes',{'double','string','string','double','double'}, ...
    'VariableNames',{'Seed','Method','Device','Evaluation','BestObservedFeasible'});
originalRng = rng;
restore = onCleanup(@() rng(originalRng));
row = 0;
firstMeasurement = NaN;
timer = [];
noise = [];
fun = @measuredObjective;
for seed = options.Seeds(:)'
    stream = RandStream('mt19937ar','Seed',seed);
    sampleOptions = icl.options('NumCandidates',max(16,options.NumCandidates), ...
        'ConditionalVariableFcn',conditional,'XConstraintFcn',xConstraint);
    empty = icl.Domain.decode(vars,zeros(0,numel(vars)));
    initial = icl.sampleCandidates(vars,sampleOptions,stream,empty,empty);
    assert(height(initial)>=numInitial,'tabularopt:BenchmarkInitial', ...
        'Could not generate enough distinct initial benchmark points.');
    initial = initial(1:numInitial,:);
    noise = RandStream('mt19937ar','Seed',seed+10000);
    labels = zeros(numInitial,1);
    constraints = zeros(numInitial,double(noisy));
    for k = 1:numInitial
        [labels(k),c] = objective(initial(k,:),noisy,noise);
        if noisy
            constraints(k) = c;
        end
    end
    initiallyFeasible = any(isfinite(labels) & all(isfinite(constraints) & constraints<=0,2));
    shared = {'InitialX',initial,'InitialObjective',labels, ...
        'MaxObjectiveEvaluations',options.Budget,'IsObjectiveDeterministic',~noisy, ...
        'AcquisitionFunctionName','expected-improvement','Verbose',0,'PlotFcn',[]};
    if noisy
        shared = [shared {'NumCoupledConstraints',1,'InitialConstraintViolations',constraints}];
    else
        shared = [shared {'ConditionalVariableFcn',conditional,'XConstraintFcn',xConstraint}];
    end
    for v = 1:numel(variants)
        name = variants{v};
        isKumo = strcmp(name,'kumo-small');
        latent = startsWith(name,'latent-');
        if isKumo
            modelSize = 'small';
            surrogateModel = 'kumo-epi';
        else
            modelSize = erase(name,'latent-');
            surrogateModel = 'epicl';
        end
        model = icl.modelFile(icl.options('ModelSize',modelSize,'Latent',latent, ...
            'SurrogateModel',surrogateModel));
        context = icl.Domain.encode(vars,initial,~isempty(conditional));
        for d = 1:numel(devices)
            requested = devices{d};
            [~,~,~,actual] = icl.predict(context,labels,context,model,requested);
            for refine = [false true]
                noise = RandStream('mt19937ar','Seed',seed+10000);
                if noisy
                    randn(noise,numInitial,1);
                end
                firstMeasurement = NaN;
                if initiallyFeasible
                    firstMeasurement = 0;
                end
                warm = shared;
                warm{6} = numInitial;
                tabularopt(fun,vars,warm{:},'ExecutionEnvironment',requested, ...
                    'RandomSeed',seed,'NumCandidates',options.NumCandidates, ...
                    'ModelSize',modelSize,'Latent',latent,'SurrogateModel',surrogateModel, ...
                    'FallbackModel','none', ...
                    'RefineAcquisition',refine);
                timer = tic;
                result = tabularopt(fun,vars,shared{:},'ExecutionEnvironment',requested, ...
                    'RandomSeed',seed,'NumCandidates',options.NumCandidates, ...
                    'ModelSize',modelSize,'Latent',latent,'SurrogateModel',surrogateModel, ...
                    'FallbackModel','none', ...
                    'RefineAcquisition',refine);
                wall = toc(timer);
                if refine
                    mode = "refined";
                else
                    mode = "baseline";
                end
                if isKumo
                    method = "Kumo-Epi small "+mode+" ("+string(requested)+")";
                else
                    method = "EpICL "+string(name)+" "+mode+" ("+string(requested)+")";
                end
                row = row+1;
                [benchmark,history] = record(benchmark,history,row,seed,method,actual, ...
                    result.XTrace,result.ObjectiveTrace,result.ConstraintsTrace, ...
                    result.ObjectiveEvaluationTimeTrace,firstMeasurement, ...
                    wall,options.Budget,noisy);
            end
        end
    end
    noise = RandStream('mt19937ar','Seed',seed+10000);
    if noisy
        randn(noise,numInitial,1);
    end
    gpOptions = shared;
    if ~noisy
        gpInitial = initial;
        for j = 1:numel(vars)
            if ~strcmp(vars(j).Type,'categorical')
                column = gpInitial.(vars(j).Name);
                column(isnan(column)) = vars(j).Range(1);
                gpInitial.(vars(j).Name) = column;
            end
        end
        gpOptions{2} = gpInitial;
    end
    warmOptions = gpOptions;
    budgetOption = find(strcmp(warmOptions(1:2:end),'MaxObjectiveEvaluations'));
    warmOptions{2*budgetOption} = numInitial;
    rng(seed);
    icl.withInstalledBayesopt(@(optimizer) runInstalled(optimizer,fun,vars,warmOptions));
    rng(seed);
    firstMeasurement = NaN;
    if initiallyFeasible
        firstMeasurement = 0;
    end
    timer = tic;
    gp = icl.withInstalledBayesopt(@(optimizer) runInstalled(optimizer,fun,vars,gpOptions));
    wall = toc(timer);
    row = row+1;
    [benchmark,history] = record(benchmark,history,row,seed,"bayesopt","cpu", ...
        gp.X,gp.Y,gp.C,gp.ObjectiveTimes,firstMeasurement,wall,options.Budget,noisy);
end
assert(all(benchmark.Evaluations==options.Budget),'tabularopt:BenchmarkBudget', ...
    'Every method must use the same total evaluation budget.');
summary = groupsummary(benchmark,{'Method','Device'},{'mean','std'}, ...
    {'BestObservedFeasible','NoiseFreeAtBest','FirstFeasibleSeconds', ...
    'ProposalOverheadSeconds','WallSeconds'});
paired = compare(benchmark);

    function [value,c] = measuredObjective(point)
        [value,c] = objective(point,noisy,noise);
        if isnan(firstMeasurement) && isfinite(value) && all(isfinite(c) & c<=0)
            firstMeasurement = toc(timer);
        end
    end
end

function [value,c] = objective(point,noisy,noise)
if noisy
    value = trueValue(point)+0.05*randn(noise);
    c = 1.5-point.x-point.y+0.1*sin(6*point.x);
else
    value = trueValue(point);
    c = [];
end
end

function value = trueValue(point)
if ismember('x',point.Properties.VariableNames)
    value = (point.x-0.7).^2+(point.y-0.3).^2;
elseif point.kind=='rate'
    value = (log(point.rate)-log(0.2)).^2+0.1;
else
    value = ((point.count-4)/4).^2;
end
end

function point = conditionalPoint(point)
point.count(point.kind=='rate') = NaN;
point.rate(point.kind=='count') = NaN;
end

function valid = mixedFeasible(point)
valid = (point.kind=='rate' & point.rate>=0.05) | ...
    (point.kind=='count' & point.count<=6);
end

function output = runInstalled(optimizer,fun,vars,shared)
r = optimizer(fun,vars,shared{:});
output = struct('X',r.XTrace,'Y',r.ObjectiveTrace,'C',r.ConstraintsTrace, ...
    'ObjectiveTimes',r.ObjectiveEvaluationTimeTrace);
end

function [benchmark,history] = record(benchmark,history,row,seed,method,device, ...
    x,y,c,objectiveTimes,first,wall,budget,noisy)
assert(height(x)==budget && numel(y)==budget,'tabularopt:BenchmarkBudget', ...
    'Every method must complete the requested evaluation budget.');
feasible = isfinite(y);
if noisy
    feasible = feasible & all(isfinite(c) & c<=0,2);
end
indices = find(feasible);
assert(isempty(indices)==isnan(first),'tabularopt:BenchmarkTiming', ...
    'First-feasible timing does not match the observed trace.');
best = NaN; truth = NaN;
trace = nan(budget,1);
if ~isempty(indices)
    [best,index] = min(y(indices));
    if noisy
        truth = trueValue(x(indices(index),:));
    end
    for k = indices(1):budget
        trace(k) = min(y(feasible & (1:budget)'<=k));
    end
end
objectiveSeconds = sum(objectiveTimes,'omitnan');
overhead = max(0,wall-objectiveSeconds);
benchmark(row,:) = table(seed,string(method),string(device),best,truth,first, ...
    overhead,wall,height(x));
rows = (row-1)*budget+(1:budget);
history(rows,:) = table(repmat(seed,budget,1),repmat(string(method),budget,1), ...
    repmat(string(device),budget,1),(1:budget)',trace);
end

function paired = compare(benchmark)
methods = unique(benchmark.Method(benchmark.Method~="bayesopt"),'stable');
extra = sum(contains(methods," refined "));
paired = table('Size',[numel(methods)+extra 8], ...
    'VariableTypes',{'string','string','double','double','double','double','double','double'}, ...
    'VariableNames',{'Method','Comparator','Pairs','MeanDifference','StdDifference','Wins','Ties','Losses'});
row = 0;
for k = 1:numel(methods)
    sample = benchmark(benchmark.Method==methods(k),:);
    comparators = "bayesopt";
    if contains(methods(k)," refined ")
        comparators(end+1) = replace(methods(k)," refined "," baseline ");
    end
    for comparator = comparators
        baseline = benchmark(benchmark.Method==comparator,:);
        [matched,index] = ismember(sample.Seed,baseline.Seed);
        assert(all(matched) && height(sample)==height(baseline), ...
            'tabularopt:BenchmarkPairs','Every method must have one result per seed.');
        delta = sample.BestObservedFeasible-baseline.BestObservedFeasible(index);
        delta = delta(isfinite(delta));
        row = row+1;
        paired(row,:) = table(methods(k),comparator,numel(delta),mean(delta),std(delta), ...
            sum(delta < -1e-12),sum(abs(delta)<=1e-12),sum(delta > 1e-12));
    end
end
end
