function [benchmark,summary,paired,history] = benchmark_tabularopt(varargin)
%BENCHMARK_TABULAROPT Compare real EpICL CPU/GPU, BAYESOPT and random search.
%   [B,S,P,H] = BENCHMARK_TABULAROPT runs a fixed five-fold radar classification
%   experiment. All methods receive the same four initial evaluations and
%   total evaluation budget. Lower classification error is better.
%
%   Name/value options:
%       Problem - 'radar' (default), 'hartmann6', 'noisy-constrained', or
%           'conditional-mixed'. The latter two compare baseline and refined
%           pools with BAYESOPT and report feasibility and proposal overhead.
%           Hartmann-6 is the standard
%           noise-free function on [0,1]^6, with eight shared initial points.
%           Also supports Olympus 'branin', 'rastrigin', 'rosenbrock',
%           'ackley', 'levy', 'zakharov', 'styblinski-tang', and 'schwefel'.
%           These use [0,1]^D and max(4,D+2) shared initial points.
%           Radar uses four shared initial points. Lower objectives are better.
%       Dimension - Olympus input dimension, default 2; Branin requires 2.
%       ObjectiveFcn - Required for Hartmann-6 and Olympus problems. Function
%           handle accepting a numeric row on the unit cube and returning a
%           scalar objective to minimize. See example_hartmann6/example_olympus.
%       Seeds - Distinct positive integer proposal seeds. Default: 1:10.
%       Budget - Total objective count, including initial points. Default:
%           24 for radar, 60 for Hartmann-6 and Olympus; at least the
%           initial-point count.
%       NumCandidates - Integer >= 2 for TABULAROPT search. Default: 64.
%       Devices - Cell of 'cpu', 'gpu' or 'auto'. Default: {'auto'}.
%           'gpu' requires working CUDA; auto explicitly reports actual mode.
%       Variants - Cell/string array selected from 'small', 'large',
%           'latent-small', 'latent-large', 'kumo-small'. Default:
%           {'small','large','kumo-small'}.
%       IncludeStudentT - Also benchmark the MATLAB Student-t surrogate on CPU.
%           Default: false. Uses the same initial observations, budget and
%           acquisition search settings as the EpICL runs.
%       ModelSize, Latent - Legacy single-variant selectors; cannot be
%           combined with Variants. ModelSize defaults to 'large' and Latent
%           to false when either selector is supplied.
%   Outputs:
%       B - Table with seed, method, actual device, best CV error fraction,
%           timed wall seconds, objective-only seconds and evaluation count.
%       S - Per-method/device mean and standard deviation across seeds.
%       P - Paired comparisons with BAYESOPT: mean loss difference, standard
%           deviation and wins/ties/losses. Negative difference favors method.
%       H - One row per method, seed and evaluation with best-so-far loss.
%           Hartmann and Olympus tables use BestObjective rather than BestCVLoss and
%           summary columns mean/std_BestObjective. P has the same schema.
%           The constrained/conditional cases use BestObservedFeasible and
%           report NoiseFreeAtBest (noisy case only), FirstFeasibleSeconds,
%           ProposalOverheadSeconds, and paired comparisons against BAYESOPT
%           and, for refinement, against the matching baseline. No observed
%           feasible point is represented by NaN and omitted from pairs.
%           FirstFeasibleSeconds is zero if a shared initial point is feasible.
%   Warm-up and shared initial evaluation times are excluded for every method.
%   Random proposal generation is outside its timer. Hartmann is cheap:
%   optimizer overhead dominates wall time, not objective evaluation cost.
%   Radar's data and five folds are fixed, and its evaluations are deterministic.
%   Cross-validation is used for tuning, not an unbiased test accuracy claim.
%   Repeated seeds characterize search randomness on one fixed dataset and
%   fold split, not generalization to other datasets.
%   Requires ionosphere data, Statistics Toolbox and the ONNX/MEX setup.

p = inputParser;
addParameter(p,'Problem','radar',@(x) ischar(x) || (isstring(x) && isscalar(x)));
addParameter(p,'ObjectiveFcn',[],@(x) isempty(x) || isa(x,'function_handle'));
addParameter(p,'Dimension',2,@(x) isnumeric(x) && isreal(x) && isscalar(x) && ...
    isfinite(x) && x>=2 && x==fix(x));
addParameter(p,'Seeds',1:10,@(x) isnumeric(x) && isreal(x) && isvector(x) && ...
    ~isempty(x) && all(isfinite(x) & x>=1 & x==fix(x)) && numel(unique(x))==numel(x));
addParameter(p,'Budget',24,@(x) isnumeric(x) && isreal(x) && isscalar(x) && ...
    isfinite(x) && x>=4 && x==fix(x));
addParameter(p,'NumCandidates',64,@(x) isnumeric(x) && isreal(x) && isscalar(x) && ...
    isfinite(x) && x>=2 && x==fix(x));
addParameter(p,'Devices',{'auto'},@(x) (iscellstr(x) || isstring(x)) && ...
    ~isempty(x) && all(ismember(x,{'cpu','gpu','auto'})) && numel(unique(x))==numel(x));
addParameter(p,'Variants',{'small','large','kumo-small'}, ...
    @(x) (iscellstr(x) || isstring(x)) && ~isempty(x) && ...
    all(ismember(x,{'small','large','latent-small','latent-large','kumo-small'})) && ...
    numel(unique(x))==numel(x));
addParameter(p,'IncludeStudentT',false,@(x) islogical(x) && isscalar(x));
addParameter(p,'ModelSize','large',@(x) ischar(x) || (isstring(x) && isscalar(x)));
addParameter(p,'Latent',false,@(x) islogical(x) && isscalar(x));
parse(p,varargin{:});
options = p.Results;
olympusProblems = {'branin','rastrigin','rosenbrock','ackley','levy', ...
    'zakharov','styblinski-tang','schwefel'};
options.Problem = validatestring(options.Problem, ...
    [{'radar','hartmann6','noisy-constrained','conditional-mixed'},olympusProblems]);
isOlympus = ismember(options.Problem,olympusProblems);
assert(isOlympus || ismember('Dimension',p.UsingDefaults), ...
    'tabularopt:BenchmarkDimension','Dimension is supported only for Olympus problems.');
assert(~strcmp(options.Problem,'branin') || options.Dimension==2, ...
    'tabularopt:BenchmarkDimension','Branin requires Dimension equal to 2.');
isHartmann = strcmp(options.Problem,'hartmann6');
isSynthetic = isHartmann || isOlympus;
assert(isSynthetic || isempty(options.ObjectiveFcn),'tabularopt:BenchmarkObjective', ...
    'ObjectiveFcn is supported only for Hartmann-6 and Olympus problems.');
if ismember(options.Problem,{'noisy-constrained','conditional-mixed'})
    assert(~options.IncludeStudentT,'tabularopt:BenchmarkStudentT', ...
        'IncludeStudentT is not supported for constrained or conditional benchmarks.');
    [benchmark,summary,paired,history] = icl.benchmarkMilestones(options,p.UsingDefaults);
    return
end
numInitial = 4;
if isHartmann
    numInitial = 8;
elseif isOlympus
    numInitial = max(4,options.Dimension+2);
end
if isSynthetic
    if ismember('Budget',p.UsingDefaults)
        options.Budget = 60;
    end
end
assert(options.Budget>=numInitial,'tabularopt:BenchmarkBudget', ...
    'Budget must include all %d shared initial observations.',numInitial);
assert(~isSynthetic || ~isempty(options.ObjectiveFcn),'tabularopt:BenchmarkObjective', ...
    'Provide ObjectiveFcn for %s; see example_hartmann6 and example_olympus.',options.Problem);
single = ~ismember('ModelSize',p.UsingDefaults) || ~ismember('Latent',p.UsingDefaults);
assert(~single || ismember('Variants',p.UsingDefaults),'tabularopt:BenchmarkVariants', ...
    'Variants cannot be combined with ModelSize or Latent.');
if single
    modelOptions = icl.options('ModelSize',options.ModelSize,'Latent',options.Latent);
    variant = modelOptions.ModelSize;
    if modelOptions.Latent
        variant = ['latent-' variant];
    end
    options.Variants = {variant};
else
    options.Variants = cellstr(options.Variants);
end
options.Devices = cellstr(options.Devices);
originalRng = rng;
restore = onCleanup(@() rng(originalRng));
if isSynthetic
    objectiveFunction = options.ObjectiveFcn;
    objective = @(point) objectiveFunction(table2array(point));
    dimension = options.Dimension;
    if isHartmann
        dimension = 6;
    end
    vars = arrayfun(@(k) optimizableVariable(sprintf('x%d',k),[0 1]),1:dimension);
else
    data = load('ionosphere');
    rng(2026);
    partition = cvpartition(data.Y,'KFold',5);
    objective = @(point) svmValidationLoss(point,data.X,data.Y,partition);
    vars = [optimizableVariable('BoxConstraint',[1e-3 1e3],'Transform','log'), ...
        optimizableVariable('KernelScale',[1e-3 1e3],'Transform','log')];
end
numberOfMethods = numel(options.Variants)*numel(options.Devices)+ ...
    double(options.IncludeStudentT)+2;
benchmark = table('Size',[numel(options.Seeds)*numberOfMethods 7], ...
    'VariableTypes',{'double','string','string','double','double','double','double'}, ...
    'VariableNames',{'Seed','Method','Device','BestCVLoss','WallSeconds', ...
    'ObjectiveSeconds','Evaluations'});
row = 0;
history = table('Size',[height(benchmark)*options.Budget 5], ...
    'VariableTypes',{'double','string','string','double','double'}, ...
    'VariableNames',{'Seed','Method','Device','Evaluation','BestCVLoss'});
for seed = options.Seeds(:)'
    stream = RandStream('mt19937ar','Seed',seed);
    initial = randomPoints(stream,numInitial,vars,isSynthetic);
    labels = zeros(numInitial,1);
    for k = 1:numInitial
        labels(k) = objective(initial(k,:));
    end
    shared = {'InitialX',initial,'InitialObjective',labels, ...
        'MaxObjectiveEvaluations',options.Budget,'IsObjectiveDeterministic',true, ...
        'AcquisitionFunctionName','expected-improvement','Verbose',0,'PlotFcn',[]};
    for variantIndex = 1:numel(options.Variants)
        variant = options.Variants{variantIndex};
        isKumo = strcmp(variant,'kumo-small');
        isLatent = startsWith(variant,'latent-');
        if isKumo
            modelSize = 'small';
            surrogateModel = 'kumo-epi';
        else
            modelSize = erase(variant,'latent-');
            surrogateModel = 'epicl';
        end
        modelOptions = icl.options('ModelSize',modelSize,'Latent',isLatent, ...
            'SurrogateModel',surrogateModel);
        model = icl.modelFile(modelOptions);
        for index = 1:numel(options.Devices)
            requested = options.Devices{index};
            context = icl.Domain.encode(vars,initial);
            [~,~,~,actual] = icl.predict(context,labels,context,model,requested);
            warm = shared;
            warm{6} = numInitial;
            tabularopt(objective,vars,warm{:},'ExecutionEnvironment',requested, ...
                'RandomSeed',seed,'NumCandidates',options.NumCandidates, ...
                'ModelSize',modelSize,'Latent',isLatent,'SurrogateModel',surrogateModel, ...
                'FallbackModel','none');
            timer = tic;
            result = tabularopt(objective,vars,shared{:},'ExecutionEnvironment',requested, ...
                'RandomSeed',seed,'NumCandidates',options.NumCandidates, ...
                'ModelSize',modelSize,'Latent',isLatent,'SurrogateModel',surrogateModel, ...
                'FallbackModel','none');
            seconds = toc(timer);
            row = row+1;
            if isKumo
                method = "Kumo-Epi small ("+string(requested)+")";
            else
                method = "EpICL "+string(variant)+" ("+string(requested)+")";
            end
            benchmark(row,:) = table(seed,method,string(actual),result.MinObjective,seconds, ...
                sum(result.ObjectiveEvaluationTimeTrace,'omitnan'),result.NumObjectiveEvaluations);
            history = recordHistory(history,row,options.Budget,seed,method,actual, ...
                result.ObjectiveMinimumTrace);
        end
    end
    if options.IncludeStudentT
        warm = shared;
        warm{6} = numInitial;
        tabularopt(objective,vars,warm{:},'SurrogateModel','student-t', ...
            'FallbackModel','none','RandomSeed',seed, ...
            'NumCandidates',options.NumCandidates);
        timer = tic;
        result = tabularopt(objective,vars,shared{:},'SurrogateModel','student-t', ...
            'FallbackModel','none','RandomSeed',seed, ...
            'NumCandidates',options.NumCandidates);
        seconds = toc(timer);
        row = row+1;
        method = "tabularopt (Student-t, CPU)";
        benchmark(row,:) = table(seed,method,"cpu",result.MinObjective,seconds, ...
            sum(result.ObjectiveEvaluationTimeTrace,'omitnan'), ...
            result.NumObjectiveEvaluations);
        history = recordHistory(history,row,options.Budget,seed,method,"cpu", ...
            result.ObjectiveMinimumTrace);
    end
    % Warm GP setup using only the already known observations, never extra data.
    icl.withInstalledBayesopt(@(optimizer) runGP(optimizer,objective,vars, ...
        initial,labels,numInitial,seed));
    timer = tic;
    gp = icl.withInstalledBayesopt(@(optimizer) runGP(optimizer,objective,vars, ...
        initial,labels,options.Budget,seed));
    row = row+1;
    benchmark(row,:) = table(seed,"bayesopt","cpu",gp.Min,toc(timer), ...
        gp.ObjectiveSeconds,gp.Count);
    history = recordHistory(history,row,options.Budget,seed,"bayesopt","cpu",gp.BestTrace);
    random = randomPoints(stream,options.Budget-numInitial,vars,isSynthetic);
    randomLoss = labels;
    timer = tic;
    for k = 1:height(random)
        randomLoss(end+1,1) = objective(random(k,:)); %#ok<AGROW>
    end
    seconds = toc(timer);
    row = row+1;
    benchmark(row,:) = table(seed,"Random search","cpu",min(randomLoss),seconds, ...
        seconds,options.Budget);
    history = recordHistory(history,row,options.Budget,seed,"Random search","cpu",cummin(randomLoss));
end
assert(all(benchmark.Evaluations==options.Budget),'tabularopt:BenchmarkBudget', ...
    'Every method must use the same total evaluation budget.');
summary = groupsummary(benchmark,{'Method','Device'},{'mean','std'}, ...
    {'BestCVLoss','WallSeconds'});
paired = icl.benchmarkComparison(benchmark);
if isSynthetic
    benchmark = renamevars(benchmark,'BestCVLoss','BestObjective');
    history = renamevars(history,'BestCVLoss','BestObjective');
    summary = renamevars(summary,{'mean_BestCVLoss','std_BestCVLoss'}, ...
        {'mean_BestObjective','std_BestObjective'});
end
end

function points = randomPoints(stream,count,vars,isSynthetic)
%RANDOMPOINTS Generate uniform synthetic or log-uniform radar settings.
%   Uses the isolated stream for both shared starts and random search.
values = rand(stream,count,numel(vars));
if ~isSynthetic
    values = exp(log(1e-3)+values*log(1e6));
end
points = array2table(values,'VariableNames',{vars.Name});
end

function history = recordHistory(history,row,budget,seed,method,device,trace)
%RECORDHISTORY Store a complete best-so-far trajectory for one benchmark run.
assert(numel(trace)==budget && all(isfinite(trace)), ...
    'tabularopt:BenchmarkTrace','A benchmark run returned an invalid trace.');
rows = (row-1)*budget+(1:budget);
history(rows,:) = table(repmat(seed,budget,1),repmat(string(method),budget,1), ...
    repmat(string(device),budget,1),(1:budget)',trace(:));
end

function loss = svmValidationLoss(point,x,y,partition)
%SVMVALIDATIONLOSS Return validation error for one radar-classifier setting.
%   POINT is a one-row BoxConstraint/KernelScale table; X,Y are radar features
%   and labels. PARTITION defines the same five train/validation folds for
%   every evaluation. LOSS is the fraction of held-out rows misclassified.
model = fitcsvm(x,y,'KernelFunction','gaussian','Standardize',true, ...
    'BoxConstraint',point.BoxConstraint,'KernelScale',point.KernelScale);
validated = crossval(model,'CVPartition',partition);
loss = kfoldLoss(validated);
end

function s = runGP(optimizer,objective,vars,initial,labels,budget,seed)
%RUNGP Extract comparable numeric statistics inside installed-class resolution.
%   S contains minimum CV loss, objective-only seconds and total count.
rng(seed);
r = optimizer(objective,vars,'InitialX',initial,'InitialObjective',labels, ...
    'MaxObjectiveEvaluations',budget,'IsObjectiveDeterministic',true, ...
    'AcquisitionFunctionName','expected-improvement','Verbose',0,'PlotFcn',[]);
% Supplied initial labels have unknown (NaN) timings in BAYESOPT. Only the
% additional, actually timed evaluations belong to this benchmark's timer.
times = r.ObjectiveEvaluationTimeTrace(height(initial)+1:end);
assert(all(isfinite(times) & times>=0),'tabularopt:BenchmarkTiming', ...
    'Measured objective durations must be finite and nonnegative.');
s = struct('Min',r.MinObjective,'ObjectiveSeconds',sum(times), ...
    'Count',r.NumObjectiveEvaluations,'BestTrace',cummin(r.ObjectiveTrace));
end
