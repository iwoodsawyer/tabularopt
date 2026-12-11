function options = options(varargin)
%OPTIONS Parse and validate the explicitly supported TABULAROPT name/value API.
%   OPTIONS = icl.options(...) rejects unknown names and unsupported
%   parallel or conditional-variable behavior.
%   Inputs are TABULAROPT name/value pairs. Names are case-insensitive, but
%   option-name prefixes are not accepted. Each value is checked for type,
%   shape and range; inconsistent initial data raises an explicit error.
%   OPTIONS is a scalar struct containing every supported option, including
%   defaults. Acquisition names are normalized and ModelFile is a char path.
%   See TABULAROPT for complete option descriptions, defaults and examples.

positiveInteger = @(v) isnumeric(v) && isscalar(v) && isreal(v) && ...
    isfinite(v) && v >= 1 && v == fix(v);
nonnegative = @(v) isnumeric(v) && isscalar(v) && isreal(v) && ...
    isfinite(v) && v >= 0;
logicalScalar = @(v) islogical(v) && isscalar(v);
text = @(v) (ischar(v) && isrow(v)) || (isstring(v) && isscalar(v));
callback = @(v) isempty(v) || isa(v,'function_handle') || ...
    (iscell(v) && all(cellfun(@(f) isa(f,'function_handle'),v(:)))) || ...
    (ischar(v) && strcmp(v,'all')) || (isstring(v) && isscalar(v)&&strcmp(v,'all'));
p = inputParser;
p.FunctionName = 'tabularopt';
p.PartialMatching = false;
addParameter(p,'MaxObjectiveEvaluations',30,positiveInteger);
addParameter(p,'MaxTime',Inf,@(v) isnumeric(v) && isscalar(v) && isreal(v) && (isinf(v)||v>=0));
addParameter(p,'NumSeedPoints',4,positiveInteger);
addParameter(p,'IsObjectiveDeterministic',false,logicalScalar);
addParameter(p,'AcquisitionFunctionName','expected-improvement-per-second-plus',text);
addParameter(p,'ExplorationRatio',0.5,nonnegative);
addParameter(p,'InitialX',[],@(v) isempty(v) || istable(v));
addParameter(p,'InitialObjective',[],@(v) isempty(v) || ...
    (isnumeric(v) && isreal(v) && iscolumn(v)));
addParameter(p,'InitialConstraintViolations',[],@(v) isempty(v) || ...
    (isnumeric(v) && isreal(v) && ismatrix(v)));
addParameter(p,'InitialErrorValues',[],@(v) isempty(v) || ...
    (isnumeric(v) && isreal(v) && iscolumn(v)));
addParameter(p,'InitialUserData',[],@(v) isempty(v) || (iscell(v) && isvector(v)));
addParameter(p,'InitialObjectiveEvaluationTimes',[],@(v) isempty(v) || ...
    (isnumeric(v) && isreal(v) && iscolumn(v)));
addParameter(p,'InitialIterationTimes',[],@(v) isempty(v) || ...
    (isnumeric(v) && isreal(v) && iscolumn(v)));
addParameter(p,'XConstraintFcn',[],@(v) isempty(v) || isa(v,'function_handle'));
addParameter(p,'OutputFcn',[],callback);
addParameter(p,'PlotFcn',[],callback);
addParameter(p,'SaveFileName','',@(v) isempty(v)||text(v));
addParameter(p,'SaveVariableName','result',text);
addParameter(p,'Verbose',1,@(v) isnumeric(v) && isscalar(v) && ismember(v,[0 1 2]));
addParameter(p,'UseParallel',false,logicalScalar);
addParameter(p,'ParallelMethod','clipped-model-prediction',text);
addParameter(p,'MinWorkerUtilization',[],@(v) isempty(v) || (isnumeric(v) && ...
    isreal(v) && isscalar(v) && isfinite(v) && v>0 && (v<1 || v==fix(v))));
addParameter(p,'NumCoupledConstraints',0,nonnegative);
addParameter(p,'AreCoupledConstraintsDeterministic',true,@(v) islogical(v) && isvector(v));
addParameter(p,'CoupledConstraintTolerances',[],@(v) isempty(v) || ...
    (isnumeric(v) && isreal(v) && isvector(v) && all(v>=0) && all(v<=1)));
addParameter(p,'MinConstraintProbability',[],@(v) isempty(v) || ...
    (nonnegative(v) && v<=1 && v>0));
addParameter(p,'Alpha',0.01,@(v) isnumeric(v) && isscalar(v) && isreal(v) && v>0 && v<1);
addParameter(p,'ConditionalVariableFcn',[],@(v) isempty(v) || isa(v,'function_handle'));
addParameter(p,'NumCandidates',128,@(v) positiveInteger(v) && v>=2);
addParameter(p,'RefineAcquisition',false,logicalScalar);
addParameter(p,'RandomSeed',0,@(v) nonnegative(v) && v==fix(v) && v<=2^32-1);
addParameter(p,'ModelSize','large',text);
addParameter(p,'Latent',false,logicalScalar);
addParameter(p,'ModelFile','',@(v) isempty(v) || text(v));
addParameter(p,'ExecutionEnvironment','auto',text);
addParameter(p,'SurrogateFcn',[],@(v) isempty(v) || isa(v,'function_handle'));
addParameter(p,'SurrogateModel','epicl',text);
addParameter(p,'FallbackModel','student-t',text);
parse(p,varargin{:});
options = p.Results;
options.ParallelMethod = validatestring(options.ParallelMethod, ...
    {'clipped-model-prediction','model-prediction','max-observed','min-observed'});
assert(options.NumCoupledConstraints==fix(options.NumCoupledConstraints), ...
    'tabularopt:ConstraintOptions','NumCoupledConstraints must be an integer.');
flags = options.AreCoupledConstraintsDeterministic;
assert(isscalar(flags) || numel(flags)==options.NumCoupledConstraints, ...
    'tabularopt:ConstraintOptions','Constraint deterministic flags must be scalar or one per constraint.');
if isempty(options.CoupledConstraintTolerances)
    options.CoupledConstraintTolerances = 0.01*ones(1,options.NumCoupledConstraints);
elseif isscalar(options.CoupledConstraintTolerances) && options.NumCoupledConstraints>1
    options.CoupledConstraintTolerances = repmat(options.CoupledConstraintTolerances, ...
        1,options.NumCoupledConstraints);
else
    assert(numel(options.CoupledConstraintTolerances)==options.NumCoupledConstraints, ...
        'tabularopt:ConstraintOptions','CoupledConstraintTolerances must contain one value per constraint.');
end
options.SurrogateModel = validatestring(options.SurrogateModel, ...
    {'epicl','kumo-epi','student-t'});
options.FallbackModel = validatestring(options.FallbackModel,{'none','student-t'});
options.ExecutionEnvironment = validatestring(options.ExecutionEnvironment,{'cpu','gpu','auto'});
options.ModelSize = validatestring(options.ModelSize,{'small','large'});
if strcmp(options.SurrogateModel,'kumo-epi')
    if ismember('ModelSize',p.UsingDefaults)
        options.ModelSize = 'small';
    end
    assert(strcmp(options.ModelSize,'small') && ~options.Latent, ...
        'tabularopt:KumoModelOptions', ...
        'Kumo-Epi currently supports ModelSize=''small'' and Latent=false only.');
end
options.AcquisitionFunctionName = validatestring(options.AcquisitionFunctionName, ...
    {'expected-improvement','expected-improvement-plus', ...
    'expected-improvement-per-second','expected-improvement-per-second-plus', ...
    'lower-confidence-bound','probability-of-improvement'});
options.ModelFile = char(options.ModelFile);
assert(isempty(options.InitialObjective) || ...
    (~isempty(options.InitialX) && numel(options.InitialObjective)==height(options.InitialX)), ...
    'tabularopt:InitialData', 'InitialObjective must match the rows of InitialX.');
assert(isempty(options.InitialX) || height(options.InitialX)<=options.MaxObjectiveEvaluations, ...
    'tabularopt:InitialData', 'InitialX cannot exceed MaxObjectiveEvaluations.');
assert(isempty(options.InitialConstraintViolations) || ...
    (~isempty(options.InitialX) && isequal(size(options.InitialConstraintViolations), ...
    [height(options.InitialX),options.NumCoupledConstraints])), ...
    'tabularopt:InitialData','InitialConstraintViolations must match InitialX and constraint count.');
if ~isempty(options.MinConstraintProbability)
    warning('tabularopt:DeprecatedMinConstraintProbability', ...
        'MinConstraintProbability is deprecated; migrate to CoupledConstraintTolerances.');
end

if ~isempty(options.InitialX)
    n = height(options.InitialX);
    for name = {'InitialErrorValues','InitialObjectiveEvaluationTimes','InitialIterationTimes'}
        value = options.(name{1});
        assert(isempty(value) || numel(value)==n, 'tabularopt:InitialData', ...
            '%s must contain one row per InitialX point.',name{1});
    end
    assert(isempty(options.InitialUserData) || ...
        (iscell(options.InitialUserData) && numel(options.InitialUserData)==n), ...
        'tabularopt:InitialData','InitialUserData must be a cell vector with one entry per InitialX point.');
else
    assert(isempty(options.InitialErrorValues) && isempty(options.InitialUserData) && ...
        isempty(options.InitialObjectiveEvaluationTimes) && isempty(options.InitialIterationTimes), ...
        'tabularopt:InitialData','Prior data requires matching InitialX rows.');
end
end
