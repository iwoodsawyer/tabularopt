classdef InContextLearningOptimization
    %INCONTEXTLEARNINGOPTIMIZATION Sequential optimization with EpICL or Student-t.
    %   R = InContextLearningOptimization(FUN,VARS,NAME,VALUE,...) minimizes
    %   FUN over the optimizableVariable vector VARS. Inputs, defaults and
    %   name/value options are documented in TABULAROPT. This is an independent
    %   value class, not a subclass of MATLAB's BayesianOptimization.
    %
    %   Problem properties:
    %       ObjectiveFcn, VariableDescriptions - Original objective and domains.
    %       Options - Read-only struct of validated name/value options.
    %
    %   Solution properties:
    %       NumObjectiveEvaluations - Number of recorded rows, including initial labels.
    %       MinObjective, XAtMinObjective - Smallest finite observed value and point.
    %       MinEstimatedObjective, XAtMinEstimatedObjective - Best predicted
    %           mean among valid visited points, not a global model minimum.
    %       TotalElapsedTime - Accumulated optimization wall time, in seconds.
    %       NextPoint - Proposed one-row table; empty when no candidate was found.
    %       StopReason - Budget, time, output callback or candidate exhaustion.
    %
    %   Trace properties (T = NumObjectiveEvaluations):
    %       XTrace - T-by-D typed evaluation table.
    %       ObjectiveTrace - T-by-1 observed values.
    %       ConstraintsTrace - T-by-C coupled inequality values; C<=0 is feasible.
    %       UserDataTrace - T-by-1 cell of optional third objective outputs.
    %       ObjectiveEvaluationTimeTrace, IterationTimeTrace, ElapsedTimeTrace
    %           - T-by-1 durations/cumulative wall times in seconds.
    %       ErrorTrace - -1 for finite objective/constraint values, +1 otherwise.
    %       FeasibilityTrace - Logical observed feasibility, including C<=0.
    %       FeasibilityProbabilityTrace - Product of modeled constraint probabilities.
    %       ActiveSurrogate, FallbackReason - Backend used and reported failure reason.
    %       IndexOfMinimumTrace, ObjectiveMinimumTrace - Running observed minima.
    %       EstimatedObjectiveMinimumTrace - Then-visited model minima; NaN
    %           before two finite observations.
    %
    %   Methods:
    %       bestPoint, predictObjective, predictObjectiveEvaluationTime,
    %       resume, plot, plotMinObjective, plotObjectiveModel,
    %       plotAcquisitionFunction, plotElapsedTime, plotObjectiveEvaluationTime.
    %
    %   See also tabularopt, optimizableVariable.

    properties (SetAccess=private)
        ObjectiveFcn
        VariableDescriptions
        Options
        XTrace
        ObjectiveTrace = zeros(0,1)
        ConstraintsTrace = zeros(0,0)
        UserDataTrace = cell(0,1)
        ObjectiveEvaluationTimeTrace = zeros(0,1)
        IterationTimeTrace = zeros(0,1)
        ElapsedTimeTrace = zeros(0,1)
        ErrorTrace = zeros(0,1)
        IndexOfMinimumTrace = zeros(0,1)
        ObjectiveMinimumTrace = zeros(0,1)
        EstimatedObjectiveMinimumTrace = zeros(0,1)
        TotalElapsedTime = 0
        NextPoint
        StopReason = ''
        ActiveSurrogate = 'epicl'
        FallbackReason = ''
    end

    properties (Dependent, SetAccess=private)
        NumObjectiveEvaluations
        MinObjective
        XAtMinObjective
        MinEstimatedObjective
        XAtMinEstimatedObjective
        FeasibilityTrace
        ObservedFeasibilityTrace
        FeasibilityProbabilityTrace
    end
    properties (Access=private)
        Stream
        EstimatedValues = zeros(0,1)
        EstimatedFeasibility = zeros(0,1)
        ObjectiveModel = []
        ConstraintModels = {}
        ErrorModel = []
        ModelFeasible = false(0,1)
        OptimizedVariables
        HasPriorData = false
        TimingModel = []
        ParallelPendingPoints = table
        ProposalIncumbent = NaN
    end
    properties (Hidden, SetAccess=private)
        PlotIdentifier
    end
    methods
        function this = InContextLearningOptimization(fun, variables, varargin)
            %INCONTEXTLEARNINGOPTIMIZATION Validate the problem and run TABULAROPT.
            %   R = InContextLearningOptimization(FUN,VARS,NAME,VALUE,...)
            %   returns a completed optimization result. FUN accepts a one-row
            %   typed table and returns a real scalar objective, optionally an
            %   coupled inequality vector and arbitrary user data. VARS is a
            %   nonempty optimizableVariable vector with unique names.
            %   See TABULAROPT for every option, default, input and output.
            assert(isa(fun,'function_handle') || isa(fun,'parallel.pool.Constant'), ...
                'tabularopt:ObjectiveFcn', ...
                'ObjectiveFcn must be a function handle or parallel.pool.Constant.');
            assert(isa(variables,'optimizableVariable') && isvector(variables) && ...
                ~isempty(variables), 'tabularopt:Variables', ...
                'Variables must be a nonempty optimizableVariable vector.');
            names = {variables.Name};
            assert(numel(unique(names))==numel(names), ...
                'tabularopt:Variables','Variable names must be unique.');
            this.ObjectiveFcn = fun;
            this.VariableDescriptions = variables(:)';
            this.Options = icl.options(varargin{:});
            this.ActiveSurrogate = this.Options.SurrogateModel;
            if ~isempty(this.Options.SurrogateFcn)
                this.ActiveSurrogate = 'custom';
            end
            this.OptimizedVariables = this.VariableDescriptions([this.VariableDescriptions.Optimize]);
            assert(~isempty(this.OptimizedVariables), 'tabularopt:Variables', ...
                'At least one variable must have Optimize=true.');
            for j = 1:numel(this.OptimizedVariables)
                variable = this.OptimizedVariables(j);
                assert(~strcmp(variable.Transform,'log') || ...
                    ~strcmp(variable.Type,'real') || variable.Range(1)>0, ...
                    'tabularopt:PointDomain','Real log variables require a positive lower bound.');
            end
            this.ConstraintsTrace = zeros(0,this.Options.NumCoupledConstraints);
            [~,this.PlotIdentifier] = fileparts(tempname);
            this.Stream = RandStream('mt19937ar','Seed',this.Options.RandomSeed);
            this.XTrace = this.decode(zeros(0,numel(this.OptimizedVariables)));
            this.NextPoint = this.XTrace;
            if ~isempty(this.Options.InitialX)
                conditionalInitial = this.applyConditional(this.Options.InitialX);
                this.encode(conditionalInitial);
                assert(all(this.feasible(conditionalInitial)), ...
                    'tabularopt:InitialData','InitialX violates XConstraintFcn.');
            end
            priorData = ~isempty(this.Options.InitialX) && ...
                (~isempty(this.Options.InitialObjective) || ~isempty(this.Options.InitialErrorValues) || ...
                 ~isempty(this.Options.InitialConstraintViolations) || ...
                 ~isempty(this.Options.InitialUserData) || ~isempty(this.Options.InitialObjectiveEvaluationTimes) || ...
                 ~isempty(this.Options.InitialIterationTimes));
            this.HasPriorData = priorData;
            if priorData
                for k = 1:height(this.Options.InitialX)
                    constraints = zeros(1,0);
                    if this.Options.NumCoupledConstraints>0
                        if ~isempty(this.Options.InitialConstraintViolations)
                            constraints = this.Options.InitialConstraintViolations(k,:);
                        else
                            constraints = nan(1,this.Options.NumCoupledConstraints);
                        end
                    end
                    value = NaN;
                    if ~isempty(this.Options.InitialObjective)
                        value = this.Options.InitialObjective(k);
                    end
                    data = [];
                    if ~isempty(this.Options.InitialUserData)
                        data = this.Options.InitialUserData{k};
                    elseif iscell(this.Options.InitialUserData)
                        data = [];
                    end
                    objectiveTime = NaN;
                    if ~isempty(this.Options.InitialObjectiveEvaluationTimes)
                        objectiveTime = this.Options.InitialObjectiveEvaluationTimes(k);
                    end
                    iterationTime = NaN;
                    if ~isempty(this.Options.InitialIterationTimes)
                        iterationTime = this.Options.InitialIterationTimes(k);
                        if isnan(iterationTime) && ~isempty(this.Options.InitialObjectiveEvaluationTimes)
                            iterationTime = objectiveTime;
                        end
                    elseif ~isempty(this.Options.InitialObjectiveEvaluationTimes)
                        iterationTime = objectiveTime;
                    end
                    priorPoint = this.applyConditional(this.Options.InitialX(k,:));
                    this = this.record(priorPoint,value,constraints, ...
                        data,objectiveTime,iterationTime, ...
                        this.initialErrorValue(k));
                end
            elseif ~isempty(this.Options.InitialObjective)
                for k = 1:height(this.Options.InitialX)
                    constraints = zeros(1,0);
                    if this.Options.NumCoupledConstraints>0
                        constraints = this.Options.InitialConstraintViolations(k,:);
                    end
                    initialPoint = this.applyConditional(this.Options.InitialX(k,:));
                    this = this.record(initialPoint, ...
                        this.Options.InitialObjective(k),constraints,[],0,0,-1);
                end
            end
            this = this.run(true);
        end

        function n = get.NumObjectiveEvaluations(this)
            %GET.NUMOBJECTIVEEVALUATIONS Return the number of recorded evaluations.
            %   N = R.NumObjectiveEvaluations is a nonnegative integer scalar
            %   including precomputed initial labels and nonfinite evaluations.
            n = height(this.XTrace);
        end
        function value = get.MinObjective(this)
            %GET.MINOBJECTIVE Return the minimum finite observation in a currently
            %   model-feasible row. Match BAYESOPT: return NaN when none exists.
            value = NaN;
            eligible = this.FeasibilityTrace & isfinite(this.ObjectiveTrace) & ...
                this.pointsInBounds(this.XTrace);
            if any(eligible)
                value = min(this.ObjectiveTrace(eligible));
            end
        end
        function x = get.XAtMinObjective(this)
            %GET.XATMINOBJECTIVE Return the best observed point, or an empty table.
            %   X = R.XAtMinObjective is a 1-by-D table. Ties select the first
            %   recorded point; no finite observation returns a 0-by-D table.
            x = this.XTrace([],:);
            eligible = this.FeasibilityTrace & isfinite(this.ObjectiveTrace) & ...
                this.pointsInBounds(this.XTrace);
            indices = find(eligible);
            if ~isempty(indices)
                [~,index] = min(this.ObjectiveTrace(indices));
                x = this.XTrace(indices(index),:);
            end
        end
        function value = get.MinEstimatedObjective(this)
            %GET.MINESTIMATEDOBJECTIVE Return the predicted mean at the
            %   visited upper-confidence point.
            value = NaN;
            x = this.XAtMinEstimatedObjective;
            if ~isempty(x)
                [meanValue] = predictObjective(this,x);
                if ~isempty(meanValue)
                    value = meanValue(1);
                end
            end
        end

        function x = get.XAtMinEstimatedObjective(this)
            %GET.XATMINESTIMATEDOBJECTIVE Return the visited upper-confidence
            %   point selected by the default bestPoint criterion.
            [x,~,~] = this.bestPoint('Criterion','min-visited-upper-confidence-interval');
        end
        function valid = get.FeasibilityTrace(this)
            %GET.FEASIBILITYTRACE Recompute model feasibility at the current model state.
            valid = this.ModelFeasible;
            if numel(valid)~=height(this.XTrace)
                valid = false(height(this.XTrace),1);
            end
        end
        function valid = get.ObservedFeasibilityTrace(this)
            %GET.OBSERVEDFEASIBILITYTRACE Return raw finite observations satisfying C<=0.
            if isempty(this.ConstraintsTrace)
                constraintValid = true(height(this.XTrace),1);
            else
                constraintValid = all(isfinite(this.ConstraintsTrace) & this.ConstraintsTrace<=0,2);
            end
            valid = this.ErrorTrace ~= 1 & isfinite(this.ObjectiveTrace) & constraintValid;
        end
        function probability = get.FeasibilityProbabilityTrace(this)
            %GET.FEASIBILITYPROBABILITYTRACE Return modeled joint constraint probabilities.
            %   Independent Student-t marginals are multiplied; no constraints gives 1.
            %   P = R.FeasibilityProbabilityTrace is a T-by-1 double vector.
            probability = this.EstimatedFeasibility;
        end

        function [x,value,iteration] = bestPoint(this,varargin)
            %BESTPOINT Select a point by an observed or estimated criterion.
            %   [X,V,I] = bestPoint(R,'Criterion',C) supports all R2025b criteria.
            %   R is an optimization result. X is a 1-by-D typed table, V the
            %   selected criterion value in objective units, and I its 1-based
            %   row in XTrace. If no eligible point exists, X is empty, V is NaN
            %   and I is empty. The confidence criterion uses a normal approximation.
            p = inputParser;
            addParameter(p,'Criterion','min-visited-upper-confidence-interval');
            addParameter(p,'Alpha',this.Options.Alpha,@(v) isnumeric(v)&&isscalar(v)&&isreal(v)&&v>0&&v<1);
            parse(p,varargin{:});
            criterion = validatestring(p.Results.Criterion, ...
                {'min-observed','min-visited-mean','min-visited-upper-confidence-interval', ...
                 'min-mean','min-upper-confidence-interval'});
            values = this.ObjectiveTrace;
            eligible = this.FeasibilityTrace & isfinite(this.ObjectiveTrace);
            if ~isempty(this.XTrace)
                eligible = eligible & this.pointsInBounds(this.XTrace);
            end
            if strcmp(criterion,'min-visited-mean')
                values = this.EstimatedValues;
                eligible = eligible & isfinite(values);
            elseif strcmp(criterion,'min-visited-upper-confidence-interval')
                values = nan(size(values));
                if nnz(isfinite(this.ObjectiveTrace) & this.pointsInBounds(this.XTrace))>=2 && any(eligible)
                    [m,e] = this.predictObjective(this.XTrace(eligible,:));
                    quantile = norminv(1-p.Results.Alpha);
                    values(eligible) = m+quantile*e;
                end
            elseif strcmp(criterion,'min-observed')
                eligible = eligible & isfinite(this.ObjectiveTrace);
            elseif strcmp(criterion,'min-mean') || strcmp(criterion,'min-upper-confidence-interval')
                x = this.XTrace([],:); value = NaN; iteration = NaN;
                if nnz(isfinite(this.ObjectiveTrace) & this.pointsInBounds(this.XTrace))>=2
                    working = this;
                    working.Stream = RandStream('mt19937ar','Seed',this.Options.RandomSeed);
                    working.Stream.State = this.Stream.State;
                    points = unique([this.XTrace(eligible,:);working.candidates()],'rows','stable');
                    if ~isempty(points)
                        points = points(working.modelFeasibleAt(points),:);
                    end
                    if ~isempty(points)
                        [m,e] = working.predictObjective(points);
                        values = m;
                        if strcmp(criterion,'min-upper-confidence-interval')
                            values = values+norminv(1-p.Results.Alpha)*e;
                        end
                        points = working.refineCandidates(points,-values);
                        points = points(working.modelFeasibleAt(points),:);
                        [m,e] = working.predictObjective(points);
                        values = m;
                        if strcmp(criterion,'min-upper-confidence-interval')
                            values = values+norminv(1-p.Results.Alpha)*e;
                        end
                        [value,index] = min(values);
                        x = points(index,:);
                    end
                end
                return
            end
            index = find(isfinite(values) & eligible);
            x = this.XTrace([],:); value = NaN; iteration = [];
            if ~isempty(index)
                [value,k] = min(values(index));
                iteration = index(k);
                x = this.XTrace(iteration,:);
            end
        end

        function [m,e,a,details] = predictObjective(this,x)
            %PREDICTOBJECTIVE Predict objective mean, epistemic SD and noise SD.
            %   [M,E,A,DETAILS] = predictObjective(R,X) requires two finite
            %   observations. X is a table with exactly the declared variable
            %   names and types. X has N rows and must lie in the declared
            %   variable domains. M, E and A are finite N-by-1 columns in
            %   objective units: posterior mean, function/epistemic SD and
            %   observation-noise SD. Optional DETAILS contains warped Student-t
            %   quadrature nodes/weights when using the pretrained EpICL model.
            %   An empty table returns empty columns after verifying context
            %   availability. The total predictive SD is HYPOT(E,A), not E alone.
            query = this.encode(x);
            valid = isfinite(this.ObjectiveTrace) & this.pointsInBounds(this.XTrace);
            assert(nnz(valid)>=2,'tabularopt:InsufficientData', ...
                'Objective prediction requires at least two finite observations.');
            details = struct();
            if isempty(query)
                m = zeros(0,1); e = m; a = m;
                return
            end
            contextRows = valid(:) & this.pointsInBounds(this.XTrace);
            context = this.encode(this.XTrace(contextRows,:));
            labels = this.ObjectiveTrace(contextRows);
            if height(query)>256 && ismember(this.ActiveSurrogate,{'epicl','kumo-epi'})
                error('tabularopt:EpICLQueryBatch', ...
                    ['EpICL queries above 256 rows are not supported: splitting ' ...
                     'can change posterior scores. Reduce the query or NumCandidates; ' ...
                     'refinement can add up to six points to the pool.']);
            elseif height(query)>4096
                batchSize = 4096;
                m = cell(0,1); e = cell(0,1); a = cell(0,1);
                nodeBlocks = {}; firstWeights = [];
                for first = 1:batchSize:height(query)
                    last = min(height(query),first+batchSize-1);
                    [mb,eb,ab,db] = this.predictResponse(context,labels,query(first:last,:));
                    m{end+1,1}=mb; e{end+1,1}=eb; a{end+1,1}=ab;
                    if isfield(db,'Nodes')
                        nodeBlocks{end+1,1}=db.Nodes;
                        if isempty(firstWeights)
                            firstWeights=db.Weights;
                        end
                    end
                end
                m=vertcat(m{:}); e=vertcat(e{:}); a=vertcat(a{:});
                details=struct();
                if ~isempty(nodeBlocks)
                    details.Nodes=vertcat(nodeBlocks{:});
                    details.Weights=firstWeights;
                    if isfield(db,'Nu')
                        details.Nu=db.Nu;
                    end
                end
            else
            [m,e,a,details] = this.predictResponse(context,labels,query);
            end
            outputs = {m,e,a};
            assert(all(cellfun(@(v) isnumeric(v) && isreal(v) && ...
                isequal(size(v),[height(x),1]) && all(isfinite(v)),outputs)) && ...
                all(e>=0) && all(a>=0), 'tabularopt:SurrogateOutput', ...
                'Surrogate must return finite N-by-1 means and nonnegative SDs.');
        end

        function [m,e,a,p] = predictConstraints(this,x)
            %PREDICTCONSTRAINTS Predict independent coupled inequality responses.
            %   [M,E,A,P] = predictConstraints(R,X) returns N-by-C means,
            %   epistemic/noise SDs and probabilities of noise-averaged C<=0.
            %   Each constraint requires two finite observations. Student-t
            %   models are used independently of the objective surrogate.
            query = this.encode(x);
            count = this.Options.NumCoupledConstraints;
            m = zeros(height(x),count); e = m; a = m; p = m;
            for j = 1:count
                assert(numel(this.ConstraintModels)>=j && ~isempty(this.ConstraintModels{j}), ...
                    'tabularopt:InsufficientData','Each constraint requires two finite observations.');
                [m(:,j),e(:,j),a(:,j),details] = this.ConstraintModels{j}.predict(query);
                p(:,j) = icl.constraintProbability(m(:,j),e(:,j),details.Nu);
            end
        end

        function [m,e,a,pError] = predictError(this,x)
            %PREDICTERROR Predict objective evaluation-error probability.
            query = this.encode(x);
            m = -ones(height(x),1); e = zeros(height(x),1); a = zeros(height(x),1);
            pError = zeros(height(x),1);
            if ~isempty(this.ErrorModel)
                [m,e,a,details] = this.ErrorModel.predict(query);
                pError = 1-icl.constraintProbability(m,e,details.Nu);
            end
        end

        function [scores,details] = acquisitionScores(this,x)
            %ACQUISITIONSCORES Return constrained search scores for N-row points.
            %   S = acquisitionScores(R,X) multiplies objective acquisition by
            %   independent feasibility probabilities. Before a feasible
            %   incumbent exists, S is feasibility probability alone.
            [proposalModel,pendingValues] = this.proposalModel();
            [m,e,a,details] = proposalModel.predictObjective(x);
            probability = this.constraintProbabilities(x);
            target = NaN;
            valid = isfinite(this.ObjectiveTrace) & this.FeasibilityTrace & ...
                this.pointsInBounds(this.XTrace);
            if nnz(valid)>0
                if this.Options.IsObjectiveDeterministic
                    target = min(this.ObjectiveTrace(valid));
                else
                    visited = this.XTrace(valid,:);
                    [visitedMean] = proposalModel.predictObjective(visited);
                    target = min(visitedMean);
                end
            end
            if ~isempty(this.ParallelPendingPoints) && isfinite(target)
                pendingEligible = isfinite(pendingValues) & ...
                    this.modelFeasibleAt(this.ParallelPendingPoints);
                target = min([target;pendingValues(pendingEligible)]);
            end
            if isfinite(target) && this.Options.RefineAcquisition && ...
                    ~strcmp(this.Options.AcquisitionFunctionName,'lower-confidence-bound')
                refinedTarget = this.ProposalIncumbent;
                if ~isfinite(refinedTarget)
                    working = this;
                    working.Stream = RandStream('mt19937ar','Seed',this.Options.RandomSeed);
                    working.Stream.State = this.Stream.State;
                    pool = working.candidates();
                    if ~isempty(pool)
                        refinedTarget = working.refineIncumbent(pool);
                    end
                end
                if isfinite(refinedTarget)
                    target = refinedTarget;
                end
            end
            if ~isfinite(target)
                scores = probability;
                return
            end
            timing = this.predictObjectiveEvaluationTime(x);
            scores = icl.acquisition(m,e,a,target,this.Options,timing,details);
            backend = this.ActiveSurrogate;
            if isfield(details,'Backend')
                backend = details.Backend;
            end
            if contains(this.Options.AcquisitionFunctionName,'plus') && ...
                    ismember(backend,{'custom','kumo-epi'})
                over = e < this.Options.ExplorationRatio*a & a>0;
                ratio = e(over)./max(this.Options.ExplorationRatio*a(over),realmin);
                scores(over) = scores(over).*ratio;
            elseif contains(this.Options.AcquisitionFunctionName,'plus') && ...
                    ismember(backend,{'student-t','epicl'})
                validContext = isfinite(proposalModel.ObjectiveTrace) & ...
                    proposalModel.pointsInBounds(proposalModel.XTrace);
                context = proposalModel.encode(proposalModel.XTrace(validContext,:));
                labels = proposalModel.ObjectiveTrace(validContext);
                for retry = 1:5
                    [~,winner] = max(scores.*probability);
                    if ~this.modelFeasibleAt(x(winner,:)) || ...
                            e(winner)>=this.Options.ExplorationRatio*a(winner)
                        break
                    end
                    multiplier = numel(labels)*10^(retry-1);
                    if strcmp(backend,'student-t')
                        model = proposalModel.ObjectiveModel;
                        if isempty(model)
                            model = icl.StudentTProcess(context,labels,this.Options.IsObjectiveDeterministic);
                        end
                        model = model.withAmplitudeScale(multiplier);
                        [m,e,a,details] = model.predict(this.encode(x));
                    else
                        [m,e,a,~,details] = icl.predict(context,labels,this.encode(x), ...
                            icl.modelFile(this.Options),this.Options.ExecutionEnvironment, ...
                            multiplier,details.Cache,this.ActiveSurrogate);
                    end
                    scores = icl.acquisition(m,e,a,target,this.Options,timing,details);
                end
            end
            scores = scores.*probability;
        end

        function seconds = predictObjectiveEvaluationTime(this,x)
            %PREDICT... Return noisy log-time Student-t predictions.
            query = this.encode(x);
            if isempty(this.TimingModel)
                seconds = repmat(this.meanTime(),height(x),1);
            else
                [logSeconds] = this.TimingModel.predict(query);
                seconds = exp(logSeconds);
                seconds = max(seconds,eps);
            end
        end

        function next = resume(this,varargin)
            %RESUME Continue with modified stopping, acquisition or output options.
            %   NEW = resume(R,'MaxObjectiveEvaluations',N) performs up to N
            %   ADDITIONAL evaluations, matching BAYESOPT. MaxTime is per run.
            %   Initial data, constraint count and RandomSeed cannot change on resume.
            %   R is unchanged because NEW is a separate value object. All other
            %   supported TABULAROPT options can change. Proposal RNG state is copied;
            %   the saved NextPoint is used unless proposal options change.
            %   Example: R2 = resume(R,'MaxObjectiveEvaluations',50,'PlotFcn', ...
            %       {@plotMinObjective,@plotAcquisitionFunction});
            assert(mod(numel(varargin),2)==0,'tabularopt:ResumeOptions', ...
                'Resume options must be name/value pairs.');
            names = fieldnames(this.Options);
            values = struct2cell(this.Options);
            pairs = reshape([names';values'],1,[]);
            supplied = false(size(names));
            updatedVariables = [];
            pairs{2*find(strcmp('MaxObjectiveEvaluations',names),1)} = 30;
            pairs{2*find(strcmp('MaxTime',names),1)} = Inf;
            for k = 1:2:numel(varargin)
                name = varargin{k};
                if strcmp(name,'VariableDescriptions')
                    updatedVariables = varargin{k+1};
                    continue
                end
                name = validatestring(name,names);
                assert(~ismember(name,{'InitialX','InitialObjective','InitialConstraintViolations', ...
                    'InitialErrorValues','InitialUserData','InitialObjectiveEvaluationTimes', ...
                    'InitialIterationTimes','NumCoupledConstraints','RandomSeed','NumSeedPoints', ...
                    'UseParallel'}), ...
                    'tabularopt:ResumeOptions','Cannot change initial data, constraint count or RandomSeed on resume.');
                index = find(strcmp(name,names));
                pairs{2*index} = varargin{k+1};
                supplied(index) = true;
            end
            index = find(strcmp('MaxObjectiveEvaluations',names));
            additional = pairs{2*index};
            assert(isnumeric(additional) && isscalar(additional) && isfinite(additional) && ...
                additional>=1 && additional==fix(additional),'tabularopt:ResumeOptions', ...
                'Resume MaxObjectiveEvaluations must be a positive integer additional budget.');
            pairs{2*index} = this.NumObjectiveEvaluations+additional;
            surrogateIndex = find(strcmp('SurrogateModel',names));
            modelSizeIndex = find(strcmp('ModelSize',names));
            if supplied(surrogateIndex) && ~supplied(modelSizeIndex) && ...
                    (ischar(pairs{2*surrogateIndex}) || (isstring(pairs{2*surrogateIndex}) && isscalar(pairs{2*surrogateIndex}))) && ...
                    strcmpi(char(pairs{2*surrogateIndex}),'kumo-epi')
                pairs([2*modelSizeIndex-1,2*modelSizeIndex]) = [];
            end
            next = this;
            next.Options = icl.options(pairs{:});
            next.Options.MaxObjectiveEvaluations = additional;
            if ~isempty(updatedVariables)
                assert(isa(updatedVariables,'optimizableVariable') && isvector(updatedVariables), ...
                    'tabularopt:ResumeOptions','VariableDescriptions must be an optimizableVariable vector.');
                oldNames = {this.OptimizedVariables.Name};
                newNames = {updatedVariables([updatedVariables.Optimize]).Name};
                assert(isequal(oldNames,newNames), ...
                    'tabularopt:ResumeOptions','Resume VariableDescriptions must preserve optimized variable names.');
                oldVars = this.VariableDescriptions;
                for j = 1:numel(updatedVariables)
                    oldIndex = find(strcmp({oldVars.Name},updatedVariables(j).Name));
                    if ~isempty(oldIndex) && strcmp(oldVars(oldIndex).Type,'categorical')
                        assert(isequal(oldVars(oldIndex).Range,updatedVariables(j).Range) && ...
                            strcmp(updatedVariables(j).Type,'categorical'), ...
                            'tabularopt:ResumeOptions','Categorical variable domains cannot change on resume.');
                    end
                end
                next.VariableDescriptions = updatedVariables(:)';
                next.OptimizedVariables = updatedVariables([updatedVariables.Optimize]);
            end
            % Copy the stream state so resuming does not mutate the original result.
            next.Stream = RandStream('mt19937ar','Seed',0);
            next.Stream.State = this.Stream.State;
            proposalOptions = {'AcquisitionFunctionName','ExplorationRatio', ...
                'NumSeedPoints','IsObjectiveDeterministic','NumCandidates','RefineAcquisition', ...
                'XConstraintFcn','ModelFile','ModelSize','Latent','SurrogateFcn', ...
                'SurrogateModel','FallbackModel','AreCoupledConstraintsDeterministic', ...
                'MinConstraintProbability','CoupledConstraintTolerances','Alpha', ...
                'ExecutionEnvironment'};
            changed = any(cellfun(@(name) ~isequal(this.Options.(name), ...
                next.Options.(name)),proposalOptions));
            if changed
                next.ActiveSurrogate = next.Options.SurrogateModel;
                if ~isempty(next.Options.SurrogateFcn)
                    next.ActiveSurrogate = 'custom';
                end
                next.FallbackReason = '';
                next.ObjectiveModel = [];
            end
            next = next.run(changed || isempty(next.NextPoint), ...
                this.NumObjectiveEvaluations+additional);
        end

        function handle = plot(this,varargin)
            %PLOT Display optimization diagnostics or invoke selected plot callbacks.
            %   H = plot(R) plots observed and estimated minima in the current
            %   axes and returns the observed-minimum line handle.
            %   H = plot(R,AX) uses the scalar axes handle AX.
            %   plot(R,'PlotFcn',FCNS) invokes a handle or cell of handles with
            %   (R,'iteration'). Named callback plots reuse their own figures.
            %   The callback form returns an empty graphics array.
            %   Example: plot(R,'PlotFcn',{@plotObjectiveModel,@plotElapsedTime}).
            if isempty(varargin) || (isscalar(varargin{1}) && isgraphics(varargin{1},'axes'))
                assert(numel(varargin)<=1,'tabularopt:PlotArguments', ...
                    'The axes form accepts only plot(R,AX). Use PlotFcn for callbacks.');
                ax = gca;
                if ~isempty(varargin)
                    ax = varargin{1};
                end
                handles = this.plotMinObjective('iteration',ax);
                handle = handles(1);
            else
                p = inputParser;
                addParameter(p,'PlotFcn',this.Options.PlotFcn,@(v) isempty(v) || ...
                    isa(v,'function_handle') || (iscell(v) && ...
                    all(cellfun(@(f) isa(f,'function_handle'),v(:)))));
                parse(p,varargin{:});
                callbacks = p.Results.PlotFcn;
                if isa(callbacks,'function_handle')
                    callbacks = {callbacks};
                end
                for k = 1:numel(callbacks)
                    this.invokePlot(callbacks{k},'iteration');
                end
                handle = gobjects(0);
            end
        end

        function handles = plotMinObjective(this,varargin)
            %PLOTMINOBJECTIVE Plot observed and estimated visited minima.
            %   H = plotMinObjective(R) returns two line handles in a reusable
            %   result-specific figure. H = plotMinObjective(R,STATE,AX) uses
            %   callback STATE and optional scalar axes AX. STATE defaults to
            %   'iteration' and also accepts 'initial'/'done'. X is evaluation
            %   count; Y is objective value. Supports the PlotFcn callback API.
            handles = icl.plotResult(this,'minimum',varargin{:});
        end

        function handles = plotObjectiveModel(this,varargin)
            %PLOTOBJECTIVEMODEL Plot posterior means, uncertainty and observations.
            %   H = plotObjectiveModel(R,STATE,AX) plots into optional axes AX
            %   or a reusable figure. STATE defaults to 'iteration'.
            %   One variable: mean, +/-1.96 epistemic SD, measurement bands and
            %   observations. Bands are normal approximations, not exact quantiles.
            %   Two or more variables: mean contour over the first two variables;
            %   other variables are fixed at the best observed point.
            %   Log axes and categorical tick labels follow variable descriptions.
            %   Before two finite observations, H is empty and a waiting message
            %   is displayed. H contains the created primary graphics objects.
            handles = icl.plotResult(this,'model',varargin{:});
        end

        function handles = plotAcquisitionFunction(this,varargin)
            %PLOTACQUISITIONFUNCTION Plot the acquisition score and next proposal.
            %   H = plotAcquisitionFunction(R,STATE,AX) uses optional axes AX
            %   or a reusable figure. STATE defaults to 'iteration'. Larger
            %   scores are better; the active acquisition option is used.
            %   One variable: line plot. Two or more: first-two-variable contour
            %   slice with remaining variables fixed at the observed incumbent.
            %   Infeasible grid points are masked. H is empty before two finite
            %   observations. Random-seed proposals need not maximize the plot.
            handles = icl.plotResult(this,'acquisition',varargin{:});
        end

        function handles = plotElapsedTime(this,varargin)
            %PLOTELAPSEDTIME Compare cumulative wall time and objective time.
            %   H = plotElapsedTime(R,STATE,AX) returns two line handles. AX is
            %   optional; STATE defaults to 'iteration'. X is evaluation count,
            %   Y is cumulative seconds. Wall time includes inference/callback
            %   overhead and previous resume calls; initial supplied labels
            %   have zero objective time. Supports the PlotFcn callback API.
            handles = icl.plotResult(this,'elapsed',varargin{:});
        end

        function handles = plotObjectiveEvaluationTime(this,varargin)
            %PLOTOBJECTIVEEVALUATIONTIME Plot per-evaluation objective durations.
            %   H = plotObjectiveEvaluationTime(R,STATE,AX) returns a line
            %   handle. AX is optional; STATE defaults to 'iteration'. X is
            %   evaluation count and Y is objective-only seconds, excluding
            %   model inference. Supplied initial labels have zero duration.
            handles = icl.plotResult(this,'evaluation-time',varargin{:});
        end

        function handles = plotConstraintModels(this,varargin)
            handles = icl.plotResult(this,'model',varargin{:});
        end

        function handles = plotObjective(this,varargin)
            handles = icl.plotResult(this,'minimum',varargin{:});
        end
    end
    methods (Access=private)
        function valid = pointsInBounds(this,x)
            valid = true(height(x),1);
            for j = 1:numel(this.OptimizedVariables)
                variable = this.OptimizedVariables(j);
                column = x.(variable.Name);
                if strcmp(variable.Type,'categorical')
                    inRange = ismember(cellstr(column),cellstr(string(variable.Range)));
                    if ~isempty(this.Options.ConditionalVariableFcn)
                        inRange = inRange | isundefined(column);
                    end
                    valid = valid & inRange;
                else
                    inRange = isfinite(column) & column>=variable.Range(1) & column<=variable.Range(2);
                    if strcmp(variable.Type,'integer')
                        inRange = inRange & column==fix(column);
                    end
                    if ~isempty(this.Options.ConditionalVariableFcn)
                        inRange = inRange | isnan(column);
                    end
                    valid = valid & inRange;
                end
            end
        end

        function point = applyConditional(this,point)
            point = icl.Domain.conditionalize(this.OptimizedVariables,point, ...
                this.Options.ConditionalVariableFcn);
        end

        function value = initialErrorValue(this,k)
            value = NaN;
            if ~isempty(this.Options.InitialErrorValues)
                value = this.Options.InitialErrorValues(k);
                if isnan(value)
                    value = NaN;
                elseif value==-1 || value==1
                    value = double(value);
                else
                    assert(false,'tabularopt:InitialData', ...
                        'InitialErrorValues must contain -1, 1 or NaN.');
                end
            end
        end

        function this = activateFallback(this,details)
            %ACTIVATEFALLBACK Persist the backend and reason after an inference failure.
            %   The Student-t objective model is refitted on all finite labels.
            if isfield(details,'FallbackReason') && ...
                    ismember(this.ActiveSurrogate,{'epicl','kumo-epi'})
                this.ActiveSurrogate = 'student-t';
                this.FallbackReason = details.FallbackReason;
                valid = isfinite(this.ObjectiveTrace) & this.pointsInBounds(this.XTrace);
                this.ObjectiveModel = icl.StudentTProcess(this.encode(this.XTrace(valid,:)), ...
                    this.ObjectiveTrace(valid),this.Options.IsObjectiveDeterministic);
            end
        end

        function [m,e,a,details] = predictResponse(this,context,labels,query,amplitudeScale)
            %PREDICTRESPONSE Dispatch an objective model with explicit fallback.
            %   EpICL inference errors alone may activate the configured Student-t
            %   fallback. Objective/custom-surrogate failures are never caught.
            details = struct();
            if nargin<5
                amplitudeScale = 1;
            end
            if ~isempty(this.Options.SurrogateFcn)
                [m,e,a] = this.Options.SurrogateFcn(context,labels,query);
                details.Backend = 'custom';
                return
            end
            if ismember(this.ActiveSurrogate,{'epicl','kumo-epi'})
                try
                    [m,e,a,~,details] = icl.predict(context,labels,query, ...
                        icl.modelFile(this.Options),this.Options.ExecutionEnvironment, ...
                        amplitudeScale,[],this.ActiveSurrogate);
                    assert(all(isfinite([m e a]),'all') && all(e>=0) && all(a>=0), ...
                        'tabularopt:SurrogateOutput', ...
                        'The selected neural surrogate returned invalid posterior moments.');
                    details.Backend = this.ActiveSurrogate;
                    return
                catch exception
                    if strcmp(this.Options.FallbackModel,'none')
                        rethrow(exception);
                    end
                    warning('tabularopt:SurrogateFallback', ...
                        '%s failed (%s): %s Using the Student-t process.', ...
                        this.ActiveSurrogate,exception.identifier,exception.message);
                    details.FallbackReason = [exception.identifier ': ' exception.message];
                end
            end
            model = this.ObjectiveModel;
            if isempty(model)
                model = icl.StudentTProcess(context,labels,this.Options.IsObjectiveDeterministic);
            end
            reason = details;
            [m,e,a,details] = model.predict(query);
            if isfield(reason,'FallbackReason')
                details.FallbackReason = reason.FallbackReason;
            end
        end

        function p = constraintProbabilities(this,x)
            %CONSTRAINTPROBABILITIES Multiply ranking probabilities for coupled
            %   constraints and the implicit error model.
            p = ones(height(x),1);
            query = this.encode(x);
            for j = 1:this.Options.NumCoupledConstraints
                if numel(this.ConstraintModels)<j || isempty(this.ConstraintModels{j})
                    p = p*0.5;
                else
                    [m,e,~,details] = this.ConstraintModels{j}.predict(query);
                    p = p.*icl.constraintProbability(m,e,details.Nu);
                end
            end
            if ~isempty(this.ErrorModel)
                [m,e,~,details] = this.ErrorModel.predict(query);
                p = p.*icl.constraintProbability(m,e,details.Nu);
            end
        end

        function feasible = modelFeasibleAt(this,x)
            feasible = this.feasible(x);
            query = this.encode(x);
            for j = 1:this.Options.NumCoupledConstraints
                if isempty(this.ConstraintModels{j})
                    feasible(:) = false;
                    return
                end
                [m,e,~,details] = this.ConstraintModels{j}.predict(query);
                feasible = feasible & icl.constraintProbability(m,e,details.Nu)>= ...
                    1-this.Options.CoupledConstraintTolerances(j);
            end
            if ~isempty(this.ErrorModel)
                [m,e,~,details] = this.ErrorModel.predict(query);
                feasible = feasible & icl.constraintProbability(m,e,details.Nu)>=0.99;
            end
            if ~isempty(this.Options.MinConstraintProbability)
                feasible = feasible & this.constraintProbabilities(x)>=this.Options.MinConstraintProbability;
            end
        end

        function this = run(this,refreshNext,evaluationLimit)
            %RUN Execute sequential evaluations until budget, time or callback stop.
            %   R = RUN(R,REFRESHNEXT) updates result R. REFRESHNEXT is a logical
            %   flag selecting a new proposal instead of the saved NextPoint.
            %   An optional EVALUATIONLIMIT is the absolute trace-count limit;
            %   resume converts its additional budget to this internal limit.
            if nargin<3
                evaluationLimit = this.Options.MaxObjectiveEvaluations;
            end
            timer = tic;
            previousElapsed = this.TotalElapsedTime;
            this.StopReason = '';
            if refreshNext
                this = this.refresh();
            end
            stopped = this.notify('initial');
            parallelUsed = false;
            if this.Options.UseParallel
                pool = [];
                try
                    if license('test','Distrib_Computing_Toolbox')
                        pool = gcp('nocreate');
                    end
                catch exception
                    warning('tabularopt:ParallelUnavailable', ...
                        'Parallel evaluation unavailable (%s); falling back to serial.',exception.message);
                end
                if ~isempty(pool)
                    [this,stopped] = this.runParallel(pool,evaluationLimit,previousElapsed,timer,stopped);
                    parallelUsed = true;
                end
            end
            if ~parallelUsed && ~stopped
            while ~stopped && this.NumObjectiveEvaluations<evaluationLimit
                if toc(timer)>=this.Options.MaxTime && ~(this.NumObjectiveEvaluations==0 && evaluationLimit>0)
                    this.StopReason = 'MaxTime';
                    break
                end
                iterationTimer = tic;
                n = this.NumObjectiveEvaluations;
                if ~this.HasPriorData && isempty(this.Options.InitialObjective) && n<height(this.Options.InitialX)
                    point = this.Options.InitialX(n+1,:);
                else
                    point = this.NextPoint;
                end
                if isempty(point)
                    this.StopReason = 'CandidatePoolExhausted';
                    warning('tabularopt:CandidatePoolExhausted', ...
                        'No eligible candidate found; domain may be exhausted or constraints too restrictive.');
                    break
                end
                point = this.applyConditional(point);
                evaluationTimer = tic;
                data = [];
                objective = this.ObjectiveFcn;
                objective = icl.resolveObjective(objective);
                % Respect declared objective outputs without retrying an evaluation.
                outputs = nargout(objective);
                if outputs>=3 || (outputs<0 && this.Options.NumCoupledConstraints>0)
                    if outputs<0
                        [value,constraints] = objective(point);
                    else
                        [value,constraints,data] = objective(point);
                    end
                elseif outputs==2
                    [value,constraints] = objective(point);
                else
                    value = objective(point);
                    constraints = [];
                end
                seconds = toc(evaluationTimer);
                this = this.record(point,value,constraints,data,seconds,toc(iterationTimer));
                this = this.refresh();
                this.IterationTimeTrace(end) = toc(iterationTimer);
                this.TotalElapsedTime = previousElapsed + toc(timer);
                this.ElapsedTimeTrace(end) = this.TotalElapsedTime;
                stopped = this.notify('iteration');
                if this.Options.Verbose>0
                    fprintf('TABULAROPT %d: Accept=%d Error=%d Infeas=%d Objective=%.6g Best=%.6g Time=%.4fs', ...
                        this.NumObjectiveEvaluations, ...
                        double(this.ObservedFeasibilityTrace(end)), ...
                        double(this.ErrorTrace(end)==1), ...
                        double(~this.ObservedFeasibilityTrace(end)), ...
                        this.ObjectiveTrace(end),this.MinObjective,seconds);
                    if this.Options.Verbose>=2
                        fprintf(' ProposalTime=%.4fs',max(0,toc(iterationTimer)-seconds));
                    end
                    fprintf('\n');
                end
                this.TotalElapsedTime = previousElapsed + toc(timer);
                this.ElapsedTimeTrace(end) = this.TotalElapsedTime;
                this.IterationTimeTrace(end) = toc(iterationTimer);
            end
            end
            if stopped
                this.StopReason = 'OutputFcn';
            elseif isempty(this.StopReason)
                this.StopReason = 'MaxObjectiveEvaluations';
            end
            this.TotalElapsedTime = previousElapsed + toc(timer);
            this.notify('done');
        end

        function this = record(this,x,value,constraints,data,seconds,iterationSeconds,initialError)
            %RECORD Append objective outputs, timings and running observed minima.
            %   R = RECORD(R,X,Y,C,DATA,T,TITER) appends a one-row point X,
            %   objective Y, constraints C, user DATA and timing values.
            if nargin<8
                initialError = [];
            end
            assert(isnumeric(value) && isscalar(value), ...
                'tabularopt:ObjectiveOutput','Objective must be a real numeric scalar.');
            assert(isnumeric(constraints) && (isvector(constraints) || isempty(constraints)) && ...
                numel(constraints)==this.Options.NumCoupledConstraints, ...
                'tabularopt:ConstraintOutput','Objective must return one value per coupled constraint.');
            if ~isempty(initialError)
                errorLabel = initialError;
                if initialError==1 || ~(isfinite(value) && isreal(value))
                    value = NaN;
                end
            else
                errorLabel = -1;
                if ~(isfinite(value) && isreal(value))
                    errorLabel = 1;
                    value = NaN;
                end
            end
            constraintEntries = constraints;
            constraintEntries(~isfinite(constraintEntries) | ~isreal(constraintEntries)) = NaN;
            constraintValid = all(isfinite(constraintEntries));
            valid = errorLabel==-1 && constraintValid;
            if errorLabel==1 || ~constraintValid
                warning('tabularopt:NonfiniteObjective', ...
                    'Nonfinite objective or constraint recorded; invalid labels are excluded from their models.');
            end
            this.XTrace = [this.XTrace;x];
            this.ObjectiveTrace(end+1,1) = double(value);
            % Match the bayesopt trace convention: -1 success and +1 invalid.
            if isempty(initialError)
                this.ErrorTrace(end+1,1) = errorLabel;
            else
                this.ErrorTrace(end+1,1) = initialError;
            end
            this.ConstraintsTrace = [this.ConstraintsTrace;reshape(double(constraintEntries),1,[])];
            this.EstimatedFeasibility(end+1,1) = double(valid && all(constraints<=0));
            this.UserDataTrace{end+1,1} = data;
            this.ObjectiveEvaluationTimeTrace(end+1,1) = seconds;
            this.IterationTimeTrace(end+1,1) = iterationSeconds;
            this.ElapsedTimeTrace(end+1,1) = this.TotalElapsedTime;
            eligible = this.ObservedFeasibilityTrace & this.pointsInBounds(this.XTrace);
            indices = find(eligible);
            if isempty(indices)
                index = NaN; best = Inf;
            else
                [best,k] = min(this.ObjectiveTrace(indices));
                index = indices(k);
            end
            this.IndexOfMinimumTrace(end+1,1) = index;
            this.ObjectiveMinimumTrace(end+1,1) = best;
            this.EstimatedValues(end+1,1) = NaN;
            this.EstimatedObjectiveMinimumTrace(end+1,1) = NaN;
        end

        function this = refresh(this)
            %REFRESH Predict visited means and select the next acquisition candidate.
            %   R = REFRESH(R) replaces cached visited means and NextPoint using
            %   the current options, finite context and sampled candidate pool.
            %   Built-in seed proposals skip unused acquisition predictions;
            %   visited estimates and custom-surrogate calls are preserved.
            inBounds = this.pointsInBounds(this.XTrace);
            valid = isfinite(this.ObjectiveTrace) & inBounds;
            this.ProposalIncumbent = NaN;
            this.EstimatedValues = nan(this.NumObjectiveEvaluations,1);
            this.ConstraintModels = cell(1,this.Options.NumCoupledConstraints);
            this.TimingModel = [];
            timed = isfinite(this.ObjectiveTrace) & isfinite(this.ObjectiveEvaluationTimeTrace) & ...
                this.ObjectiveEvaluationTimeTrace>0 & ...
                this.pointsInBounds(this.XTrace);
            if nnz(timed)>=2
                this.TimingModel = icl.StudentTProcess( ...
                    this.encode(this.XTrace(timed,:)), ...
                    log(this.ObjectiveEvaluationTimeTrace(timed)),false);
            end
            this.ErrorModel = [];
            finiteError = isfinite(this.ErrorTrace) & ismember(this.ErrorTrace,[-1 1]) & inBounds;
            if nnz(finiteError)>=2 && nnz(this.ErrorTrace(finiteError)==1)>=1
                this.ErrorModel = icl.StudentTProcess( ...
                    this.encode(this.XTrace(finiteError,:)),this.ErrorTrace(finiteError),true);
            end
            flags = this.Options.AreCoupledConstraintsDeterministic;
            for j = 1:this.Options.NumCoupledConstraints
                known = isfinite(this.ConstraintsTrace(:,j));
                known = known & this.pointsInBounds(this.XTrace);
                if nnz(known)>=2
                    this.ConstraintModels{j} = icl.StudentTProcess( ...
                        this.encode(this.XTrace(known,:)),this.ConstraintsTrace(known,j), ...
                        flags(min(j,numel(flags))));
                end
            end
            this.EstimatedFeasibility = zeros(height(this.XTrace),1);
            this.EstimatedFeasibility(inBounds) = this.constraintProbabilities(this.XTrace(inBounds,:));
            this.EstimatedFeasibility(~valid) = 0;
            this.ModelFeasible = valid & this.ErrorTrace~=1;
            if any(inBounds)
                this.ModelFeasible(inBounds) = this.ModelFeasible(inBounds) & ...
                    this.feasible(this.XTrace(inBounds,:));
            end
            if ~isempty(this.ErrorModel)
                [~,~,~,errorProbability] = this.predictError(this.XTrace(inBounds,:));
                this.ModelFeasible(inBounds) = this.ModelFeasible(inBounds) & errorProbability<=0.01;
            else
                this.ModelFeasible = this.ModelFeasible & ~(this.ErrorTrace==1);
            end
            for j = 1:this.Options.NumCoupledConstraints
                if isempty(this.ConstraintModels{j})
                    this.ModelFeasible = false(height(this.XTrace),1);
                    break
                end
                [m,e,~,details] = this.ConstraintModels{j}.predict(this.encode(this.XTrace(inBounds,:)));
                probability = icl.constraintProbability(m,e,details.Nu);
                this.ModelFeasible(inBounds) = this.ModelFeasible(inBounds) & ...
                    probability>=1-this.Options.CoupledConstraintTolerances(j);
            end
            if ~isempty(this.Options.MinConstraintProbability)
                this.ModelFeasible = this.ModelFeasible & ...
                    this.EstimatedFeasibility>=this.Options.MinConstraintProbability;
            end
            if ~isempty(this.XTrace)
                eligible = this.ModelFeasible & this.pointsInBounds(this.XTrace);
                indices = find(eligible);
                if isempty(indices)
                    this.IndexOfMinimumTrace(end) = NaN;
                    this.ObjectiveMinimumTrace(end) = Inf;
                else
                    [best,k] = min(this.ObjectiveTrace(indices));
                    this.IndexOfMinimumTrace(end) = indices(k);
                    this.ObjectiveMinimumTrace(end) = best;
                end
            end
            if nnz(valid)>=2
                visited = this.XTrace(valid & this.pointsInBounds(this.XTrace),:);
                if strcmp(this.ActiveSurrogate,'student-t') && isempty(this.Options.SurrogateFcn)
                    this.ObjectiveModel = icl.StudentTProcess(this.encode(visited), ...
                        this.ObjectiveTrace(valid & this.pointsInBounds(this.XTrace)),this.Options.IsObjectiveDeterministic);
                end
                [mVisited,~,~,details] = this.predictObjective(visited);
                this = this.activateFallback(details);
                eligible = valid & this.ModelFeasible;
                indices = find(valid & this.pointsInBounds(this.XTrace));
                this.EstimatedValues(indices(eligible(indices))) = mVisited(eligible(indices));
                this.EstimatedObjectiveMinimumTrace(end,1) = this.MinEstimatedObjective;
            end
            candidates = this.candidates();
            seeding = nnz(valid)<this.Options.NumSeedPoints;
            % Custom surrogate calls remain observable even during random seeding.
            if nnz(valid)>=2 && ~isempty(candidates) && ...
                    (~seeding || ~isempty(this.Options.SurrogateFcn))
                if ~seeding && this.Options.RefineAcquisition && ...
                        ~strcmp(this.Options.AcquisitionFunctionName,'lower-confidence-bound')
                    this.ProposalIncumbent = this.refineIncumbent(candidates);
                end
                [scores,details] = this.acquisitionScores(candidates);
                this = this.activateFallback(details);
                if ~seeding && this.Options.RefineAcquisition
                    candidates = this.refineCandidates(candidates,scores);
                    [scores,details] = this.acquisitionScores(candidates);
                    this = this.activateFallback(details);
                    candidates = this.polishCandidate(candidates,scores);
                    [scores,details] = this.acquisitionScores(candidates);
                    this = this.activateFallback(details);
                end
            else
                scores = zeros(height(candidates),1);
            end
            this.NextPoint = this.XTrace([],:);
            if ~isempty(candidates)
                if seeding
                    index = randi(this.Stream,height(candidates));
                else
                    [~,index] = max(scores);
                end
                this.NextPoint = candidates(index,:);
            end
        end

        function refined = refineCandidates(this,x,scores)
            %REFINECANDIDATES Resample a neighborhood around the top acquisition points.
            refined = x;
            if isempty(x) || numel(scores)==0
                return
            end
            [~,order] = sort(scores,'descend');
            count = min(3,numel(order));
            for k = 1:count
                center = icl.Domain.unitCoordinates(this.OptimizedVariables,x(order(k),:), ...
                    ~isempty(this.Options.ConditionalVariableFcn));
                for radius = [0.02 0.08]
                    local = min(1,max(0,center+radius*randn(this.Stream,1,numel(this.OptimizedVariables))));
                    point = icl.Domain.decode(this.OptimizedVariables,local);
                    point = this.applyConditional(point);
                    if this.feasible(point) && (~this.Options.IsObjectiveDeterministic || ...
                            ~ismember(point,this.XTrace,'rows'))
                        refined = unique([refined;point],'rows','stable');
                    end
                end
            end
        end

        function [model,values] = proposalModel(this)
            model = this;
            values = zeros(0,1);
            if ~isempty(this.ParallelPendingPoints)
                values = this.parallelImpute(this.ParallelPendingPoints);
                model.XTrace = [this.XTrace;this.ParallelPendingPoints];
                model.ObjectiveTrace = [this.ObjectiveTrace;values];
                if strcmp(this.ActiveSurrogate,'student-t')
                    valid = isfinite(model.ObjectiveTrace) & model.pointsInBounds(model.XTrace);
                    model.ObjectiveModel = icl.StudentTProcess( ...
                        model.encode(model.XTrace(valid,:)),model.ObjectiveTrace(valid), ...
                        this.Options.IsObjectiveDeterministic);
                end
            end
        end

        function value = refineIncumbent(this,candidates)
            value = NaN;
            visited = isfinite(this.ObjectiveTrace) & this.FeasibilityTrace & ...
                this.pointsInBounds(this.XTrace);
            if ~any(visited)
                return
            end
            model = this.proposalModel();
            [means] = model.predictObjective(this.XTrace(visited,:));
            value = min(means);
            feasible = this.modelFeasibleAt(candidates);
            candidates = candidates(feasible,:);
            if isempty(candidates)
                return
            end
            [means] = model.predictObjective(candidates);
            candidates = this.refineCandidates(candidates,-means);
            candidates = candidates(this.modelFeasibleAt(candidates),:);
            [means] = model.predictObjective(candidates);
            [best,index] = min(means);
            value = min(value,best);
            if strcmp(this.ActiveSurrogate,'student-t') && isempty(this.Options.SurrogateFcn)
                start = icl.Domain.unitCoordinates(this.OptimizedVariables,candidates(index,:), ...
                    ~isempty(this.Options.ConditionalVariableFcn));
                settings = optimset('Display','off','MaxIter',20,'MaxFunEvals',100);
                [~,best] = fminsearch(@(u) this.incumbentScore(model,u),start,settings);
                value = min(value,best);
            end
        end

        function value = incumbentScore(this,model,u)
            point = icl.Domain.decode(this.OptimizedVariables,min(1,max(0,u)));
            point = this.applyConditional(point);
            if this.modelFeasibleAt(point)
                value = model.predictObjective(point);
            else
                value = Inf;
            end
        end

        function polished = polishCandidate(this,x,scores)
            %POLISHCANDIDATE Short numerical polish for Student-t only.
            polished = x;
            if ~strcmp(this.ActiveSurrogate,'student-t') || ~isempty(this.Options.SurrogateFcn) || ...
                    isempty(x) || numel(scores)==0
                return
            end
            [~,index] = max(scores);
            start = icl.Domain.unitCoordinates(this.OptimizedVariables,x(index,:), ...
                ~isempty(this.Options.ConditionalVariableFcn));
            objective = @(u) this.polishScore(u);
            settings = optimset('Display','off','MaxIter',20,'MaxFunEvals',100);
            [u,~] = fminsearch(objective,start,settings);
            u = min(1,max(0,u));
            point = icl.Domain.decode(this.OptimizedVariables,u);
            point = this.applyConditional(point);
            if this.feasible(point) && (~this.Options.IsObjectiveDeterministic || ...
                    ~ismember(point,this.XTrace,'rows'))
                polished = unique([polished;point],'rows','stable');
            end
        end

        function score = polishScore(this,u)
            point = icl.Domain.decode(this.OptimizedVariables,min(1,max(0,u)));
            point = this.applyConditional(point);
            if ~this.feasible(point)
                score = Inf;
            else
                score = -this.acquisitionScores(point);
            end
        end

        function x = candidates(this)
            %CANDIDATES Sample global and local points and enforce domain eligibility.
            %   X = CANDIDATES(R) returns a typed table of eligible unique proposals.
            %   It is empty after 20 unsuccessful sampling attempts.
            incumbent = this.XAtMinObjective;
            if ~this.Options.IsObjectiveDeterministic && ~isempty(this.XAtMinEstimatedObjective)
                incumbent = this.XAtMinEstimatedObjective;
            end
            x = icl.sampleCandidates(this.OptimizedVariables,this.Options, ...
                this.Stream,this.XTrace,incumbent);
        end

    end
    methods (Hidden)
        function [this,stopped] = runParallel(this,pool,evaluationLimit,previousElapsed,timer,stopped,pending)
            %RUNPARALLEL Submit objective evaluations while reserving each pending slot.
            if stopped
                return
            end
            this.StopReason = '';
            this.ParallelPendingPoints = this.XTrace([],:);
            if nargin<7
                pending = icl.PendingFutures(pool);
            end
            pendingPoints = this.XTrace([],:);
            pendingTimers = {};
            objective = this.ObjectiveFcn;

            workerCount = pool.NumWorkers;
            if isempty(this.Options.MinWorkerUtilization)
                targetPending = max(1,floor(0.8*workerCount));
            elseif this.Options.MinWorkerUtilization<1
                targetPending = max(1,floor(this.Options.MinWorkerUtilization*workerCount));
            else
                targetPending = min(workerCount,max(1,round(this.Options.MinWorkerUtilization)));
            end
            targetPending = min(workerCount,targetPending);

            cleanup = onCleanup(@() pending.cleanup());
            while ~stopped
                if this.NumObjectiveEvaluations>=evaluationLimit
                    break
                end
                if toc(timer)>=this.Options.MaxTime && ...
                        ~(this.NumObjectiveEvaluations==0 && isempty(pendingPoints) && evaluationLimit>0)
                    this.StopReason = 'MaxTime';
                    pending.cancel();
                    break
                end
                available = evaluationLimit-this.NumObjectiveEvaluations-numel(pendingTimers);
                fillIdle = numel(pendingTimers)<targetPending;
                modelSubmitted = false;
                while fillIdle && numel(pendingTimers)<workerCount && available>0
                    point = this.XTrace([],:);
                    n = this.NumObjectiveEvaluations+numel(pendingTimers);
                    if ~this.HasPriorData && isempty(this.Options.InitialObjective) && ...
                            n<height(this.Options.InitialX)
                        point = this.Options.InitialX(n+1,:);
                    elseif ~modelSubmitted && ~isempty(this.NextPoint) && ...
                            ~ismember(this.NextPoint,pendingPoints,'rows')
                        point = this.NextPoint;
                        modelSubmitted = true;
                    else
                        batch = this.parallelRandomCandidates();
                        if ~isempty(batch)
                            point = batch(1,:);
                        end
                    end
                    if isempty(point)
                        break
                    end
                    point = this.applyConditional(point);
                    if ismember(point,pendingPoints,'rows') && ...
                            this.Options.IsObjectiveDeterministic
                        break
                    end
                    pending.submit(objective,point,this.Options.NumCoupledConstraints);
                    pendingPoints = [pendingPoints;point]; %#ok<AGROW>
                    pendingTimers{end+1,1} = tic; %#ok<AGROW>
                    this.ParallelPendingPoints = pendingPoints;
                    available = evaluationLimit-this.NumObjectiveEvaluations-numel(pendingTimers);
                end
                this.ParallelPendingPoints = pendingPoints;

                if pending.count()==0
                    if isempty(this.StopReason)
                        this.StopReason = 'CandidatePoolExhausted';
                        warning('tabularopt:CandidatePoolExhausted', ...
                            'No eligible candidate found; domain may be exhausted or constraints too restrictive.');
                    end
                    break
                end

                try
                    timeout = max(0,this.Options.MaxTime-toc(timer));
                    [index,result] = pending.fetch(timeout);
                catch exception
                    pending.cleanup();
                    if isprop(exception,'cause') && ~isempty(exception.cause)
                        throw(exception.cause{1});
                    end
                    rethrow(exception);
                end
                if isempty(index)
                    this.StopReason = 'MaxTime';
                    pending.cancel();
                    break
                end
                point = pendingPoints(index,:);
                jobTimer = pendingTimers{index};
                seconds = result.Elapsed;
                iterationSeconds = toc(jobTimer);
                this = this.record(point,result.Value,result.Constraints, ...
                    result.UserData,seconds,iterationSeconds);
                pending.remove(index);
                pendingPoints(index,:) = [];
                pendingTimers(index,:) = [];
                this.ParallelPendingPoints = pendingPoints;

                this.TotalElapsedTime = previousElapsed+toc(timer);
                this.ElapsedTimeTrace(end) = this.TotalElapsedTime;
                this.IterationTimeTrace(end) = iterationSeconds;
                this = this.refresh();
                this.ParallelPendingPoints = pendingPoints;
                stopped = this.notify('iteration');
                if stopped
                    this.StopReason = 'OutputFcn';
                elseif toc(timer)>=this.Options.MaxTime
                    this.StopReason = 'MaxTime';
                end
                if ~isempty(this.StopReason)
                    pending.cancel();
                    pendingPoints = pendingPoints([],:);
                    pendingTimers = {};
                    this.ParallelPendingPoints = pendingPoints;
                    break
                end
                if this.NumObjectiveEvaluations>=evaluationLimit
                    pending.cancel();
                    pendingPoints = pendingPoints([],:);
                    pendingTimers = {};
                    this.ParallelPendingPoints = pendingPoints;
                    break
                end
            end
            pending.cancel();
            this.ParallelPendingPoints = this.XTrace([],:);
            this.ProposalIncumbent = NaN;
        end

    end
    methods (Access=private)
        function batch = parallelRandomCandidates(this)
            trace = [this.XTrace;this.ParallelPendingPoints];
            batch = icl.sampleCandidates(this.OptimizedVariables,this.Options, ...
                this.Stream,trace,this.XTrace([],:));
            if ~isempty(this.ParallelPendingPoints)
                batch = batch(~ismember(batch,this.ParallelPendingPoints,'rows'),:);
            end
            if ~isempty(batch)
                batch = batch(randperm(this.Stream,height(batch)),:);
            end
        end

        function values = parallelImpute(this,points)
            %PARALLELIMPUTE Estimate in-flight objective values for acquisition.
            values = nan(height(points),1);
            finiteValues = this.ObjectiveTrace(isfinite(this.ObjectiveTrace) & ...
                this.pointsInBounds(this.XTrace));
            if isempty(finiteValues)
                values(:) = 0;
            elseif strcmp(this.Options.ParallelMethod,'max-observed')
                values(:) = max(finiteValues);
            elseif strcmp(this.Options.ParallelMethod,'min-observed')
                values(:) = min(finiteValues);
            else
                if numel(finiteValues)>=2
                    [m] = this.predictObjective(points);
                    values = m;
                else
                    values(:) = mean(finiteValues);
                end
                if strcmp(this.Options.ParallelMethod,'clipped-model-prediction')
                    values = min(max(values,min(finiteValues)),max(finiteValues));
                end
            end
        end

        function valid = feasible(this,x)
            %FEASIBLE Evaluate the vectorized deterministic XConstraintFcn.
            %   TF = FEASIBLE(R,X) is an N-by-1 logical mask for N-row table X.
            valid = icl.Domain.feasible(x,this.Options.XConstraintFcn);
        end

        function matrix = encode(this,x)
            %ENCODE Validate table domains and encode log values and category codes.
            %   A = ENCODE(R,X) returns an N-by-D double matrix. Numeric log
            %   columns become log values; categories become zero-based codes.
            if ~isempty(x) && ~isempty(this.Options.ConditionalVariableFcn)
                x = this.applyConditional(x);
            end
            matrix = icl.Domain.encode(this.OptimizedVariables,x, ...
                ~isempty(this.Options.ConditionalVariableFcn));
        end

        function x = decode(this,u)
            %DECODE Convert unit search coordinates into a typed objective table.
            %   X = DECODE(R,U) maps an N-by-D matrix in [0,1] to variable domains,
            %   rounding integer values and selecting declared categories.
            x = icl.Domain.decode(this.OptimizedVariables,u);
        end

        function seconds = meanTime(this)
            %MEANTIME Average measured evaluation times, excluding supplied labels.
            %   T = MEANTIME(R) is a positive scalar in seconds, or 1 if untimed.
            times = this.ObjectiveEvaluationTimeTrace;
            seconds = 1;
            valid = isfinite(times) & times>0 & isfinite(this.ObjectiveTrace) & ...
                this.pointsInBounds(this.XTrace);
            if any(valid)
                seconds = max(mean(times(valid)),eps);
            end
        end

        function stop = notify(this,state)
            %NOTIFY Invoke output and plot callbacks using BAYESOPT-style states.
            %   STOP = NOTIFY(R,STATE) combines logical stop requests from output
            %   callbacks, then updates plots. STATE is initial/iteration/done.
            stop = false;
            callbacks = this.Options.OutputFcn;
            if isa(callbacks,'function_handle')
                callbacks = {callbacks};
            end
            for k = 1:numel(callbacks)
                requested = callbacks{k}(this,state);
                assert(islogical(requested) && isscalar(requested), ...
                    'tabularopt:OutputFcnReturn','OutputFcn must return a logical scalar.');
                stop = stop || requested;
            end
            callbacks = this.Options.PlotFcn;
            if isa(callbacks,'function_handle')
                callbacks = {callbacks};
            end
            if (ischar(callbacks) || isstring(callbacks)) && strcmp(string(callbacks),'all')
                callbacks = {@plotMinObjective,@plotObjectiveModel,@plotAcquisitionFunction, ...
                    @plotElapsedTime,@plotObjectiveEvaluationTime};
            end
            for k = 1:numel(callbacks)
                this.invokePlot(callbacks{k},state);
            end
        end

        function invokePlot(this,callback,state)
            %INVOKEPLOT Dispatch familiar plot names or call a custom plot function.
            %   INVOKEPLOT(R,F,STATE) adapts the five supported BAYESOPT plot
            %   callback names to this class; other handles F receive (R,STATE).
            name = func2str(callback);
            known = {'plotMinObjective','plotObjectiveModel','plotAcquisitionFunction', ...
                'plotElapsedTime','plotObjectiveEvaluationTime','plotConstraintModels','plotObjective'};
            if ismember(name,known)
                feval(name,this,state);
            elseif strcmp(name,'plotConstraintModels') || strcmp(name,'plotObjective')
                feval('plotObjectiveModel',this,state);
            elseif strcmp(name,'assignInBase')
                assignin('base',this.Options.SaveVariableName,this);
            elseif strcmp(name,'saveToFile')
                assert(~isempty(this.Options.SaveFileName),'tabularopt:SaveFileName', ...
                    'SaveFileName is required when using @saveToFile.');
                saved = struct();
                saved.(this.Options.SaveVariableName) = this;
                save(this.Options.SaveFileName,'-struct','saved');
            else
                callback(this,state);
            end
        end
    end
end
