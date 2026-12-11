function Results = tabularopt(ObjectiveFcn, VariableDescriptions, varargin)
%TABULAROPT Minimize an expensive objective using EpICL or a Student-t process.
%   RESULTS = TABULAROPT(FUN,VARS) searches for a global minimum and returns an
%   InContextLearningOptimization value object containing observations,
%   predictions, best points and timing traces. The objective is minimized,
%   not maximized. The pretrained model is never fitted by gradient descent.
%
%   Input arguments:
%       FUN  - Function handle called with a 1-by-D table X. X variable names
%              match VARS. Numeric columns are double; category columns are
%              categorical. Supported objective signatures are:
%                  Y = FUN(X)
%                  [Y,C] = FUN(X)
%                  [Y,C,USERDATA] = FUN(X)
%              C is a real vector with NumCoupledConstraints entries; C<=0
%              denotes feasibility. C must be empty when that count is zero.
%              Y must be a real numeric scalar. Nonfinite Y is recorded with
%              a warning and excluded from the model. Exceptions propagate.
%              USERDATA is arbitrary data stored in Results.UserDataTrace.
%              Variable-output functions are called for two outputs when
%              constraints are configured, otherwise one output.
%       VARS - Nonempty optimizableVariable vector with unique names. Real,
%              integer, categorical and log-transformed domains are supported.
%              Conditional variables may use missing values for inactive entries.
%
%   RESULTS = TABULAROPT(FUN,VARS,NAME,VALUE,...) sets these options:
%
%   Search and stopping:
%       MaxObjectiveEvaluations - Positive integer total evaluation budget,
%           including supplied InitialObjective values. Default: 30.
%       MaxTime - Nonnegative wall-clock time limit in seconds, or Inf. Includes
%           inference and callbacks. An objective already running is not
%           interrupted. Each RESUME call starts a new time limit. Default: Inf.
%       NumSeedPoints - Positive integer. Choose random proposals until this many
%           finite observations exist. EpICL can predict after two. Default: 4.
%       IsObjectiveDeterministic - Logical scalar. True excludes previously
%           evaluated points from proposals; false allows repeats. Default: true.
%       AcquisitionFunctionName - One of:
%           'expected-improvement'
%           'expected-improvement-plus'
%           'expected-improvement-per-second'
%           'expected-improvement-per-second-plus' (default)
%           'lower-confidence-bound'
%           'probability-of-improvement'
%           EI/PI use quadrature over the conditional-mean posterior, not
%           observation noise. PI subtracts the predicted noise SD from the
%           improvement target. Custom surrogate moments use a normal
%           approximation. Per-second scores use a fitted log-time Student-t
%           process. LCB is fixed at 2*epistemicSD-mu.
%       ExplorationRatio - Finite nonnegative scalar. Plus variants use
%           Bull amplitude inflation for over-exploited EpICL/Student-t
%           proposals. Kumo-Epi and custom surrogates retain the
%           epistemic-score penalty fallback. LCB does not apply
%           ExplorationRatio. Default: 0.5.
%       NumCandidates - Integer >= 2 controlling global/local random search
%           pool size. The acquisition is not maximized exactly. Default: 128.
%           EpICL queries are limited to 256 rows, including refinement points.
%       RefineAcquisition - Refine the model-feasible EI/PI incumbent and
%           candidate pool, with Student-t local polishing. Default false.
%       RandomSeed - Integer in [0,2^32-1] for an isolated proposal RNG.
%           Does not seed the objective or change MATLAB's RNG. Default: 0.
%
%   Initial observations and constraints:
%       InitialX - N-by-D typed table matching VARS. If no prior-data arrays
%           are supplied, these points are evaluated first. N cannot exceed
%           the evaluation budget. Default: [].
%       InitialObjective - Real N-by-1 numeric column of precomputed values.
%           Requires matching InitialX. Omitted prior timings and error labels
%           are unknown (NaN). Default: [].
%       XConstraintFcn - Function handle TF = F(X), where X is an N-by-D
%           table and TF an N-by-1 logical feasibility mask. Called on batches
%           of proposed points; should be vectorized and fast. Default: [].
%       NumCoupledConstraints - Nonnegative integer count of objective-returned
%           inequalities. Independent Student-t models estimate C<=0. Default: 0.
%       AreCoupledConstraintsDeterministic - Logical scalar or one flag per
%           constraint. True fixes its noise nugget near zero. Default: true.
%       CoupledConstraintTolerances - Per-constraint feasibility tolerances in
%           [0,1], default 0.01 each. The implicit error tolerance is 0.01.
%       Alpha - One-sided upper-confidence quantile parameter in (0,1). Default: 0.01.
%       MinConstraintProbability - Deprecated optional legacy joint-probability
%           floor. Supplying it warns and adds an eligibility floor.
%       InitialConstraintViolations - Real N-by-C matrix for prior coupled
%           constraints; omitted values are unknown. Default: [].
%       InitialErrorValues - N-by-1 prior error labels (-1, 1 or NaN).
%       InitialUserData - N-element cell vector of prior user data.
%       InitialObjectiveEvaluationTimes, InitialIterationTimes - N-by-1
%           prior timings. Missing iteration times are backfilled from
%           available objective times. Omitted prior data is unknown.
%
%   Output and plotting:
%       OutputFcn - Function handle or cell of handles STOP = F(RESULTS,STATE).
%           STATE is 'initial', 'iteration' or 'done'. STOP must be a logical
%           scalar; true stops after the current evaluation. Default: [].
%       PlotFcn - Handle or cell of handles F(RESULTS,STATE). Familiar callbacks
%           @plotMinObjective, @plotObjectiveModel, @plotAcquisitionFunction,
%           @plotElapsedTime and @plotObjectiveEvaluationTime update figures.
%           Custom callbacks are also supported. Plotting is opt-in: default [].
%       Verbose - 0 suppresses output; 1 or 2 prints evaluations. Default: 1.
%
%   Surrogate and execution:
%       SurrogateModel - 'epicl' (default), 'kumo-epi' or 'student-t'.
%           Kumo-Epi uses Kumo's small-regressor quantiles as its marginal
%           law and EpICL's t copula for dependence and uncertainty split.
%           It selects the small, non-latent model. Student-t fits a CPU
%           process without neural models, MEX or Python.
%       FallbackModel - 'student-t' (default) or 'none'. Neural-surrogate
%           inference failures warn and switch to Student-t for later iterations.
%           Results.ActiveSurrogate and FallbackReason report the switch.
%           'none' propagates the original error, including strict GPU errors.
%       ModelSize - 'large' (default) or 'small'. Selects the pretrained
%           EpICL L or S trunk. Kumo-Epi requires 'small'.
%       Latent - Logical scalar, default false. True uses EpICL-Lat with
%           32 fixed, evidence-weighted latent draws and additional runtime.
%       ModelFile - Optional character vector or string path to an exported
%           ONNX model and its same-basename JSON metadata. Default empty:
%           choose the installed model from SurrogateModel, ModelSize and
%           Latent. A nonempty ModelFile overrides ModelSize and Latent, and
%           its metadata must match SurrogateModel.
%       ExecutionEnvironment - 'auto' (default), 'cpu' or 'gpu'. Auto tries
%           CUDA neural inference and warns/falls back to CPU on initialization
%           failure. Explicit gpu errors if unavailable. MATLAB posterior
%           conditioning remains on CPU even when the neural head uses CUDA.
%           With FallbackModel='student-t', strict GPU failure can activate
%           the warned CPU Student-t fallback instead of propagating.
%       SurrogateFcn - Optional explicit custom [M,E,A] = F(XC,YC,XQ), using
%           numeric encoded context/query matrices and objective column YC.
%           Outputs must be finite Q-by-1 columns: mean M, nonnegative
%           epistemic SD E and noise SD A in objective units. Default [] uses
%           real pretrained EpICL. A custom surrogate overrides SurrogateModel;
%           its errors and invalid outputs never activate automatic fallback.
%
%   Compatibility placeholders:
%       UseParallel - Logical scalar. True uses an existing parallel pool for
%           ObjectiveFcn evaluations and falls back to serial when no pool exists.
%           Default false.
%       ParallelMethod - In-flight objective imputation method:
%           'clipped-model-prediction' (default), 'model-prediction',
%           'max-observed', or 'min-observed'.
%       MinWorkerUtilization - When pending jobs fall below this threshold,
%           fill idle workers. An integer specifies a worker count; a value in
%           (0,1) specifies pool utilization. Default: floor(0.8*pool.NumWorkers).
%       ConditionalVariableFcn - Sets inactive/required variable values before
%           constraint and objective evaluation (default []). Optimize=false
%           variables are omitted from traces and objective tables.
%       Other BAYESOPT options are rejected rather than silently ignored.
%
%   Output argument:
%       RESULTS - InContextLearningOptimization with read-only options,
%           XTrace, ObjectiveTrace, user data, timing traces, observed and
%           estimated feasible visited minima, ConstraintsTrace, NextPoint,
%           ActiveSurrogate, FallbackReason and StopReason. Estimated minima
%           require two finite observations and a probability-qualified point.
%           RESUME uses an additional-evaluation budget, matching BAYESOPT;
%           this entry point uses a total budget including initial observations.
%
%   Example:
%       v = optimizableVariable('x',[-2 2]);
%       r = tabularopt(@(t) (t.x-0.3)^2,v,'MaxObjectiveEvaluations',15, ...
%           'PlotFcn',{@plotMinObjective,@plotObjectiveModel});
%       [mu,epistemicSD,noiseSD] = predictObjective(r,r.XTrace);
%       r = resume(r,'MaxObjectiveEvaluations',25);
%
%   See also InContextLearningOptimization, optimizableVariable, build_mex.

Results = InContextLearningOptimization(ObjectiveFcn, VariableDescriptions, varargin{:});
end
