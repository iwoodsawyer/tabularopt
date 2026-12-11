% Development-only MathWorks example workflow compatibility checks.
%
% Run from the project folder:
%   addpath(fullfile(pwd,'dev','bayesopt_examples'));
%   [results,catalog] = run_bayesopt_examples('ExecutionEnvironment','cpu');
%
% run_bayesopt_examples     - Run original workflow adaptations and save failures.
% bayesopt_example_catalog  - Inventory all ten examples on the referenced page.
% TestBayesoptExamples      - Check three Bayesian workflows on both surrogates.
%
% Scope: the Model Building and Assessment examples page inspected 2026-12-07.
% Only three entries use Bayesian/hyperparameter optimization. The catalog
% explicitly identifies the other seven as outside the optimizer-test scope.
% These are independently written, small synthetic-data adaptations, not
% copies or executions of MathWorks example scripts. They test API behavior,
% model fitting, objective values and predictions, not matching optima or
% large-data performance.
%
% Automatic fitrauto/fitr* OptimizeHyperparameters integration, ASHA, parallel
% optimization and conditional variables are not supported by tabularopt.
% Model selection/tuning is therefore expressed as explicit objective
% functions. Tests verify that incompatible options fail rather than vanish.
%
% Real EpICL inference uses FallbackModel='none': a broken model/MEX/device
% fails the tests instead of silently substituting the Student-t surrogate.
% Student-t tests run separately. Tall-array tests actually call fitckernel
% with tall training/validation arrays; missing capabilities fail visibly.
% Tall evaluation uses local MATLAB, without starting a parallel pool, and
% restores the caller's mapreduce execution mode afterwards.
%
% This folder is excluded from git-archive/GitHub source archives via
% .gitattributes export-ignore. Omit it from manual File Exchange packages.
% It is outside the normal run_tests folder and the release model assets.
% Generated CSV and JUnit diagnostics stay in ignored results/.
