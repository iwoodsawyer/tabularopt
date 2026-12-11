%EXAMPLE_HARTMANN6 Compare EpICL, BAYESOPT and random search in six dimensions.
%   Run this script after installing models/runtime and building the MEX.
%   Requires Statistics and Machine Learning Toolbox. Uses 10 paired seeds
%   and 60 evaluations per method, with eight shared initial observations.
%   Creates hartmannRuns, hartmannSummary, hartmannPaired and hartmannHistory,
%   plus a comparison figure. Real model errors are not replaced by a fallback.
%   MATLAB implementation and plotting remain on CPU; neural inference uses
%   the device actually reported in hartmannRuns.Device.
%   See also hartmann6, benchmark_tabularopt.

%% 1. A landscape with six knobs
% Imagine six adjustable settings, each between zero and one. Hartmann-6 maps
% them to one score. We want the LOWEST score, so negative values are good.
% It contains several valleys: finding one valley does not prove it is best.
% Its known best score is about -3.322368, unlike real experiments where the
% best possible answer is usually unknown. The standard function is described
% at https://www.sfu.ca/~ssurjano/hart6.html; it is unscaled and has no noise.
referencePoint = [0.20169 0.150011 0.476874 0.275332 0.311652 0.6573];
fprintf('Hartmann-6 reference score: %.6f\n',hartmann6(referencePoint));

%% 2. Give each method the same information
% Every seed defines eight shared starting settings and measurements.
% Each method then gets 52 more measurements: 60 TOTAL, not 60 additional.
% EpICL S/L use pretrained models; bayesopt fits a Gaussian process.
% Random search guesses uniformly in the cube. Repeat ten seeds so a single
% lucky guess is not the entire comparison. The same initial data and EI
% acquisition name are used, but the algorithms/search effort are not equal.
[hartmannRuns,hartmannSummary,hartmannPaired,hartmannHistory] = ...
    benchmark_tabularopt('Problem','hartmann6','Seeds',1:10,'Budget',60, ...
    'NumCandidates',64,'Devices',{'auto'});

%% 3. Read quality separately from runtime
% BestObjective is the lowest score reached in a run. A more negative value
% is better. The mean summarizes ten runs; SD measures variation across seeds,
% not uncertainty in a population-wide performance claim.
% Wins/ties/losses compare final scores with bayesopt on the SAME seed.
% The objective is cheap: model/scoring overhead dominates these timings.
% GPU acceleration of the neural network does not make the whole optimizer
% GPU-only, nor guarantee a faster end-to-end search.
disp(hartmannSummary);
disp(hartmannPaired);
icl.plotBenchmark(hartmannSummary,hartmannHistory);

%% 4. What this experiment can and cannot show
% A lower score means better search quality at this fixed measurement budget.
% It does not prove a globally optimal solution, or superiority on other
% problems. A cheap synthetic function is useful for correctness and search
% comparisons, but is not evidence that an expensive real experiment is faster.
% Initial measurements, model warm-up and random proposal generation are outside
% search timers for consistency with the radar benchmark. Plots are not timed.
% To explore a different budget, call benchmark_tabularopt explicitly and keep
% the seed set and initial-data rule the same for every compared method.
