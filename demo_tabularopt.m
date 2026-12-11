%DEMO_TABULAROPT Find a low point on a curve using a small measurement budget.
%   Run after tools/setup.ps1. Inputs: none. Outputs: RESULTS (the completed
%   optimization), mean/uncertainty columns and diagnostic figures.
%   The script restores MATLAB's original random-number state.
%
%   Imagine a lab experiment controlled by a knob x between -3 and 3. Each
%   measurement costs time and contains noise. We want a small response, but
%   can take only 12 measurements. tabularopt suggests where to measure next.

demoRoot = fileparts(mfilename('fullpath'));
addpath(demoRoot);
originalRng = rng;
restoreRng = onCleanup(@() rng(originalRng));
rng(7);

%% 1. Describe the knob and the measurement
% optimizableVariable gives the name and allowed range. The measurement
% function receives a one-row table, so the knob value is point.x.
variable = optimizableVariable('x',[-3 3]);

%% 2. Search using the real pretrained EpICL model
% First gather random measurements. After that, the model balances trying a
% promising location (exploitation) against reducing uncertainty (exploration).
% 'auto' uses CUDA when available; otherwise it warns and runs on CPU.
results = tabularopt(@noisyMeasurement,variable, ...
    'MaxObjectiveEvaluations',12,'NumCandidates',32,'RandomSeed',7, ...
    'ExecutionEnvironment','auto','AcquisitionFunctionName','expected-improvement-plus', ...
    'PlotFcn',{@plotMinObjective,@plotObjectiveModel,@plotAcquisitionFunction});
disp(results.XAtMinObjective);
fprintf('Smallest measured response: %.4f\n',results.MinObjective);
fprintf('This is a noisy measurement, not a guarantee of the true minimum.\n');

%% 3. Distinguish two kinds of uncertainty
% Epistemic uncertainty: we have not measured enough to know the true curve.
% Noise uncertainty: repeated measurements differ even at the same location.
% More data can reduce the first; the second describes the experiment itself.
gridPoints = table(linspace(-3,3,61)','VariableNames',{'x'});
[meanPrediction,epistemic,noise] = predictObjective(results,gridPoints);
figure('Name','Understanding measurements and uncertainty');
tiledlayout(1,2);
nexttile; plot(results);
title('Best response found so far');
nexttile; hold on;
plot(gridPoints.x,trueResponse(gridPoints.x),'k--','DisplayName','True curve (demo only)');
plot(gridPoints.x,meanPrediction,'b','DisplayName','Model average prediction');
plot(gridPoints.x,meanPrediction+1.96*epistemic,'b:','DisplayName','Uncertainty about curve');
plot(gridPoints.x,meanPrediction-1.96*epistemic,'b:','HandleVisibility','off');
plot(gridPoints.x,meanPrediction+1.96*hypot(epistemic,noise),'r:', ...
    'DisplayName','Curve uncertainty + measurement noise');
plot(gridPoints.x,meanPrediction-1.96*hypot(epistemic,noise),'r:','HandleVisibility','off');
scatter(results.XTrace.x,results.ObjectiveTrace,25,'filled','DisplayName','Actual measurements');
xlabel('Knob setting x'); ylabel('Measured response');
legend('Location','best'); grid on;
% +/-1.96 SD bands are approximate normal-based bands. They are not exact
% EpICL probability intervals. The true curve is known only in this simulation.
clear restoreRng

function value = noisyMeasurement(point)
%NOISYMEASUREMENT Simulate one noisy lab measurement at a knob setting.
%   VALUE = NOISYMEASUREMENT(POINT) uses POINT.x from a one-row table and
%   returns a real scalar response. Noise increases with distance from zero.
value = trueResponse(point.x)+0.15*(1+abs(point.x))*randn;
end

function value = trueResponse(x)
%TRUERESPONSE Evaluate the noise-free curve used only for demo visualization.
%   VALUE = TRUERESPONSE(X) preserves the numeric input's size. The optimizer
%   cannot access this curve directly: it sees only noisyMeasurement outputs.
value = sin(3*x)+(x/3).^2;
end
