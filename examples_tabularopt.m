%EXAMPLES_TABULAROPT Design a solar-home battery, then tune a radar classifier.
%   Run after tools/setup.ps1. Inputs: none. Outputs: EXAMPLERESULTS (the
%   battery optimization), BATTERYSIMULATION (hourly energy flows),
%   BATTERYSUMMARY (daily costs), BENCHMARK, SUMMARY, PAIRED, HISTORY,
%   benchmark CSV files and plots. Battery data are synthetic.
%
%   Question: can we classify radar returns well without trying thousands of
%   combinations? A support-vector machine (SVM) has two settings to choose:
%       BoxConstraint - How strongly to penalize mistakes during training.
%       KernelScale   - How broadly each training point influences predictions.
%   We minimize validation error: 0.05 means 5 percent of validation examples
%   were classified incorrectly. Lower is better.

%% 1. Design a battery for a home with rooftop solar
% Solar panels produce most energy around noon, but this home uses most
% electricity in the evening, when buying from the grid is expensive.
% A battery shifts solar energy to the evening. Bigger is not always better:
% capacity costs money, energy is lost during charging/discharging, and use
% wears out the battery. We minimize their combined cost in dollars per day.
%
% Capacity is the battery size in kWh, NOT its power rating in kW.
% Reserve is the fraction held back before 17:00 for the expensive evening.
% The objective receives a table row; each evaluation simulates one day.
%
% Three useful units:
%   kW     = power, the rate of using or producing energy.
%   kWh    = energy; a 2 kW appliance running for one hour uses 2 kWh.
%   $/kWh  = price; 2 kWh at $0.50/kWh costs $1.00.
% For example, Capacity=8 and Reserve=0.5 means an 8 kWh battery with
% 4 kWh saved for the evening. Capacity is a design decision; reserve is
% a control decision about WHEN to use the stored energy.
%
% How the search learns:
%   1. Try four starting designs and calculate their daily costs.
%   2. Give their settings and costs to the pretrained EpICL model.
%   3. Predict which untried designs look promising or uncertain.
%   4. Simulate a suggested design and repeat, up to 24 evaluations total.
% The model proposes experiments; the simulator, not the model, supplies
% the measured cost. A small budget finds a candidate, not a proven optimum.
exampleRoot = fileparts(mfilename('fullpath'));
addpath(exampleRoot);
variables = [optimizableVariable('Capacity',[1 14]), ...
    optimizableVariable('Reserve',[0 0.8])];
exampleResults = tabularopt(@batteryCost,variables, ...
    'MaxObjectiveEvaluations',24,'NumSeedPoints',4,'IsObjectiveDeterministic',true, ...
    'NumCandidates',64,'RandomSeed',3,'Verbose',0, ...
    'ExecutionEnvironment','auto','PlotFcn',@plotMinObjective);
bestDesign = exampleResults.XAtMinObjective;
batterySimulation = simulateBattery(bestDesign.Capacity,bestDesign.Reserve);
noBattery = simulateBattery(0,0);
batterySummary = table(["Solar without battery";"Optimized solar + battery"], ...
    [noBattery.GridCost;batterySimulation.GridCost], ...
    [noBattery.CapacityCost;batterySimulation.CapacityCost], ...
    [noBattery.WearCost;batterySimulation.WearCost], ...
    [noBattery.TotalCost;batterySimulation.TotalCost], ...
    'VariableNames',{'Design','GridCost','CapacityCost','WearCost','TotalDailyCost'});
fprintf('Best battery design found with %d simulated days:\n', ...
    exampleResults.NumObjectiveEvaluations);
disp(exampleResults.XAtMinObjective);
disp(batterySummary);
fprintf('Daily saving versus solar without a battery: $%.2f.\n', ...
    noBattery.TotalCost-batterySimulation.TotalCost);

figure('Name','Solar-home battery: where does the energy go?');
tiledlayout(2,2);
nexttile;
plot(batterySimulation.Hours,batterySimulation.Load,'k-'); hold on;
plot(batterySimulation.Hours,batterySimulation.Solar,'Color',[0.85 0.55 0]);
xlabel('Hour of day'); ylabel('Average power (kW)');
legend('Home demand','Solar generation','Location','best'); grid on;
title('Synthetic sunny-day demand and solar');
nexttile;
stairs(0:24,batterySimulation.StoredEnergy,'LineWidth',1.5);
yline(bestDesign.Capacity*bestDesign.Reserve,'--','Evening reserve');
xline(17,':','Peak price starts');
xlabel('Hour of day'); ylabel('Stored energy (kWh)'); grid on;
title('Store sunlight for the evening');
nexttile;
stairs(batterySimulation.Hours,noBattery.GridImport,'k--'); hold on;
stairs(batterySimulation.Hours,batterySimulation.GridImport,'b-');
yyaxis right;
stairs(batterySimulation.Hours,batterySimulation.BuyPrice,'r:');
ylabel('Electricity price ($/kWh)');
yyaxis left; ylabel('Grid import (kW)'); xlabel('Hour of day');
legend('Without battery','With battery','Buying price','Location','best'); grid on;
title('Avoid buying at expensive times');
nexttile;
bar(categorical(batterySummary.Design), ...
    [batterySummary.GridCost,batterySummary.CapacityCost,batterySummary.WearCost], ...
    'stacked');
ylabel('Daily cost ($)'); legend('Net grid cost','Capacity','Wear','Location','best');
title('Include ownership cost, not just the bill'); grid on;

% Both simulations start empty. Stored energy left at midnight receives no
% cash credit; no free initial charge or invented export income is included.
% Read the four panels from left to right:
%   Demand and solar: why does a battery help when production and use differ?
%   Stored energy: does the reserve move energy into the evening?
%   Grid imports: are purchases reduced during the $0.50/kWh peak period?
%   Costs: do the bill savings outweigh paying for the battery and its wear?
% TotalDailyCost = GridCost + CapacityCost + WearCost. GridCost subtracts
% income from exported solar. A negative saving means this design is worse
% than having no battery; optimization does not guarantee a financial gain.
% These are illustrative assumptions, not a real investment recommendation.
% A real design needs many days, measured tariffs and equipment constraints.
% A short budget does not guarantee the exact answer. For more measurements:
% exampleResults = resume(exampleResults,'MaxObjectiveEvaluations',10);
% This would perform up to TEN ADDITIONAL measurements.

%% 2. Move to a real radar-classification problem
% The ionosphere dataset contains radar measurements and two class labels.
% Five-fold cross-validation splits the rows into five groups. Train on four
% groups, validate on the remaining group, then repeat and average the error.
% Everyone uses the SAME groups, so comparisons are not caused by different
% random train/validation splits. These errors are tuning scores, not final
% test accuracy: a separate untouched dataset is needed for that claim.

%% 3. Give every search method the same number of chances
% Each method sees four identical starting measurements and can use at most
% 24 measurements in total. We repeat with ten different search seeds.
% tabularopt uses the pretrained EpICL model to suggest promising settings.
% bayesopt uses MATLAB's Gaussian-process model. Random search simply guesses.
% 'auto' tries GPU inference, with a warned CPU fallback if CUDA is unavailable.
% EpICL S/L use auto, and the Student-t surrogate runs on CPU.
% The table reports the actual device for each method.
% Warm-up and the four shared starting measurements are outside the timer.
[benchmark,summary,paired,history] = benchmark_tabularopt('Seeds',1:10,'Budget',24, ...
    'Devices',{'auto'},'NumCandidates',16,'IncludeStudentT',true);

%% 4. Read the results: quality and speed answer different questions
disp(benchmark);
disp(summary);
disp(paired);
fprintf('\nMultiply BestCVLoss by 100 to get validation error in percent.\n');
fprintf('WallSeconds includes the search model and classifier evaluations.\n');
fprintf('ObjectiveSeconds includes only the classifier evaluations.\n');
fprintf('A GPU is not necessarily faster for a small dataset or short run.\n');
fprintf('Paired wins/ties/losses compare each method with bayesopt on the same seed.\n');
writetable(benchmark,fullfile(exampleRoot,'benchmark_results.csv'));
writetable(history,fullfile(exampleRoot,'benchmark_history.csv'));

icl.plotBenchmark(summary,history);

%% 5. Interpret carefully
% Error bars show variation across seeds, not confidence intervals. A method
% can find a better answer but take longer. Even ten runs on one fixed dataset
% and one fold split cannot prove that one method always wins. Use more
% datasets, independent fold splits and an untouched test set before drawing
% general conclusions about performance.

function value = batteryCost(point)
%BATTERYCOST Return the simulated daily cost of a proposed battery design.
%   VALUE = BATTERYCOST(POINT) accepts a one-row table with Capacity (kWh)
%   and Reserve (fraction). VALUE is the scalar combined grid, ownership
%   and wear cost in dollars per day. The simulation is deterministic.
simulation = simulateBattery(point.Capacity,point.Reserve);
value = simulation.TotalCost;
end

function simulation = simulateBattery(capacity,reserve)
%SIMULATEBATTERY Dispatch a solar-only-charged battery over 24 hourly steps.
%   SIMULATION = SIMULATEBATTERY(CAPACITY,RESERVE) uses a nonnegative battery
%   capacity in kWh and a reserve fraction in [0,1]. Capacity zero represents
%   a solar home without a battery. Before 17:00, discharge cannot use the
%   reserve; afterward it may use all stored energy to meet home demand.
%   The battery starts empty, has a 3 kW charge/discharge limit and 95 percent
%   efficiency in each direction. It never charges from the grid or exports
%   stored energy. Solar surplus is exported for $0.04/kWh.
%   Output fields contain hourly demand, solar, prices and energy flows,
%   25 storage states, and daily grid/capacity/wear/total costs in dollars.
hours = (0:23)';
loadPower = 0.6+0.4*exp(-((hours-7).^2)/3)+2.3*exp(-((hours-19).^2)/5);
solarPower = 4*max(sin(pi*(hours-6)/12),0);
buyPrice = 0.15*ones(24,1);
buyPrice(hours<6) = 0.10;
buyPrice(hours>=17 & hours<21) = 0.50;
sellPrice = 0.04;
efficiency = 0.95;
powerLimit = 3;
stepHours = 1;
% One kWh entering the battery stores 0.95 kWh; delivering one kWh to the
% home removes 1/0.95 kWh from storage. Applying both losses conserves energy.
stored = zeros(25,1);
gridImport = zeros(24,1);
gridExport = zeros(24,1);
charge = zeros(24,1);
discharge = zeros(24,1);
for k = 1:24
    % Solar meets demand first; only the surplus can charge the battery.
    surplus = max(solarPower(k)-loadPower(k),0)*stepHours;
    deficit = max(loadPower(k)-solarPower(k),0)*stepHours;
    if surplus>0
        charge(k) = min([surplus,powerLimit*stepHours, ...
            (capacity-stored(k))/efficiency]);
        stored(k+1) = stored(k)+efficiency*charge(k);
        gridExport(k) = surplus-charge(k);
    else
        % Before peak prices, keep the reserve; afterward spend it on demand.
        floorEnergy = capacity*reserve*(hours(k)<17);
        available = max(stored(k)-floorEnergy,0)*efficiency;
        discharge(k) = min([deficit,powerLimit*stepHours,available]);
        stored(k+1) = stored(k)-discharge(k)/efficiency;
        gridImport(k) = deficit-discharge(k);
    end
end
gridCost = sum(gridImport.*buyPrice-gridExport*sellPrice);
capacityCost = 0.12*capacity; % Illustrative amortized ownership cost per day.
wearCost = 0.025*sum(discharge); % Illustrative cost per delivered kWh.
simulation = struct('Hours',hours,'Load',loadPower,'Solar',solarPower, ...
    'BuyPrice',buyPrice,'StoredEnergy',stored,'GridImport',gridImport, ...
    'GridExport',gridExport,'Charge',charge,'Discharge',discharge, ...
    'GridCost',gridCost,'CapacityCost',capacityCost,'WearCost',wearCost, ...
    'TotalCost',gridCost+capacityCost+wearCost);
end
