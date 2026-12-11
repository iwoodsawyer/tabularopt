function report = export_readme_figures()
%EXPORT_README_FIGURES Reproduce the README illustrations and result snapshots.
%   REPORT = EXPORT_README_FIGURES runs the noisy demo and solar/radar
%   examples and Hartmann-6 using the real pretrained model, then exports four PNG figures,
%   the per-seed and per-evaluation benchmark CSVs and a JSON result summary
%   to docs/assets. Runs ten seeds at 24 radar and 60 Hartmann evaluations.
%   Requires the dependencies installed by tools/setup.ps1. There are no
%   inputs. REPORT contains battery costs/design and grouped benchmark results.
%   Existing figures are preserved; new figures are closed on completion.
%   The MATLAB path, RNG and default figure visibility are restored.

root = fileparts(fileparts(mfilename('fullpath')));
oldPath = path;
oldRng = rng;
oldVisibility = get(groot,'defaultFigureVisible');
oldFigures = findall(groot,'Type','figure');
restore = onCleanup(@() restoreSession(oldPath,oldRng,oldVisibility,oldFigures));
addpath(root);
set(groot,'defaultFigureVisible','off');
destination = fullfile(root,'docs','assets');
if ~isfolder(destination)
    mkdir(destination);
end
demo_tabularopt;
saveFigure('Understanding measurements and uncertainty', ...
    fullfile(destination,'uncertainty-demo.png'),oldFigures,[1400 600]);
summary = table; paired = table; history = table;
examples_tabularopt;
saveFigure('Solar-home battery: where does the energy go?', ...
    fullfile(destination,'solar-battery.png'),oldFigures,[1400 950]);
saveFigure('Choosing radar classifier settings: fair comparison', ...
    fullfile(destination,'radar-benchmark.png'),oldFigures,[1900 800]);
writetable(benchmark,fullfile(destination,'benchmark-results.csv'));
writetable(history,fullfile(destination,'benchmark-history.csv'));
writetable(paired,fullfile(destination,'benchmark-paired.csv'));
report = struct('BatteryEvaluations',exampleResults.NumObjectiveEvaluations, ...
    'Capacity_kWh',bestDesign.Capacity,'ReserveFraction',bestDesign.Reserve, ...
    'WithoutBatteryDailyCost',noBattery.TotalCost, ...
    'WithBatteryDailyCost',batterySimulation.TotalCost, ...
    'DailySaving',noBattery.TotalCost-batterySimulation.TotalCost, ...
    'Benchmark',table2struct(summary),'Paired',table2struct(paired));
example_hartmann6;
saveFigure('Hartmann-6: quality and search time', ...
    fullfile(destination,'hartmann6-benchmark.png'),oldFigures,[1900 800]);
writetable(hartmannRuns,fullfile(destination,'hartmann6-results.csv'));
writetable(hartmannHistory,fullfile(destination,'hartmann6-history.csv'));
writetable(hartmannPaired,fullfile(destination,'hartmann6-paired.csv'));
report.Hartmann6 = struct('Budget',60,'InitialPoints',8,'Seeds',10,'NumCandidates',64, ...
    'Benchmark',table2struct(hartmannSummary),'Paired',table2struct(hartmannPaired));
writelines(jsonencode(report,PrettyPrint=true),fullfile(destination,'results.json'));
disp(report);
end

function saveFigure(name,filename,oldFigures,dimensions)
%SAVEFIGURE Export one newly created named figure on a white background.
%   SAVEFIGURE(NAME,FILENAME,OLDFIGURES,DIMENSIONS) excludes pre-existing
%   figures, requires exactly one match and exports at 150 dots per inch.
%   DIMENSIONS is the figure width/height in pixels. No value is returned.
figures = findall(groot,'Type','figure','Name',name);
figures = figures(~ismember(figures,oldFigures));
assert(isscalar(figures),'tabularopt:DocumentationFigure', ...
    'Expected exactly one new figure named "%s".',name);
set(figures,'Color','white','Units','pixels','Position',[100 100 dimensions]);
set(findall(figures,'Type','axes'),'FontSize',11);
if strcmp(name,'Choosing radar classifier settings: fair comparison') || ...
        strcmp(name,'Hartmann-6: quality and search time')
    set(findall(figures,'Type','axes'),'XTickLabelRotation',25);
end
drawnow;
exportgraphics(figures,filename,'Resolution',150,'BackgroundColor','white');
end

function restoreSession(oldPath,oldRng,oldVisibility,oldFigures)
%RESTORESESSION Restore session settings and close only this export's figures.
%   RESTORESESSION(PATH,RNG,VISIBILITY,FIGURES) preserves all figures that
%   existed before the export started. There is no return value.
figures = findall(groot,'Type','figure');
close(figures(~ismember(figures,oldFigures)));
set(groot,'defaultFigureVisible',oldVisibility);
path(oldPath);
rng(oldRng);
end
