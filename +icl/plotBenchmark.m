function fig = plotBenchmark(summary,history,problem,minimum)
%PLOTBENCHMARK Plot error, search time and learning curves for benchmark runs.
%   FIG = icl.plotBenchmark(S,H) accepts the summary and per-evaluation
%   history from BENCHMARK_TABULAROPT, including Problem='hartmann6'.
%   FIG = icl.plotBenchmark(S,H,PROBLEM) labels an Olympus comparison and
%   avoids displaying the Hartmann-6 reference minimum.
%   FIG = icl.plotBenchmark(S,H,PROBLEM,MINIMUM) plots objective gaps to
%   MINIMUM on logarithmic quality axes. Gaps and lower standard-deviation
%   whiskers below a labeled positive floor are clipped to that floor.
%   Error bars show one sample standard
%   deviation across search seeds, not confidence intervals. The curves
%   show mean best-so-far validation error at each evaluation.
if nargin<3
    problem = 'hartmann6';
end
isSynthetic = ismember('mean_BestObjective',summary.Properties.VariableNames);
name = 'Choosing radar classifier settings: fair comparison';
metric = 'BestCVLoss'; scale = 100;
yLabel = 'Best validation error (%)';
if isSynthetic
    name = [char(problem) ': quality and search time'];
    if strcmpi(problem,'hartmann6')
        name = 'Hartmann-6: quality and search time';
    end
    metric = 'BestObjective'; scale = 1;
    yLabel = 'Best objective (lower is better)';
end
plotGap = nargin>=4;
if plotGap
    assert(isSynthetic,'tabularopt:BenchmarkPlotMetric', ...
        'Logarithmic gap plots require synthetic objective results.');
    validateattributes(minimum,{'numeric'},{'real','finite','scalar'});
    gaps = history.BestObjective-minimum;
    tolerance = 1e-9*max(1,abs(minimum));
    assert(all(gaps>=-tolerance),'tabularopt:BenchmarkPlotMinimum', ...
        'A recorded objective is below the supplied minimum.');
    positive = gaps(gaps>0);
    floorValue = eps(max(1,abs(minimum)));
    if ~isempty(positive)
        floorValue = max(floorValue,min(positive)/10);
    end
    yLabel = 'Best objective gap to minimum';
end
fig = figure('Name',name,'Color','white');
layout = tiledlayout(fig,1,3);
if plotGap
    title(layout,[char(problem) ': log gap to minimum'],'Interpreter','none');
end
labels = displayLabels(summary.Method,summary.Device);
x = 1:height(summary);
ax = nexttile;
if plotGap
    meanGap = max(summary.mean_BestObjective-minimum,floorValue);
    lowerGap = max(summary.mean_BestObjective-minimum-summary.std_BestObjective,floorValue);
    upperGap = max(summary.mean_BestObjective-minimum+summary.std_BestObjective,floorValue);
    errorbar(ax,x,meanGap,meanGap-lowerGap,upperGap-meanGap, ...
        'k.','LineStyle','none','MarkerSize',14);
    set(ax,'YScale','log');
    xlim(ax,[0.5 numel(x)+0.5]);
else
    bar(ax,x,scale*summary.(['mean_' metric])); hold(ax,'on');
    errorbar(ax,x,scale*summary.(['mean_' metric]),scale*summary.(['std_' metric]), ...
        'k.','LineStyle','none');
end
set(ax,'XTick',x,'XTickLabel',labels,'XTickLabelRotation',30);
ylabel(ax,yLabel); title(ax,'Final quality: mean \pm 1 SD'); grid(ax,'on');
if plotGap
    title(ax,{'Final gap: mean \pm 1 SD',sprintf('Floor: %.2g',floorValue)});
elseif isSynthetic && strcmpi(problem,'hartmann6')
    yline(ax,-3.322368,'--','Known minimum (approx.)','LabelHorizontalAlignment','left');
end
ax = nexttile;
bar(ax,x,summary.mean_WallSeconds);
set(ax,'XTick',x,'XTickLabel',labels,'XTickLabelRotation',30);
ylabel(ax,'Mean search time (seconds)'); title(ax,'Search time'); grid(ax,'on');
ax = nexttile;
curves = groupsummary(history,{'Method','Device','Evaluation'},'mean',metric);
groups = unique(curves(:,{'Method','Device'}),'rows','stable');
hold(ax,'on');
for k = 1:height(groups)
    points = curves(curves.Method==groups.Method(k) & curves.Device==groups.Device(k),:);
    values = scale*points.(['mean_' metric]);
    if plotGap
        values = max(values-minimum,floorValue);
    end
    plot(ax,points.Evaluation,values, ...
        'LineWidth',1.8,'DisplayName',displayLabels(groups.Method(k),groups.Device(k)));
end
if plotGap
    set(ax,'YScale','log');
end
xlabel(ax,'Objective evaluations'); ylabel(ax,['Mean ' lower(yLabel)]);
title(ax,'Progress with budget'); grid(ax,'on');
legend(ax,'Location','best','Interpreter','none');
end

function labels = displayLabels(methods,devices)
%DISPLAYLABELS Use concise model names while retaining actual execution device.
labels = replace(methods,["EpICL small","EpICL large"],["EpICL S","EpICL L"]);
labels = replace(labels,"tabularopt (Student-t, CPU)","Student-t");
labels = regexprep(labels,' \((auto|cpu|gpu)\)$','');
labels = labels+" ["+upper(devices)+"]";
end
