function fig = plotBenchmark(summary,history)
%PLOTBENCHMARK Plot error, search time and learning curves for benchmark runs.
%   FIG = icl.plotBenchmark(S,H) accepts the summary and per-evaluation
%   history from BENCHMARK_TABULAROPT, including Problem='hartmann6'.
%   Error bars show one sample standard
%   deviation across search seeds, not confidence intervals. The curves
%   show mean best-so-far validation error at each evaluation.
isHartmann = ismember('mean_BestObjective',summary.Properties.VariableNames);
name = 'Choosing radar classifier settings: fair comparison';
metric = 'BestCVLoss'; scale = 100;
yLabel = 'Best validation error (%)';
if isHartmann
    name = 'Hartmann-6: quality and search time';
    metric = 'BestObjective'; scale = 1;
    yLabel = 'Best objective (lower is better)';
end
fig = figure('Name',name,'Color','white');
tiledlayout(fig,1,3);
labels = displayLabels(summary.Method,summary.Device);
x = 1:height(summary);
ax = nexttile;
bar(ax,x,scale*summary.(['mean_' metric])); hold(ax,'on');
errorbar(ax,x,scale*summary.(['mean_' metric]),scale*summary.(['std_' metric]), ...
    'k.','LineStyle','none');
set(ax,'XTick',x,'XTickLabel',labels,'XTickLabelRotation',30);
ylabel(ax,yLabel); title(ax,'Final quality: mean \pm 1 SD'); grid(ax,'on');
if isHartmann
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
    plot(ax,points.Evaluation,scale*points.(['mean_' metric]), ...
        'LineWidth',1.8,'DisplayName',displayLabels(groups.Method(k),groups.Device(k)));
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
