function handles = plotResult(result,kind,state,ax)
%PLOTRESULT Render a reusable TABULAROPT diagnostic figure or explicit axes.
%   H = icl.plotResult(R,KIND,STATE,AX) plots optimization result R. KIND is
%   'minimum', 'model', 'acquisition', 'elapsed' or 'evaluation-time'.
%   STATE is 'initial', 'iteration' (default) or 'done'. AX is an optional
%   scalar axes handle; omitting it reuses a figure tagged for R and KIND.
%   H is a column of primary graphics handles, or empty when no model exists.
%   Model/acquisition grids use the first one or two variables, with all
%   remaining variables fixed at the observed incumbent. Plotting does not
%   evaluate the objective or consume the optimizer's proposal RNG.

if nargin < 3
    state = 'iteration';
end
if nargin < 4
    ax = [];
end
state = validatestring(state,{'initial','iteration','done'});
kind = validatestring(kind,{'minimum','model','acquisition','elapsed','evaluation-time'});
if isempty(ax)
    tag = ['tabularopt-' result.PlotIdentifier '-' kind];
    fig = findall(groot,'Type','figure','Tag',tag);
    if isempty(fig)
        fig = figure('Tag',tag,'Name',['TABULAROPT: ' kind],'NumberTitle','off');
        ax = axes(fig);
    else
        ax = findall(fig(1),'Type','axes');
        ax = ax(1);
    end
else
    assert(isscalar(ax) && isgraphics(ax,'axes'),'tabularopt:PlotAxes', ...
        'AX must be a scalar valid axes handle.');
end
cla(ax);
hold(ax,'off');
set(ax,'XScale','linear','YScale','linear', ...
    'XTickMode','auto','YTickMode','auto','XTickLabelMode','auto','YTickLabelMode','auto');
colorbar(ax,'off');
count = (1:result.NumObjectiveEvaluations)';
handles = gobjects(0,1);
switch kind
    case 'minimum'
        % LINE retains graphics handles even for the initial empty trace.
        handles = [line('Parent',ax,'XData',count,'YData',result.ObjectiveMinimumTrace, ...
            'Color','b','Marker','o'); ...
            line('Parent',ax,'XData',count,'YData',result.EstimatedObjectiveMinimumTrace, ...
            'Color','r','LineStyle','--')];
        xlabel(ax,'Objective evaluations'); ylabel(ax,'Minimum objective');
        legend(ax,handles,{'Best observed','Best estimated visited mean'},'Location','best');
    case 'elapsed'
        handles = [line('Parent',ax,'XData',count,'YData',result.ElapsedTimeTrace, ...
            'Color','b','Marker','o'); ...
            line('Parent',ax,'XData',count,'YData',cumsum(result.ObjectiveEvaluationTimeTrace), ...
            'Color','r','LineStyle','--')];
        xlabel(ax,'Objective evaluations'); ylabel(ax,'Cumulative time (seconds)');
        legend(ax,handles,{'Wall time','Objective time'},'Location','best');
    case 'evaluation-time'
        handles = line('Parent',ax,'XData',count,'YData',result.ObjectiveEvaluationTimeTrace, ...
            'Color','b','Marker','o');
        xlabel(ax,'Objective evaluations'); ylabel(ax,'Objective duration (seconds)');
    otherwise
        if nnz(isfinite(result.ObjectiveTrace))<2
            title(ax,'Waiting for two finite observations');
            xlabel(ax,'Search domain'); ylabel(ax,'No posterior available');
            drawnow limitrate;
            return
        end
        [points,coordinates,variables] = modelGrid(result);
        if strcmp(kind,'acquisition')
            feasible = icl.Domain.feasible(points,result.Options.XConstraintFcn);
            m = result.acquisitionScores(points);
            label = 'Acquisition score (larger is better)';
        else
            [m,e,a] = result.predictObjective(points);
            feasible = icl.Domain.feasible(points,result.Options.XConstraintFcn);
            label = 'Posterior objective mean';
        end
        m(~feasible) = NaN;
        if isscalar(variables)
            x = coordinates{1};
            handles = plot(ax,x,m,'b-','DisplayName',label);
            hold(ax,'on');
            if strcmp(kind,'model')
                e(~feasible) = NaN; a(~feasible) = NaN;
                plot(ax,x,m+1.96*e,'b:',x,m-1.96*e,'b:', ...
                    'HandleVisibility','off');
                plot(ax,x,m+1.96*hypot(e,a),'r--',x,m-1.96*hypot(e,a),'r--', ...
                    'HandleVisibility','off');
                observed = result.XTrace(result.FeasibilityTrace,:);
                scatter(ax,axisValues(observed,variables(1)), ...
                    result.ObjectiveTrace(result.FeasibilityTrace),25,'k','filled', ...
                    'DisplayName','Observations');
                title(ax,'Mean: blue; epistemic bands: dotted; measurement bands: red');
            end
            if ~isempty(result.NextPoint)
                xline(ax,axisValues(result.NextPoint,variables(1)),'k--', ...
                    'NextPoint','HandleVisibility','off');
            end
            legend(ax,'Location','best');
        else
            z = reshape(m,numel(coordinates{1}),numel(coordinates{2}))';
            [~,handles] = contourf(ax,coordinates{1},coordinates{2},z,12,'LineColor','none');
            colorbar(ax);
            hold(ax,'on');
            observed = result.XTrace(result.FeasibilityTrace,:);
            scatter(ax,axisValues(observed,variables(1)), ...
                axisValues(observed,variables(2)),20,'k','+');
            if ~isempty(result.NextPoint)
                scatter(ax,axisValues(result.NextPoint,variables(1)), ...
                    axisValues(result.NextPoint,variables(2)),80,'k','p','filled');
            end
            ylabel(ax,variables(2).Name,'Interpreter','none');
            configureAxis(ax,variables(2),'Y');
            title(ax,[label '; other variables fixed at incumbent']);
        end
        xlabel(ax,variables(1).Name,'Interpreter','none');
        configureAxis(ax,variables(1),'X');
        if isscalar(variables)
            ylabel(ax,label);
        end
end
if ~ismember(kind,{'model','acquisition'})
    title(ax,['TABULAROPT ' kind ' (' state ')']);
elseif strcmp(kind,'acquisition')
    title(ax,result.Options.AcquisitionFunctionName,'Interpreter','none');
end
grid(ax,'on');
drawnow limitrate;
handles = handles(:);
end

function [points,coordinates,variables] = modelGrid(result)
%MODELGRID Construct a deterministic first-one/two-variable incumbent slice.
%   [X,C,V] = MODELGRID(R) returns a typed query table X, numeric plot-coordinate
%   vectors C and selected optimizableVariable objects V. Numeric 1-D grids
%   have 61 points; 2-D grids have up to 15 points per axis. Integer and
%   categorical grids use distinct legal values. No objective is evaluated.

variables = result.VariableDescriptions(1:min(2,numel(result.VariableDescriptions)));
values = cell(1,numel(variables));
coordinates = values;
sizePerAxis = 15;
if isscalar(variables)
    sizePerAxis = 61;
end
for k = 1:numel(variables)
    variable = variables(k);
    if strcmp(variable.Type,'categorical')
        values{k} = categorical(string(variable.Range(:)),string(variable.Range));
        coordinates{k} = (1:numel(variable.Range))';
    else
        range = variable.Range;
        if strcmp(variable.Transform,'log')
            values{k} = exp(linspace(log(range(1)),log(range(2)),sizePerAxis))';
        else
            values{k} = linspace(range(1),range(2),sizePerAxis)';
        end
        if strcmp(variable.Type,'integer')
            values{k} = unique(round(values{k}));
        end
        values{k} = min(range(2),max(range(1),values{k}));
        coordinates{k} = values{k};
    end
end
if isscalar(variables)
    incumbent = result.XAtMinObjective;
    if isempty(incumbent)
        incumbent = result.XTrace(find(isfinite(result.ObjectiveTrace),1),:);
    end
    points = repmat(incumbent,numel(values{1}),1);
    points.(variables(1).Name) = values{1};
else
    [i,j] = ndgrid(1:numel(values{1}),1:numel(values{2}));
    incumbent = result.XAtMinObjective;
    if isempty(incumbent)
        incumbent = result.XTrace(find(isfinite(result.ObjectiveTrace),1),:);
    end
    points = repmat(incumbent,numel(i),1);
    points.(variables(1).Name) = values{1}(i(:));
    points.(variables(2).Name) = values{2}(j(:));
end
end

function coordinates = axisValues(points,variable)
%AXISVALUES Map one table variable to numeric coordinates used by a plot.
%   C = AXISVALUES(X,V) returns the numeric column of typed table X for
%   variable V. Categorical values become one-based declared-range indices.
coordinates = points.(variable.Name);
if strcmp(variable.Type,'categorical')
    [~,coordinates] = ismember(string(coordinates),string(variable.Range));
end
end

function configureAxis(ax,variable,direction)
%CONFIGUREAXIS Apply categorical ticks or log scaling to one plot axis.
%   CONFIGUREAXIS(AX,V,D) configures scalar axes AX for variable V, with
%   D equal to 'X' or 'Y'. Numeric non-log axes retain their default scaling.
if strcmp(variable.Type,'categorical')
    set(ax,[direction 'Tick'],1:numel(variable.Range), ...
        [direction 'TickLabel'],cellstr(string(variable.Range)));
elseif strcmp(variable.Transform,'log')
    set(ax,[direction 'Scale'],'log');
end
end
