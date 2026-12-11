classdef TestPlotting < matlab.unittest.TestCase
    %TESTPLOTTING Verify BAYESOPT-style diagnostics without evaluating objectives.
    %   RUN_TESTS discovers these matlab.unittest cases. Each receives fixture
    %   TEST and returns no value. Offscreen figures exercise actual graphics;
    %   deterministic surrogate fixtures make plot data independently checkable.
    %   Tests remove only figures they create and restore figure visibility.
    methods (TestMethodSetup)
        function offscreen(test)
            %OFFSCREEN Configure invisible test figures and restore user settings.
            %   The TestCase fixture owns teardown; no pre-existing figure is closed.
            original = get(groot,'defaultFigureVisible');
            set(groot,'defaultFigureVisible','off');
            test.addTeardown(@() set(groot,'defaultFigureVisible',original));
        end
    end
    methods (Test)
        function updatingCallbacks(test)
            %UPDATINGCALLBACKS Verify all five callback plots update reusable figures.
            %   Plot during an actual three-evaluation run with known surrogate
            %   outputs. Verify minima, timing traces, uncertainty lines and
            %   reuse after manual plotting/resume, without changing global RNG.
            before = rng;
            r = tabularopt(@(x) x.x^2,optimizableVariable('x',[-1 1]), ...
                'MaxObjectiveEvaluations',3,'NumCandidates',4,'Verbose',0, ...
                'SurrogateFcn',@plotSurrogate,'PlotFcn',{@plotMinObjective, ...
                @plotObjectiveModel,@plotAcquisitionFunction,@plotElapsedTime, ...
                @plotObjectiveEvaluationTime});
            figures = resultFigures(r);
            test.addTeardown(@() deleteValid(figures));
            test.verifyNumElements(figures,5);
            h = plotMinObjective(r);
            test.verifyEqual(h(1).YData,r.ObjectiveMinimumTrace');
            test.verifyEqual(h(2).YData,r.EstimatedObjectiveMinimumTrace');
            h = plotElapsedTime(r);
            test.verifyEqual(h(1).YData,r.ElapsedTimeTrace');
            test.verifyEqual(h(2).YData,cumsum(r.ObjectiveEvaluationTimeTrace)');
            h = plotObjectiveEvaluationTime(r);
            test.verifyEqual(h.YData,r.ObjectiveEvaluationTimeTrace');
            h = plotObjectiveModel(r);
            test.verifyEqual(h.YData,h.XData.^2,'AbsTol',1e-12);
            h = plotAcquisitionFunction(r);
            test.verifyTrue(all(h.YData>=0));
            test.verifyEmpty(plot(r,'PlotFcn',{@plotObjectiveModel,@plotMinObjective}));
            plot(r,'PlotFcn',@plotElapsedTime);
            test.verifyEqual(resultFigures(r),figures);
            r2 = resume(r,'MaxObjectiveEvaluations',1);
            test.verifyEqual(resultFigures(r2),figures);
            test.verifyEqual(rng,before);
        end

        function emptyModelAndExplicitAxes(test)
            %EMPTYMODELANDEXPLICITAXES Verify waiting messages and empty trace handles.
            %   Stop before evaluation. Model/acquisition plots must explain
            %   missing context, while minimum/timing plots return usable empty
            %   line handles in the supplied axes. Invalid axes are rejected.
            r = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]), ...
                'OutputFcn',@(r,s) true,'Verbose',0,'NumCandidates',4);
            fig = figure('Visible','off');
            test.addTeardown(@() deleteValid(fig));
            ax = axes(fig);
            test.verifyEmpty(plotObjectiveModel(r,'initial',ax));
            test.verifySubstring(ax.Title.String,'two finite observations');
            test.verifyEmpty(plotAcquisitionFunction(r,'done',ax));
            h = plot(r,ax);
            test.verifyEmpty(h.YData);
            test.verifyWarningFree(@() plotMinObjective(r,'initial',ax));
            h = plotElapsedTime(r,'initial',ax);
            test.verifyEmpty(h(1).YData);
            h = plotObjectiveEvaluationTime(r,'done',ax);
            test.verifyEmpty(h.YData);
            test.verifyError(@() plotMinObjective(r,'iteration',1),'tabularopt:PlotAxes');
            test.verifyError(@() plot(r,ax,1),'tabularopt:PlotArguments');
        end

        function twoDimensionalLogSlice(test)
            %TWODIMENSIONALLOGSLICE Verify contours, domain scales and fixed variables.
            %   Predict over two log variables with a third fixed integer.
            %   Check true contour data against analytic means, log-axis
            %   settings, variable labels and the categorical-free grid shape.
            vars = [optimizableVariable('rate',[0.01 1],'Transform','log'), ...
                optimizableVariable('gain',[0.1 10],'Transform','log'), ...
                optimizableVariable('count',[1 4],'Type','integer')];
            initial = table([0.01;1],[0.1;10],[1;4], ...
                'VariableNames',{'rate','gain','count'});
            r = tabularopt(@(x) x.rate,vars,'InitialX',initial,'InitialObjective',[1;2], ...
                'MaxObjectiveEvaluations',2,'NumCandidates',4,'Verbose',0, ...
                'SurrogateFcn',@plotSurrogate);
            fig = figure('Visible','off');
            test.addTeardown(@() deleteValid(fig));
            ax = axes(fig);
            h = plotObjectiveModel(r,'iteration',ax);
            test.verifySize(h.ZData,[15 15]);
            test.verifyEqual(ax.XScale,'log');
            test.verifyEqual(ax.YScale,'log');
            test.verifyEqual(ax.XLabel.String,'rate');
            test.verifyEqual(ax.YLabel.String,'gain');
            [x,y] = meshgrid(h.XData,h.YData);
            expected = log(x).^2+log(y).^2+r.XAtMinObjective.count.^2;
            test.verifyEqual(h.ZData,expected,'AbsTol',1e-10);
            plotAcquisitionFunction(r,'iteration',ax);
            test.verifyEqual(ax.XScale,'log');
        end

        function categoricalAndIntegerAxes(test)
            %CATEGORICALANDINTEGERAXES Verify declared category ticks and legal grids.
            %   Exercise a two-variable category/integer contour and a
            %   one-variable categorical mean plot, using declared-order numeric
            %   coordinates while displaying human-readable category labels.
            vars = [optimizableVariable('kind',{'a','b'},'Type','categorical'), ...
                optimizableVariable('count',[1 3],'Type','integer')];
            x = table(categorical({'a';'b'}),[1;3],'VariableNames',{'kind','count'});
            r = tabularopt(@(x) x.count,vars,'InitialX',x,'InitialObjective',[1;2], ...
                'MaxObjectiveEvaluations',2,'NumCandidates',4,'Verbose',0, ...
                'SurrogateFcn',@plotSurrogate);
            fig = figure('Visible','off');
            test.addTeardown(@() deleteValid(fig));
            ax = axes(fig);
            h = plotObjectiveModel(r,'iteration',ax);
            test.verifyEqual(string(ax.XTickLabel),["a";"b"]);
            test.verifyEqual(h.YData,[1;2;3]);
            category = optimizableVariable('kind',{'a','b'},'Type','categorical');
            x = table(categorical({'a';'b'}),'VariableNames',{'kind'});
            r = tabularopt(@(x) 1,category,'InitialX',x,'InitialObjective',[1;2], ...
                'MaxObjectiveEvaluations',2,'NumCandidates',4,'Verbose',0, ...
                'SurrogateFcn',@plotSurrogate);
            h = plotObjectiveModel(r,'iteration',ax);
            test.verifyEqual(h.YData,[0 1]);
            test.verifyEqual(string(ax.XTickLabel),["a";"b"]);
            mixed = [optimizableVariable('value',[0 1]),category];
            x = table([0;1],categorical({'a';'b'}),'VariableNames',{'value','kind'});
            r = tabularopt(@(x) x.value,mixed,'InitialX',x,'InitialObjective',[0;1], ...
                'MaxObjectiveEvaluations',2,'NumCandidates',4,'Verbose',0, ...
                'SurrogateFcn',@plotSurrogate);
            plotObjectiveModel(r,'iteration',ax);
            test.verifyEqual(ax.XTickMode,'auto');
            test.verifyEqual(string(ax.YTickLabel),["a";"b"]);
        end

        function constrainedGridAndNoProposal(test)
            %CONSTRAINEDGRIDANDNOPROPOSAL Verify infeasible masking and exhausted plots.
            %   Ensure acquisition curves omit an infeasible half-domain. An
            %   exhausted deterministic integer domain still supports model
            %   plotting without fabricating a NextPoint marker.
            initial = table([0.25;1],'VariableNames',{'x'});
            r = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]), ...
                'InitialX',initial,'InitialObjective',[1;2], ...
                'MaxObjectiveEvaluations',2,'NumCandidates',4,'Verbose',0, ...
                'XConstraintFcn',@(x) x.x>0,'SurrogateFcn',@plotSurrogate);
            fig = figure('Visible','off');
            test.addTeardown(@() deleteValid(fig));
            ax = axes(fig);
            h = plotAcquisitionFunction(r,'iteration',ax);
            test.verifyTrue(isnan(h.YData(1)));
            test.verifyTrue(all(isfinite(h.YData(2:end))));
            r = tabularopt(@(x) x.x,optimizableVariable('x',[1 2],'Type','integer'), ...
                'InitialX',table([1;2],'VariableNames',{'x'}),'InitialObjective',[1;2], ...
                'IsObjectiveDeterministic',true,'MaxObjectiveEvaluations',2, ...
                'NumCandidates',4,'Verbose',0,'SurrogateFcn',@plotSurrogate);
            test.verifyEmpty(r.NextPoint);
            h = plotObjectiveModel(r,'iteration',ax);
            test.verifyEqual(h.YData,[1 4]);
        end
    end
end

function [m,e,a] = plotSurrogate(~,~,query)
%PLOTSURROGATE Return analytic moments for independently verifiable graphics.
%   Query is an N-by-D encoded matrix; M is its squared row norm, with
%   constant N-by-1 epistemic/noise SD columns. No model or RNG is used.
m = sum(query.^2,2);
e = 0.2*ones(size(m)); a = 0.1*ones(size(m));
end

function figures = resultFigures(result)
%RESULTFIGURES Find only diagnostic figures belonging to the given test result.
%   FIGURES is a graphics-handle column selected by the result-specific tag.
figures = findall(groot,'Type','figure');
selected = arrayfun(@(f) contains(f.Tag,result.PlotIdentifier),figures);
figures = figures(selected);
end

function deleteValid(handles)
%DELETEVALID Delete the specific graphics handles still valid at test teardown.
%   Already-closed handles are ignored; no unrelated figures are selected.
delete(handles(isgraphics(handles)));
end
