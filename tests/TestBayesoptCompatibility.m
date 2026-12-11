classdef TestBayesoptCompatibility < matlab.unittest.TestCase
    %TESTBAYESOPTCOMPATIBILITY Test the shared contract against installed BAYESOPT.
    %   These tests compare supported inputs, trace shapes, budgets, callbacks,
    %   prediction outputs, constraints and resume behavior. Algorithms need
    %   not choose the same points or give identical predictive uncertainty.
    %   Parallel, coupled and conditional cases have separate focused tests.
    methods (Test)
        function commonSequentialContract(test)
            %COMMONSEQUENTIALCONTRACT Compare real result objects on one problem.
            %   Both use identical initial labels and total budgets. Verify
            %   observed best-point indices, prediction shapes, positive timings,
            %   callback states and unchanged initial rows after resume.
            vars = optimizableVariable('x',[-1 1]);
            initial = table([-0.8;0.8],'VariableNames',{'x'});
            args = {'InitialX',initial,'InitialObjective',[1.1025;0.3025], ...
                'MaxObjectiveEvaluations',4,'IsObjectiveDeterministic',true, ...
                'Verbose',0,'PlotFcn',[],'AcquisitionFunctionName','expected-improvement'};
            objective = @(x) (x.x-0.25)^2;
            tabular = exercise(@tabularopt,objective,vars,args);
            bayesian = icl.withInstalledBayesopt(@(optimizer) exercise(optimizer,objective,vars,args));
            for item = {tabular,bayesian}
                s = item{1};
                test.verifyEqual(s.InitialX,initial);
                test.verifyEqual(s.Count,4);
                test.verifyEqual(s.ResumedCount,6);
                test.verifyEqual(s.BestValue,min(s.Objectives));
                test.verifyEqual(s.BestPoint,s.Trace(s.BestIndex,:));
                test.verifySize(s.Mean,[4 1]); test.verifySize(s.SD,[4 1]);
                test.verifyTrue(all(isfinite(s.Mean) & s.SD>=0), ...
                    sprintf('Prediction columns: %s',mat2str([s.Mean s.SD],16)));
                test.verifySize(s.Error,[4 1]); test.verifySize(s.Feasible,[4 1]);
                % BAYESOPT represents precomputed-label timings as NaN; compare
                % measured evaluations rather than unknown initial durations.
                test.verifyTrue(all(s.ObjectiveTimes(3:end)>=0 & s.IterationTimes(3:end)>=0));
                test.verifyEqual(s.States{1},'initial');
                test.verifyEqual(s.States{end},'done');
                test.verifyEqual(nnz(strcmp(s.States,'iteration')),2);
                test.verifyEqual(s.ResumedTrace(1:4,:),s.Trace);
            end
        end

        function mixedVariablesAndXConstraints(test)
            %MIXEDVARIABLESANDXCONSTRAINTS Exercise shared typed and constrained input.
            %   Pass log, integer and categorical variables to each optimizer.
            %   Both must return legal typed rows satisfying a vectorized
            %   deterministic X constraint and store objective user data.
            vars = [optimizableVariable('rate',[0.01 1],'Transform','log'), ...
                optimizableVariable('count',[1 3],'Type','integer'), ...
                optimizableVariable('kind',{'a','b'},'Type','categorical')];
            initial = table([0.1;0.5],[1;2],categorical({'a';'b'}), ...
                'VariableNames',{'rate','count','kind'});
            args = {'InitialX',initial,'MaxObjectiveEvaluations',4, ...
                'IsObjectiveDeterministic',true,'Verbose',0,'PlotFcn',[], ...
                'XConstraintFcn',@(x) x.rate<=0.8};
            tabular = mixedRun(@tabularopt,vars,args);
            bayesian = icl.withInstalledBayesopt(@(optimizer) mixedRun(optimizer,vars,args));
            for item = {tabular,bayesian}
                s = item{1};
                test.verifyEqual(s.Trace.rate(1:2),initial.rate,'AbsTol',1e-14);
                test.verifyEqual(s.Trace.count(1:2),initial.count);
                test.verifyEqual(s.Trace.kind(1:2),initial.kind);
                test.verifyTrue(all(s.Trace.rate>=0.01 & s.Trace.rate<=0.8));
                test.verifyEqual(s.Trace.count,round(s.Trace.count));
                test.verifyClass(s.Trace.kind,'categorical');
                test.verifyNumElements(s.UserData,4);
                test.verifyEqual(s.UserData{1}.Count,1);
                test.verifyEqual(s.Min,min(s.Values));
            end
        end

        function acquisitionNamesAndStopping(test)
            %ACQUISITIONNAMESANDSTOPPING Check all common acquisition names and stop API.
            %   Both optimizers accept the six documented acquisition names
            %   with precomputed labels and an output callback stopping after
            %   the next evaluation. Unsupported TABULAROPT options fail clearly.
            names = {'expected-improvement','expected-improvement-plus', ...
                'expected-improvement-per-second','expected-improvement-per-second-plus', ...
                'lower-confidence-bound','probability-of-improvement'};
            for k = 1:numel(names)
                tabular = stoppingRun(@tabularopt,names{k});
                bayesian = icl.withInstalledBayesopt(@(optimizer) stoppingRun(optimizer,names{k}));
                test.verifyEqual(tabular,3);
                test.verifyEqual(bayesian,3);
            end
            r = tabularopt(@(x)x.x^2,optimizableVariable('x',[0 1]), ...
                'UseParallel',true,'MaxObjectiveEvaluations',2,'Verbose',0,'NumCandidates',4);
            test.verifyEqual(r.NumObjectiveEvaluations,2);
        end
    end
end

function s = exercise(optimizer,objective,vars,args)
%EXERCISE Extract the shared public contract before class resolution changes.
%   S is a plain struct; OPTIMIZER is TABULAROPT or installed BAYESOPT.
states = {};
r = optimizer(objective,vars,args{:},'OutputFcn',@output);
[point,value,index] = bestPoint(r,'Criterion','min-observed');
[m,sd] = predictObjective(r,r.XTrace);
s = struct('Count',r.NumObjectiveEvaluations,'InitialX',r.XTrace(1:2,:), ...
    'Trace',r.XTrace,'Objectives',r.ObjectiveTrace,'BestPoint',point, ...
    'BestValue',value,'BestIndex',index,'Mean',m,'SD',sd, ...
    'Error',r.ErrorTrace,'Feasible',r.FeasibilityTrace, ...
    'ObjectiveTimes',r.ObjectiveEvaluationTimeTrace,'IterationTimes',r.IterationTimeTrace);
s.States = states;
resumed = resume(r,'MaxObjectiveEvaluations',2,'OutputFcn',[]);
s.ResumedCount = resumed.NumObjectiveEvaluations;
s.ResumedTrace = resumed.XTrace;
    function stop = output(~,state)
        %OUTPUT Record public callback states without requesting termination.
        states{end+1} = state;
        stop = false;
    end
end

function s = mixedRun(optimizer,vars,args)
%MIXEDRUN Return plain traces from a typed three-output objective.
r = optimizer(@mixedObjective,vars,args{:});
s = struct('Trace',r.XTrace,'Values',r.ObjectiveTrace,'Min',r.MinObjective);
s.UserData = r.UserDataTrace;
end

function [value,constraints,data] = mixedObjective(x)
%MIXEDOBJECTIVE Return a scalar cost, no coupled constraints and count metadata.
value = x.rate+x.count;
constraints = [];
data = struct('Count',x.count);
end

function count = stoppingRun(optimizer,name)
%STOPPINGRUN Use the shared acquisition/OutputFcn interface and return count.
r = optimizer(@(x) x.x^2,optimizableVariable('x',[-1 1]), ...
    'InitialX',table([-0.8;0.8],'VariableNames',{'x'}), ...
    'InitialObjective',[0.64;0.64],'MaxObjectiveEvaluations',5, ...
    'OutputFcn',@(r,state) strcmp(state,'iteration') && r.NumObjectiveEvaluations>=3, ...
    'AcquisitionFunctionName',name,'Verbose',0,'PlotFcn',[]);
count = r.NumObjectiveEvaluations;
end
