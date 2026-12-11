classdef TestParallelEvaluation < matlab.unittest.TestCase
    methods (Test)
        function dispatchAndCancellation(test)
            test.assumeTrue(logical(license('test','Distrib_Computing_Toolbox')));
            pool = gcp('nocreate');
            if isempty(pool)
                pool = parpool('Processes',2);
                test.addTeardown(@() delete(pool));
            end
            test.assumeGreaterThanOrEqual(pool.NumWorkers,2);
            warm = parfeval(pool,@pause,0,0.01);
            wait(warm);
            vars = optimizableVariable('x',[0 1]);
            initial = table([0;1],'VariableNames',{'x'});
            common = {'InitialX',initial,'UseParallel',true, ...
                'MaxObjectiveEvaluations',2,'NumCandidates',4, ...
                'MinWorkerUtilization',2,'SurrogateModel','student-t','Verbose',0};
            timer = tic;
            r = tabularopt(@timedObjective,vars,common{:}, ...
                'OutputFcn',@(r,state) strcmp(state,'iteration'));
            test.verifyEqual(r.StopReason,'OutputFcn');
            test.verifyEqual(r.NumObjectiveEvaluations,1);
            test.verifyEqual(r.XTrace.x,1);
            test.verifyLessThan(toc(timer),4);

            timer = tic;
            r = tabularopt(@slowObjective,vars,common{:},'MaxTime',1);
            test.verifyEqual(r.StopReason,'MaxTime');
            test.verifyEqual(r.NumObjectiveEvaluations,0);
            test.verifyLessThan(toc(timer),4);

            constant = parallel.pool.Constant(@makeObjective);
            test.addTeardown(@() delete(constant));
            r = tabularopt(constant,vars,common{:});
            test.verifyEqual(sort(r.ObjectiveTrace),[0;1]);
            test.verifyEqual(r.NumObjectiveEvaluations,2);
            r = tabularopt(constant,vars,common{:},'InitialObjective',[0;1]);
            test.verifyEqual(r.StopReason,'MaxObjectiveEvaluations');
            test.verifyEqual(r.NumObjectiveEvaluations,2);

            test.verifyError(@() tabularopt(@failingObjective,vars,common{:}), ...
                'test:ParallelObjectiveFailure');
            test.verifyTrue(isvalid(pool));

            test.verifyError(@() tabularopt(@timedObjective,vars,common{:}, ...
                'OutputFcn',@failingCallback),'test:ParallelCallbackFailure');
            a = parfeval(pool,@pause,0,1.5);
            b = parfeval(pool,@pause,0,1.5);
            test.verifyTrue(wait([a b],'finished',4));

            contextSizes = [];
            r = tabularopt(@shortObjective,vars,'InitialX',initial, ...
                'InitialObjective',[0;1],'UseParallel',true, ...
                'MaxObjectiveEvaluations',4,'NumSeedPoints',2, ...
                'NumCandidates',4,'MinWorkerUtilization',2, ...
                'SurrogateFcn',@trackingSurrogate,'Verbose',0, ...
                'OutputFcn',@(r,state) strcmp(state,'iteration'));
            test.verifyEqual(r.NumObjectiveEvaluations,3);
            test.verifyTrue(any(contextSizes==4));

            function [m,e,a] = trackingSurrogate(context,~,query)
                contextSizes(end+1) = size(context,1);
                m = query(:,1);
                e = 0.2*ones(size(m));
                a = 0.1*ones(size(m));
            end
        end
    end
end

function value = timedObjective(point)
if point.x==0
    pause(6);
else
    pause(0.1);
end
value = point.x;
end

function value = slowObjective(point)
pause(6);
value = point.x;
end

function objective = makeObjective()
assert(~isempty(getCurrentTask()),'test:ConstantOnClient', ...
    'The constant must be initialized on a worker.');
objective = @(point) point.x;
end

function value = failingObjective(point)
if point.x==1
    error('test:ParallelObjectiveFailure','Expected worker failure.');
end
pause(6);
value = point.x;
end

function stop = failingCallback(~,state)
if strcmp(state,'iteration')
    error('test:ParallelCallbackFailure','Expected callback failure.');
end
stop = false;
end

function value = shortObjective(point)
pause(0.5);
value = point.x;
end
