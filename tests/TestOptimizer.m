classdef TestOptimizer < matlab.unittest.TestCase
    %TESTOPTIMIZER Verify the sequential API using controlled surrogate outputs.
    %   RUN_TESTS discovers these matlab.unittest cases. Each case receives
    %   the TestCase fixture TEST and returns no value; failures are recorded
    %   through framework assertions. The analytic surrogate is a test fixture,
    %   not the production EpICL model or an optimizer fallback.
    methods (Test)
        function seedEstimatesAndCustomCalls(test)
            %SEEDESTIMATESANDCUSTOMCALLS Preserve seed estimates and custom effects.
            %   Built-in seed proposals retain visited means/NextPoint and
            %   resume semantics. Custom surrogates still receive both visited
            %   and candidate calls while acquisition scores are discarded.
            initial = table([0;1],'VariableNames',{'x'});
            args = {'InitialX',initial,'InitialObjective',[1;0.25], ...
                'MaxObjectiveEvaluations',2,'NumSeedPoints',4, ...
                'NumCandidates',4,'Verbose',0,'RandomSeed',11};
            vars = optimizableVariable('x',[0 1]);
            r = tabularopt(@(t) (t.x-0.5)^2,vars,args{:},'SurrogateModel','student-t');
            test.verifyTrue(isfinite(r.MinEstimatedObjective));
            test.verifyEqual(height(r.NextPoint),1);
            continued = resume(r,'MaxObjectiveEvaluations',1);
            test.verifyEqual(continued.XTrace(3,:),r.NextPoint);
            calls = [];
            r = tabularopt(@(t) t.x,vars,args{:},'SurrogateFcn',@counted);
            test.verifyTrue(all(ismember([2 4],calls)));
            test.verifyTrue(isfinite(r.MinEstimatedObjective));
            function [m,e,a] = counted(~,~,query)
                %COUNTED Record query counts to guard custom-surrogate effects.
                calls(end+1) = size(query,1);
                m = query(:,1); e = 0.2*ones(size(m)); a = 0.1*ones(size(m));
            end
        end

        function coreAPI(test)
            %COREAPI Verify trace shapes, best points, predictions and callbacks.
            %   Optimize a quadratic with controlled means/SDs. Check observed
            %   and estimated minima, callback state order, empty predictions,
            %   timing columns and upper-confidence best-point selection.
            states = {};
            plotStates = {};
            r = tabularopt(@(x) (x.x-0.25)^2,optimizableVariable('x',[-1 1]), ...
                'MaxObjectiveEvaluations',5,'NumCandidates',16,'Verbose',1, ...
                'SurrogateFcn',@testSurrogate,'OutputFcn',{@output},'PlotFcn',@plotter);
            test.verifyEqual(r.NumObjectiveEvaluations,5);
            test.verifyEqual(size(r.ConstraintsTrace),[5 0]);
            test.verifyEqual(size(r.UserDataTrace),[5 1]);
            test.verifyEqual(r.ErrorTrace,-ones(5,1));
            test.verifyEqual(r.FeasibilityProbabilityTrace,ones(5,1));
            test.verifyEqual(r.MinObjective,min(r.ObjectiveTrace));
            test.verifyEqual(r.ObjectiveMinimumTrace,cummin(r.ObjectiveTrace));
            test.verifyTrue(isfinite(r.MinEstimatedObjective));
            test.verifyEqual(height(r.XAtMinEstimatedObjective),1);
            test.verifyEqual(height(r.NextPoint),1);
            test.verifyGreaterThan(r.TotalElapsedTime,0);
            test.verifyTrue(all(r.IterationTimeTrace>=r.ObjectiveEvaluationTimeTrace));
            [x,value,index] = bestPoint(r,'Criterion','min-observed');
            test.verifyEqual(x,r.XAtMinObjective);
            test.verifyEqual(value,r.ObjectiveTrace(index));
            [uciPoint,upper] = bestPoint(r,'Criterion','min-visited-upper-confidence-interval');
            test.verifyEqual(height(uciPoint),1);
            test.verifyTrue(isfinite(upper));
            [m,e,a] = predictObjective(r,r.XTrace);
            test.verifyEqual(m,r.ObjectiveTrace,'AbsTol',1e-12);
            test.verifyEqual(e,0.2*ones(5,1));
            test.verifyEqual(a,0.1*ones(5,1));
            timing = predictObjectiveEvaluationTime(r,r.XTrace);
            test.verifyTrue(all(isfinite(timing)&timing>0));
            [m,e,a] = predictObjective(r,r.XTrace([],:));
            test.verifyEmpty(m); test.verifyEmpty(e); test.verifyEmpty(a);
            test.verifyEqual(states,{'initial','iteration','iteration','iteration','iteration','iteration','done'});
            test.verifyEqual(plotStates,states);
            function stop = output(~,state)
                %OUTPUT Record callback states without stopping optimization.
                states{end+1} = state;
                stop = false;
            end
            function plotter(~,state)
                %PLOTTER Record plot callback invocation states.
                plotStates{end+1} = state;
            end
        end

        function mixedDomainsAndInitialLabels(test)
            %MIXEDDOMAINSANDINITIALLABELS Exercise integer, log and category encoding.
            %   Supply typed initial rows both with and without labels. Verify
            %   domain bounds, integer rounding, unique deterministic proposals,
            %   optional user data and zero timing for precomputed observations.
            vars = [optimizableVariable('rate',[0.01 1],'Transform','log'), ...
                optimizableVariable('count',[1 4],'Type','integer'), ...
                optimizableVariable('kind',{'a','b'},'Type','categorical')];
            x = table([0.01;1],[1;4],categorical({'a';'b'}), ...
                'VariableNames',{'rate','count','kind'});
            r = tabularopt(@mixedObjective,vars,'InitialX',x,'InitialObjective',[3;2], ...
                'MaxObjectiveEvaluations',4,'NumCandidates',8,'Verbose',0, ...
                'IsObjectiveDeterministic',true,'SurrogateFcn',@testSurrogate);
            test.verifyEqual(r.XTrace(1:2,:),x);
            test.verifyTrue(all(isnan(r.ObjectiveEvaluationTimeTrace(1:2))));
            test.verifyEqual(r.UserDataTrace{3},struct('count',r.XTrace.count(3)));
            test.verifyTrue(all(r.XTrace.rate>=0.01 & r.XTrace.rate<=1));
            test.verifyEqual(r.XTrace.count,round(r.XTrace.count));
            test.verifyEqual(height(unique(r.XTrace,'rows')),4);
            r2 = tabularopt(@(t) t.rate,vars,'InitialX',x,'MaxObjectiveEvaluations',2, ...
                'Verbose',0,'NumCandidates',4,'SurrogateFcn',@testSurrogate);
            test.verifyEqual(r2.XTrace,x);
            r3 = tabularopt(@(t) t.rate,vars,'InitialX',x,'InitialObjective',[3;2], ...
                'MaxObjectiveEvaluations',2,'Verbose',0,'NumCandidates',4, ...
                'SurrogateFcn',@testSurrogate);
            test.verifyEqual(predictObjectiveEvaluationTime(r3,x),ones(2,1));
        end

        function resumeAndReproducibility(test)
            %RESUMEANDREPRODUCIBILITY Verify additional budgets and independent RNG state.
            %   Compare repeat runs/resumes, ensure the original value object
            %   and global RNG are unchanged, and verify saved NextPoint use.
            %   Invalid seed changes and incomplete name/value pairs must fail.
            args = {'MaxObjectiveEvaluations',3,'NumCandidates',8,'Verbose',0, ...
                'SurrogateFcn',@testSurrogate,'RandomSeed',19};
            before = rng;
            r = tabularopt(@(x) x.x^2,optimizableVariable('x',[-1 1]),args{:});
            test.verifyEqual(rng,before);
            same = tabularopt(@(x) x.x^2,optimizableVariable('x',[-1 1]),args{:});
            test.verifyEqual(r.XTrace,same.XTrace);
            continued = resume(r,'MaxObjectiveEvaluations',1);
            test.verifyEqual(continued.XTrace(4,:),r.NextPoint);
            resumed = resume(r,'MaxObjectiveEvaluations',2,'AcquisitionFunctionName','lower-confidence-bound');
            repeated = resume(r,'MaxObjectiveEvaluations',2,'AcquisitionFunctionName','lower-confidence-bound');
            test.verifyEqual(resumed.XTrace,repeated.XTrace);
            test.verifyEqual(r.NumObjectiveEvaluations,3);
            test.verifyEqual(resumed.NumObjectiveEvaluations,5);
            test.verifyEqual(resumed.Options.MaxObjectiveEvaluations,2);
            defaultResume = resume(resumed);
            test.verifyEqual(defaultResume.NumObjectiveEvaluations,35);
            test.verifyError(@() resume(r,'MaxObjectiveEvaluations',0),'tabularopt:ResumeOptions');
            test.verifyEqual(resumed.XTrace(1:3,:),r.XTrace);
            test.verifyGreaterThan(resumed.TotalElapsedTime,r.TotalElapsedTime);
            test.verifyError(@() resume(r,'RandomSeed',1),'tabularopt:ResumeOptions');
            test.verifyError(@() resume(r,'MaxTime'),'tabularopt:ResumeOptions');
        end

        function constraintsAndStops(test)
            %CONSTRAINTSANDSTOPS Verify deterministic domain constraints and stops.
            %   Enforce a vectorized positive-domain constraint. Check stopping
            %   at initial/iteration callbacks, wall-time termination and a
            %   warned empty feasible domain without an objective evaluation.
            r = tabularopt(@(x) x.x,optimizableVariable('x',[-1 1]), ...
                'XConstraintFcn',@(x) x.x>0,'OutputFcn',@stopAfterTwo, ...
                'NumCandidates',8,'Verbose',0,'SurrogateFcn',@testSurrogate);
            test.verifyEqual(r.StopReason,'OutputFcn');
            test.verifyEqual(r.NumObjectiveEvaluations,2);
            test.verifyTrue(all(r.XTrace.x>0));
            r = tabularopt(@(x) x.x,optimizableVariable('x',[-1 1]), ...
                'OutputFcn',@(r,s) true,'Verbose',0,'NumCandidates',4);
            test.verifyEqual(r.NumObjectiveEvaluations,0);
            test.verifyEmpty(r.XAtMinObjective);
            test.verifyEmpty(r.XAtMinEstimatedObjective);
            test.verifyTrue(isnan(r.MinObjective));
            test.verifyTrue(isnan(r.MinEstimatedObjective));
            r = tabularopt(@slowObjective,optimizableVariable('x',[-1 1]), ...
                'MaxTime',0.015,'NumCandidates',4,'NumSeedPoints',2, ...
                'SurrogateFcn',@testSurrogate,'Verbose',0);
            test.verifyLessThanOrEqual(r.NumObjectiveEvaluations,1);
            test.verifyEqual(r.StopReason,'MaxTime');
            test.verifyWarning(@() tabularopt(@(x) x.x,optimizableVariable('x',[0 1]), ...
                'XConstraintFcn',@(x) false(height(x),1),'Verbose',0, ...
                'NumCandidates',4),'tabularopt:CandidatePoolExhausted');
        end

        function exhaustionAndNonfinite(test)
            %EXHAUSTIONANDNONFINITE Verify exhausted domains and invalid observations.
            %   Fill a two-value deterministic domain and request more work.
            %   Verify the exhaustion warning, nonfinite-objective warnings,
            %   exclusion from context, feasibility flags and minimum indices.
            r = [];
            test.verifyWarning(@exhaust,'tabularopt:CandidatePoolExhausted');
            test.verifyEqual(r.StopReason,'CandidatePoolExhausted');
            test.verifyEqual(r.NumObjectiveEvaluations,2);
            test.verifyWarning(@() tabularopt(@(x) NaN,optimizableVariable('x',[0 1]), ...
                'MaxObjectiveEvaluations',1,'Verbose',0,'NumCandidates',4), ...
                'tabularopt:NonfiniteObjective');
            old = warning('off','tabularopt:NonfiniteObjective');
            restore = onCleanup(@() warning(old));
            r = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]), ...
                'InitialX',table([0;0.5;1],'VariableNames',{'x'}), ...
                'InitialObjective',[Inf;2;1],'MaxObjectiveEvaluations',3, ...
                'Verbose',0,'NumCandidates',4,'SurrogateFcn',@testSurrogate);
            test.verifyTrue(all(isnan(r.ErrorTrace)));
            test.verifyEqual(r.FeasibilityTrace,[false;true;true]);
            test.verifyEqual(r.MinObjective,1);
            test.verifyEqual(r.IndexOfMinimumTrace,[NaN;2;3]);
            function exhaust()
                %EXHAUST Fill a finite domain and request an additional evaluation.
                r = tabularopt(@(x) x.x,optimizableVariable('x',[1 2],'Type','integer'), ...
                    'InitialX',table([1;2],'VariableNames',{'x'}), ...
                    'InitialObjective',[1;2],'IsObjectiveDeterministic',true, ...
                    'MaxObjectiveEvaluations',3,'Verbose',0,'NumCandidates',4, ...
                    'SurrogateFcn',@testSurrogate);
            end
        end

        function inputErrors(test)
            %INPUTERRORS Ensure unsupported interfaces and malformed data fail clearly.
            %   Exercise invalid objective/variable inputs, unsupported options,
            %   mismatched initial data, constraint/callback return shapes and
            %   propagated objective exceptions. One observation cannot predict.
            v = optimizableVariable('x',[0 1]);
            base = {'Verbose',0,'NumCandidates',4,'MaxObjectiveEvaluations',1};
            test.verifyError(@() tabularopt(1,v),'tabularopt:ObjectiveFcn');
            test.verifyError(@() tabularopt(@sin,[]),'tabularopt:Variables');
            test.verifyError(@() tabularopt(@sin,[v v]),'tabularopt:Variables');
            rParallel = tabularopt(@(x)x.x,v,'UseParallel',true, ...
                'MaxObjectiveEvaluations',2,'NumCandidates',4,'Verbose',0);
            test.verifyEqual(rParallel.NumObjectiveEvaluations,2);
            test.verifyError(@() tabularopt(@sin,v,'InitialObjective',1),'tabularopt:InitialData');
            test.verifyError(@() tabularopt(@sin,v,'InitialX',table([0;1]), ...
                'MaxObjectiveEvaluations',1),'tabularopt:InitialData');
            test.verifyError(@() tabularopt(@sin,v,'InitialX',table(-1,'VariableNames',{'x'})), ...
                'tabularopt:PointDomain');
            test.verifyError(@() tabularopt(@sin,v,'InitialX',table(0,'VariableNames',{'z'})), ...
                'tabularopt:PointTable');
            test.verifyError(@() tabularopt(@sin,v,'InitialX',table(0,'VariableNames',{'x'}), ...
                'XConstraintFcn',@(x) false(height(x),1)),'tabularopt:InitialData');
            test.verifyError(@() tabularopt(@(x) [1 2],v,base{:}),'tabularopt:ObjectiveOutput');
            test.verifyError(@() tabularopt(@coupledObjective,v,base{:}),'tabularopt:ConstraintOutput');
            test.verifyError(@() tabularopt(@(x) x.x,v,base{:},'XConstraintFcn',@(x) 1), ...
                'tabularopt:XConstraintOutput');
            test.verifyError(@() tabularopt(@(x) x.x,v,base{:},'OutputFcn',@(r,s) 1), ...
                'tabularopt:OutputFcnReturn');
            test.verifyError(@() tabularopt(@throwObjective,v,base{:}),'test:ObjectiveFailure');
            r = tabularopt(@(x) x.x,v,base{:});
            test.verifyError(@() predictObjective(r,r.XTrace),'tabularopt:InsufficientData');
        end

        function parallelEvaluation(test)
            %PARALLELEVALUATION Exercise pool fallback and Constant objective dispatch.
            direct = icl.evaluateObjective(@(p)p.x,table(0.5,'VariableNames',{'x'}),0);
            test.verifyEqual(direct.Value,0.5);
            r = tabularopt(@(p)p.x,optimizableVariable('x',[0 1]), ...
                'UseParallel',true,'MaxObjectiveEvaluations',2, ...
                'NumCandidates',4,'Verbose',0);
            test.verifyEqual(r.NumObjectiveEvaluations,2);
            test.verifyEqual(icl.options('ParallelMethod','model-prediction').ParallelMethod, ...
                'model-prediction');
            test.verifyError(@() icl.options('ParallelMethod','bad'), ...
                'MATLAB:unrecognizedStringChoice');
        end

        function surrogateAndDomainErrors(test)
            %SURROGATEANDDOMAINERRORS Validate custom surrogate output and point types.
            %   Negative uncertainties must fail rather than appear successful.
            %   Check non-double numeric columns, fractional integer values,
            %   noncategorical columns and unknown declared category values.
            v = optimizableVariable('x',[0 1]);
            initial = {'InitialX',table([0;1],'VariableNames',{'x'}), ...
                'InitialObjective',[0;1],'MaxObjectiveEvaluations',2,'Verbose',0,'NumCandidates',4};
            test.verifyError(@() tabularopt(@sin,v,initial{:},'SurrogateFcn',@badSurrogate), ...
                'tabularopt:SurrogateOutput');
            r = tabularopt(@sin,v,initial{:},'SurrogateFcn',@testSurrogate);
            test.verifyError(@() predictObjective(r,table(single(0),'VariableNames',{'x'})), ...
                'tabularopt:PointDomain');
            integer = optimizableVariable('x',[1 3],'Type','integer');
            test.verifyError(@() tabularopt(@sin,integer,'InitialX', ...
                table(1.5,'VariableNames',{'x'})),'tabularopt:PointDomain');
            category = optimizableVariable('x',{'a','b'},'Type','categorical');
            test.verifyError(@() tabularopt(@sin,category,'InitialX', ...
                table(1,'VariableNames',{'x'})),'tabularopt:PointDomain');
            test.verifyError(@() tabularopt(@sin,category,'InitialX', ...
                table(categorical({'c'}),'VariableNames',{'x'})),'tabularopt:PointDomain');
        end

        function acquisitions(test)
            %ACQUISITIONS Check EI, PI, LCB, quadrature/Student-t and exploration.
            %   Exercise all six supported acquisition names. Verify improved
            %   points rank higher, deterministic EI/PI limits are correct,
            %   quadrature and Student-t tail branches work, and plus exploration
            %   responds to predicted noise and over-exploitation.
            names = {'expected-improvement','expected-improvement-plus', ...
                'expected-improvement-per-second','expected-improvement-per-second-plus', ...
                'lower-confidence-bound','probability-of-improvement'};
            for k = 1:numel(names)
                o = icl.options('AcquisitionFunctionName',names{k});
                scores = icl.acquisition([-1;1],[0;0],[0;0],0,o,2);
                test.verifyTrue(all(isfinite(scores)));
                test.verifyGreaterThan(scores(1),scores(2));
                if strcmp(names{k},'expected-improvement')
                    test.verifyEqual(scores,[1;0]);
                elseif strcmp(names{k},'probability-of-improvement')
                    test.verifyEqual(scores,[1;0]);
                end
                o = icl.options('AcquisitionFunctionName',names{k},'ExecutionEnvironment','auto');
                s = icl.acquisition(0,1,0,0,o,1);
                test.verifyGreaterThan(s,0);
            end
            o = icl.options('AcquisitionFunctionName','expected-improvement-plus');
            test.verifyEqual(icl.acquisition(0,1,1,0,o,1), ...
                icl.acquisition(0,1,0,0,o,1));
            lcb = icl.options('AcquisitionFunctionName','lower-confidence-bound','ExplorationRatio',10);
            test.verifyEqual(icl.acquisition(3,1,0,0,lcb,1),-1);
            pi = icl.options('AcquisitionFunctionName','probability-of-improvement');
            test.verifyLessThan(icl.acquisition(0,1,0.5,0,pi,1),1);
            model = icl.StudentTProcess([0;0.5;1],[-1;0.2;0.3],false);
            scaled = model.withAmplitudeScale(10);
            [m,e,a] = scaled.predict([0.25;0.75]);
            test.verifyTrue(all(isfinite([m;e;a])) && all(e>=0&a>=0));
            initial = table([0;1],'VariableNames',{'x'});
            timed = tabularopt(@(p)p.x,optimizableVariable('x',[0 1]), ...
                'InitialX',initial,'InitialObjective',[0;1], ...
                'InitialObjectiveEvaluationTimes',[1;2], ...
                'MaxObjectiveEvaluations',2,'SurrogateModel','student-t', ...
                'NumCandidates',4,'Verbose',0);
            timing = predictObjectiveEvaluationTime(timed,initial);
            test.verifySize(timing,[2 1]);
            test.verifyTrue(all(isfinite(timing)&timing>0));
            batched = tabularopt(@(p)p.x,optimizableVariable('x',[0 1]), ...
                'InitialX',initial,'InitialObjective',[0;1], ...
                'MaxObjectiveEvaluations',2,'SurrogateFcn',@testSurrogate, ...
                'NumCandidates',4,'Verbose',0);
            query = table(linspace(0,1,4097)','VariableNames',{'x'});
            [m,e,a] = predictObjective(batched,query);
            test.verifySize(m,[4097 1]);
            test.verifySize(e,[4097 1]);
            test.verifySize(a,[4097 1]);
            % Verify Student-t heavy tails give larger tail EI/PI than Gaussian
            oEI = icl.options('AcquisitionFunctionName','expected-improvement');
            oPI = icl.options('AcquisitionFunctionName','probability-of-improvement');
            tDetails = struct('Nu',5);
            test.verifyGreaterThan(icl.acquisition(2,1,0,0,oEI,1,tDetails), ...
                icl.acquisition(2,1,0,0,oEI,1));
            test.verifyGreaterThan(icl.acquisition(2,1,0,0,oPI,1,tDetails), ...
                icl.acquisition(2,1,0,0,oPI,1));
            % Verify exact quadrature integration over skewed/warped nodes
            qDetails = struct('Nodes',[-2 0 1; 0 1 2],'Weights',[0.25 0.5 0.25]);
            test.verifyEqual(icl.acquisition([0;1],[1;1],[0;0],0,oEI,1,qDetails),[0.5;0],'AbsTol',1e-12);
            test.verifyEqual(icl.acquisition([0;1],[1;1],[0;0],0,oPI,1,qDetails),[0.25;0],'AbsTol',1e-12);
        end

        function refinementAndPlusPreservePredictions(test)
            initial = table([0;0.5;1],'VariableNames',{'x'});
            common = {'InitialX',initial,'InitialObjective',[0.4;0;0.6], ...
                'MaxObjectiveEvaluations',3,'NumSeedPoints',3,'NumCandidates',6, ...
                'SurrogateModel','student-t','Verbose',0};
            r = tabularopt(@(p) p.x,optimizableVariable('x',[0 1]),common{:}, ...
                'AcquisitionFunctionName','expected-improvement-plus','ExplorationRatio',100);
            [beforeM,beforeE,beforeA] = predictObjective(r,initial);
            scores = acquisitionScores(r,initial);
            test.verifyTrue(all(isfinite(scores)));
            [afterM,afterE,afterA] = predictObjective(r,initial);
            test.verifyEqual(afterM,beforeM);
            test.verifyEqual(afterE,beforeE);
            test.verifyEqual(afterA,beforeA);
            refined = resume(r,'RefineAcquisition',true,'MaxObjectiveEvaluations',1, ...
                'AcquisitionFunctionName','expected-improvement');
            test.verifyEqual(refined.NumObjectiveEvaluations,4);
            test.verifyTrue(refined.Options.RefineAcquisition);
        end

        function refinedIncumbentUsesFeasiblePool(test)
            vars = optimizableVariable('x',[0 1]);
            initial = table([0.8;0.9],'VariableNames',{'x'});
            common = {'InitialX',initial,'InitialObjective',[0.8;0.9], ...
                'MaxObjectiveEvaluations',2,'NumSeedPoints',2,'NumCandidates',32, ...
                'RandomSeed',9,'Verbose',0,'SurrogateFcn',@linearSurrogate, ...
                'XConstraintFcn',@(x) x.x>=0.5, ...
                'AcquisitionFunctionName','expected-improvement', ...
                'IsObjectiveDeterministic',true};
            baseline = tabularopt(@(x) x.x,vars,common{:});
            refined = tabularopt(@(x) x.x,vars,common{:},'RefineAcquisition',true);
            query = table(0.7,'VariableNames',{'x'});
            baselineScore = acquisitionScores(baseline,query);
            refinedScore = acquisitionScores(refined,query);
            test.verifyLessThan(refinedScore,baselineScore);
            options = icl.options('AcquisitionFunctionName','expected-improvement');
            minimumFeasibleScore = icl.acquisition(0.7,0.2,0.1,0.5,options,1);
            test.verifyGreaterThanOrEqual(refinedScore,minimumFeasibleScore);

            infeasible = tabularopt(@coupledObjective,vars, ...
                'InitialX',initial,'InitialObjective',[0.8;0.9], ...
                'NumCoupledConstraints',1,'InitialConstraintViolations',[1;1], ...
                'MaxObjectiveEvaluations',2,'NumSeedPoints',2,'NumCandidates',8, ...
                'Verbose',0,'SurrogateFcn',@linearSurrogate,'RefineAcquisition',true);
            [~,~,~,probability] = predictConstraints(infeasible,query);
            test.verifyFalse(any(infeasible.FeasibilityTrace));
            test.verifyEqual(acquisitionScores(infeasible,query),probability,'AbsTol',1e-12);

            old = warning('off','tabularopt:NonfiniteObjective');
            restore = onCleanup(@() warning(old));
            errors = tabularopt(@coupledObjective,vars, ...
                'InitialX',table([0;0.5;1],'VariableNames',{'x'}), ...
                'InitialObjective',[0;1;2],'InitialErrorValues',[1;-1;NaN], ...
                'NumCoupledConstraints',1,'InitialConstraintViolations',[1;1;1], ...
                'MaxObjectiveEvaluations',3,'NumSeedPoints',2,'NumCandidates',4, ...
                'Verbose',0,'SurrogateFcn',@linearSurrogate,'RefineAcquisition',true);
            test.verifyFalse(any(errors.FeasibilityTrace));
            test.verifyTrue(isfinite(acquisitionScores(errors,query)));
        end

        function nonvisitedBestPointSearchesPool(test)
            initial = table([0.8;0.9],'VariableNames',{'x'});
            r = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]), ...
                'InitialX',initial,'InitialObjective',[0.8;0.9], ...
                'MaxObjectiveEvaluations',2,'NumCandidates',32,'Verbose',0, ...
                'SurrogateFcn',@linearSurrogate,'RandomSeed',9);
            before = rng;
            [x,value,index] = bestPoint(r,'Criterion','min-mean');
            test.verifyLessThan(value,0.5);
            test.verifyEqual(value,x.x,'AbsTol',1e-12);
            test.verifyTrue(isnan(index));
            [again,upper] = bestPoint(r,'Criterion','min-upper-confidence-interval', ...
                'Alpha',0.1);
            test.verifyEqual(upper,again.x+norminv(0.9)*0.2,'AbsTol',1e-12);
            test.verifyEqual(rng,before);
            [repeated,repeatedValue] = bestPoint(r,'Criterion','min-mean');
            test.verifyEqual(repeated,x);
            test.verifyEqual(repeatedValue,value);
        end

        function priorUnknownErrorsAndTimes(test)
            initial = table([0;1],'VariableNames',{'x'});
            common = {'InitialX',initial,'MaxObjectiveEvaluations',2, ...
                'NumCandidates',4,'Verbose',0};
            r = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]),common{:}, ...
                'InitialObjective',[0;1],'InitialObjectiveEvaluationTimes',[1;2], ...
                'InitialIterationTimes',[NaN;3],'InitialUserData',{'a';'b'}, ...
                'SurrogateFcn',@linearSurrogate);
            test.verifyTrue(all(isnan(r.ErrorTrace)));
            test.verifyEqual(r.IterationTimeTrace,[1;3]);
            test.verifyEqual(r.MinObjective,0);
            test.verifyEqual(r.ObservedFeasibilityTrace,[true;true]);
            test.verifyEqual(r.UserDataTrace,{'a';'b'});
            untimed = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]),common{:}, ...
                'InitialObjective',[0;1],'InitialObjectiveEvaluationTimes',[Inf;2], ...
                'SurrogateFcn',@linearSurrogate);
            test.verifyEqual(predictObjectiveEvaluationTime(untimed,initial),[2;2]);
            unknown = tabularopt(@(~) error('test:UnexpectedEvaluation','Unexpected call.'), ...
                optimizableVariable('x',[0 1]),common{:}, ...
                'InitialObjectiveEvaluationTimes',[1;2]);
            test.verifyTrue(all(isnan(unknown.ObjectiveTrace)));
            test.verifyTrue(all(isnan(unknown.ErrorTrace)));
            constrained = tabularopt(@(~) error('test:UnexpectedEvaluation','Unexpected call.'), ...
                optimizableVariable('x',[0 1]),common{:}, ...
                'NumCoupledConstraints',1,'InitialConstraintViolations',[-1;1]);
            test.verifyEqual(constrained.ConstraintsTrace,[-1;1]);
            test.verifyTrue(all(isnan(constrained.ObjectiveTrace)));
            test.verifyError(@() icl.options('InitialErrorValues',1),'tabularopt:InitialData');
        end

        function changedBoundsExcludeOldRows(test)
            initial = table([0;0.6;1],'VariableNames',{'x'});
            r = tabularopt(@(~) 10,optimizableVariable('x',[0 1]), ...
                'InitialX',initial,'InitialObjective',[-10;1;2], ...
                'MaxObjectiveEvaluations',3,'NumCandidates',8,'Verbose',0, ...
                'SurrogateFcn',@linearSurrogate);
            resumed = resume(r,'VariableDescriptions',optimizableVariable('x',[0.5 1]), ...
                'MaxObjectiveEvaluations',1);
            test.verifyEqual(resumed.XTrace(1,:),initial(1,:));
            test.verifyEqual(resumed.MinObjective,1);
            test.verifyEqual(resumed.XAtMinObjective.x,0.6);
            [point,value] = bestPoint(resumed,'Criterion','min-observed');
            test.verifyEqual(point.x,0.6);
            test.verifyEqual(value,1);
            test.verifyTrue(isfinite(predictObjective(resumed,point)));
        end

        function conditionalMissingValues(test)
            vars = [optimizableVariable('kind',{'off','on'},'Type','categorical'), ...
                optimizableVariable('amount',[0 1],'Type','integer')];
            initial = table(categorical({'off';'on'},{'off','on'}),[1;1], ...
                'VariableNames',{'kind','amount'});
            r = tabularopt(@objective,vars,'InitialX',initial, ...
                'MaxObjectiveEvaluations',3,'NumCandidates',32,'NumSeedPoints',2, ...
                'Verbose',0,'RandomSeed',12,'IsObjectiveDeterministic',true, ...
                'ConditionalVariableFcn',@conditional,'XConstraintFcn',@constraint, ...
                'SurrogateFcn',@testSurrogate,'RefineAcquisition',true);
            off = r.XTrace.kind=='off';
            test.verifyTrue(any(off));
            test.verifyTrue(all(isnan(r.XTrace.amount(off))));
            test.verifyTrue(all(isfinite(r.XTrace.amount(~off))));
            test.verifyEqual(height(unique(r.XTrace,'rows')),3);
            test.verifyTrue(all(isfinite(predictObjective(r,r.XTrace))));
            inactive = r.XTrace(find(off,1),:);
            supplied = inactive;
            supplied.amount = 1;
            test.verifyEqual(predictObjective(r,supplied),predictObjective(r,inactive));
            test.verifyError(@() icl.Domain.encode(vars,r.XTrace),'tabularopt:PointDomain');
            catVars = optimizableVariable('choice',{'first','second'},'Type','categorical');
            missing = table(categorical({'other'},{'first','second'}), ...
                'VariableNames',{'choice'});
            test.verifyEqual(icl.Domain.encode(catVars,missing,true),0);
            test.verifyError(@() icl.Domain.encode(catVars,missing),'tabularopt:PointDomain');
            catVars = [optimizableVariable('kind',{'off','on'},'Type','categorical'), ...
                optimizableVariable('choice',{'first','second'},'Type','categorical')];
            catInitial = table(categorical({'off';'on'},{'off','on'}), ...
                categorical({'second';'second'},{'first','second'}), ...
                'VariableNames',{'kind','choice'});
            catResult = tabularopt(@catObjective,catVars,'InitialX',catInitial, ...
                'MaxObjectiveEvaluations',2,'NumCandidates',4,'Verbose',0, ...
                'ConditionalVariableFcn',@catConditional,'SurrogateFcn',@testSurrogate);
            test.verifyTrue(isundefined(catResult.XTrace.choice(1)));
            test.verifyTrue(all(isfinite(predictObjective(catResult,catResult.XTrace))));
            function x = conditional(x)
                x.amount(x.kind=='off') = NaN;
            end
            function ok = constraint(x)
                assert(all(isnan(x.amount(x.kind=='off'))));
                ok = true(height(x),1);
            end
            function y = objective(x)
                assert(x.kind~='off' || isnan(x.amount));
                y = double(x.kind=='on');
            end
            function x = catConditional(x)
                inactive = x.kind=='off';
                x.choice(inactive) = categorical(repmat({''},nnz(inactive),1),{'first','second'});
            end
            function y = catObjective(x)
                assert(x.kind~='off' || isundefined(x.choice));
                y = double(x.kind=='on');
            end
        end

        function fakeParallelScheduler(test)
            initial = table([0;1],'VariableNames',{'x'});
            common = {'InitialX',initial,'InitialObjective',[0;1], ...
                'MaxObjectiveEvaluations',2,'NumCandidates',8,'NumSeedPoints',2, ...
                'MinWorkerUtilization',2,'Verbose',0,'SurrogateFcn',@linearSurrogate};
            pool = struct('NumWorkers',2);
            r = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]),common{:});
            pending = FakePending();
            [completed,stopped] = r.runParallel(pool,5,0,tic,false,pending);
            test.verifyFalse(stopped);
            test.verifyEqual(completed.NumObjectiveEvaluations,5);
            test.verifyEqual(numel(pending.Submitted),3);
            test.verifyEqual(pending.MaxPending,2);
            test.verifyEqual(completed.XTrace(3,:),pending.Submitted{2});
            test.verifyEqual(pending.count(),0);
            test.verifyEqual(pending.Canceled,0);

            pending = FakePending();
            [oneSlot,~] = r.runParallel(pool,3,0,tic,false,pending);
            test.verifyEqual(oneSlot.NumObjectiveEvaluations,3);
            test.verifyEqual(numel(pending.Submitted),1);
            test.verifyEqual(pending.MaxPending,1);

            pending = FakePending();
            pending.Timeout = true;
            [timed,~] = r.runParallel(pool,5,0,tic,false,pending);
            test.verifyEqual(timed.StopReason,'MaxTime');
            test.verifyEqual(timed.NumObjectiveEvaluations,2);
            test.verifyEqual(pending.Canceled,2);

            stopping = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]),common{:}, ...
                'OutputFcn',@(r,state) strcmp(state,'iteration'));
            pending = FakePending();
            [stoppedResult,stopped] = stopping.runParallel(pool,5,0,tic,false,pending);
            test.verifyTrue(stopped);
            test.verifyEqual(stoppedResult.NumObjectiveEvaluations,3);
            test.verifyEqual(pending.Canceled,1);

            pending = FakePending();
            pending.FailFetch = true;
            test.verifyError(@() r.runParallel(pool,5,0,tic,false,pending), ...
                'test:FakeWorkerFailure');
            test.verifyEqual(pending.Canceled,2);
            test.verifyEqual(pending.count(),0);

            failing = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]),common{:}, ...
                'OutputFcn',@throwCallback);
            pending = FakePending();
            test.verifyError(@() failing.runParallel(pool,5,0,tic,false,pending), ...
                'test:CallbackFailure');
            test.verifyEqual(pending.Canceled,1);
        end

        function plotResults(test)
            %PLOTRESULTS Verify both implicit and explicit axes plotting.
            %   Plot an observed-minimum trace into offscreen axes, then the
            %   current axes. Verify the returned line contains actual trace
            %   values and counts, not an unrelated plotting placeholder.
            r = tabularopt(@(x) x.x,optimizableVariable('x',[0 1]), ...
                'MaxObjectiveEvaluations',1,'Verbose',0,'NumCandidates',4);
            figureHandle = figure('Visible','off');
            cleanup = onCleanup(@() close(figureHandle));
            ax = axes(figureHandle);
            h = plot(r,ax);
            test.verifyEqual(h.YData,r.ObjectiveMinimumTrace');
            h = plot(r);
            test.verifyEqual(h.XData,1);
        end
    end
end

function [m,e,a] = testSurrogate(~,~,query)
%TESTSURROGATE Return controlled analytic predictions for API testing only.
m = sum((query-0.25).^2,2);
e = 0.2*ones(size(m)); a = 0.1*ones(size(m));
end

function [m,e,a] = linearSurrogate(~,~,query)
m = query(:,1);
e = 0.2*ones(size(m));
a = 0.1*ones(size(m));
end

function [m,e,a] = badSurrogate(~,~,query)
%BADSURROGATE Return invalid uncertainty to exercise output validation.
m = zeros(size(query,1),1); e = -ones(size(m)); a = e;
end

function [value,constraints,data] = mixedObjective(x)
%MIXEDOBJECTIVE Return an objective and user data without coupled constraints.
value = x.rate+x.count;
constraints = [];
data = struct('count',x.count);
end

function [value,constraints] = coupledObjective(~)
%COUPLEDOBJECTIVE Return unsupported coupled constraints for validation.
value = 1; constraints = 1;
end

function value = slowObjective(x)
%SLOWOBJECTIVE Introduce a measurable evaluation duration for MaxTime tests.
pause(0.03);
value = x.x;
end

function value = throwObjective(~)
%THROWOBJECTIVE Raise an objective exception that TABULAROPT must propagate.
value = NaN; %#ok<NASGU>
error('test:ObjectiveFailure','Intentional test failure.');
end

function stop = stopAfterTwo(result,state)
%STOPAFTERTWO Stop after exactly two recorded objective evaluations.
stop = strcmp(state,'iteration') && result.NumObjectiveEvaluations>=2;
end

function stop = throwCallback(~,state)
stop = false;
if strcmp(state,'iteration')
    error('test:CallbackFailure','Intentional callback failure.');
end
end
