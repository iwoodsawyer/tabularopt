classdef TestBayesoptExamples < matlab.unittest.TestCase
    %TESTBAYESOPTEXAMPLES Exercise three original Bayesian workflow adaptations.
    %   Uses actual MATLAB learners and real EpICL/Student-t predictions.
    %   Small fixed synthetic datasets keep this a regression suite, not a
    %   performance benchmark. No MathWorks example source is copied.
    %   See Contents and bayesopt_example_catalog for scope and known gaps.

    properties (ClassSetupParameter)
        Configuration = {struct('Budget',6,'NumCandidates',16, ...
            'ModelSize','small','ExecutionEnvironment','auto')}
    end
    properties (TestParameter)
        SurrogateModel = {'epicl','student-t'}
    end
    properties (Access=private)
        Config
    end

    methods (TestClassSetup)
        function configure(test,Configuration)
            %CONFIGURE Receive runner settings without global configuration.
            test.Config = Configuration;
        end
    end
    methods (TestMethodSetup)
        function seedTraining(test)
            %SEEDTRAINING Make learner randomness reproducible and restore it.
            original = rng;
            test.addTeardown(@() rng(original));
            rng(41,'twister');
        end
    end

    methods (Test)
        function regressionModelSelection(test,SurrogateModel)
            %REGRESSIONMODELSELECTION Select linear/tree/SVM models explicitly.
            %   All families are evaluated initially. Check typed categorical
            %   choices, real fitted-model user data and held-out predictions.
            %   This adapts the Bayesian part of automated model selection;
            %   it does not claim FITRAUTO/ASHA or conditional-variable support.
            [x,y,xv,yv] = regressionData;
            vars = [optimizableVariable('Family',{'linear','tree','svm'},'Type','categorical'), ...
                optimizableVariable('Lambda',[0.01 10],'Transform','log'), ...
                optimizableVariable('Scale',[0.2 3],'Transform','log'), ...
                optimizableVariable('Leaf',[2 12],'Type','integer')];
            initial = table(categorical({'linear';'tree';'svm'}),[0.1;1;0.3], ...
                [1;0.5;2],[4;6;8],'VariableNames',{'Family','Lambda','Scale','Leaf'});
            r = test.optimize(@objective,vars,initial,SurrogateModel,true);
            [~,value,index] = bestPoint(r,'Criterion','min-observed');
            data = r.UserDataTrace{index};
            prediction = predict(data.Model,xv);
            test.verifySize(prediction,size(yv));
            test.verifyTrue(all(isfinite(prediction)));
            test.verifyEqual(mean((prediction-yv).^2),value,'RelTol',1e-10,'AbsTol',1e-12);
            test.verifyEqual(numel(unique(r.XTrace.Family(1:3))),3);

            function [value,c,data] = objective(t)
                %OBJECTIVE Train one family and return held-out MSE/model data.
                switch char(t.Family)
                    case 'linear'
                        model = fitrlinear(x,y,'Learner','leastsquares', ...
                            'Regularization','ridge','Lambda',t.Lambda,'Solver','lbfgs');
                    case 'tree'
                        model = fitrtree(x,y,'MinLeafSize',t.Leaf);
                    case 'svm'
                        model = fitrsvm(x,y,'KernelFunction','gaussian', ...
                            'KernelScale',t.Scale,'BoxConstraint',1/t.Lambda,'Standardize',true);
                    otherwise
                        error('tabularopt:ExampleFamily','Unexpected model family.');
                end
                value = mean((predict(model,xv)-yv).^2);
                c = [];
                data = struct('Model',model,'Family',t.Family);
            end
        end

        function boostedRegressionTuning(test,SurrogateModel)
            %BOOSTEDREGRESSIONTUNING Tune a boosted ensemble with fixed-fold CV.
            %   Optimize rate, tree count and leaf size using actual three-fold
            %   MSE. Recompute the best loss independently and fit a final model.
            [x,y,xv,yv] = regressionData;
            folds = cvpartition(numel(y),'KFold',3);
            vars = [optimizableVariable('Rate',[0.02 0.8],'Transform','log'), ...
                optimizableVariable('Cycles',[5 25],'Type','integer'), ...
                optimizableVariable('Leaf',[2 12],'Type','integer')];
            initial = table([0.05;0.5],[8;15],[3;8], ...
                'VariableNames',{'Rate','Cycles','Leaf'});
            r = test.optimize(@objective,vars,initial,SurrogateModel,true);
            [point,value] = bestPoint(r,'Criterion','min-observed');
            test.verifyEqual(objective(point),value,'RelTol',1e-10,'AbsTol',1e-12);
            model = fitrensemble(x,y,'Method','LSBoost','LearnRate',point.Rate, ...
                'NumLearningCycles',point.Cycles,'Learners',templateTree('MinLeafSize',point.Leaf));
            prediction = predict(model,xv);
            test.verifySize(prediction,size(yv));
            test.verifyTrue(all(isfinite(prediction)));

            function value = objective(t)
                %OBJECTIVE Return cross-validated MSE using unchanged folds.
                model = fitrensemble(x,y,'Method','LSBoost','LearnRate',t.Rate, ...
                    'NumLearningCycles',t.Cycles,'Learners',templateTree('MinLeafSize',t.Leaf), ...
                    'CVPartition',folds);
                value = kfoldLoss(model);
            end
        end

        function tallKernelClassification(test,SurrogateModel)
            %TALLKERNELCLASSIFICATION Optimize real tall-array kernel training.
            %   Tune scale and regularization using gathered holdout error.
            %   Kernel training is stochastic, so deterministic duplicate
            %   exclusion is disabled. Missing tall support is a real failure.
            previousReducer = gcmr('nocreate');
            restore = onCleanup(@() restoreReducer(previousReducer));
            mapreducer(0);
            stream = RandStream('mt19937ar','Seed',53);
            x = randn(stream,120,3);
            labels = categorical(x(:,1)+0.4*x(:,2)>0,[false true],{'negative','positive'});
            xt = tall(x(1:90,:));
            yt = tall(labels(1:90));
            xv = tall(x(91:end,:));
            yv = tall(labels(91:end));
            vars = [optimizableVariable('Scale',[0.2 3],'Transform','log'), ...
                optimizableVariable('Lambda',[0.001 0.1],'Transform','log')];
            initial = table([0.5;2],[0.005;0.05],'VariableNames',{'Scale','Lambda'});
            r = test.optimize(@objective,vars,initial,SurrogateModel,false);
            test.verifyTrue(all(r.ObjectiveTrace>=0 & r.ObjectiveTrace<=1));
            [~,value,index] = bestPoint(r,'Criterion','min-observed');
            model = r.UserDataTrace{index}.Model;
            prediction = gather(predict(model,xv));
            test.verifySize(prediction,[30 1]);
            test.verifyFalse(any(isundefined(prediction)));
            truth = labels(91:end);
            weights = zeros(size(truth));
            % MATLAB LOSS normalizes validation weights to the training priors.
            for k = 1:numel(model.ClassNames)
                mask = truth==model.ClassNames(k);
                test.assertGreaterThan(nnz(mask),0);
                weights(mask) = model.Prior(k)/nnz(mask);
            end
            risk = sum(weights.*double(prediction~=truth))/sum(weights);
            test.verifyEqual(risk,value,'AbsTol',1e-12);

            function [value,c,data] = objective(t)
                %OBJECTIVE Fit a tall kernel classifier and gather scalar loss.
                model = fitckernel(xt,yt,'KernelScale',t.Scale,'Lambda',t.Lambda, ...
                    'NumExpansionDimensions',64,'IterationLimit',50,'Verbose',0);
                value = gather(loss(model,xv,yv));
                c = [];
                data = struct('Model',model);
            end
        end

        function automaticAndParallelOptionsFailExplicitly(test)
            %AUTOMATICANDPARALLELOPTIONSFAILEXPLICITLY Guard known API gaps.
            %   Rejected options must not silently run an unrelated optimizer.
            vars = optimizableVariable('x',[0 1]);
            objective = @(t) t.x^2;
            r = tabularopt(objective,vars,'UseParallel',true, ...
                'MaxObjectiveEvaluations',2,'Verbose',0,'NumCandidates',4);
            test.verifyEqual(r.NumObjectiveEvaluations,2);
            rc = tabularopt(objective,vars,'ConditionalVariableFcn',@(t) t, ...
                'MaxObjectiveEvaluations',2,'Verbose',0,'NumCandidates',4);
            test.verifyEqual(rc.NumObjectiveEvaluations,2);
            for option = {'OptimizeHyperparameters','HyperparameterOptimizationOptions','Optimizer'}
                test.verifyError(@() tabularopt(objective,vars,option{1},'asha'), ...
                    'MATLAB:InputParser:UnmatchedParameter');
            end
        end
    end

    methods (Access=private)
        function r = optimize(test,objective,vars,initial,surrogate,deterministic)
            %OPTIMIZE Run the selected real backend and check the result contract.
            r = tabularopt(objective,vars,'InitialX',initial, ...
                'MaxObjectiveEvaluations',test.Config.Budget,'NumCandidates',test.Config.NumCandidates, ...
                'SurrogateModel',surrogate,'FallbackModel','none','ModelSize',test.Config.ModelSize, ...
                'ExecutionEnvironment',test.Config.ExecutionEnvironment, ...
                'IsObjectiveDeterministic',deterministic,'RandomSeed',19, ...
                'Verbose',0,'PlotFcn',[],'AcquisitionFunctionName','expected-improvement');
            test.verifyEqual(r.ActiveSurrogate,surrogate);
            test.verifyEqual(r.NumObjectiveEvaluations,test.Config.Budget);
            test.verifyEqual(r.XTrace(1:height(initial),:),initial);
            test.verifyTrue(all(isfinite(r.ObjectiveTrace)));
            test.verifyEqual(r.ErrorTrace,-ones(test.Config.Budget,1));
            [point,value,index] = bestPoint(r,'Criterion','min-observed');
            test.verifyEqual(value,min(r.ObjectiveTrace));
            test.verifyEqual(point,r.XTrace(index,:));
            [m,e,a] = predictObjective(r,r.XTrace);
            test.verifySize(m,[test.Config.Budget 1]);
            test.verifySize(e,size(m));
            test.verifySize(a,size(m));
            test.verifyTrue(all(isfinite([m;e;a])) && all(e>=0 & a>=0));
        end
    end
end

function [x,y,xv,yv] = regressionData()
%REGRESSIONDATA Return fixed nonlinear training and held-out regression data.
%   X/Y contain 90 observations; XV/YV contain 30 separate observations.
%   Uses a local stream without consuming the caller's random numbers.
stream = RandStream('mt19937ar','Seed',37);
allX = randn(stream,120,3);
allY = sin(2*allX(:,1))+0.5*allX(:,2).^2-0.3*allX(:,3)+0.05*randn(stream,120,1);
x = allX(1:90,:);
y = allY(1:90);
xv = allX(91:end,:);
yv = allY(91:end);
end

function restoreReducer(previous)
%RESTOREREDUCER Restore an explicit reducer or the default execution mode.
if isempty(previous)
    mapreducer;
else
    mapreducer(previous);
end
end
