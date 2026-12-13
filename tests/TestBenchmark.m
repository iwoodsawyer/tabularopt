classdef TestBenchmark < matlab.unittest.TestCase
    %TESTBENCHMARK Verify the real performance experiment's comparison contract.
    %   Uses a small budget on actual radar data, not synthetic timing stubs.
    %   Larger ten-seed results are produced by EXAMPLES_TABULAROPT.
    methods (Test)
        function olympusLogGapPlots(test)
            summary = table(["A";"B"],["cpu";"cpu"],[-9;-9.9],[2;0.2],[1;1], ...
                'VariableNames',{'Method','Device','mean_BestObjective', ...
                'std_BestObjective','mean_WallSeconds'});
            history = table(["A";"A";"B";"B"],repmat("cpu",4,1),[1;2;1;2], ...
                [-8;-9;-9;-10],'VariableNames',{'Method','Device','Evaluation','BestObjective'});
            original = get(groot,'defaultFigureVisible');
            test.addTeardown(@() set(groot,'defaultFigureVisible',original));
            set(groot,'defaultFigureVisible','off');
            fig = icl.plotBenchmark(summary,history,'schwefel',-10);
            test.addTeardown(@() close(fig));
            axes = findall(fig,'Type','axes');
            test.verifyEqual(sum(strcmp({axes.YScale},'log')),2);
            errorBars = findall(fig,'Type','errorbar');
            test.verifyEqual(errorBars.YData,[1 0.1],'AbsTol',1e-12);
            test.verifyTrue(all(errorBars.YData-errorBars.YNegativeDelta>0));
            test.verifyEqual(xlim(ancestor(errorBars,'axes')),[0.5 2.5]);
            test.verifyError(@() icl.plotBenchmark(summary,history,'schwefel',-9), ...
                'tabularopt:BenchmarkPlotMinimum');
        end

        function olympusBenchmarkContract(test)
            problems = {'branin','rastrigin','rosenbrock','ackley','levy', ...
                'zakharov','styblinski-tang','schwefel'};
            objective = @(x) sum(x.^2,2);
            stream = RandStream('mt19937ar','Seed',3);
            starts = cummin(objective(rand(stream,4,2)));
            before = rng;
            originalPath = path;
            for k = 1:numel(problems)
                [b,s,p,h] = benchmark_tabularopt('Problem',problems{k},'Seeds',3, ...
                    'Budget',5,'NumCandidates',4,'Devices',{'cpu'}, ...
                    'Variants',{'small'},'IncludeStudentT',true,'ObjectiveFcn',objective);
                test.verifyEqual(path,originalPath);
                test.verifyEqual(h.BestObjective(1:4),starts,'AbsTol',1e-12);
                test.verifyEqual(b.Evaluations,5*ones(4,1));
                test.verifyEqual(height(s),4);
                test.verifyEqual(height(p),3);
                test.verifyEqual(height(h),20);
                test.verifyTrue(all(isfinite(b.BestObjective)));
                for j = 1:4
                    test.verifyEqual(h.BestObjective((j-1)*5+(1:4)),h.BestObjective(1:4));
                    test.verifyEqual(h.BestObjective(j*5),b.BestObjective(j),'AbsTol',1e-10);
                end
            end
            test.verifyEqual(rng,before);
            [b,~,~,h] = benchmark_tabularopt('Problem','schwefel','Dimension',3, ...
                'Seeds',1,'Budget',6,'NumCandidates',2,'Variants',{'small'},'Devices',{'cpu'}, ...
                'ObjectiveFcn',objective);
            test.verifyEqual(b.Evaluations,6*ones(3,1));
            test.verifyEqual(height(h),18);
            test.verifyEqual(h.BestObjective(1:5),h.BestObjective(7:11));
            test.verifyEqual(h.BestObjective(1:5),h.BestObjective(13:17));
            test.verifyError(@() benchmark_tabularopt('Problem','branin','Dimension',3), ...
                'tabularopt:BenchmarkDimension');
            test.verifyError(@() benchmark_tabularopt('Problem','radar','Dimension',2), ...
                'tabularopt:BenchmarkDimension');
            test.verifyError(@() benchmark_tabularopt('Problem','rastrigin', ...
                'Dimension',4,'Budget',5),'tabularopt:BenchmarkBudget');
            test.verifyError(@() benchmark_tabularopt('Problem','branin'), ...
                'tabularopt:BenchmarkObjective');
            test.verifyError(@() benchmark_tabularopt('Problem','radar','ObjectiveFcn',objective), ...
                'tabularopt:BenchmarkObjective');
            test.verifyEqual(path,originalPath);
            original = get(groot,'defaultFigureVisible');
            test.addTeardown(@() set(groot,'defaultFigureVisible',original));
            set(groot,'defaultFigureVisible','off');
            [~,s,~,h] = benchmark_tabularopt('Problem','branin','Seeds',1, ...
                'Budget',4,'NumCandidates',2,'Variants',{'small'},'Devices',{'cpu'}, ...
                'ObjectiveFcn',objective);
            fig = icl.plotBenchmark(s,h,'branin');
            test.addTeardown(@() close(fig));
            test.verifyEqual(fig.Name,'branin: quality and search time');
            test.verifyEmpty(findall(fig,'Type','ConstantLine'));
            gapFig = icl.plotBenchmark(s,h,'branin',0);
            test.addTeardown(@() close(gapFig));
            axes = findall(gapFig,'Type','axes');
            test.verifyEqual(sum(strcmp({axes.YScale},'log')),2);
        end

        function hartmannDefinitionAndComparison(test)
            %HARTMANNDEFINITIONANDCOMPARISON Verify fair six-D runs.
            %   Check eight shared initial values, an additional evaluation for each method,
            %   actual CPU timings, paired counts, histories and plotting.
            objective = @(x) sum(x.^2,2);
            before = rng;
            [b,s,p,h] = benchmark_tabularopt('Problem','hartmann6','Seeds',3, ...
                'Budget',9,'NumCandidates',4,'Devices',{'cpu'}, ...
                'IncludeStudentT',true,'ObjectiveFcn',objective);
            test.verifyEqual(rng,before);
            test.verifySize(b,[6 7]);
            test.verifyEqual(b.Evaluations,9*ones(6,1));
            test.verifyTrue(all(isfinite(b.BestObjective) & b.BestObjective>=0));
            test.verifyTrue(all(b.Device=="cpu"));
            test.verifyTrue(all(isfinite(b.WallSeconds) & b.WallSeconds>0));
            test.verifyTrue(any(b.Method=="tabularopt (Student-t, CPU)"));
            test.verifyEqual(height(s),6);
            test.verifyEqual(height(p),5);
            test.verifyEqual(height(h),54);
            test.verifyEqual(p.Wins+p.Ties+p.Losses,ones(5,1));
            starts = h.BestObjective(1:8);
            for k = 1:6
                test.verifyEqual(h.BestObjective((k-1)*9+(1:8)),starts);
                test.verifyEqual(h.BestObjective(k*9),b.BestObjective(k));
            end
            original = get(groot,'defaultFigureVisible');
            test.addTeardown(@() set(groot,'defaultFigureVisible',original));
            set(groot,'defaultFigureVisible','off');
            fig = icl.plotBenchmark(s,h);
            test.addTeardown(@() close(fig));
            test.verifyEqual(numel(findall(fig,'Type','axes')),3);
            minimum = 0;
            gapFig = icl.plotBenchmark(s,h,'hartmann6',minimum);
            test.addTeardown(@() close(gapFig));
            axes = findall(gapFig,'Type','axes');
            test.verifyEqual(sum(strcmp({axes.YScale},'log')),2);
            bars = findall(gapFig,'Type','errorbar');
            test.verifyEqual(bars.YData(:),s.mean_BestObjective-minimum,'AbsTol',1e-12);
            test.verifyError(@() benchmark_tabularopt('Problem','hartmann6','Budget',7), ...
                'tabularopt:BenchmarkBudget');
        end

        function fairBudgetsAndTimings(test)
            %FAIRBUDGETSANDTIMINGS Test shared starts, real timings and RNG restoration.
            %   Compare CPU/auto tabularopt, installed BAYESOPT and random search
            %   with five evaluations each. Check finite costs, device reporting,
            %   summary dimensions and preserved caller RNG state.
            before = rng;
            [b,s,p,h] = benchmark_tabularopt('Seeds',1,'Budget',5,'NumCandidates',4, ...
                'Devices',{'cpu','auto'},'ModelSize','small');
            test.verifyEqual(rng,before);
            test.verifySize(b,[4 7]);
            test.verifyEqual(b.Evaluations,5*ones(4,1));
            test.verifyTrue(all(b.BestCVLoss>=0 & b.BestCVLoss<=1));
            test.verifyTrue(all(isfinite(b.WallSeconds) & b.WallSeconds>0));
            test.verifyTrue(all(isfinite(b.ObjectiveSeconds) & b.ObjectiveSeconds>=0));
            test.verifyTrue(all(ismember(b.Device,["cpu","gpu"])));
            test.verifyEqual(height(s),4);
            test.verifyEqual(height(p),3);
            test.verifyEqual(height(h),20);
            test.verifyEqual(p.Wins+p.Ties+p.Losses,p.Pairs);
            test.verifyEqual(h.BestCVLoss(1:4),h.BestCVLoss(6:9),'AbsTol',1e-12);
        end

        function stringDeviceAndSeedOnlyBudget(test)
            %STRINGDEVICEANDSEEDONLYBUDGET Verify string options and shared-only runs.
            %   A four-evaluation budget uses only supplied initial labels.
            %   Measured objective time must therefore be zero for both model
            %   optimizers. String device selectors should behave like cellstr,
            %   and the explicit small model must be used for warmup and search.
            [b,~] = benchmark_tabularopt('Seeds',2,'Budget',4,'Devices',"cpu", ...
                'NumCandidates',4,'ModelSize','small');
            test.verifyEqual(b.Evaluations,4*ones(3,1));
            test.verifyEqual(b.ObjectiveSeconds(1:2),zeros(2,1));
            test.verifyEqual(b.BestCVLoss,repmat(b.BestCVLoss(1),3,1));
        end

        function multipleVariantsAndPairedResults(test)
            %MULTIPLEVARIANTSANDPAIREDRESULTS Compare models on matching seeds.
            %   Check two seeds, distinct model labels, equal budgets and
            %   paired win/tie/loss counts against the actual BAYESOPT results.
            [b,s,p,h] = benchmark_tabularopt('Seeds',[1 2],'Budget',4, ...
                'Devices',{'cpu'},'Variants',{'small','latent-small'},'NumCandidates',2);
            test.verifyEqual(height(b),8);
            test.verifyEqual(height(s),4);
            test.verifyEqual(height(h),32);
            test.verifyEqual(p.Pairs,2*ones(3,1));
            test.verifyEqual(p.Wins,zeros(3,1));
            test.verifyEqual(p.Ties,2*ones(3,1));
            test.verifyEqual(p.Losses,zeros(3,1));
            test.verifyEqual(p.MeanDifference,zeros(3,1));
            test.verifyTrue(any(contains(b.Method,'latent-small')));
            oldVisibility = get(groot,'defaultFigureVisible');
            test.addTeardown(@() set(groot,'defaultFigureVisible',oldVisibility));
            set(groot,'defaultFigureVisible','off');
            fig = icl.plotBenchmark(s,h);
            test.addTeardown(@() close(fig));
            test.verifyEqual(numel(findall(fig,'Type','axes')),3);
            test.verifyError(@() benchmark_tabularopt('Seeds',[1 1]), ...
                'MATLAB:InputParser:ArgumentFailedValidation');
            test.verifyError(@() benchmark_tabularopt('Variants',{'small'},'Latent',true), ...
                'tabularopt:BenchmarkVariants');
        end

        function kumoVariantIsBenchmarkable(test)
            %KUMOVARIANTISBENCHMARKABLE Verify the released Kumo option in the runner.
            %   Run the actual small Kumo-EpICL model with the shared benchmark
            %   budget and confirm it is reported and paired with the baselines.
            [b,~,paired] = benchmark_tabularopt('Seeds',1,'Budget',4, ...
                'NumCandidates',2,'Devices',{'cpu'},'Variants',{'kumo-small'});
            test.verifyEqual(height(b),3);
            test.verifyTrue(any(b.Method=="Kumo-Epi small (cpu)"));
            test.verifyEqual(b.Evaluations,4*ones(3,1));
            test.verifyEqual(height(paired),2);
            test.verifyEqual(paired.Pairs,ones(2,1));
        end

        function constrainedAndConditionalCases(test)
            test.verifyError(@() benchmark_tabularopt('Problem','noisy-constrained', ...
                'IncludeStudentT',true),'tabularopt:BenchmarkStudentT');
            for problem = {'noisy-constrained','conditional-mixed'}
                [b,s,p,h] = benchmark_tabularopt('Problem',problem{1},'Seeds',1, ...
                    'Budget',5,'NumCandidates',8,'Variants',{'small'},'Devices',{'cpu'});
                test.verifyEqual(height(b),3);
                test.verifyEqual(height(s),3);
                test.verifyEqual(height(p),3);
                test.verifyTrue(any(contains(p.Comparator,"baseline")));
                test.verifyEqual(height(h),15);
                test.verifyEqual(b.Evaluations,5*ones(3,1));
                test.verifyTrue(all(isfinite(b.BestObservedFeasible)));
                test.verifyTrue(all(isfinite(b.FirstFeasibleSeconds)));
                test.verifyTrue(all(b.ProposalOverheadSeconds>=0));
                test.verifyEqual(h.BestObservedFeasible(1:4), ...
                    h.BestObservedFeasible(6:9),'AbsTol',1e-12);
                test.verifyEqual(h.BestObservedFeasible(1:4), ...
                    h.BestObservedFeasible(11:14),'AbsTol',1e-12);
                if strcmp(problem{1},'noisy-constrained')
                    test.verifyTrue(all(isfinite(b.NoiseFreeAtBest)));
                else
                    test.verifyTrue(all(isnan(b.NoiseFreeAtBest)));
                end
            end
            b = benchmark_tabularopt('Problem','noisy-constrained','Seeds',3, ...
                'Budget',8,'NumCandidates',16,'Variants',{'small'},'Devices',{'cpu'});
            test.verifyTrue(all(isfinite(b.FirstFeasibleSeconds) & b.FirstFeasibleSeconds>0));
        end

        function pairedOutcomesUseSeedNotRowOrder(test)
            %PAIREDOUTCOMESUSESEEDNOTROWORDER Verify wins, ties and losses.
            %   Shuffled baseline rows must still pair by seed; duplicate or
            %   missing seed results must be rejected rather than mispaired.
            b = table([2;1;3;3;1;2], ...
                ["bayesopt";"bayesopt";"bayesopt";"Random";"Random";"Random"], ...
                [0.2;0.1;0.3;0.4;0.05;0.2], ...
                'VariableNames',{'Seed','Method','BestCVLoss'});
            p = icl.benchmarkComparison(b);
            test.verifyEqual([p.Wins p.Ties p.Losses],[1 1 1]);
            test.verifyEqual(p.MeanDifference,1/60,'AbsTol',1e-12);
            b.Seed(6) = 1;
            test.verifyError(@() icl.benchmarkComparison(b),'tabularopt:BenchmarkPairs');
            b.Seed(6) = 4;
            test.verifyError(@() icl.benchmarkComparison(b),'tabularopt:BenchmarkPairs');
        end
    end
end
