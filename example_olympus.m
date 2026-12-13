%EXAMPLE_OLYMPUS Compare optimizers on eight analytical Olympus surfaces.
%   Requires Statistics and Machine Learning Toolbox and the models/MEX setup.
%   This full experiment runs 10 seeds and 60 evaluations for each method and
%   problem, so it can take a long time. All objectives are minimized.
%   Results are stored in olympusResults, indexed by valid MATLAB field names.
%   Each field contains Runs, Summary, Paired and History tables. A separate
%   figure shows log-scaled gaps to the known minimum, elapsed time and
%   convergence for each problem.
%   Results and PNG figures are saved after each problem under a new
%   timestamped docs\assets\olympus-* directory.
%   See also benchmark_tabularopt, example_hartmann6.

problems = {'branin','rastrigin','rosenbrock','ackley','levy', ...
    'zakharov','styblinski-tang','schwefel'};
settings = struct('Dimension',2,'Seeds',1:10,'Budget',60, ...
    'NumCandidates',64,'Devices',{{'auto'}},'IncludeStudentT',true);
outputDir = fullfile(fileparts(mfilename('fullpath')),'docs','assets', ...
    ['olympus-' char(datetime('now','Format','yyyyMMdd-HHmmss'))]);
assert(~isfolder(outputDir),'tabularopt:BenchmarkOutputExists', ...
    'Output directory already exists: %s',outputDir);
[created,message] = mkdir(outputDir);
assert(created,'tabularopt:BenchmarkOutputDirectory','%s',message);
fprintf('Saving Olympus results to %s\n',outputDir);
olympusResults = struct;
for problemIndex = 1:numel(problems)
    problem = problems{problemIndex};
    fprintf('\nOlympus benchmark: %s\n',problem);
    olympusFunction = @olympusObjective;
    objective = @(x) olympusFunction(problem,x);
    [runs,summary,paired,history] = benchmark_tabularopt( ...
        'Problem',problem,'Dimension',settings.Dimension,'Seeds',settings.Seeds, ...
        'Budget',settings.Budget,'NumCandidates',settings.NumCandidates, ...
        'Devices',settings.Devices,'IncludeStudentT',settings.IncludeStudentT, ...
        'ObjectiveFcn',objective);
    field = matlab.lang.makeValidName(strrep(problem,'-','_'));
    olympusResults.(field) = struct('Runs',runs,'Summary',summary, ...
        'Paired',paired,'History',history);
    save(fullfile(outputDir,'olympus_results.mat'),'olympusResults','settings');
    writetable(runs,fullfile(outputDir,[problem '-runs.csv']));
    writetable(summary,fullfile(outputDir,[problem '-summary.csv']));
    writetable(paired,fullfile(outputDir,[problem '-paired.csv']));
    writetable(history,fullfile(outputDir,[problem '-history.csv']));
    disp(summary);
    disp(paired);
    fig = icl.plotBenchmark(summary,history,problem, ...
        olympusMinimum(problem,settings.Dimension));
    fig.Position(3:4) = [1600 600];
    exportgraphics(fig,fullfile(outputDir,[problem '.png']),'Resolution',150);
end

function value = olympusObjective(problem,x)
%OLYMPUSOBJECTIVE Evaluate Olympus analytical surfaces on the unit cube.
%   X is an N-by-D matrix. The result is an N-by-1 column to minimize.
%   Scaling and formulas follow the Olympus surface definitions:
%   https://github.com/the-matter-lab/olympus/tree/440b6b58ebfcaa2391cff7e94b570fb4fda98d68/src/olympus/surfaces
validateattributes(x,{'numeric'},{'real','finite','2d','nonempty','>=',0,'<=',1});
x = double(x);
d = size(x,2);
assert(d>=2,'tabularopt:BenchmarkDimension','At least two dimensions are required.');
switch problem
    case 'branin'
        assert(d==2,'tabularopt:BenchmarkDimension','Branin requires two dimensions.');
        a = 15*x(:,1)-5;
        b = 15*x(:,2);
        value = (b-5.1/(4*pi^2)*a.^2+5/pi*a-6).^2 + ...
            10*(1-1/(8*pi))*cos(a)+10;
    case 'rastrigin'
        z = 10*x-5;
        value = 10*d+sum(z.^2-10*cos(2*pi*z),2);
    case 'rosenbrock'
        z = 4*x-2;
        value = sum(100*(z(:,2:end)-z(:,1:end-1).^2).^2 + ...
            (1-z(:,1:end-1)).^2,2);
    case 'ackley'
        z = 64*x-32;
        value = -20*exp(-0.2*sqrt(mean(z.^2,2))) - ...
            exp(mean(cos(2*pi*z),2))+20+exp(1);
    case 'levy'
        z = 20*x-10;
        w = 1+(z-1)/4;
        value = sin(pi*w(:,1)).^2 + ...
            sum((w(:,1:end-1)-1).^2.*(1+10*sin(pi*w(:,1:end-1)+1).^2),2) + ...
            (w(:,end)-1).^2.*(1+sin(2*pi*w(:,end)).^2);
    case 'zakharov'
        z = 15*x-5;
        weighted = sum(z.*(0.5*(1:d)),2);
        value = sum(z.^2,2)+weighted.^2+weighted.^4;
    case 'styblinski-tang'
        z = 10*x-5;
        value = 0.5*sum(z.^4-16*z.^2+5*z,2);
    case 'schwefel'
        z = 1000*x-500;
        value = -sum(z.*sin(sqrt(abs(z))),2);
    otherwise
        error('tabularopt:BenchmarkProblem','Unknown Olympus problem: %s.',problem);
end
end

function value = olympusMinimum(problem,dimension)
%OLYMPUSMINIMUM Global minimum of an Olympus analytical surface.
validateattributes(dimension,{'numeric'}, ...
    {'real','finite','scalar','integer','>=',2});
switch problem
    case 'branin'
        assert(dimension==2,'tabularopt:BenchmarkDimension','Branin requires two dimensions.');
        value = 5/(4*pi);
    case {'rastrigin','rosenbrock','ackley','levy','zakharov'}
        value = 0;
    case 'styblinski-tang'
        z = fminbnd(@(x) 0.5*(x.^4-16*x.^2+5*x),-5,0, ...
            optimset('TolX',1e-12));
        value = dimension*0.5*(z^4-16*z^2+5*z);
    case 'schwefel'
        z = fminbnd(@(x) -x.*sin(sqrt(x)),400,440, ...
            optimset('TolX',1e-12));
        value = -dimension*z*sin(sqrt(z));
    otherwise
        error('tabularopt:BenchmarkProblem','Unknown Olympus problem: %s.',problem);
end
end
