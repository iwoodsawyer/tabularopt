function [results,catalog] = run_bayesopt_examples(varargin)
%RUN_BAYESOPT_EXAMPLES Run development-only Bayesian example workflow tests.
%   [RESULTS,CATALOG] = RUN_BAYESOPT_EXAMPLES(NAME,VALUE,...) runs original
%   adaptations of the three Bayesian workflows on the referenced MathWorks
%   Model Building and Assessment page. It does not execute licensed example
%   scripts or replace the optimizer inside FITRAUTO/FITR* automatic tuning.
%
%   Options:
%       Budget - Total evaluations per workflow, integer >= 4. Default: 6.
%       NumCandidates - Acquisition pool size, integer >= 2. Default: 16.
%       Surrogates - Nonempty cellstr/string subset of {'epicl','student-t'},
%           without duplicates. Default: both. EpICL fallback is disabled.
%       ModelSize - 'small' (default) or 'large' for real EpICL inference.
%       ExecutionEnvironment - 'auto' (default), 'cpu' or 'gpu'.
%       OutputDirectory - Diagnostics folder. Default: results beside this
%           function, ignored by Git. Existing reports are overwritten.
%
%   Outputs:
%       RESULTS - matlab.unittest.TestResult array. Failed/incomplete cases
%           raise tabularopt:ExampleCompatibilityFailed AFTER diagnostics
%           are saved. JUnit XML contains actual failure messages/stacks.
%       CATALOG - Ten-entry inventory, identifying the three tested workflows
%           and seven non-Bayesian examples. Also saved as catalog.csv.
%   Requires Statistics and Machine Learning Toolbox, working tall-array
%   training, and ONNX models/MEX/runtime for the selected EpICL tests.
%   Writes results.csv and junit.xml; does not modify production source,
%   build the MEX, open plots or change the caller's MATLAB path/RNG.
%
%   Example:
%       addpath(fullfile(pwd,'dev','bayesopt_examples'));
%       [results,catalog] = run_bayesopt_examples('ExecutionEnvironment','cpu');
%   See also TestBayesoptExamples, bayesopt_example_catalog.

folder = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(folder));
p = inputParser;
p.FunctionName = mfilename;
p.PartialMatching = false;
integer = @(v) isnumeric(v) && isscalar(v) && isreal(v) && isfinite(v) && v==fix(v);
addParameter(p,'Budget',6,@(v) integer(v) && v>=4);
addParameter(p,'NumCandidates',16,@(v) integer(v) && v>=2);
addParameter(p,'Surrogates',{'epicl','student-t'}, ...
    @(v) (iscellstr(v) || isstring(v)) && isvector(v) && ~isempty(v));
addParameter(p,'ModelSize','small',@(v) ischar(v) || (isstring(v) && isscalar(v)));
addParameter(p,'ExecutionEnvironment','auto',@(v) ischar(v) || (isstring(v) && isscalar(v)));
addParameter(p,'OutputDirectory',fullfile(folder,'results'), ...
    @(v) (ischar(v) && isrow(v)) || (isstring(v) && isscalar(v)));
parse(p,varargin{:});
configuration = rmfield(p.Results,{'Surrogates','OutputDirectory'});
configuration.ModelSize = validatestring(configuration.ModelSize,{'small','large'});
configuration.ExecutionEnvironment = validatestring(configuration.ExecutionEnvironment,{'auto','cpu','gpu'});
surrogates = cellstr(p.Results.Surrogates);
assert(all(ismember(surrogates,{'epicl','student-t'})) && ...
    numel(unique(surrogates))==numel(surrogates), ...
    'tabularopt:ExampleOptions','Surrogates must be unique epicl/student-t names.');
originalPath = path;
originalRNG = rng;
restore = onCleanup(@() restoreEnvironment(originalPath,originalRNG));
addpath(root,folder);
output = char(p.Results.OutputDirectory);
if ~isfolder(output)
    mkdir(output);
end
import matlab.unittest.parameters.Parameter
parameters = [Parameter.fromData('Configuration',{configuration}), ...
    Parameter.fromData('SurrogateModel',surrogates)];
suite = matlab.unittest.TestSuite.fromClass(?TestBayesoptExamples, ...
    'ExternalParameters',parameters);
runner = matlab.unittest.TestRunner.withTextOutput;
runner.addPlugin(matlab.unittest.plugins.XMLPlugin.producingJUnitFormat( ...
    fullfile(output,'junit.xml')));
results = runner.run(suite);
summary = table(string({results.Name})',[results.Passed]',[results.Failed]', ...
    [results.Incomplete]',[results.Duration]','VariableNames', ...
    {'Test','Passed','Failed','Incomplete','Seconds'});
writetable(summary,fullfile(output,'results.csv'));
catalog = bayesopt_example_catalog;
writetable(catalog,fullfile(output,'catalog.csv'));
disp(summary);
assert(all([results.Passed]),'tabularopt:ExampleCompatibilityFailed', ...
    'Example compatibility failed; inspect %s for CSV and JUnit diagnostics.',output);
end

function restoreEnvironment(originalPath,originalRNG)
%RESTOREENVIRONMENT Restore the caller's path and global random stream.
path(originalPath);
rng(originalRNG);
end
