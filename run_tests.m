function results = run_tests(folder)
%RUN_TESTS Run unit/integration tests and enforce 90 percent statement coverage.
%   RESULTS = RUN_TESTS creates coverage\coverage.xml and an HTML report.
%   The measured scope is every production MATLAB API, helper and build
%   function. Tests, demos and this test runner are excluded.
%   Requires MATLAB Test for statement coverage, the exported model and SDK.
%   RESULTS is a matlab.unittest.TestResult array with
%   one entry per test case. Any failed/incomplete test or statement coverage
%   below 90 percent raises an error. Coverage is computed from MATLAB's
%   covered/total statement counts, not a line-coverage proxy.
%   RUN_TESTS(FOLDER) writes coverage reports to FOLDER instead of coverage/.

root = fileparts(mfilename('fullpath'));
originalPath = path;
restorePath = onCleanup(@() path(originalPath));
addpath(root);
files = {fullfile(root,'tabularopt.m'),fullfile(root,'InContextLearningOptimization.m'), ...
    fullfile(root,'build_mex.m'),fullfile(root,'tools','verify_gpu.m'), ...
    fullfile(root,'benchmark_tabularopt.m'),fullfile(root,'hartmann6.m')};
helpers = dir(fullfile(root,'+icl','*.m'));
files = [files, arrayfun(@(f) fullfile(f.folder,f.name),helpers,'UniformOutput',false)'];
suite = matlab.unittest.TestSuite.fromFolder(fullfile(root,'tests'));
runner = matlab.unittest.TestRunner.withTextOutput;
if nargin<1 || isempty(folder)
    folder = fullfile(root,'coverage');
end
if ~isfolder(folder)
    mkdir(folder);
end
import matlab.unittest.plugins.CodeCoveragePlugin
import matlab.unittest.plugins.codecoverage.CoberturaFormat
import matlab.unittest.plugins.codecoverage.CoverageReport
import matlab.unittest.plugins.codecoverage.CoverageResult
collected = CoverageResult;
runner.addPlugin(CodeCoveragePlugin.forFile(files, ...
    'MetricLevel','statement','Producing',[CoberturaFormat(fullfile(folder,'coverage.xml')), ...
    CoverageReport(fullfile(folder,'html')),collected]));
results = runner.run(suite);
assert(all([results.Passed]),'tabularopt:TestsFailed','Some tests failed or were incomplete.');
summary = coverageSummary(collected.Result,'statement');
covered = sum(summary(:,1));
total = sum(summary(:,2));
coverage = covered/total;
fprintf('MATLAB statement coverage: %.2f%% (%d/%d statements)\n',100*coverage,covered,total);
assert(coverage>=0.90,'tabularopt:CoverageThreshold','Statement coverage is below 90%%.');
end
