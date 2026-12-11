function output = withInstalledBayesopt(action)
%WITHINSTALLEDBAYESOPT Run an action with installed MATLAB bayesopt resolution.
%   OUTPUT = icl.withInstalledBayesopt(ACTION) calls OUTPUT = ACTION(OPTIMIZER),
%   where OPTIMIZER is a handle to the installed BAYESOPT. The workspace is
%   temporarily removed from the search path to avoid reference-file shadows.
%   ACTION must extract plain numeric/table/struct data before returning;
%   do not return a BayesianOptimization object with path-dependent methods.
%   Current directory and path are restored even if ACTION raises an error.
%   This adapter is shared by benchmarks and direct compatibility tests.

root = fileparts(fileparts(mfilename('fullpath')));
originalFolder = pwd;
originalPath = path;
restore = onCleanup(@() restoreEnvironment(originalFolder,originalPath));
cd(tempdir);
entries = strsplit(path,pathsep);
if any(strcmpi(entries,root))
    rmpath(root);
end
installed = which('bayesopt');
assert(startsWith(installed,matlabroot,'IgnoreCase',true), ...
    'tabularopt:BayesoptResolution','BAYESOPT must resolve inside the MATLAB installation.');
output = action(@bayesopt);
end

function restoreEnvironment(folder,savedPath)
%RESTOREENVIRONMENT Restore the original directory and MATLAB search path.
%   Inputs are saved character vectors. No output or persistent change.
path(savedPath);
cd(folder);
end
