function objective = resolveObjective(objective)
%RESOLVEOBJECTIVE Resolve a function handle or supported parallel Constant wrapper.
if isa(objective,'parallel.pool.Constant')
    try
        value = objective.Value;
    catch exception
        error('tabularopt:ParallelConstant', ...
            'parallel.pool.Constant direct function values are unsupported: %s',exception.message);
    end
    if isstruct(value)
        if isfield(value,'ObjectiveFcn')
            value = value.ObjectiveFcn;
        elseif isfield(value,'Fcn')
            value = value.Fcn;
        elseif isfield(value,'Value')
            value = value.Value;
        end
    elseif iscell(value)
        value = value{1};
    end
    objective = value;
end
assert(isa(objective,'function_handle'), 'tabularopt:ObjectiveFcn', ...
    'ObjectiveFcn must be a function handle or parallel.pool.Constant containing one.');
end
