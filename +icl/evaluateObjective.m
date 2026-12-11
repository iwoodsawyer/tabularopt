function result = evaluateObjective(objective,point,constraintCount)
%EVALUATEOBJECTIVE Evaluate an objective on a parallel worker and return a result struct.
%   Result values are validated on the MATLAB host after fetch.
timer = tic;
objective = icl.resolveObjective(objective);
data = [];
outputs = nargout(objective);
if outputs>=3 || (outputs<0 && constraintCount>0)
    if outputs<0
        [value,constraints] = objective(point);
    else
        [value,constraints,data] = objective(point);
    end
elseif outputs==2
    [value,constraints] = objective(point);
else
    value = objective(point);
    constraints = [];
end
result = struct('Value',value,'Constraints',constraints,'UserData',data, ...
    'Elapsed',toc(timer));
end
