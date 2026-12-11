classdef Domain
    %DOMAIN Shared encoding, decoding and validation of optimizer variables.
    %   Static methods operate on optimizableVariable vector VARS and typed
    %   tables or numeric matrices. No optimizer state or random generator is
    %   held here. Domain behavior is shared by search and plotting.
    methods (Static)
        function matrix = encode(vars,x,allowMissing)
            %ENCODE Validate a typed N-by-D table and return numeric model inputs.
            %   A = icl.Domain.encode(VARS,X) maps log columns to logarithms and
            %   categories to zero-based declared-order codes. Other columns
            %   remain double. Names, order, types and bounds must match VARS.
            if nargin<3
                allowMissing = false;
            end
            assert(istable(x) && isequal(x.Properties.VariableNames,{vars.Name}), ...
                'tabularopt:PointTable','Point table must match declared variable names and order.');
            matrix = zeros(height(x),numel(vars));
            for j = 1:numel(vars)
                variable = vars(j); column = x.(variable.Name);
                if strcmp(variable.Type,'categorical')
                    assert(iscategorical(column) && iscolumn(column), ...
                        'tabularopt:PointDomain','Categorical variables must have categorical columns.');
                    [valid,codes] = ismember(cellstr(column),cellstr(string(variable.Range)));
                    missing = isundefined(column);
                    valid = valid | (allowMissing & missing);
                    codes(missing & allowMissing) = 1;
                    assert(all(valid),'tabularopt:PointDomain','Unknown categorical value.');
                    matrix(:,j) = codes-1;
                else
                    if allowMissing && isa(column,'double') && isreal(column)
                        column(isnan(column)) = variable.Range(1);
                    end
                    assert(isa(column,'double') && iscolumn(column) && isreal(column) && ...
                        all(isfinite(column)) && all(column>=variable.Range(1) & ...
                        column<=variable.Range(2)), 'tabularopt:PointDomain','Numeric point outside variable domain.');
                    assert(~strcmp(variable.Type,'integer') || all(column==fix(column)), ...
                        'tabularopt:PointDomain','Integer variable contains noninteger values.');
                    if strcmp(variable.Transform,'log')
                        if strcmp(variable.Type,'integer') && variable.Range(1)==0
                            column = log1p(column);
                        else
                            column = log(column);
                        end
                    end
                    matrix(:,j) = column;
                end
            end
        end

        function x = decode(vars,u)
            %DECODE Convert N-by-D unit coordinates into a typed objective table.
            %   X = icl.Domain.decode(VARS,U) maps coordinates in [0,1] to
            %   domains, rounds integers and selects declared categories.
            x = table;
            for j = 1:numel(vars)
                variable = vars(j);
                if strcmp(variable.Type,'categorical')
                    range = cellstr(string(variable.Range));
                    codes = min(numel(range),floor(u(:,j)*numel(range))+1);
                    column = categorical(range(codes),range);
                else
                    range = variable.Range;
                    if strcmp(variable.Transform,'log')
                        if strcmp(variable.Type,'integer') && range(1)==0
                            range = log1p(range);
                        else
                            range = log(range);
                        end
                    end
                    column = range(1) + u(:,j)*(range(2)-range(1));
                    if strcmp(variable.Transform,'log')
                        if strcmp(variable.Type,'integer') && variable.Range(1)==0
                            column = expm1(column);
                        else
                            column = exp(column);
                        end
                    end
                    if strcmp(variable.Type,'integer')
                        column = round(column);
                    end
                    column = min(variable.Range(2),max(variable.Range(1),column));
                end
                x.(variable.Name) = column(:);
            end
        end

        function u = unitCoordinates(vars,x,allowMissing)
            %UNITCOORDINATES Normalize typed observations for local search.
            %   U = icl.Domain.unitCoordinates(VARS,X) returns N-by-D doubles.
            %   Numeric coordinates use transformed bounds; categories use
            %   bin midpoints. X must be a valid table for VARS.
            if nargin<3
                allowMissing = false;
            end
            u = icl.Domain.encode(vars,x,allowMissing);
            for j = 1:numel(vars)
                if strcmp(vars(j).Type,'categorical')
                    u(:,j) = (u(:,j)+0.5)/numel(vars(j).Range);
                else
                    range = vars(j).Range;
                    if strcmp(vars(j).Transform,'log')
                        if strcmp(vars(j).Type,'integer') && range(1)==0
                            range = log1p(range);
                        else
                            range = log(range);
                        end

                    end
                    u(:,j) = (u(:,j)-range(1))/(range(2)-range(1));
                end
            end
        end

        function x = conditionalize(vars,x,conditional)
            if isempty(conditional)
                return
            end
            point = conditional(x);
            assert(istable(point) && height(point)==height(x) && ...
                isequal(point.Properties.VariableNames,{vars.Name}), ...
                'tabularopt:ConditionalVariableOutput', ...
                'ConditionalVariableFcn must return an optimized-variable table of the same height.');
            icl.Domain.encode(vars,point,true);
            x = point;
        end

        function valid = feasible(x,constraint)
            %FEASIBLE Return the N-by-1 logical deterministic feasibility mask.
            %   TF = icl.Domain.feasible(X,F) invokes vectorized F(X), or
            %   returns all true when F is empty. Invalid output shapes fail.
            valid = true(height(x),1);
            if ~isempty(constraint)
                valid = constraint(x);
                assert(islogical(valid) && isequal(size(valid),[height(x),1]), ...
                    'tabularopt:XConstraintOutput','XConstraintFcn must return an N-by-1 logical vector.');
            end
        end
    end
end
