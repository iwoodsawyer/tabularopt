function x = sampleCandidates(vars,options,stream,trace,incumbent)
%SAMPLECANDIDATES Generate feasible global/local acquisition search points.
%   X = icl.sampleCandidates(VARS,OPTIONS,STREAM,TRACE,INCUMBENT) returns a
%   typed table of unique eligible points. STREAM is the optimizer's isolated
%   RandStream; TRACE contains previously evaluated points. INCUMBENT is
%   empty or the best one-row table. Global proposals use stratified Latin
%   Hypercube coordinates across dimensions. When an incumbent exists, half
%   of the proposals use multi-scale local perturbations (radii 0.02, 0.08,
%   0.25) for continuous/integer variables and discrete uniform mutations
%   for categorical variables. Returns empty after 20 unsuccessful batches.
%   Deterministic objectives exclude visited points; noisy ones allow repeats.

x = trace([],:);
numVars = numel(vars);
isCat = arrayfun(@(v) strcmp(v.Type,'categorical'), vars);
radii = [0.02; 0.08; 0.25];
for attempt = 1:20
    nCand = options.NumCandidates;
    u = stratifiedUnit(stream, nCand, numVars);
    if ~isempty(incumbent)
        % Retain half the global design while exploring around the incumbent.
        center = icl.Domain.unitCoordinates(vars,incumbent,~isempty(options.ConditionalVariableFcn));
        count = floor(nCand/2);
        if count > 0
            scales = radii(mod((0:count-1)', numel(radii)) + 1);
            localU = min(1, max(0, center + scales .* randn(stream, count, numVars)));
            if any(isCat)
                mutate = rand(stream, count, sum(isCat)) < 0.3;
                randomCat = rand(stream, count, sum(isCat));
                catCols = find(isCat);
                for k = 1:numel(catCols)
                    col = catCols(k);
                    localU(:,col) = center(col);
                    localU(mutate(:,k),col) = randomCat(mutate(:,k),k);
                end
            end
            u(1:count,:) = localU;
        end
    end
    sample = icl.Domain.decode(vars,u);
    sample = icl.Domain.conditionalize(vars,sample,options.ConditionalVariableFcn);
    sample = sample(icl.Domain.feasible(sample,options.XConstraintFcn),:);
    % Decoding can collapse distinct unit samples to the same discrete point.
    sample = unique(sample,'rows','stable');
    if options.IsObjectiveDeterministic && ~isempty(trace)
        sample = sample(~ismember(sample,trace,'rows'),:);
    end
    x = unique([x;sample],'rows','stable');
    if ~isempty(x)
        break
    end
end
end

function u = stratifiedUnit(stream, n, d)
%STRATIFIEDUNIT Generate stratified Latin Hypercube samples in [0,1]^d.
%   U = STRATIFIEDUNIT(STREAM,N,D) uses only the isolated RandStream STREAM.
u = zeros(n, d);
edges = (0:n-1)' / n;
for j = 1:d
    perm = randperm(stream, n)';
    u(:,j) = edges(perm) + rand(stream, n, 1) / n;
end
end
