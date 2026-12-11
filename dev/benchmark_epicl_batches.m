function result = benchmark_epicl_batches()
%BENCHMARK_EPICL_BATCHES Compare full and split EpICL acquisition scores.
% Requires all four exported variants and both CPU and CUDA execution.
stream = RandStream('mt19937ar','Seed',17);
rows = cell(0,7);
options = icl.options('AcquisitionFunctionName','expected-improvement');
for variant = {'small','large','latent-small','latent-large'}
    name = variant{1};
    latent = startsWith(name,'latent-');
    model = icl.modelFile(icl.options('ModelSize',erase(name,'latent-'),'Latent',latent));
    for device = {'cpu','gpu'}
        for n = [8 128]
            xc = rand(stream,n,2);
            yc = sin(5*xc(:,1))+xc(:,2);
            for q = [128 256]
                xq = rand(stream,q,2);
                timer = tic;
                [m,e,a,actual,d] = icl.predict(xc,yc,xq,model,device{1});
                score = icl.acquisition(m,e,a,min(yc),options,1,d);
                seconds = toc(timer);
                split = zeros(q,1);
                for first = [1 q/2+1]
                    idx = first:first+q/2-1;
                    [ms,es,as,~,ds] = icl.predict(xc,yc,xq(idx,:),model,device{1});
                    split(idx) = icl.acquisition(ms,es,as,min(yc),options,1,ds);
                end
                [~,winner] = max(score);
                [~,splitWinner] = max(split);
                rows(end+1,:) = {name,actual,n,q,seconds,max(abs(score-split)), ...
                    winner==splitWinner}; %#ok<AGROW>
            end
        end
    end
end
result = cell2table(rows,'VariableNames',{'Variant','Device','Context','Queries', ...
    'Seconds','MaxScoreDifference','SameWinner'});
end
