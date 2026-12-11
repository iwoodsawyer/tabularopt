classdef PendingFutures < handle
    properties (SetAccess=private)
        Futures
    end
    properties (Access=private)
        Pool
    end
    methods
        function this = PendingFutures(pool)
            this.Pool = pool;
            this.Futures = parallel.FevalFuture.empty(0,1);
        end
        function submit(this,objective,point,numConstraints)
            future = parfeval(this.Pool,@icl.evaluateObjective,1,objective,point,numConstraints);
            this.Futures(end+1,1) = future;
        end
        function [index,result] = fetch(this,timeout)
            [index,result] = fetchNext(this.Futures,timeout);
        end
        function n = count(this)
            n = numel(this.Futures);
        end
        function remove(this,index)
            this.Futures(index,:) = [];
        end
        function cancel(this)
            if ~isempty(this.Futures)
                cancel(this.Futures);
                this.Futures = parallel.FevalFuture.empty(0,1);
            end
        end
        function cleanup(this)
            try
                this.cancel();
            catch exception
                warning('tabularopt:ParallelCleanup', ...
                    'Could not cancel pending objective evaluations: %s',exception.message);
            end
        end
    end
end
