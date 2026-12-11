classdef FakePending < handle
    properties
        Jobs = {}
        Submitted = {}
        Canceled = 0
        MaxPending = 0
        Timeout = false
        FailFetch = false
    end
    methods
        function submit(this,objective,point,numConstraints)
            job = {objective,point,numConstraints};
            this.Jobs{end+1} = job;
            this.Submitted{end+1} = point;
            this.MaxPending = max(this.MaxPending,numel(this.Jobs));
        end
        function [index,result] = fetch(this,~)
            if this.FailFetch
                error('test:FakeWorkerFailure','Expected worker failure.');
            end
            if this.Timeout
                index = []; result = [];
                return
            end
            index = numel(this.Jobs);
            job = this.Jobs{index};
            result = icl.evaluateObjective(job{:});
        end
        function n = count(this)
            n = numel(this.Jobs);
        end
        function remove(this,index)
            this.Jobs(index) = [];
        end
        function cancel(this)
            this.Canceled = this.Canceled+numel(this.Jobs);
            this.Jobs = {};
        end
        function cleanup(this)
            this.cancel();
        end
    end
end
