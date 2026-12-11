classdef TestStudentTConstraints < matlab.unittest.TestCase
    %TESTSTUDENTTCONSTRAINTS Verify paper-based conditioning and coupled search.
    %   Uses analytical reference formulas and small real optimization runs.
    methods (Test)
        function solverSelectionAndUnavailableFallback(test)
            %SOLVERSELECTIONANDUNAVAILABLEFALLBACK Check optional solver routing.
            %   Mock only toolbox availability/FMINUNC to test licensed, missing
            %   and checkout-denied paths without requiring Optimization Toolbox.
            %   Solver failures must propagate, not silently invoke FMINSEARCH.
            fixture = test.applyFixture(matlab.unittest.fixtures.TemporaryFolderFixture);
            folder = fixture.Folder;
            writeFixture(fullfile(folder,'license.m'),[
                "function varargout = license(varargin)"
                "if nargin==2 && ismember(varargin{1},{'test','checkout'}) && strcmp(varargin{2},'Optimization_Toolbox')"
                "    mode = strtrim(fileread(fullfile(fileparts(mfilename('fullpath')),'available.txt')));"
                "    varargout{1} = strcmp(mode,'1') || (strcmp(mode,'checkout-denied') && strcmp(varargin{1},'test'));"
                "else"
                "    [varargout{1:nargout}] = builtin('license',varargin{:});"
                "end"
                "end"
                ]);
            writeFixture(fullfile(folder,'fminunc.m'),[
                "function [theta,value,exitflag] = fminunc(fun,initial,settings)"
                "folder = fileparts(mfilename('fullpath'));"
                "if isfile(fullfile(folder,'fail.txt'))"
                "    error('tabularopt:TestFitFailure','Deliberate solver failure.');"
                "end"
                "assert(strcmp(settings.Algorithm,'quasi-newton'));"
                "file = fopen(fullfile(folder,'called.txt'),'w'); fclose(file);"
                "[theta,value,exitflag] = fminsearch(fun,initial,settings);"
                "end"
                ]);
            writeFixture(fullfile(folder,'available.txt'),"1");
            test.applyFixture(matlab.unittest.fixtures.PathFixture(folder));
            test.addTeardown(@() clear('fminunc','license'));
            x = [0;0.4;1]; y = [-1;0.7;0.2];
            model = icl.StudentTProcess(x,y,false);
            test.verifyTrue(isfile(fullfile(folder,'called.txt')));
            test.verifyTrue(isfinite(model.LogLikelihood));
            delete(fullfile(folder,'called.txt'));
            for mode = ["0","checkout-denied"]
                writeFixture(fullfile(folder,'available.txt'),mode);
                model = icl.StudentTProcess(x,y,false);
                test.verifyFalse(isfile(fullfile(folder,'called.txt')));
                [m,e,a] = model.predict([0.2;0.8]);
                test.verifyTrue(all(isfinite([m;e;a])) && all(e>=0 & a>0));
            end
            writeFixture(fullfile(folder,'available.txt'),"1");
            writeFixture(fullfile(folder,'fail.txt'),"fail");
            test.verifyError(@() icl.StudentTProcess(x,y,false),'tabularopt:TestFitFailure');
        end

        function paperConditioning(test)
            %PAPERCONDITIONING Check Student-t scale versus covariance conversion.
            %   Independently reconstruct Section 2.2's conditional scale and
            %   covariance from fitted kernel parameters, not from helper outputs.
            x = [0;0.4;1]; y = [-1;0.7;0.2]; q = [0.2;0.8];
            model = icl.StudentTProcess(x,y,false);
            [m,e,a,d] = model.predict(q);
            distance = (x-x').^2;
            k = model.Amplitude*exp(-distance/(2*model.LengthScale^2));
            k = k+(model.NoiseVariance+1e-8)*eye(3);
            cross = model.Amplitude*exp(-(q-x').^2/(2*model.LengthScale^2));
            labels = (y-model.Center)/model.Scale;
            beta = labels'*(k\labels);
            base = model.Amplitude-diag(cross*(k\cross'));
            scale = (model.Nu+beta-2)/(model.Nu+3)*base;
            covariance = (model.Nu+3)/(model.Nu+3-2)*scale;
            test.verifyEqual(m,model.Center+model.Scale*(cross*(k\labels)),'AbsTol',1e-10);
            test.verifyEqual(e.^2,model.Scale^2*covariance,'AbsTol',1e-10);
            test.verifyGreaterThan(a,zeros(2,1));
            test.verifyEqual(d.Nu,model.Nu+3);
            test.verifyTrue(isfinite(model.LogLikelihood));
            sigma = (model.Nu-2)/model.Nu*k;
            logp = gammaln((model.Nu+3)/2)-gammaln(model.Nu/2) ...
                -1.5*log(model.Nu*pi)-0.5*log(det(sigma)) ...
                -(model.Nu+3)/2*log1p((labels'*(sigma\labels))/model.Nu);
            test.verifyEqual(model.LogLikelihood,logp,'AbsTol',1e-10);
        end

        function fallbackAndSelection(test)
            %FALLBACKANDSELECTION Verify explicit mode, warned missing/broken models.
            %   Fallback must be persistent within a result and disabling it must
            %   propagate the original error. Objective exceptions are not caught.
            v = optimizableVariable('x',[0 1]);
            args = {'InitialX',table([0;1],'VariableNames',{'x'}), ...
                'InitialObjective',[1;0],'MaxObjectiveEvaluations',3, ...
                'NumCandidates',4,'Verbose',0};
            r = tabularopt(@(p) (p.x-0.7)^2,v,args{:},'SurrogateModel','student-t');
            test.verifyEqual(r.ActiveSurrogate,'student-t');
            test.verifyEqual(r.NumObjectiveEvaluations,3);
            result = [];
            test.verifyWarning(@missing,'tabularopt:SurrogateFallback');
            test.verifyEqual(result.ActiveSurrogate,'student-t');
            test.verifySubstring(result.FallbackReason,'tabularopt:MissingModel');
            test.verifyError(@() tabularopt(@(p) p.x,v,args{:}, ...
                'ModelFile','absent.onnx','FallbackModel','none'),'tabularopt:MissingModel');
            file = [tempname '.onnx'];
            fid = fopen(file,'w'); fclose(fid);
            test.addTeardown(@() delete(file));
            metadata = strrep(file,'.onnx','.json');
            root = fileparts(fileparts(mfilename('fullpath')));
            copyfile(fullfile(root,'models','epicl-small.json'),metadata);
            test.addTeardown(@() delete(metadata));
            test.verifyWarning(@broken,'tabularopt:SurrogateFallback');
            test.verifyEqual(result.ActiveSurrogate,'student-t');
            function missing()
                %MISSING Request a model unavailable at the supplied path.
                result = tabularopt(@(p) p.x,v,args{:},'ModelFile','absent.onnx');
            end
            function broken()
                %BROKEN Exercise inference fallback for malformed model metadata.
                result = tabularopt(@(p) p.x,v,args{:},'ModelFile',file);
            end
        end

        function coupledSearchAndResume(test)
            %COUPLEDSEARCHANDRESUME Distinguish usable context from feasible minima.
            %   Infeasible observations still train the objective. Independent
            %   noisy/deterministic constraints have matrix predictions and traces.
            x = table([0;0.4;0.8;1],'VariableNames',{'x'});
            r = tabularopt(@constrained,optimizableVariable('x',[0 1]), ...
                'SurrogateModel','student-t','NumCoupledConstraints',2, ...
                'AreCoupledConstraintsDeterministic',[true false], ...
                'InitialX',x,'InitialObjective',x.x, ...
                'InitialConstraintViolations',[0.3-x.x,x.x-0.9], ...
                'MaxObjectiveEvaluations',6,'NumCandidates',16,'Verbose',0);
            test.verifySize(r.ConstraintsTrace,[6 2]);
            test.verifyEqual(r.FeasibilityTrace(1:4),[false;true;true;false]);
            test.verifyEqual(r.MinObjective,min(r.ObjectiveTrace(r.FeasibilityTrace)));
            test.verifyNotEqual(r.XAtMinObjective.x,0);
            [m,e,a,p] = r.predictConstraints(x);
            test.verifySize(m,[4 2]);
            test.verifyTrue(all(isfinite([m e a p]),'all'));
            test.verifyTrue(all(p>=0 & p<=1,'all'));
            test.verifyEqual(r.FeasibilityProbabilityTrace(1:4),prod(p,2),'AbsTol',1e-10);
            scores = r.acquisitionScores(x);
            test.verifyTrue(all(isfinite(scores) & scores>=0));
            next = resume(r,'MaxObjectiveEvaluations',1);
            test.verifyEqual(next.XTrace(7,:),r.NextPoint);
            test.verifySize(next.ConstraintsTrace,[7 2]);
            test.verifyError(@() resume(r,'NumCoupledConstraints',1),'tabularopt:ResumeOptions');
        end

        function noFeasibleIncumbent(test)
            %NOFEASIBLEINCUMBENT Search by probability before feasible observations.
            %   Feasible-only best points stay empty; plotting must still work.
            x = table([0;1],'VariableNames',{'x'});
            r = tabularopt(@(p) p.x,optimizableVariable('x',[0 1]), ...
                'InitialX',x,'InitialObjective',[0;1], ...
                'InitialConstraintViolations',[2;1],'NumCoupledConstraints',1, ...
                'SurrogateModel','student-t','MaxObjectiveEvaluations',2, ...
                'NumCandidates',4,'Verbose',0);
            test.verifyTrue(isnan(r.MinObjective));
            test.verifyEmpty(r.XAtMinObjective);
            test.verifyEqual(r.acquisitionScores(x),r.FeasibilityProbabilityTrace,'AbsTol',1e-12);
            [m,~,~] = r.predictObjective(x);
            test.verifyTrue(all(isfinite(m)));
            fig = figure('Visible','off');
            test.addTeardown(@() close(fig));
            r.plotAcquisitionFunction('iteration',axes(fig));
            test.verifyEqual(icl.constraintProbability([0;1;-1],[0;0;0],5),[1;0;1]);
            one = tabularopt(@constrained,optimizableVariable('x',[0 1]), ...
                'NumCoupledConstraints',2,'SurrogateModel','student-t', ...
                'MaxObjectiveEvaluations',1,'Verbose',0,'NumCandidates',4);
            test.verifyEqual(one.FeasibilityProbabilityTrace,0.25);
            test.verifyError(@() one.predictConstraints(one.XTrace),'tabularopt:InsufficientData');
        end

        function noisyConstraintReplicates(test)
            %NOISYCONSTRAINTREPLICATES Fit repeated noisy measurements without singularity.
            %   A fitted noise nugget permits conflicting constraint labels at
            %   identical inputs; predictions represent the noise-averaged response.
            x = table([0;0;0.5;0.5;1;1],'VariableNames',{'x'});
            r = tabularopt(@singleConstraint,optimizableVariable('x',[0 1]), ...
                'InitialX',x,'InitialObjective',(x.x-0.9).^2, ...
                'InitialConstraintViolations',[-0.8;0.1;0.2;0.3;-0.1;0.8], ...
                'NumCoupledConstraints',1,'SurrogateModel','student-t', ...
                'MaxObjectiveEvaluations',6,'Verbose',0,'NumCandidates',4);
            [m,e,a,p] = r.predictConstraints(x);
            test.verifyGreaterThan(a,zeros(6,1));
            test.verifyEqual(m(1),m(2));
            test.verifyEqual(p(5),p(6));
            test.verifyTrue(all(isfinite([m e a p]),'all'));
            [~,~,index] = r.bestPoint('Criterion','min-visited-mean');
            if ~isempty(index) && ~isempty(r.Options.MinConstraintProbability)
                test.verifyGreaterThanOrEqual(p(index),r.Options.MinConstraintProbability);
            end
            next = resume(r,'MaxObjectiveEvaluations',1, ...
                'AcquisitionFunctionName','lower-confidence-bound');
            test.verifyTrue(all(next.acquisitionScores(x)>=0));
        end

        function constraintValidation(test)
            %CONSTRAINTVALIDATION Reject mismatched initial and objective constraints.
            %   Nonfinite constraints warn and cannot become a feasible minimum.
            v = optimizableVariable('x',[0 1]);
            test.verifyError(@() tabularopt(@constrained,v,'NumCoupledConstraints',1.5), ...
                'tabularopt:ConstraintOptions');
            test.verifyError(@() tabularopt(@constrained,v,'NumCoupledConstraints',2, ...
                'AreCoupledConstraintsDeterministic',[true false true]),'tabularopt:ConstraintOptions');
            test.verifyError(@() tabularopt(@singleObjective,v,'NumCoupledConstraints',1, ...
                'MaxObjectiveEvaluations',1),'tabularopt:ConstraintOutput');
            r = tabularopt(@constrained,v,'NumCoupledConstraints',2, ...
                'InitialX',table(0,'VariableNames',{'x'}),'InitialObjective',0, ...
                'MaxObjectiveEvaluations',1,'Verbose',0,'NumCandidates',4);
            test.verifyEqual(r.NumObjectiveEvaluations,1);
            test.verifyWarning(@invalid,'tabularopt:NonfiniteObjective');
            function invalid()
                %INVALID Supply a failed constraint alongside a finite objective.
                tabularopt(@(p) p.x,v,'NumCoupledConstraints',1, ...
                    'InitialX',table(0,'VariableNames',{'x'}),'InitialObjective',0, ...
                    'InitialConstraintViolations',NaN,'MaxObjectiveEvaluations',1, ...
                    'Verbose',0,'NumCandidates',4);
            end
        end
    end
end

function [y,c] = constrained(x)
%CONSTRAINED Return a scalar cost and two coupled inequality values.
y = x.x;
c = [0.3-x.x,x.x-0.9];
end

function y = singleObjective(x)
%SINGLEOBJECTIVE Return only a cost, deliberately omitting coupled constraints.
y = x.x;
end

function [y,c] = singleConstraint(x)
%SINGLECONSTRAINT Return a cost and one inequality for continued replicate tests.
y = (x.x-0.9)^2;
c = x.x-0.2;
end

function writeFixture(filename,lines)
%WRITEFIXTURE Write small solver-routing fixtures in the test-owned folder.
file = fopen(filename,'w');
assert(file~=-1,'tabularopt:TestFixture','Cannot write solver test fixture.');
restore = onCleanup(@() fclose(file));
fprintf(file,'%s\n',lines);
end
