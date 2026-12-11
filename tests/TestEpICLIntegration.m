classdef TestEpICLIntegration < matlab.unittest.TestCase
    %TESTEPICLINTEGRATION Verify real pretrained ONNX, C++ MEX and MATLAB algebra.
    %   RUN_TESTS discovers these matlab.unittest cases. Each receives a
    %   TestCase fixture TEST and returns no value. The official exported
    %   model, Python parity fixtures and compiler SDK must exist; integration
    %   failures are not skipped or replaced with mocked predictions.
    methods (Test)
        function modelVariants(test)
            %MODELVARIANTS Compare each exported model with upstream inference.
            %   Validate the real MEX head, restored mean and uncertainty,
            %   including evidence-weighted latent mixture and acquisition nodes.
            root = fileparts(fileparts(mfilename('fullpath')));
            names = {'epicl-small','epicl-large','epicl-lat-small','epicl-lat-large'};
            for k = 1:numel(names)
                name = names{k};
                model = fullfile(root,'models',[name '.onnx']);
                d = load(fullfile(root,'models',[name '-parity.mat']));
                config = jsondecode(fileread(fullfile(root,'models',[name '.json'])));
                if isempty(config.latent)
                    head = epicl_mex(model,d.xc,d.yc,d.xq,'cpu');
                else
                    head = epicl_mex(model,d.xc,d.yc,d.xq,'cpu',false,d.latent_draw);
                    test.verifyError(@() runMex(model,d.xc,d.yc,d.xq,'cpu'), ...
                        'tabularopt:MexInput');
                end
                test.verifyEqual(head,d.head,'AbsTol',single(3e-4));
                [m,e,a,device,details] = icl.predict(d.xc,d.yc,d.xq,model,'cpu');
                test.verifyEqual(device,'cpu');
                test.verifyEqual(m,d.predict_mean,'AbsTol',3e-4);
                test.verifyEqual(e,d.predict_epistemic,'AbsTol',3e-4);
                test.verifyEqual(a,d.predict_aleatoric,'AbsTol',3e-4);
                test.verifyEqual(sum(details.Weights),1,'AbsTol',1e-10);
                test.verifyEqual(details.Nodes*details.Weights',m,'AbsTol',1e-8);
                [scaledM,scaledE,scaledA,~,scaledDetails] = ...
                    icl.predict(d.xc,d.yc,d.xq,model,'cpu',3,details.Cache);
                [freshM,freshE,freshA,~,freshDetails] = ...
                    icl.predict(d.xc,d.yc,d.xq,model,'cpu',3);
                test.verifyEqual(scaledM,freshM,'AbsTol',1e-12);
                test.verifyEqual(scaledE,freshE,'AbsTol',1e-12);
                test.verifyEqual(scaledA,freshA,'AbsTol',1e-12);
                test.verifyEqual(scaledDetails.Weights,freshDetails.Weights,'AbsTol',1e-12);
                if ~isempty(config.latent)
                    weights = sum(reshape(details.Weights,1024,[]),1)';
                    test.verifyEqual(weights,d.predict_weights,'AbsTol',1e-4);
                end
            end
        end

        function modelSelection(test)
            %MODELSELECTION Resolve all selectors, override and resume changes.
            %   Check defaults, explicit models and rejection of invalid options.
            o = icl.options;
            test.verifyEqual(o.ModelSize,'large');
            test.verifyFalse(o.Latent);
            for size = {'small','large'}
                for latent = [false true]
                    o = icl.options('ModelSize',size{1},'Latent',latent);
                    filename = icl.modelFile(o);
                    prefix = 'epicl-';
                    if latent
                        prefix = 'epicl-lat-';
                    end
                    test.verifyTrue(endsWith(filename,[prefix size{1} '.onnx']));
                end
            end
            o = icl.options('ModelSize','small','Latent',true,'ModelFile','custom.onnx');
            test.verifyEqual(icl.modelFile(o),'custom.onnx');
            o = icl.options('SurrogateModel','kumo-epi');
            test.verifyEqual(o.ModelSize,'small');
            test.verifyFalse(o.Latent);
            test.verifyTrue(endsWith(icl.modelFile(o),'kumo-epi-small.onnx'));
            test.verifyError(@() icl.options('SurrogateModel','kumo-epi', ...
                'ModelSize','large'),'tabularopt:KumoModelOptions');
            test.verifyError(@() icl.options('SurrogateModel','kumo-epi', ...
                'Latent',true),'tabularopt:KumoModelOptions');
            test.verifyError(@() icl.options('SurrogateModel','kumo-epicl'), ...
                'MATLAB:unrecognizedStringChoice');
            test.verifyError(@() icl.options('ModelSize','medium'),'MATLAB:unrecognizedStringChoice');
            test.verifyError(@() icl.options('Latent',1),'MATLAB:InputParser:ArgumentFailedValidation');
        end

        function kumoModelParity(test)
            %KUMOMODELPARITY Verify Kumo quantiles and the copula uncertainty split.
            %   Compare the combined ONNX outputs and MATLAB posterior to the
            %   official Kumo-Epi export fixture, including affine label units
            %   and conditional-mean quadrature moments.
            root = fileparts(fileparts(mfilename('fullpath')));
            model = fullfile(root,'models','kumo-epi-small.onnx');
            d = load(fullfile(root,'models','kumo-epi-small-parity.mat'));
            [head,device,quantiles] = epicl_mex(model,d.xc,d.yc,d.xq,'cpu');
            test.verifyEqual(device,'cpu');
            test.verifyEqual(head,d.head,'AbsTol',single(3e-4));
            test.verifyEqual(double(quantiles),d.kumo_quantiles,'AbsTol',3e-4);
            [m3,e3,a3] = icl.predict(d.xc,d.yc,d.xq,model,'cpu');
            [m,e,a,device,details] = icl.predict(d.xc,d.yc,d.xq,model,'cpu');
            test.verifyEqual([m3 e3 a3],[m e a],'AbsTol',1e-15);
            test.verifyEqual(device,'cpu');
            test.verifyEqual(m,d.kumo_mean,'AbsTol',3e-4);
            test.verifyEqual(e,d.kumo_epistemic,'AbsTol',3e-4);
            test.verifyEqual(a,d.kumo_aleatoric,'AbsTol',3e-4);
            test.verifyEqual(sum(details.Weights),1,'AbsTol',1e-10);
            test.verifyEqual(details.Nodes*details.Weights(:),m,'AbsTol',1e-12);
            nodeSD = sqrt(((details.Nodes-m).^2)*details.Weights(:));
            test.verifyEqual(nodeSD,e,'AbsTol',1e-12);
            [cachedM,cachedE,cachedA] = icl.predict( ...
                d.xc,d.yc,d.xq,model,'cpu',3,details.Cache);
            [freshM,freshE,freshA] = icl.predict(d.xc,d.yc,d.xq,model,'cpu',3);
            test.verifyEqual(cachedM,freshM,'AbsTol',1e-12);
            test.verifyEqual(cachedE,freshE,'AbsTol',1e-12);
            test.verifyEqual(cachedA,freshA,'AbsTol',1e-12);
            [scaledM,scaledE,scaledA,~,scaledDetails] = icl.predict( ...
                d.xc,10+3*d.yc,d.xq,model,'cpu');
            test.verifyEqual(scaledM,10+3*m,'AbsTol',1e-5);
            test.verifyEqual(scaledE,3*e,'AbsTol',1e-5);
            test.verifyEqual(scaledA,3*a,'AbsTol',1e-5);
            test.verifyEqual(scaledDetails.Nodes*scaledDetails.Weights(:),scaledM,'AbsTol',1e-12);
            test.verifyEqual(scaledDetails.Nodes,10+3*details.Nodes,'AbsTol',1e-4);
            eiOptions = icl.options('AcquisitionFunctionName','expected-improvement');
            baseEI = icl.acquisition(m,e,a,double(min(d.yc)),eiOptions,1,details);
            scaledEI = icl.acquisition(scaledM,scaledE,scaledA,10+3*double(min(d.yc)), ...
                eiOptions,1,scaledDetails);
            test.verifyEqual(scaledEI,3*baseEI,'AbsTol',1e-5);
            [constM,constE,constA] = icl.predict(d.xc,repmat(5,size(d.yc)),d.xq,model,'cpu');
            test.verifyEqual(constM,repmat(5,size(m)),'AbsTol',1e-12);
            test.verifyLessThan(max([constE;constA]),1e-14);
        end

        function kumoOptimizationResumeAndModelFile(test)
            %KUMOOPTIMIZATIONRESUMEANDMODELFILE Exercise live Kumo-Epi search,
            %   plus penalty, resume from default EpICL, and ModelFile checks.
            root = fileparts(fileparts(mfilename('fullpath')));
            v = optimizableVariable('x',[-1 1]);
            initial = table([-0.8;0.1;0.9],'VariableNames',{'x'});
            r = tabularopt(@(p) (p.x-0.25)^2,v,'SurrogateModel','kumo-epi', ...
                'InitialX',initial,'InitialObjective',[1.1025;0.0225;0.4225], ...
                'MaxObjectiveEvaluations',4,'NumSeedPoints',3,'NumCandidates',8, ...
                'AcquisitionFunctionName','expected-improvement-plus', ...
                'ExplorationRatio',100,'ExecutionEnvironment','cpu', ...
                'FallbackModel','none','Verbose',0);
            test.verifyEqual(r.ActiveSurrogate,'kumo-epi');
            test.verifyEqual(r.NumObjectiveEvaluations,4);
            [m,e,a] = predictObjective(r,initial);
            scores = acquisitionScores(r,initial);
            test.verifyTrue(all(isfinite(scores) & scores>=0));
            [m2,e2,a2] = predictObjective(r,initial);
            test.verifyEqual([m2 e2 a2],[m e a]);

            base = tabularopt(@(p) (p.x-0.25)^2,v,'InitialX',initial(1:2,:), ...
                'InitialObjective',[1.1025;0.0225],'MaxObjectiveEvaluations',2, ...
                'NumSeedPoints',2,'NumCandidates',4,'ExecutionEnvironment','cpu', ...
                'FallbackModel','none','Verbose',0);
            test.verifyEqual(base.Options.ModelSize,'large');
            resumed = resume(base,'SurrogateModel','kumo-epi','MaxObjectiveEvaluations',1);
            test.verifyEqual(resumed.ActiveSurrogate,'kumo-epi');
            test.verifyEqual(resumed.Options.ModelSize,'small');
            test.verifyEqual(resumed.NumObjectiveEvaluations,3);
            test.verifyError(@() resume(base,'SurrogateModel','kumo-epi', ...
                'ModelSize','large','MaxObjectiveEvaluations',1), ...
                'tabularopt:KumoModelOptions');

            test.verifyError(@() tabularopt(@(p) p.x,v,'SurrogateModel','kumo-epi', ...
                'ModelFile',fullfile(root,'models','epicl-small.onnx'), ...
                'InitialX',initial(1:2,:),'InitialObjective',[0;1], ...
                'MaxObjectiveEvaluations',2,'ExecutionEnvironment','cpu', ...
                'FallbackModel','none','Verbose',0),'tabularopt:ModelConfig');
            test.verifyError(@() tabularopt(@(p) p.x,v,'SurrogateModel','epicl', ...
                'ModelFile',fullfile(root,'models','kumo-epi-small.onnx'), ...
                'InitialX',initial(1:2,:),'InitialObjective',[0;1], ...
                'MaxObjectiveEvaluations',2,'ExecutionEnvironment','cpu', ...
                'FallbackModel','none','Verbose',0),'tabularopt:ModelConfig');
        end

        function oversizedQueryIsExplicit(test)
            initial = table([0;1],'VariableNames',{'x'});
            r = tabularopt(@(p) p.x,optimizableVariable('x',[0 1]), ...
                'InitialX',initial,'InitialObjective',[0;1], ...
                'MaxObjectiveEvaluations',2,'NumSeedPoints',4,'NumCandidates',2, ...
                'ModelSize','small','ExecutionEnvironment','cpu', ...
                'FallbackModel','none','Verbose',0);
            query = table(linspace(0,1,256)','VariableNames',{'x'});
            test.verifySize(acquisitionScores(r,query),[256 1]);
            query = table(linspace(0,1,257)','VariableNames',{'x'});
            test.verifyError(@() predictObjective(r,query),'tabularopt:EpICLQueryBatch');
        end

        function plusDoesNotAlterPredictions(test)
            initial = table([0;0.5;1],'VariableNames',{'x'});
            for latent = [false true]
                r = tabularopt(@(p) p.x,optimizableVariable('x',[0 1]), ...
                    'InitialX',initial,'InitialObjective',[0.4;0;0.6], ...
                    'MaxObjectiveEvaluations',3,'NumSeedPoints',4,'NumCandidates',2, ...
                    'ModelSize','small','Latent',latent,'ExecutionEnvironment','cpu', ...
                    'FallbackModel','none','AcquisitionFunctionName','expected-improvement-plus', ...
                    'ExplorationRatio',100,'Verbose',0);
                [m,e,a] = predictObjective(r,initial);
                scores = acquisitionScores(r,initial);
                test.verifyTrue(all(isfinite(scores)));
                [m2,e2,a2] = predictObjective(r,initial);
                test.verifyEqual(m2,m);
                test.verifyEqual(e2,e);
                test.verifyEqual(a2,a);
            end
        end

        function resumeWithLatentModel(test)
            %RESUMEWITHLATENTMODEL Switch variants and evaluate the new proposal.
            %   Start with the large model and two observed points, then resume
            %   using the small latent model. The original result stays unchanged.
            initial = table([-0.8;0.8],'VariableNames',{'x'});
            r = tabularopt(@(x) (x.x-0.25)^2,optimizableVariable('x',[-1 1]), ...
                'InitialX',initial,'InitialObjective',[1.1025;0.3025], ...
                'MaxObjectiveEvaluations',2,'NumSeedPoints',2,'NumCandidates',2, ...
                'ExecutionEnvironment','cpu','Verbose',0);
            next = resume(r,'ModelSize','small','Latent',true,'MaxObjectiveEvaluations',1);
            test.verifyEqual(r.Options.ModelSize,'large');
            test.verifyFalse(r.Options.Latent);
            test.verifyEqual(next.Options.ModelSize,'small');
            test.verifyTrue(next.Options.Latent);
            test.verifyEqual(next.NumObjectiveEvaluations,3);
            test.verifyEqual(next.XTrace(1:2,:),initial);
            test.verifyTrue(all(isfinite(next.ObjectiveTrace)));
        end

        function buildBridge(test)
            %BUILDBRIDGE Compile the real C++ interface and validate SDK errors.
            %   Build the deployed CPU/CUDA bridge with the selected compiler, verify MEX
            %   availability, and reject a directory without the official SDK.
            deployed = jsondecode(fileread(fullfile( ...
                fileparts(fileparts(mfilename('fullpath'))),'runtime','device-support.json')));
            folder = tempname;
            mkdir(folder);
            test.addTeardown(@() rmdir(folder,'s'));
            build_mex(deployed.SDKPath,[],folder);
            test.verifyTrue(isfile(fullfile(folder,['epicl_mex.' mexext])));
            isolated = jsondecode(fileread(fullfile(folder,'runtime','device-support.json')));
            test.verifyEqual(isolated.HasCUDA,deployed.HasCUDA);
            test.verifyEqual(deployed.HasCUDA,isfile(fullfile( ...
                deployed.SDKPath,'runtimes','win-x64','native','onnxruntime_providers_cuda.dll')));
            test.verifyError(@() build_mex(tempdir),'tabularopt:MissingSDK');
            if deployed.HasCUDA
                test.verifyError(@() build_mex(deployed.SDKPath,tempdir), ...
                    'tabularopt:MissingCUDA');
            end
        end

        function officialParity(test)
            %OFFICIALPARITY Compare MATLAB to official PyTorch posterior fixtures.
            %   Use identical context/query tensors. Compare learned channels,
            %   predictive means and epistemic/noise SDs against upstream
            %   outputs within measured tolerances; reject malformed heads.
            root = fileparts(fileparts(mfilename('fullpath')));
            d = load(fullfile(root,'models','parity.mat'));
            model = fullfile(root,'models','epicl-small.onnx');
            h = epicl_mex(model,single(d.xc),single(d.yc),single(d.xq));
            test.verifyEqual(double(h),double(d.head),'AbsTol',3e-4);
            config = jsondecode(fileread(fullfile(root,'models','epicl-small.json')));
            [m,e,a] = icl.posterior(h,d.yc,config);
            test.verifyEqual(m,d.mean,'AbsTol',1e-4);
            test.verifyEqual(e,d.epistemic,'AbsTol',1e-4);
            test.verifyEqual(a,d.aleatoric,'AbsTol',1e-4);
            test.verifyError(@() icl.posterior(h(:,1:3),d.yc,config),'tabularopt:HeadShape');
        end

        function predictionUnitsAndOptimization(test)
            %PREDICTIONUNITSANDOPTIMIZATION Verify scaling and live model optimization.
            %   Affine-transform labels and verify the restored mean/SD units.
            %   Check missing-model errors and run a real four-evaluation
            %   EpICL optimization with finite, nonnegative uncertainty columns.
            root = fileparts(fileparts(mfilename('fullpath')));
            d = load(fullfile(root,'models','parity.mat'));
            model = fullfile(root,'models','epicl-small.onnx');
            labels = double(d.yc);
            [m,e,a] = icl.predict(d.xc,labels,d.xq,model,'cpu');
            [m2,e2,a2] = icl.predict(d.xc,10+3*labels,d.xq,model,'cpu');
            test.verifyEqual(m2,10+3*m,'AbsTol',1e-8);
            test.verifyEqual(e2,3*e,'AbsTol',1e-8);
            test.verifyEqual(a2,3*a,'AbsTol',1e-8);
            test.verifyError(@() icl.predict(d.xc,d.yc,d.xq,'absent.onnx'),'tabularopt:MissingModel');
            r = tabularopt(@(x) (x.x-0.3)^2,optimizableVariable('x',[-1 1]), ...
                'MaxObjectiveEvaluations',4,'NumSeedPoints',2,'Verbose',0,'NumCandidates',8);
            [m,e,a] = predictObjective(r,r.XTrace);
            test.verifySize(m,[4 1]); test.verifyTrue(all(e>=0 & a>=0));
            test.verifyLessThan(r.MinObjective,1);
        end

        function splineRoundtrip(test)
            %SPLINEROUNDTRIP Verify identity tails and learned monotone spline inverses.
            %   Generate learned spline parameters under a restored test RNG.
            %   Verify monotonicity, forward/inverse recovery, identity parameters
            %   and unchanged values outside the bounded spline interval.
            rngState = rng;
            cleanup = onCleanup(@() rng(rngState));
            rng(5);
            values = repmat(linspace(-6,6,101),3,1);
            parameters = 0.3*randn(3,3*32-1);
            transformed = icl.warp(values,parameters,32,false);
            restored = icl.warp(transformed,parameters,32,true);
            test.verifyEqual(restored,values,'AbsTol',1e-10);
            test.verifyTrue(all(diff(transformed,1,2)>0,'all'));
            identity = icl.warp(values,zeros(size(parameters)),32,true);
            test.verifyEqual(identity,values,'AbsTol',1e-12);
        end

        function preparedSplineReuseAndDerivative(test)
            %PREPAREDSPLINEREUSEANDDERIVATIVE Reuse knots across value batches.
            %   Check skewed bins, exact interval endpoints/identity tails and
            %   forward log derivatives against independent finite differences.
            %   Prepared and public paths must agree for both warp directions.
            stream = RandStream('mt19937ar','Seed',17);
            parameters = 1.5*randn(stream,3,3*32-1);
            spline = icl.prepareWarp(parameters,32);
            values = [-6 -4 -3.5 -0.1 0.3 3.5 4 6];
            values = repmat(values,3,1);
            [forward,logDerivative] = icl.warpPrepared(values,spline,false);
            [reference,referenceDerivative] = icl.warp(values,parameters,32,false);
            test.verifyEqual(forward,reference);
            test.verifyEqual(logDerivative,referenceDerivative);
            test.verifyEqual(icl.warpPrepared(forward,spline,true),values,'AbsTol',1e-9);
            test.verifyEqual(forward(:,[1 2 7 8]),values(:,[1 2 7 8]));
            test.verifyEqual(logDerivative(:,[1 2 7 8]),zeros(3,4));
            batch = 0.05*randn(stream,3,11);
            [~,ld] = icl.warpPrepared(batch,spline,false);
            step = 1e-6;
            slope = (icl.warpPrepared(batch+step,spline,false) ...
                -icl.warpPrepared(batch-step,spline,false))/(2*step);
            test.verifyEqual(exp(ld),slope,'RelTol',1e-5,'AbsTol',1e-7);
            test.verifyEqual(icl.warpPrepared(batch,spline,true), ...
                icl.warp(batch,parameters,32,true));
            test.verifyError(@inverseDerivative,'tabularopt:WarpDerivative');
            function inverseDerivative()
                %INVERSEDERIVATIVE Request an unsupported inverse derivative.
                [~,ld] = icl.warpPrepared(batch,spline,true);
            end
        end

        function mexValidation(test)
            %MEXVALIDATION Ensure malformed tensor layouts and models fail safely.
            %   Reject wrong storage types, complex/nonfinite data, transposed
            %   labels, insufficient context and dimension mismatches. Missing
            %   model errors must not poison the cached valid inference session.
            root = fileparts(fileparts(mfilename('fullpath')));
            model = fullfile(root,'models','epicl-small.onnx');
            xc = single([0;1]); yc = single([0;1]); xq = single(0.5);
            test.verifyError(@() runMex(model,double(xc),yc,xq),'tabularopt:MexInput');
            test.verifyError(@() runMex(model,complex(xc),yc,xq),'tabularopt:MexInput');
            test.verifyError(@() runMex(model,xc,yc',xq),'tabularopt:MexInput');
            test.verifyError(@() runMex(model,xc(1),yc(1),xq),'tabularopt:MexInput');
            test.verifyError(@() runMex(model,xc,yc,single(NaN)),'tabularopt:MexInput');
            test.verifyError(@() runMex(model,xc,yc,single([1 2])),'tabularopt:MexInput');
            test.verifyError(@() runMex(model,xc,yc,xq,'cpu',false,single(0)), ...
                'tabularopt:MexInput');
            test.verifyError(@() runMex('absent.onnx',xc,yc,xq),'tabularopt:OnnxRuntime');
            test.verifyError(@() runMex(string(model),xc,yc,xq),'tabularopt:MexInput');
            test.verifyError(@() epicl_mex(model,xc,yc,xq),'tabularopt:MexInput');
            h = runMex(model,xc,yc,xq);
            test.verifySize(h,[3 130]);
            h = runMex(model,xc,yc,xq);
            test.verifyTrue(all(isfinite(h),'all'));
        end
    end
end

function head = runMex(varargin)
%RUNMEX Request one output so error tests reach native input validation.
head = epicl_mex(varargin{:});
end
