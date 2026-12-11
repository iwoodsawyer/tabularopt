classdef StudentTProcess
    %STUDENTTPROCESS Exact Student-t process regression with an RBF kernel.
    %   P = icl.StudentTProcess(X,Y,DETERMINISTIC) fits a single scalar response.
    %   X is an N-by-D numeric matrix, Y a finite N-by-1 column, N >= 2.
    %   The covariance parameterization follows GPy ExactStudentTInference;
    %   it is equivalent to Section 2.2 of Beyond What's Normal after converting
    %   its scale matrix Sigma to covariance K = nu/(nu-2)*Sigma.
    %   Kernel amplitude, length scale, degrees of freedom and noisy nugget
    %   are fitted by bounded log-marginal-likelihood optimization using
    %   FMINUNC (quasi-Newton) when Optimization Toolbox is available, otherwise
    %   FMINSEARCH. No MEX, Python runtime or neural weights are required.
    properties (SetAccess=private)
        Nu
        LengthScale
        Amplitude
        NoiseVariance
        Center
        Scale
        LogLikelihood
    end
    properties (Access=private)
        X
        Lower
        Upper
        L
        Alpha
        Beta
        Labels
    end
    methods
        function scaled = withAmplitudeScale(this,multiplier)
            %WITHAMPLITUDESCALE Recondition with covariance amplitude scaled by MULTIPLIER^2.
            assert(isnumeric(multiplier)&&isscalar(multiplier)&&isreal(multiplier)&&multiplier>0, ...
                'tabularopt:AcquisitionScale','Amplitude multiplier must be positive.');
            scaled = this;
            scaled.Amplitude = this.Amplitude*multiplier^2;
            cross = icl.StudentTProcess.kernel(scaled.X,scaled.X,scaled.LengthScale,scaled.Amplitude);
            noise = (scaled.NoiseVariance+1e-8)*eye(size(scaled.X,1));
            covariance = cross+noise;
            [scaled.L,flag] = chol(covariance,'lower');
            assert(flag==0,'tabularopt:Covariance','Scaled covariance is not positive definite.');
            scaled.Alpha = scaled.L'\(scaled.L\scaled.Labels);
            scaled.Beta = scaled.Labels'*scaled.Alpha;
        end

        function this = StudentTProcess(x,y,deterministic)
            %STUDENTTPROCESS Normalize data and maximize exact context evidence.
            %   P = icl.StudentTProcess(X,Y,TF) treats TF=true as negligible
            %   observation noise; TF=false estimates a shared scale-mixture nugget.
            assert(isnumeric(x) && isreal(x) && all(isfinite(x),'all') && ...
                isnumeric(y) && isreal(y) && iscolumn(y) && ...
                numel(y)==size(x,1) && numel(y)>=2 && all(isfinite(y)), ...
                'tabularopt:StudentTInput','Student-t fitting requires finite aligned data.');
            this.Lower = min(x,[],1);
            this.Upper = max(x,[],1);
            this.X = (double(x)-this.Lower)./max(this.Upper-this.Lower,1e-12);
            this.Center = mean(y);
            this.Scale = max(std(y,1),1e-12);
            labels = (double(y)-this.Center)/this.Scale;
            this.Labels = labels;
            lower = log([0.02 0.01 0.05]);
            upper = log([5 100 198]);
            start = log([0.5 1 3]);
            if ~deterministic
                lower(end+1) = log(1e-6); upper(end+1) = log(10);
                start(end+1) = log(0.01);
            end
            % Optimize in unconstrained coordinates; decode maps back to log bounds.
            initial = log((start-lower)./(upper-start));
            settings = optimset('Display','off','MaxIter',500,'MaxFunEvals',1500);
            if exist('fminunc','file')~=0 && license('test','Optimization_Toolbox') && ...
                    license('checkout','Optimization_Toolbox')
                settings = optimset(settings,'Algorithm','quasi-newton');
                [theta,~,exitflag] = fminunc(@loss,initial,settings);
            else
                [theta,~,exitflag] = fminsearch(@loss,initial,settings);
            end
            if exitflag<=0
                warning('tabularopt:StudentTFitLimit', ...
                    ['Student-t hyperparameter fitting did not converge (exit flag %d); ' ...
                    'using the returned likelihood iterate.'],exitflag);
            end
            parameters = decode(theta);
            this.LengthScale = parameters(1);
            this.Amplitude = parameters(2);
            this.Nu = 2+parameters(3);
            this.NoiseVariance = 1e-8;
            if ~deterministic
                this.NoiseVariance = parameters(4);
            end
            [this.LogLikelihood,this.L,this.Alpha,this.Beta] = evidence(parameters);

            function parameters = decode(theta)
                %DECODE Map unconstrained optimization coordinates to finite bounds.
                parameters = exp(lower+(upper-lower)./(1+exp(-theta)));
            end
            function value = loss(theta)
                %LOSS Return negative exact Student-t log marginal likelihood.
                value = -evidence(decode(theta));
            end
            function [logp,l,alpha,beta] = evidence(parameters)
                %EVIDENCE Factor covariance and evaluate the normalized t density.
                nu = 2+parameters(3);
                noise = 1e-8;
                if ~deterministic
                    noise = parameters(4);
                end
                k = icl.StudentTProcess.kernel(this.X,this.X,parameters(1),parameters(2));
                k = k+(noise+1e-8)*eye(numel(y));
                l = chol(k,'lower');
                alpha = l'\(l\labels);
                beta = labels'*alpha;
                n = numel(y);
                logp = gammaln((nu+n)/2)-gammaln(nu/2) ...
                    -0.5*n*log((nu-2)*pi)-sum(log(diag(l))) ...
                    -0.5*(nu+n)*log1p(beta/(nu-2));
            end
        end

        function [m,e,a,details] = predict(this,x)
            %PREDICT Return Q-by-1 means and function/noise SDs in response units.
            %   [M,E,A,D] = predict(P,XQ) returns Student-t posterior degrees of
            %   freedom in D.Nu, enabling non-Gaussian EI/PI. HYPOT(E,A) is the
            %   total predictive SD. The nugget shares the Student-t scale.
            query = (double(x)-this.Lower)./max(this.Upper-this.Lower,1e-12);
            cross = icl.StudentTProcess.kernel(query,this.X,this.LengthScale,this.Amplitude);
            projected = this.L\cross';
            variance = max(0,this.Amplitude-sum(projected.*projected,1)');
            % Conditioning rescales both latent variance and the shared noise nugget.
            factor = (this.Nu+this.Beta-2)/(this.Nu+size(this.X,1)-2);
            m = this.Center+this.Scale*(cross*this.Alpha);
            e = this.Scale*sqrt(factor*variance);
            a = repmat(this.Scale*sqrt(factor*this.NoiseVariance),size(x,1),1);
            details = struct('Nu',this.Nu+size(this.X,1),'Backend','student-t');
        end
    end
    methods (Static, Access=private)
        function k = kernel(x,z,lengthScale,amplitude)
            %KERNEL Evaluate an isotropic RBF covariance without query factorization.
            distance = max(0,sum(x.*x,2)+sum(z.*z,2)'-2*x*z');
            k = amplitude*exp(-distance/(2*lengthScale^2));
        end
    end
end
