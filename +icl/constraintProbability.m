function p = constraintProbability(m,e,nu)
%CONSTRAINTPROBABILITY Evaluate P(C<=0) for a Student-t conditional mean.
%   P = icl.constraintProbability(M,E,NU) accepts N-by-1 means and SDs and
%   posterior degrees of freedom NU>2. Returns an N-by-1 probability column.
%   Zero variance uses the deterministic <=0 limit, including equality.
scale = max(e*sqrt((nu-2)/nu),realmin);
p = tcdf(-m./scale,nu);
zero = e==0;
p(zero) = double(m(zero)<=0);
end
