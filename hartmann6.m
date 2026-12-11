function value = hartmann6(x)
%HARTMANN6 Evaluate the standard six-dimensional Hartmann test function.
%   VALUE = HARTMANN6(X) accepts an N-by-6 real finite numeric matrix in
%   [0,1]^6 and returns an N-by-1 objective column. Lower values are better.
%   The unscaled, noise-free function has multiple local minima and a global
%   minimum approximately -3.322368 at
%   [0.20169 0.150011 0.476874 0.275332 0.311652 0.6573].
%   This is a cheap synthetic benchmark, not an expensive real experiment.
%   Coefficients follow the standard definition documented at
%   https://www.sfu.ca/~ssurjano/hart6.html.
%   See also example_hartmann6, benchmark_tabularopt.

validateattributes(x,{'numeric'},{'real','finite','2d','ncols',6,'>=',0,'<=',1}, ...
    mfilename,'X');
x = double(x);
a = [10 3 17 3.5 1.7 8; 0.05 10 17 0.1 8 14; ...
    3 3.5 1.7 10 17 8; 17 8 0.05 10 0.1 14];
p = 1e-4*[1312 1696 5569 124 8283 5886; 2329 4135 8307 3736 1004 9991; ...
    2348 1451 3522 2883 3047 6650; 4047 8828 8732 5743 1091 381];
alpha = [1 1.2 3 3.2];
value = zeros(size(x,1),1);
for k = 1:4
    difference = x-p(k,:);
    value = value-alpha(k)*exp(-sum(a(k,:).*difference.*difference,2));
end
end
