function catalog = bayesopt_example_catalog()
%BAYESOPT_EXAMPLE_CATALOG Inventory the referenced MathWorks examples page.
%   CATALOG = BAYESOPT_EXAMPLE_CATALOG returns a table with Title, URL,
%   BayesianWorkflow, TestMethod and Adaptation columns. There are no inputs.
%   The snapshot covers all ten entries visible on 2026-12-07 (online R2026b).
%   Seven do not use Bayesian optimization and are explicitly out of scope.
%   URLs identify workflow concepts; no MathWorks source is redistributed.
%   See also run_bayesopt_examples, TestBayesoptExamples.

title = [
    "Robust Feature Selection Using NCA for Regression"
    "Select Predictors for Random Forests"
    "Automated Regression Model Selection with Bayesian and ASHA Optimization"
    "Optimize a Boosted Regression Ensemble"
    "Bayesian Optimization with Tall Arrays"
    "Perform Time Series Direct Forecasting with directforecaster"
    "Manually Perform Time Series Forecasting Using Ensembles of Boosted Regression Trees"
    "Create Prediction Intervals Using Split Conformal Prediction"
    "Interpret Linear Regression Results"
    "Linear Regression with Interaction Effects"
    ];
slug = [
    "robust-feature-selection-using-nca-for-regression"
    "select-predictors-for-random-forests"
    "automated-regression-model-selection-with-bayesian-optimization"
    "optimize-a-boosted-regression-ensemble"
    "bayesian-optimization-with-tall-arrays"
    "perform-time-series-direct-forecasting-with-directforecaster"
    "time-series-forecasting-using-ensemble-of-boosted-regression-trees"
    "create-prediction-intervals-using-split-conformal-prediction"
    "understanding-linear-regression-outputs"
    "linear-regression-with-interaction-effects"
    ];
bayesian = false(10,1);
bayesian(3:5) = true;
method = strings(10,1);
method(3:5) = ["regressionModelSelection";"boostedRegressionTuning";"tallKernelClassification"];
adaptation = repmat("Not a Bayesian-optimization example; not executed.",10,1);
adaptation(3) = "Explicit linear/tree/SVM selection objective; not fitrauto or ASHA integration.";
adaptation(4) = "Explicit fixed-fold CV objective; not fitrensemble OptimizeHyperparameters integration.";
adaptation(5) = "Explicit holdout-loss objective with real tall-array fitckernel training.";
catalog = table(title,"https://www.mathworks.com/help/stats/"+slug+".html", ...
    bayesian,method,adaptation,'VariableNames', ...
    {'Title','URL','BayesianWorkflow','TestMethod','Adaptation'});
end
