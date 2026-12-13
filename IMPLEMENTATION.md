# Technical implementation details

This document describes the algorithm actually implemented by `tabularopt`.
It is a sequential, surrogate-assisted **minimizer** with a MATLAB
`bayesopt`-style interface, not a reimplementation of MATLAB's Gaussian
process optimizer. For usage and installation see the [README](README.md);
for the model's original design see the
[EpICL project](https://github.com/ElSacho/EpICL).

## 1. Optimization problem and workflow

Given a possibly expensive objective $f$, the optimizer searches for

$$
\min_{x \in \mathcal{X},\;c(x)=\mathrm{true}} f(x).
$$

The domain $\mathcal{X}$ may contain real, integer, log-transformed and
categorical variables. An optional deterministic `XConstraintFcn` supplies
$c(x)$. Coupled inequalities returned by the objective are modeled separately
as described in Section 7. Observations may be noisy.
The history available at a particular iteration is
$\mathcal{D}_n=\{(x_i,y_i)\}_{i=1}^{n}$, using only finite $y_i$ as context.
Nonfinite results are recorded, warned about, and omitted from that context;
objective exceptions propagate.

The main loop in [InContextLearningOptimization.m](InContextLearningOptimization.m)
does the following:

1. Record supplied initial labels or evaluate supplied initial points.
2. Sample a feasible candidate pool, removing duplicates and, for deterministic
   objectives, previously evaluated points.
3. Before `NumSeedPoints` finite objective observations, select a random pool member.
   The default is four. Once there are at least two finite observations, the
   implementation can already make predictions; the seed threshold controls
   when it starts *selecting* by acquisition. Built-in surrogates retain visited
   estimates but skip candidate scoring that would be discarded during seeding.
   Custom surrogate calls remain unchanged to preserve user-defined side effects.
4. Predict objective and constraint distributions, score candidates with the
   constrained acquisition and evaluate the highest-scoring candidate.
5. Append the result, refresh predictions and the next proposal, and repeat
   until the evaluation budget, time limit, callback stop or candidate-pool
   exhaustion. An objective already running is not interrupted.

The constructor's evaluation budget includes precomputed initial labels.
`resume` instead takes an **additional** evaluation budget. `RandomSeed`
controls an isolated proposal random stream; it does not seed a stochastic
objective. The model's pretrained weights are not optimized on the task:
the observations are supplied as context and the learned probabilistic head is
conditioned analytically.

## 2. Domain representation and candidate search

[+icl/Domain.m](+icl/Domain.m) validates typed MATLAB tables and maps inputs
to numeric model features. Ordinary numeric values remain in their original
units, log variables become $\log x$, and categories become zero-based codes
in their declared order. These codes are numeric inputs to the model, not a
learned categorical kernel or a one-hot encoding.

[+icl/sampleCandidates.m](+icl/sampleCandidates.m) searches in unit
coordinates. Numeric coordinates are linearly mapped between their transformed
bounds; categories occupy equal-width bins; integers are rounded and clamped.
Each pool starts with a stratified Latin hypercube. If an incumbent exists,
half its rows are replaced with independent Gaussian perturbations around the
incumbent, clipped to $[0,1]$, cycling through standard deviations
0.02, 0.08 and 0.25 in unit space. Each local categorical coordinate is
mutated with probability 0.3 to a uniformly sampled category; otherwise it
retains the incumbent category.

Candidates are decoded, conditionalized, filtered by `XConstraintFcn`, and deduplicated.
Deterministic searches also exclude all previously visited points; noisy
searches may repeat them. Sampling retries up to 20 batches only when a batch
contains no eligible points. Finding none produces a warning and stops; it
does **not** prove the feasible domain is empty. The acquisition maximum is
only over the sampled pool, not a global optimum. Its size is controlled by
`NumCandidates` (default 128).
`RefineAcquisition=true` enables neighborhood resampling, a refined
model-feasible posterior-mean EI/PI incumbent, and a short Student-t-only
numerical polish. It defaults to false: the small paired constrained and
conditional comparisons did not show a gain justifying the extra overhead.
EpICL queries above 256 rows are rejected rather than silently split:
batch-dependent posterior terms can make split scores differ. Reduce
`NumCandidates` further when refinement adds up to six local points.

A bounded full-EI probe on MATLAB R2025b, Intel i9-13900H and RTX 4050 Laptop
GPU used two features, contexts of 8 and 128 rows, and query pools of 128 and
256 rows for all four variants on CPU and GPU. All 32 split/unsplit comparisons
selected the same candidate, but the largest absolute score difference was
`2.04e-5`; these samples do not prove batching equivalence. The export declares
dynamic context, query and feature axes, and the MEX wrapper has no explicit
combined-row ceiling; the network processes `2*context + query` rows because
it copies the context. The largest tested combination was 512 network rows.
The 256-row guard is a conservative tested policy, not a measured hardware
maximum or a guarantee for larger contexts, more features or other hardware.
The [per-case probe data](docs/assets/epicl-batch-probe.csv) includes timings
affected by other validation activity and is not a controlled speed comparison.
Reproduce the probe with `addpath('dev'); benchmark_epicl_batches`.

For deterministic objectives the local center is the best observed point.
For noisy objectives it is the visited upper-confidence point when available;
otherwise the best observed point is used. Without refinement, EI/PI uses an
observed deterministic incumbent or the visited posterior mean for noisy
objectives. With refinement it searches model-feasible posterior means over
the candidate pool and local neighborhoods, independently of the reported
upper-confidence point.

## 3. EpICL inference and normalization

The supported pretrained models are EpICL L and S and their latent
counterparts EpICL-Lat L and S, plus Kumo-Epi small. `ModelSize` and
`Latent` select the EpICL variants; `SurrogateModel='kumo-epi'` selects the
small, non-latent Kumo marginal model. `ModelFile` overrides the model path.
Each export uses **one raw-table estimator**, not the upstream default
multi-view ensemble. The model is selected in
[+icl/modelFile.m](+icl/modelFile.m).

For context labels, [+icl/predict.m](+icl/predict.m) uses the population
standard deviation:

$$
\bar{y}=\frac{1}{n}\sum_i y_i,\qquad
s_y=\max\left(\sqrt{\frac{1}{n}\sum_i(y_i-\bar{y})^2},10^{-12}\right),\qquad
\tilde{y}_i=\frac{y_i-\bar{y}}{s_y}.
$$

Encoded context features, normalized labels and query features are passed as
float32 to the ONNX neural trunk and head. A latent export also receives one
latent draw. The head emits one row per query followed by one row per context
point, with learned channels for a mean, noise, kernel representation and
monotone spline. MATLAB performs posterior conditioning and the uncertainty
split; the ONNX graph is not itself the entire regressor. The returned mean
is transformed back as $\bar{y}+s_y\tilde{\mu}$, and standard deviations are
multiplied by $s_y$.

Kumo-Epi adds a second ONNX output containing Kumo's 999 sorted regression
quantiles from its own final layers, evaluated on the shared trunk. MATLAB
rescales those quantiles to the standardized context labels, reconstructs
Kumo's piecewise-linear quantile law with exponential tails, and uses EpICL's
t copula to split its marginal variance into epistemic and aleatoric parts and
supply conditional-mean quadrature nodes in objective units. The
small-regressor branch is checked against the pinned ONNX-Community Kumo
regression graph.

### Learned Student-t conditioning

For one component, let $m_i$, $v_i$, and $h_i$ denote learned mean,
amplitude, and rank-$r$ feature channels. Define
$\phi_i=h_i/\sqrt{r}$ and the learned kernel

$$
k(i,j)=v_i v_j\exp\left(-\frac{1}{2}\|\phi_i-\phi_j\|^2\right).
$$

The head also supplies a per-point positive noise scale
$\sigma_i=10^{-3}+\mathrm{softplus}(a_i)$ and a monotone,
point-dependent forward spline $g_i$ that maps standardized observations to
the latent scale. The spline is rational-quadratic on $[-4,4]$ and identity
outside that interval; widths, heights and slopes are constrained positive.
The exact spline and inverse are in [+icl/warp.m](+icl/warp.m).

Write $K_{cc}$ for the context kernel plus diagonal $\sigma_i^2$ and
relative jitter, $K_{qc}$ for query-to-context kernel values, and
$r_c=g_c(\tilde{y}_c)-m_c$. The implementation factors
$K_{cc}=LL^{T}$, solves $\alpha=K_{cc}^{-1}r_c$ via triangular
solves, and calculates marginal query quantities:

$$
\mu_q=m_q+K_{qc}\alpha,\qquad
v_{f,q}=\max\!\left(0,\;v_q^2-\|L^{-1}K_{cq}\|^2\right).
$$

The norm is evaluated per query. With learned prior degrees of freedom $\nu$,
the posterior has $\nu+n$ degrees of freedom and the code scales conditional
function and observation variances using

$$
\lambda=\max\left(10^{-3},\frac{\nu+r_c^{T}\alpha-2}{\nu+n-2}\right).
$$

The actual implementation also adds numerical jitter and, for the plain
model, float32 round trips and noise floors to match the upstream head.
Cholesky failure is reported rather than silently replacing the model. The
context factorization is cubic in $n$; only marginal query variances are
computed, avoiding a full query-query covariance factorization. See
[+icl/posterior.m](+icl/posterior.m).

### Warped moments and uncertainty

The predictive distribution in objective units is generally **not Gaussian**:
it combines a Student-t scale mixture with a learned nonlinear inverse warp.
The implementation approximates the law of total expectation and variance
using 32 midpoint quantiles of a chi-squared scale mixture and 32-point
standard-normal Gauss-Hermite rules in each of two directions. The positive
scale samples are normalized to have sample mean one.

Schematically, for a scale $S$ and independent standard normals $U,V$,
let

$$
Z=\mu_q+\sqrt{S}\left(\sqrt{v_{f,q}}\,U+\sqrt{v_{n,q}}\,V\right),
\qquad Y=g_q^{-1}(Z),\qquad H=\mathbb{E}_V[Y\mid S,U].
$$

Here $v_f$ and $v_n$ include the implementation's scaling and jitter. The
quadrature estimates $\mathbb{E}[H]$ as the mean, $\mathrm{Var}_{S,U}(H)$
as epistemic variance, and $\mathbb{E}_{S,U}[\mathrm{Var}_V(Y\mid S,U)]$
as aleatoric variance. Consequently the total predictive variance is their
sum. This is the implementation's decomposition, including its treatment
of the shared Student-t scale; it is not a claim that the components are
perfectly calibrated for every new task.

### Latent variants

The latent exports include 32 fixed seed-zero draws. The model and posterior
are evaluated for each draw, with context evidence weighting the components.
For component $j$, the computed relative log evidence, up to constants common
to all components, is

$$
\ell_j=\sum_i \log g'_{j,i}(\tilde{y}_i)
 -\sum_i \log L_{j,ii}
 -\frac{\nu+n}{2}\log\left(1+\frac{r_j^{T} K_j^{-1}r_j}{\nu-2}\right),
\qquad w_j=\frac{e^{\ell_j}}{\sum_k e^{\ell_k}}.
$$

The code subtracts the maximum log evidence before exponentiating. If
$\mu_j,e_j,a_j$ are the component mean and epistemic and aleatoric standard
deviations, respectively, the mixture uses

$$
\mu=\sum_j w_j\mu_j,\quad
e^2=\sum_j w_j(e_j^2+\mu_j^2)-\mu^2,\quad
a^2=\sum_j w_j a_j^2.
$$

Thus between-component mean variation contributes to epistemic uncertainty.
This is a finite deterministic approximation, not integration over all
possible latent draws. Latent models require substantially more inference work.

## 4. Acquisition functions

All acquisition scores are **maximized**. Let $b$ be the incumbent objective
and $F$ the random conditional mean $H$ described above, in original objective
units. Acquisition intentionally integrates over uncertainty in the
noise-averaged response rather than treating a fresh noisy measurement as
the quantity being improved. Given quadrature nodes $h_k(x)$ and normalized
weights $w_k$, [+icl/acquisition.m](+icl/acquisition.m) approximates

$$
\mathrm{EI}(x)=\sum_k w_k\max(0,b-h_k(x)),\qquad
\mathrm{PI}(x)=\sum_k w_k\,\mathbf{1}\{h_k(x)<b\}.
$$

The latent variant concatenates the nodes of all components and multiplies
their node weights by the corresponding evidence weights. EpICL uses 1,024
conditional-mean nodes per component, while Kumo-Epi uses the 160 conditional
means from its 20-by-8 t-copula quadrature. These are quadrature approximations,
not closed-form Gaussian EI/PI and not exact integrals; PI is a weighted
discrete approximation to a potentially discontinuous event. If only moments
are supplied by a custom `SurrogateFcn`, EI/PI use a Gaussian approximation.
The helper also has a Student-t moment-matching branch when an internal caller
supplies degrees of freedom without quadrature nodes.

For probability of improvement, the target is $b-a$, where $a$ is observation
noise SD. For the plus EI variants, `ExplorationRatio` controls Bull
over-exploitation retries on Student-t and EpICL: if the selected feasible
proposal has $e<\rho a$, the implementation retries with signal-SD multipliers
$N,10N,100N,1000N,10000N$, where $N$ is the context size. Student-t covariance
amplitude is scaled by the square of the multiplier; EpICL query/context head
amplitude is scaled directly. Kumo-Epi and custom surrogates use the
epistemic-score ratio fallback ($e/(\rho a)$ when $e<\rho a$) because Kumo's
frozen quantile marginals and custom callbacks do not expose an adjustable
marginal covariance amplitude. These rules are implementation heuristics,
not a claim that all posterior components are exactly calibrated.
The lower-confidence-bound option is fixed at $2e-\mu$ and never applies
`ExplorationRatio`.
Per-second EI/PI divides by a positive, position-dependent prediction of
objective duration. A noisy Student-t process is fitted to $\log(time)$ over
successful timed evaluations; public prediction returns $\exp(\mu_{\log})$.
Until two timed rows exist, it returns the positive-time average.

For a noisy objective, $b$ is the lowest predicted mean among **visited**
valid points; for a deterministic objective, $b$ is the lowest finite
observed value. The estimated best is not a global minimum of the surrogate.
Plot bands and the optional upper-confidence best-point criterion are normal
moment approximations, not exact warped-distribution quantiles.

## 5. Parallel objective evaluation

`UseParallel=true` is the R2025b serial-compatible parallel mode. It uses an
already-created parallel pool for concurrent `ObjectiveFcn` evaluations. It
does not parallelize candidate sampling or surrogate fitting/prediction.
The pool is never created or shut down by the optimizer. Without an existing
pool, the same optimization runs serially.

Each submitted job reserves one entry in the objective-evaluation budget.
Canceled jobs do not create trace rows. When the number of pending jobs falls
below `floor(0.8*pool.NumWorkers)`, idle workers are filled with proposals;
`MinWorkerUtilization` can override that threshold. `ParallelMethod` imputes unfinished measurements for surrogate and
acquisition updates:
`clipped-model-prediction`, `model-prediction`, `max-observed`, or
`min-observed`. Parallel timings and completion order are not reproducible,
although proposal RNG remains isolated.

`parallel.pool.Constant` objectives are resolved on the worker; their value
may be a function handle or contain one under `Fcn`, `ObjectiveFcn`, `Value`,
or a one-element cell.

The opt-in integration test `addpath(pwd); runtests('dev\parallel_tests\TestParallelEvaluation.m')`
uses an existing pool when present and deletes only a pool it created. The
default suite also exercises the scheduler with a fake pending-job backend,
including reservations, out-of-order completions, cancellation and cleanup.

## 6. Runtime boundary and reproducibility

[tools/export_epicl.py](tools/export_epicl.py) exports the pinned upstream
revision `10322713540cfd327ec73c97e2994d26bb582d6c`, weights `v1.0.0`, and
metadata. Exported ONNX inputs have dynamic context, query and feature
dimensions. [native/epicl_mex.cpp](native/epicl_mex.cpp) validates tensor
shapes, converts MATLAB column-major storage, and invokes ONNX Runtime.
The bridge caches CPU and CUDA sessions and uses a private runtime rather
than replacing MATLAB's libraries.

`ExecutionEnvironment='auto'` attempts CUDA for the neural head and warns
before falling back to CPU if GPU initialization fails; explicit `'gpu'` is
strict at the neural-runtime boundary. At the optimizer boundary, configured
Student-t fallback can recover from inference failures with a warning; use
`FallbackModel='none'` when strict propagation is required.
Conditioning, spline evaluation, quadrature and acquisition remain in MATLAB
on the CPU. Numerical agreement between devices does not imply GPU speedup:
small inference workloads can be dominated by overhead.

[run_tests.m](run_tests.m) enforces at least 90% MATLAB statement coverage;
the tests include real exported-head/posterior comparisons against upstream
fixtures. Coverage does not establish statistical calibration, global
optimality, or C++ coverage. [benchmark_tabularopt.m](benchmark_tabularopt.m)
compares EpICL variants, the optional CPU Student-t surrogate, installed
`bayesopt` and random search under paired
initial observations and budgets. Repeated proposal seeds on one dataset and
one fixed cross-validation split measure search variability, not general
performance on new datasets or unbiased test accuracy.

The noisy-constrained and conditional-mixed benchmark cases share initial
observations and paired seeds between the baseline pool, refined pool and
`bayesopt`. They report observed feasible quality, time to first feasible
observation and proposal overhead; the noisy case also reports the known
noise-free value at the selected point. Each optimizer/device/refinement
configuration is warmed before timing, and initial observation costs are
excluded. Benchmark figures and per-run data are reported below; they are not
universal speed claims.

### Hartmann-6 comparison

[example_hartmann6.m](example_hartmann6.m) implements the standard unscaled, noise-free function
on the six-dimensional unit cube:

$$
f(x)=-\sum_{i=1}^{4}\alpha_i\exp\left(-\sum_{j=1}^{6}A_{ij}(x_j-P_{ij})^2\right).
$$

The coefficients are supplied explicitly in the MATLAB function. The reference
minimum is approximately -3.322368 at
`[0.20169 0.150011 0.476874 0.275332 0.311652 0.6573]`; the landscape contains
multiple local minima. See the
[SFU benchmark definition](https://www.sfu.ca/~ssurjano/hart6.html).
[example_hartmann6.m](example_hartmann6.m) explains the experiment and plots
quality, runtime and convergence at undergraduate level. Its quality plots
use a logarithmic gap to the numerically refined reference minimum
`-3.322368011415515`; gaps and lower standard-deviation whiskers below the
displayed positive floor are clipped.

To include Student-t, add `'IncludeStudentT',true` to the benchmark call in
the example.

Eight uniform initial points per seed and their measured labels are shared
by EpICL S, EpICL L, the optional Student-t surrogate, installed `bayesopt`
and random search. All receive 60 evaluations total, leaving 52 additional
proposals. The `IncludeStudentT` option adds the MATLAB-only Student-t method
on CPU using the same candidate count, isolated proposal seed and EI
acquisition. EpICL fallback is disabled so inference failures cannot become
mislabeled results.
Hartmann tables expose `BestObjective`, with summary fields
`mean_BestObjective`/`std_BestObjective`; the radar interface retains `BestCVLoss`.
Both return paired win/tie/loss comparisons and complete best-so-far histories.

### Olympus analytical comparisons

[example_olympus.m](example_olympus.m) runs Branin, Rastrigin, Rosenbrock,
Ackley, Levy, Zakharov, Styblinski-Tang and Schwefel. Their noise-free
definitions and input scaling follow the
[Olympus surfaces](https://github.com/the-matter-lab/olympus/tree/440b6b58ebfcaa2391cff7e94b570fb4fda98d68/src/olympus/surfaces);
`ackley` selects Olympus's AckleyPath, and Schwefel has no additive offset.
Inputs lie in `[0,1]^D`.
The default dimension is 2; `Dimension` may be increased except for Branin.
Each seed uses `max(4,D+2)` shared uniform initial observations. The default
budget is 60 total observations, with the same methods, result schemas and
timing conventions as Hartmann-6. This is a new benchmark using Olympus
functions, not a reproduction of Olympus optimization results.

The example defines both the objective and reference minimum locally. For a
standalone synthetic benchmark call, supply an `ObjectiveFcn` handle accepting
a numeric input row and returning a scalar. The `Problem` selects the domain
and initial design; the supplied handle determines the actual objective.

```matlab
rastrigin = @(x) 10*numel(x) + sum((10*x-5).^2 - 10*cos(2*pi*(10*x-5)));
[runs,summary,paired,history] = benchmark_tabularopt( ...
    'Problem','rastrigin','Dimension',3,'ObjectiveFcn',rastrigin);
```

Initial labels, warm-up and random proposal generation are outside search
timers; remaining objective evaluations and optimizer work are included.
The function is deliberately cheap, so optimizer overhead dominates wall
time. This benchmark evaluates search quality at a fixed measurement budget,
not acceleration of an expensive experiment. Ten seeds on a single function
do not establish universal superiority or a globally optimal result.

In the ten-seed R2025b run, Student-t reached a mean best objective of
`-3.2346` (SD `0.1109`) in `1.28 s` and won 6, tied 0 and lost 4 paired seeds
against `bayesopt`. EpICL L averaged `-3.2759` (SD `0.0800`) and won 8 paired
seeds; EpICL S averaged `-3.2159` (SD `0.1229`). Student-t uses CPU-only
MATLAB inference and does not require the ONNX/MEX runtime.

### CPU versus GPU and refinement benchmarks

On MATLAB R2025b with an Intel Core i9-13900H and NVIDIA RTX 4050 Laptop GPU,
a three-seed Hartmann-6 run used EpICL S, 32 candidates and 12 evaluations
(eight shared initial observations). Mean end-to-end search times were:

| Neural device | Mean wall time | Mean timed objective time |
| --- | ---: | ---: |
| CPU | 1.80 s | 0.0058 s |
| GPU | 1.59 s | 0.0025 s |

These are whole-search times, not neural-inference-only timings. GPU execution
still uses CPU posterior algebra. Warm-up and shared initial evaluations are
excluded; GPU was approximately 11% faster in this small, noisy timing sample.
Both devices found the same objectives for these seeds. See the [per-run
data](docs/assets/cpu-gpu-hartmann.csv). To reproduce, adjust the call in
[example_hartmann6.m](example_hartmann6.m) to use seeds 1:3, budget 12,
32 candidates, variant `small`, and both `cpu` and `gpu` devices.

Paired refinement benchmarks used three seeds and eight evaluations, comparing
baseline and refined EpICL pools against installed `bayesopt`. EpICL used 16
candidates; initial points were shared within each problem and all
optimizer/device/refinement configurations were warmed before timing. Mean
CPU metrics were:

| Problem and method | Mean observed feasible objective | Mean noise-free objective | Mean first feasible time | Mean proposal overhead |
| --- | ---: | ---: | ---: | ---: |
| Noisy, baseline | 0.14801 | 0.14808 | 0.043 s | 1.54 s |
| Noisy, refined | 0.14849 | 0.14857 | 0.087 s | 3.23 s |
| Noisy, `bayesopt` | 0.10898 | 0.10906 | 0.041 s | 0.40 s |
| Conditional, baseline | 0.03335 | - | 0 s | 1.10 s |
| Conditional, refined | 0.03339 | - | 0 s | 2.78 s |
| Conditional, `bayesopt` | 0.05530 | - | 0 s | 0.43 s |

The noisy case reports the known noise-free value at the selected point.
First-feasible time is zero when an initial point is feasible. These small
samples do not show a refinement benefit sufficient to justify its overhead,
so refinement remains opt-in. See the full CPU/GPU data for the
[noisy-constrained](docs/assets/noisy-constrained-benchmark.csv) and
[conditional-mixed](docs/assets/conditional-mixed-benchmark.csv) cases. Re-run
both cases with:

```matlab
for problem = {'noisy-constrained','conditional-mixed'}
    benchmark_tabularopt('Problem',problem{1},'Seeds',1:3,'Budget',8, ...
        'NumCandidates',16,'Variants',{'small'},'Devices',{'cpu','gpu'});
end
```

These results describe small synthetic workloads on one machine; they are
not universal speed or quality guarantees.

## 7. Scope and limitations

* Parallel evaluation uses an existing pool; no parallel surrogate fitting.
* Constraint models are independent; learned dependence is not modeled.
* No guarantee of global optimality or exact MATLAB `bayesopt` behavior.
* Categorical codes are numeric model features; their declared ordering can
  affect model predictions even though local categorical mutation is discrete.
* Repeated latent draws and quadrature add cost; context factorization and
  finite candidate search can dominate as data or pool size grow.
* Epistemic and aleatoric estimates are model- and approximation-dependent.
  Treat acquisition scores and uncertainty bands as decision aids, not
  guarantees or automatically calibrated probability statements.

## 8. Coupled inequalities and noisy feasibility

Set `NumCoupledConstraints=C` and return `[y,c]` or `[y,c,userData]` from the
objective, where `c` is a real vector with C entries. Inequality j is satisfied
when `c(j)<=0`. `XConstraintFcn` still filters cheap, known domain constraints
*before* evaluation; coupled constraints are learned *after* evaluation.
`InitialConstraintViolations`, when supplied, is an N-by-C matrix; omitted
prior constraint values are unknown. Nonfinite objective/constraint values warn; each model
uses its own finite response labels, so known information is not discarded
merely because another response failed.

Each constraint is fitted with an independent Student-t process. The logical
scalar or C-element `AreCoupledConstraintsDeterministic` selects a near-zero
noise nugget or a fitted nugget per constraint; its default is true. The
conditional Student-t CDF estimates the probability that the **noise-averaged**
constraint is nonpositive:

$$
p_j(x)=T_{\nu_j+n_j}\left(\frac{-\mu_j(x)}{s_j(x)}\right),\qquad
s_j=e_j\sqrt{\frac{\nu_j+n_j-2}{\nu_j+n_j}}.
$$

Here `e_j` is epistemic SD, not the total noisy-observation SD. Zero variance
uses the exact nonpositive limit. Before two finite constraint labels exist,
the optimizer explicitly uses an uninformative 0.5 probability for that
constraint; `predictConstraints` instead reports insufficient data rather
than presenting a fitted prediction. Independence gives joint probability
$p(x)=\prod_j p_j(x)$. This approximation does not account for correlations
between constraints or objective/constraint dependence.

`ObservedFeasibilityTrace` uses observed constraints and recorded errors.
`FeasibilityTrace` and reported minima use model feasibility: each constraint
probability must meet its `CoupledConstraintTolerances` threshold, and the
error probability must be at most 0.01 when an error model exists. An explicit
deprecated `MinConstraintProbability` adds a joint floor.
Before an appropriate feasible incumbent exists, acquisition searches for
feasibility by maximizing p alone. Otherwise EI/PI scores are multiplied by p.
For LCB, scores use the fixed $2e-\mu$ formula before probability weighting.
No-constraint behavior is unchanged.

`ConstraintsTrace` stores the N-by-C observations;
`FeasibilityProbabilityTrace` stores current modeled joint probabilities at
visited points (zero for nonfinite objective observations).
`[m,e,a,p]=predictConstraints(r,x)` returns N-by-C marginal
means, epistemic SDs, noise SDs and probabilities. `acquisitionScores(r,x)`
uses the same constrained calculation as search and acquisition plots.
If no model-feasible observation exists, `MinObjective` is NaN and the best observed
point is an empty table. Objective modeling still uses infeasible observations.
Resume cannot change the constraint count or initial constraint labels.

Example (save as a MATLAB script with its local objective function):

```matlab
r = tabularopt(@designCost, optimizableVariable('x',[0 1]), ...
    'NumCoupledConstraints',1,'AreCoupledConstraintsDeterministic',true);

function [cost,c] = designCost(t)
    cost = (t.x-0.2)^2;
    c = 0.4-t.x;                  % Require x >= 0.4
end
```

## 9. Student-t process and fallback

The fallback follows Section 2.2, equations (4)-(5), of Thomas M. Whitehead's
[Beyond What's Normal](papers/BeyondWhatsNormal.pdf), and the referenced
[tangoed2whiskey/GPy fork](https://github.com/tangoed2whiskey/GPy).
The specific comparison is
[ExactStudentTInference](https://github.com/tangoed2whiskey/GPy/blob/devel/GPy/inference/latent_function_inference/exact_studentt_inference.py).
This is an original MATLAB implementation of those mathematical formulas,
not copied Python source. The paper also discusses bimodal and Heaviside
processes; **those are not implemented**. A Student-t process is not a GP
with an independent Student-t likelihood.

The paper parameterizes a multivariate t with a **scale** matrix Sigma.
GPy's inference and this implementation parameterize it with a covariance K.
For prior degrees of freedom nu>2:

$$
K=\frac{\nu}{\nu-2}\Sigma,\qquad
\beta=r^{T}K^{-1}r.
$$

With an RBF kernel plus a nugget and numerical jitter, conditioning gives

$$
\mu_q=m_q+K_{qc}K_{cc}^{-1}r,\qquad
\mathrm{Cov}(F_q\mid y)=
\frac{\nu+\beta-2}{\nu+n-2}
\left(K_{qq}-K_{qc}K_{cc}^{-1}K_{cq}\right).
$$

The posterior degrees of freedom are nu+n. Its Student-t **scale** is the
conditional covariance multiplied by (nu+n-2)/(nu+n). EI/PI use this scale,
not the SD directly in a standard t CDF/PDF. The noise nugget shares the
Student-t mixing scale; it is not independent t noise.

[+icl/StudentTProcess.m](+icl/StudentTProcess.m) centers/scales labels using
the population SD and maps each input coordinate using the context min/max.
The RBF uses one isotropic length scale. Quasi-Newton `fminunc` maximizes exact
normalized log marginal likelihood through bounded parameter transformations
when the function and an Optimization Toolbox license are available.
Otherwise, including unsuccessful license checkout, fitting uses `fminsearch`:
length scale 0.02-5, covariance amplitude 0.01-100, nu 2.05-200, and noisy
nugget variance 1e-6-10 in normalized units. Deterministic responses fix
the nugget to 1e-8. Numerical diagonal jitter is 1e-8.
The log likelihood is

$$
\ell=
\log\Gamma\left(\frac{\nu+n}{2}\right)-\log\Gamma\left(\frac{\nu}{2}\right)
-\frac{n}{2}\log((\nu-2)\pi)
-\sum_i\log L_{ii}
-\frac{\nu+n}{2}\log\left(1+\frac{\beta}{\nu-2}\right).
$$

Fitting uses one deterministic initial parameter set and up to 500 iterations /
1,500 evaluations. Nonconvergence warns and uses the returned iterate;
factorization and solver errors propagate rather than activating a solver
fallback. This is local likelihood optimization, not a
guarantee of globally fitted hyperparameters. The model is refitted on updated
context during each refresh and reused for visited and candidate predictions.
Only marginal query variances are computed. Integer/category features retain
the domain encoding; the RBF therefore treats categorical codes as ordinal.

Use `'SurrogateModel','student-t'` to run without neural dependencies. The
default remains `'epicl'`. With default `'FallbackModel','student-t'`, missing
model/MEX, bad metadata and neural/posterior inference errors produce
`tabularopt:SurrogateFallback`, preserving the original error identifier and
message in `FallbackReason`. During optimization `ActiveSurrogate` switches
to `student-t` and stays there until relevant model/proposal options change
on resume. Public predictions return the actual backend in their fourth
output; a value-object prediction cannot mutate the original result.
`FallbackModel='none'` propagates the original error. Errors from the
objective, a custom `SurrogateFcn`, or Student-t fitting are never swallowed.
An explicit custom surrogate is reported as `ActiveSurrogate='custom'`.
Benchmarks explicitly disable fallback so a failed EpICL run cannot be
misreported as an EpICL measurement.

## 10. Complete option and result reference

`tabularopt(ObjectiveFcn,variables,Name,Value,...)` and the result constructor
accept the same arguments. `help tabularopt` provides MATLAB-style details.

| Option | Default / semantics |
| --- | --- |
| `MaxObjectiveEvaluations` | 30; total count including initial labels; additional on resume |
| `MaxTime` | Inf; per call, includes inference/callbacks, no interruption of running objective |
| `NumSeedPoints` | 4; at least 2, random selection until this many finite objective observations |
| `InitialX`, `InitialObjective` | Empty; typed initial table and optional N-by-1 labels |
| `InitialConstraintViolations` | Empty; optional N-by-C prior constraint values |
| `InitialErrorValues`, `InitialUserData` | Empty; optional prior error labels and user-data cells |
| `InitialObjectiveEvaluationTimes`, `InitialIterationTimes` | Empty; optional prior timings |
| `ConditionalVariableFcn` | Empty; vectorized conditionalization before constraints and evaluation |
| `IsObjectiveDeterministic` | false; true excludes visited points and fixes Student-t objective nugget |
| `NumCoupledConstraints` | 0; nonnegative integer inequality count |
| `AreCoupledConstraintsDeterministic` | true; logical scalar or C flags |
| `CoupledConstraintTolerances` | 0.01 per constraint; error model tolerance 0.01 |
| `MinConstraintProbability` | Optional deprecated legacy joint floor |
| `XConstraintFcn` | Empty; vectorized N-by-1 logical domain feasibility mask |
| `AcquisitionFunctionName` | `expected-improvement-per-second-plus`; EI, EI-plus, EI-per-second, EI-per-second-plus, PI, LCB |
| `ExplorationRatio` | 0.5; plus Bull retry threshold and custom fallback |
| `NumCandidates` | 128; finite global/local search pool |
| `RefineAcquisition` | false; opt-in incumbent/pool refinement and Student-t polishing |
| `RandomSeed` | 0; isolated proposal stream, objective RNG unchanged |
| `OutputFcn`, `PlotFcn` | Empty; handle or cell, called with `(result,state)` |
| `Verbose` | 1; 0 disables, 1/2 print evaluations |
| `SurrogateModel` | `epicl`, `kumo-epi` (small only); or `student-t` |
| `FallbackModel` | `student-t`; or `none` |
| `ModelSize`, `Latent` | `large`, false; select an EpICL variant; Kumo-Epi is small and non-latent |
| `ModelFile` | Empty; explicit ONNX path overrides selectors, requires companion JSON |
| `ExecutionEnvironment` | `auto`; or `cpu` / strict neural `gpu` |
| `SurrogateFcn` | Empty; explicit `[m,e,a]=f(Xcontext,Ycontext,Xquery)` overrides objective backend |
| `UseParallel` | false; true uses an existing pool or falls back to serial |
| `ParallelMethod` | `clipped-model-prediction`; four supported in-flight imputations |
| `MinWorkerUtilization` | Empty; pool default `floor(0.8*pool.NumWorkers)` |

Unknown names and unsupported options fail. Objective exceptions propagate;
nonfinite values warn and are recorded with `ErrorTrace=+1`; successful finite
responses have -1. Variable-output functions are requested for two outputs
when coupled constraints are configured, otherwise one. User data is arbitrary
and recorded in `UserDataTrace`.

Read-only properties include the original problem and options, `XTrace`,
`ObjectiveTrace`, `ConstraintsTrace`, `UserDataTrace`, objective/iteration/
elapsed timing traces, observed and estimated feasible minima, minimum indices,
`NextPoint`, `StopReason`, `ActiveSurrogate` and `FallbackReason`. Omitted
precomputed timings and error labels are NaN; an unknown error label is not a
recorded failure. Missing iteration times are backfilled from objective times.
No eligible observations give NaN for the reported minimum; no estimated
eligible point gives NaN estimated minimum. Estimated minimum traces use the
then-current model over visited points, not the whole domain.

`bestPoint` defaults to `min-visited-upper-confidence-interval`, using the
one-sided normal quantile with `Alpha=0.01`. Alternatives include
`min-observed`, `min-visited-mean`, `min-mean` and
`min-upper-confidence-interval`; the last two search a refined candidate
pool and do not claim a global model optimum. `predictObjective`,
`predictConstraints`, `predictObjectiveEvaluationTime`, `acquisitionScores`,
`resume` and the plot methods complete the main interface.
`resume` clones proposal RNG state and evaluates the saved `NextPoint`
unless relevant proposal/model options change. Initial data and seed cannot
be replaced through resume.

## 11. Diagnostic plots

Plotting is opt-in (`PlotFcn=[]`), never evaluates the objective or draws
from the proposal RNG, but model plots incur inference overhead.

```matlab
r = tabularopt(@(t) (t.x-0.3)^2, optimizableVariable('x',[-2 2]), ...
    'PlotFcn', {@plotMinObjective,@plotObjectiveModel, ...
                @plotAcquisitionFunction,@plotElapsedTime, ...
                @plotObjectiveEvaluationTime});
plot(r);
plot(r,'PlotFcn',{@plotObjectiveModel,@plotElapsedTime});
plotAcquisitionFunction(r,'iteration',gca);
```

* `plotMinObjective`: observed and estimated feasible visited minima.
* `plotObjectiveModel`: one-variable mean/epistemic/measurement bands or a
  two-variable mean contour; higher dimensions use a first-two-variable slice.
* `plotAcquisitionFunction`: constrained search scores with the proposed
  point marked. Seed proposals need not maximize the curve.
* `plotElapsedTime`: cumulative wall and objective-only time.
* `plotObjectiveEvaluationTime`: duration per recorded evaluation.

Log domains use log axes; category axes show declared labels. Known
domain-infeasible grid points are masked. Before two finite objective labels,
plots explain that no posterior is available. Figures are reused per result
and kind across resume; closed figures are recreated. With no observed feasible
incumbent, model slices anchor at a finite visited point. Uncertainty bands
are normal moment approximations, not exact EpICL or Student-t quantiles.

## 12. Native contract, GPU evidence and modular layout

The frozen Kumo trunk plus trained EpICL head exports dynamic context, query
and feature dimensions. RMS normalization, transpose and missing-cell mean
are decomposed into standard ONNX operators without changing weights.
Float32 inputs are `x_context[n,f]`, `y_context[n]`, `x_query[q,f]`; latent
graphs additionally take `latent_draw[16]`. Output is `head[q+n,130]`,
queries then context copies. MEX labels are MATLAB n-by-1 and are reshaped
to the ONNX vector. Float32 channel round trips are preserved in MATLAB
conditioning to match upstream parity fixtures.

The bridge explicitly loads `epicl_onnxruntime.dll` and CUDA dependencies
from private `runtime`, avoiding MATLAB's bundled older ONNX Runtime.
It caches CPU/CUDA sessions and releases resources on MEX clear. No MATLAB
installation files or global DLL search paths are modified. The sixth MEX
input enables CUDA profiling for verification only; the seventh supplies a
latent draw. `build_mex` records deployment in `runtime/device-support.json`.
Identical DLLs are not overwritten when Windows holds them loaded; changed
locked libraries require restarting the owning MATLAB session.

[tools/verify_gpu.m](tools/verify_gpu.m) checks real operator execution rather
than hardware registration. It is a diagnostic tool, not part of optimization.
Recorded RTX 4050 Laptop GPU (6 GB, compute capability 8.9) verification
executed 177 CUDA MatMul nodes and 2,548 CUDA node events, with a maximum head
CPU/GPU difference of 1.72e-5. Means and both uncertainty components pass
parity tests. The tiny 4-context/5-query fixture had recorded warm neural
times of about 19.5 ms CPU versus 30.9 ms GPU; timings depend on workload/load
and do not establish a GPU speed advantage. Some shape/control nodes and all
MATLAB conditioning remain on CPU. Save a fresh report from the project folder:

```matlab
addpath('tools');
writelines(jsonencode(verify_gpu),'gpu_verification.json');
```

On Windows, CUDA DLLs already loaded by MATLAB GPU initialization can conflict
with the private runtime. If DLL loading fails, use a fresh MATLAB session and
run this tool before `gpuDevice`/`gpuDeviceCount`. Verification and its GPU test
passed with the private runtime initialized first.

Modules divide the state lifecycle from reusable concerns:

* [+icl/Domain.m](+icl/Domain.m): table validation and coordinate mappings.
* [+icl/prepareWarp.m](+icl/prepareWarp.m) and
  [+icl/warpPrepared.m](+icl/warpPrepared.m): spline preparation and evaluation;
  posterior quadrature prepares knots once per query group for all 32 scale
  nodes. The public `icl.warp` interface, quadrature rule and query-group
  jitter are unchanged. No native posterior or approximate scoring is used.
* [+icl/sampleCandidates.m](+icl/sampleCandidates.m): finite search pools.
* [+icl/options.m](+icl/options.m): API validation.
* [+icl/acquisition.m](+icl/acquisition.m): EI/PI/LCB and plus scores.
* [+icl/predict.m](+icl/predict.m), [+icl/posterior.m](+icl/posterior.m),
  [+icl/warp.m](+icl/warp.m): neural execution and probabilistic conditioning.
* [+icl/StudentTProcess.m](+icl/StudentTProcess.m),
  [+icl/constraintProbability.m](+icl/constraintProbability.m): fallback
  regression and constraint probability.
* [+icl/plotResult.m](+icl/plotResult.m): diagnostic rendering.
* [native/Runtime.hpp](native/Runtime.hpp): runtime/provider lifecycle.
* [+icl/withInstalledBayesopt.m](+icl/withInstalledBayesopt.m): baseline
  resolution, checking installed-toolbox ownership and restoring path/folder.

This is not a complete drop-in replacement or a subclass of MathWorks'
optimizer. Learned constraint correlations, GP-specific options, automatic
save callbacks and additional built-in bayesopt callbacks are not implemented.
The optimizer does not copy MathWorks implementation source.

## 13. Validation

`run_tests` enforces at least 90% production MATLAB statement coverage,
excluding tests, teaching scripts and the runner itself. It writes
`coverage/coverage.xml` and `coverage/html/index.html`. Coverage is computed
from MATLAB's `coverageSummary` statement counts, not inferred from XML line
coverage. It does not imply branch coverage, C++ coverage or absence of bugs.

```matlab
results = run_tests;
```

Integration tests compile the bridge and compare all five real models'
neural heads and posterior moments with upstream Python fixtures. CUDA
execution/parity and explicit CPU runtime fallback are checked separately;
CUDA paths are not exercised in CPU-only coverage. The common sequential
contract includes numeric/integer/log/categorical domains, initial data,
acquisition names, callbacks, predictions, timings, domain constraints and
additional-budget resume. Coupled tests check noisy repeated measurements,
feasible-only minima, independent probabilities, no-feasible-incumbent search,
constrained plots and input validation. Student-t tests reconstruct the paper's
conditional scale/covariance and normalized density independently and exercise
explicit mode, missing-model fallback, corrupt-model fallback and disabled
fallback. The native build and GPU fallback tests use test-owned build/runtime
copies, avoiding replacement of shared project libraries.

The latest full run passed 53 default tests with 93.07% statement coverage
(1,827/1,963 statements), including the isolated native build test. A separate
real-pool integration test also passed.

An earlier CUDA-capable validation passed **42 tests** with **98.89% statement
coverage (1,153/1,166 statements)**, including the Hartmann-6 comparison,
spline reuse, seed-phase behavior, CUDA library discovery and optional `fminunc` routing.
All seven development-only example compatibility tests also passed.
The changed MATLAB files also passed
Code Analyzer. These checks ran against a source-identical isolated copy;
they do not imply full MATLAB bayesopt API or algorithm parity.
Separate standalone validation also ran constrained Student-t optimization
and warned missing-MEX fallback in a copy with no neural models or MEX.
The release installer separately compiled and smoke-tested all four models on
CPU using only ONNX/JSON assets, with no Python environment or parity fixtures.
The supplied-CUDA installer passed strict GPU smoke checks and its then-current
suite. Release archive import and preflight fixture tests also passed.
The optional `fminunc` change passed seven focused Student-t and
constraint tests, including solver selection, unavailable/checkout-denied
license fallback and solver-error propagation. Real quasi-Newton execution was
also verified on a licensed Optimization Toolbox installation.
Automatic installation was separately verified with CUDA and cuDNN in distinct
installation roots and no predeployed private runtime: all four GPU model
smoke checks and the full suite passed. An inert invalid-DLL fixture caused a
real GPU loading failure; setup warned, rebuilt in a fresh MATLAB process,
passed all four CPU smoke checks and persisted a CPU runtime manifest.
Installer fixture tests also verify CPU-only bypass, strict GPU override
failure and that developer test failures remain errors rather than fallback.

An exact before/after check with fixed real small/large neural heads (30 context
rows, 128 queries, four features) preserved all posterior moments, quadrature
nodes and weights bit-for-bit. Fixed-seed deterministic/noisy EpICL and Student-t
runs also preserved objective/proposal and estimated-minimum traces. Five warm
CPU posterior timings had medians of 0.440 to 0.405 seconds (small) and 0.443 to
0.431 seconds (large). These modest local savings are not end-to-end or GPU
speedup claims; workload and machine load affect timings. Profiling confirmed
no internal acquisition scoring for built-in seed-phase proposals.

## 14. Python-free release installation

For a GitHub source clone or MATLAB File Exchange download, extract the project
into a writable folder and preserve its subfolders. Obtain the **pre-exported
ONNX models and companion JSON metadata from the GitHub release**; end users
do not export models, install Python/uv or retrieve PyTorch weights. No GitHub
repository/release URL is configured in this source tree yet, so setup accepts
locally downloaded assets rather than guessing an online release location.

| Requirement | Purpose |
| --- | --- |
| MATLAB R2025b, Windows x64 | Validated platform |
| Statistics and Machine Learning Toolbox | Variables, Student-t functions, benchmark |
| Visual C++ 2022 MEX compiler | Compile the bridge; select with `mex -setup C++` |
| ONNX Runtime 1.32.0 CPU and GPU NuGet SDKs | Downloaded as needed by `build_mex` into versioned project folders |
| PowerShell and internet access | GPU detection and automatic SDK download |
| CUDA 13-capable NVIDIA GPU and compatible driver | Optional GPU inference; runtime libraries can be downloaded |
| MATLAB Test and upstream parity fixtures | Full developer coverage suite only |

### Release model layout

All five model pairs must be in `models`:

```text
models/
  epicl-small.onnx       epicl-small.json
  epicl-large.onnx       epicl-large.json
  epicl-lat-small.onnx   epicl-lat-small.json
  epicl-lat-large.onnx   epicl-lat-large.json
  kumo-epi-small.onnx kumo-epi-small.json
```

Download the individual `.onnx` and `.json` release assets and place all ten
files directly in the project's `models` folder, preserving the names shown.
Keep the same-basename JSON with each ONNX file: it supplies kernel/warp
configuration and, for latent variants, the fixed draws. A model alone is not
a complete installation. The runtime/MEX/CUDA libraries are **not** included
in the model assets.

### Direct MEX build from MATLAB

Open MATLAB with the project folder as the current folder and run:

```matlab
build_mex
```

The build downloads and extracts the pinned CPU SDK to `onnxruntime-1.32.0`
and, when Windows reports an NVIDIA GPU, the GPU SDK to
`onnxruntime-gpu-1.32.0`.
Complete SDKs are reused. An incomplete or different-version existing folder
causes an error rather than being overwritten. If CUDA 13/cuDNN 9 libraries
are incomplete, it downloads NVIDIA's CUDA 13.5.1 and cuDNN 9.29.0
redistributables, verifies their SHA-256 hashes, and extracts the required
DLLs and licenses into `cuda-runtime-13.5.1`. This may download several GB.
Download or integrity failures are errors; no driver is installed or updated.
The GPU and its NVIDIA driver must support CUDA 13.5. A nonstandard local DLL
folder can be supplied with `build_mex([],'C:\CUDA-DLLs')`.
ONNX Runtime 1.27 and later use CUDA 13 by default; CUDA 12 DLLs cannot be
substituted for the CUDA 13 libraries used here.
The model assets in `models` are needed for inference, not compilation.
The direct build does not perform GPU inference smoke checks; the optional
PowerShell setup below does.

### Automated setup (optional)

Run from PowerShell in the project folder:

```powershell
.\tools\setup.ps1
# With MATLAB outside PATH:
.\tools\setup.ps1 -Matlab 'C:\Program Files\MATLAB\R2025b\bin\matlab.exe'
```

[tools/setup.ps1](tools/setup.ps1) validates that all ONNX/JSON pairs are
present, reuses the same project-root ONNX Runtime 1.32.0 SDK folders as
`build_mex` (or downloads missing SDKs from Microsoft's NuGet packages),
builds the native bridge and runs real inference smoke checks for all five
models. It does not invoke Python, use `.venv`, export weights or install CUDA.
[+icl/findCUDA.m](+icl/findCUDA.m) first searches private downloaded and deployed
libraries, then `CUDA_PATH`, `CUDA_PATH_V13_*`, `CUDNN_PATH` and standard NVIDIA CUDA v13.*
and cuDNN v9.* installations under Program Files. CUDA and cuDNN can reside in
separate folders; supported layouts include the root, `bin`, `bin/x64` and `bin/13.*`.
MATLAB-bundled CUDA libraries and Python package folders are not searched.
Discovery checks required nonempty DLL filenames; real loading and strict GPU
inference validate compatibility and the NVIDIA driver, without initializing
MATLAB's GPU subsystem.

When all libraries are found, setup obtains the GPU SDK, builds the bridge and
requires actual GPU inference for all five models. Automatic discovery, GPU
SDK, build or smoke-inference failure produces an explicit warning and CPU
installation. After failed GPU inference, CPU rebuilding runs in a **fresh
MATLAB process** so the loaded GPU runtime cannot lock the DLL being replaced.
Missing compilers, CPU installation failures and developer test failures still
raise errors. Full test failures never trigger a CPU success-shaped fallback.

`-CPUOnly` skips GPU discovery and the GPU SDK entirely:

```powershell
.\tools\setup.ps1 -CPUOnly
```

Completed installation needs no internet for inference. Keep `models`,
`runtime` and the compiled `epicl_mex.mexw64` beside the MATLAB source.

### Explicit GPU installation and manual discovery

For an unusual layout, place the required CUDA 13/cuDNN 9 DLLs together in a
folder and pass it to setup. This is a **strict GPU request**: failure raises an
error rather than falling back to CPU.

```powershell
.\tools\setup.ps1 -CUDALibraryPath 'C:\CUDA-DLLs'
```

The required files are `nvJitLink_130_0.dll`, `cudart64_13.dll`,
`cublasLt64_13.dll`, `cublas64_13.dll`, `cufft64_12.dll`, `cudnn64_9.dll`,
`cudnn_ops64_9.dll`, `cudnn_graph64_9.dll`,
`cudnn_engines_precompiled64_9.dll`, `cudnn_heuristic64_9.dll`,
`cudnn_engines_runtime_compiled64_9.dll`, `cudnn_adv64_9.dll`,
`cudnn_cnn64_9.dll`, `cudnn_engines_tensor_ir64_9.dll` and `cudnn_ext64_9.dll`.
Obtain compatible libraries from NVIDIA and follow its
licensing/redistribution terms. Setup copies the required DLLs to the private
runtime, downloads the GPU ONNX Runtime SDK, and requires actual GPU smoke
checks to succeed; it does not report an automatic CPU fallback as GPU success.
The large models and GPU libraries require several GB of storage.

Manual builds accept `build_mex(sdkFolder,cudaDLLFolder)`. For a GPU SDK,
omitting the CUDA folder uses the same automatic discovery:

```matlab
[files,missing] = icl.findCUDA;
% MISSING must be empty before deployment; FILES lists each DLL source.
build_mex(fullfile(pwd,'onnxruntime-gpu-1.32.0'));
```

Explicit-SDK `build_mex` errors on missing libraries and does not implement
installer CPU fallback or GPU smoke tests. No Python package layout is consulted.
No MATLAB installation files or global DLL search paths
are changed. Close other MATLAB sessions using the bridge before replacing
loaded MEX/runtime files.

### Developer export and full tests (not user installation)

[tools/export_models.ps1](tools/export_models.ps1) is a separate maintainer/CI
tool. It uses uv/Python 3.12 and the pinned upstream packages to export all five
models and generate Python parity MAT fixtures. Python is required only for
this export/verification step:

```powershell
.\tools\export_models.ps1
.\tools\setup.ps1 -CPUOnly -RunTests
```

`-RunTests` requires `parity.mat` and one `*-parity.mat` per model. These
fixtures are not required for normal release installation, which runs smoke
checks instead. The GitHub Actions workflow deliberately separates developer
export from the Python-free installer.

Run `.\tests\TestSetup.ps1` from PowerShell to test release archive import,
invalid/incomplete releases, option conflicts and missing parity fixtures
without MATLAB, downloads or Python. These isolated fixture tests use a MATLAB
command stub; real inference is verified by the installer's separate smoke
checks.

To re-export one variant after preparing the developer environment:

```powershell
.\.venv\Scripts\python.exe .\tools\export_epicl.py --output models --size large --latent
```

Use `--size small` for S and omit `--latent` for a non-latent model.

### Recreate README illustrations

```matlab
addpath('tools');
report = export_readme_figures;
```

[tools/export_readme_figures.m](tools/export_readme_figures.m) reruns the
teaching scripts, the ten-seed radar benchmark (24 evaluations) and ten-seed
Hartmann-6 benchmark (60 evaluations), and writes four PNGs, raw per-run and
per-evaluation benchmark CSVs, paired comparisons and JSON summaries under
[docs/assets](docs/assets). It preserves the MATLAB path, RNG, default figure
visibility and existing figures. New wall times will differ from saved results.

## 15. Publishing on GitHub and MATLAB File Exchange

Source, tests, setup scripts and documentation are versioned. Local Python
dependencies, downloaded weights, deployed runtimes, MEX binaries, coverage
reports and benchmark/GPU output files are excluded by `.gitignore`.
Install release models/runtime and build the MEX with `.\tools\setup.ps1`;
developer parity fixtures are generated separately.
`.gitattributes` normalizes source text and identifies binary model/data files.
The README illustrations and result snapshots are included in the source
distribution and do not require model downloads to view. Keep `docs/assets`
in any File Exchange archive so the relative image links remain available.
Choose a project license before publishing; no license or remote URL is
assumed. Check upstream dependency and model redistribution terms separately.

The [GitHub Actions workflow](.github/workflows/matlab-tests.yml) runs on
Windows with MATLAB R2025b and the CPU-only ONNX Runtime. Its separate developer
export step generates models/parity fixtures before installation and testing;
Python is used for that CI export only, not end-user installation.
It builds the MEX, runs all tests and enforces 90% MATLAB statement coverage.
Coverage reports are uploaded as workflow artifacts, including on failure.
GPU execution is verified separately on a CUDA-capable machine with
[tools/verify_gpu.m](tools/verify_gpu.m); GitHub-hosted Windows runners do not
provide a CUDA GPU.
The hosted MATLAB setup supports public projects; private repositories require
appropriate MathWorks licensing (see the
[setup action documentation](https://github.com/matlab-actions/setup-matlab)).
