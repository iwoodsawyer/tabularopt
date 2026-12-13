# Bayesian Optimization using Epistemic Tabular Foundation Model

### Sequential optimization in MATLAB, powered by pretrained EpICL.

A MATLAB optimizer **`tabularopt`** with a familiar **`bayesopt`-style interface**, powered by real pretrained [EpICL](https://github.com/ElSacho/EpICL) surrogates.
Turn measured settings and outcomes into informed proposals for the next
experiment. Tune models, explore noisy responses and search challenging
multidimensional landscapes-with predictions, uncertainty and an auditable history.

![The tabularopt optimization loop: measurements, EpICL predictions, next settings and evaluation](docs/assets/optimization-loop.svg)

**[Quick start](#quick-start)** |
**[See results](#examples-and-results)** |
**[API reference](#supported-interface)** |
**[Implementation and mathematics](IMPLEMENTATION.md)** |
**[Installation](#installation)**

| MATLAB-native workflow | Pretrained surrogates | Transparent results |
| --- | --- | --- |
| `optimizableVariable`, objective tables, callbacks and resume | Pretrained EpICL through ONNX and a C++ MEX | Observation traces, predictions and five diagnostic plots |
| Real, integer, log-scaled and categorical settings; noisy constraints | Automatic GPU setup with warned CPU fallback; MATLAB Student-t alternative | Separate response uncertainty and measurement noise |

**Validated:** MATLAB R2025b on Windows x64; MATLAB integration tests; CUDA execution
verified on an NVIDIA RTX 4050 Laptop GPU. **Scope:** core sequential
optimization, not a complete drop-in replacement for `bayesopt`.

## Quick start

[Install the model and MEX](#installation) once, then run this in MATLAB:

```matlab
v = optimizableVariable('x', [-2 2]);
r = tabularopt(@(t) (t.x-0.3)^2, v, ...
    'MaxObjectiveEvaluations', 15, 'IsObjectiveDeterministic', true, ...
    'PlotFcn', @plotMinObjective);
r.XAtMinObjective
[mu, epistemicSD, noiseSD] = predictObjective(r, r.XTrace);
r2 = resume(r, 'MaxObjectiveEvaluations', 10); % 10 more, up to 25 total
```

The objective receives a **one-row table**: `t.x` is the proposed setting.
The returned [InContextLearningOptimization](InContextLearningOptimization.m)
object stores the measured settings, costs, predictions and timing traces.
Here the known best setting is `x = 0.3`; a short search need not find it exactly.

EpICL L is the default. Use `'ModelSize','small'` for the lighter EpICL S;
`'Latent',true` selects either latent variant at greater computational cost.
To use Kumo's small-regressor quantile marginals with EpICL's dependence and
uncertainty split, select `'SurrogateModel','kumo-epi'`.
For a MATLAB-only surrogate without neural models or MEX, use
`'SurrogateModel','student-t'`. See the
[model and algorithm details](IMPLEMENTATION.md) for assumptions and limitations.

## Examples and results

The figures and tables below come from **real MATLAB runs**. Teaching scripts
explain the objectives, units and interpretation at undergraduate level.
The comparison benchmarks use EpICL S/L, Kumo-Epi small, Student-t,
installed `bayesopt` and random search.

```matlab
demo_tabularopt       % One noisy setting: search, predictions and uncertainty
examples_tabularopt   % Solar battery sizing/reserve, then radar classifier tuning
example_hartmann6     % Six-dimensional landscape: 10 seeds, 60 evaluations each
example_olympus       % Eight Olympus analytical functions; long-running
```

The Olympus example compares `branin`, `rastrigin`, `rosenbrock`, `ackley`,
`levy`, `zakharov`, `styblinski-tang`, and `schwefel` with paired seeds.
Their default dimension is 2; for higher-dimensional functions, change the
example's `settings.Dimension` and remove Branin from its problem list.
It is a new comparison, not a reproduction of the Olympus paper's results.
It saves tables and figures after each problem in a timestamped
`docs/assets/olympus-*` directory. Figure quality axes show the gap to the
known minimum on a logarithmic scale. Gaps and lower standard-deviation
whiskers below the positive floor shown in each plot are clipped to that floor.
The Olympus and Hartmann objectives are local functions in their examples.
Standalone synthetic calls to `benchmark_tabularopt` require an `ObjectiveFcn`
handle that accepts a numeric row and returns a scalar.

### 1. Learn what the model does not know

**Question:** Where should you measure next when an experiment is noisy?
Use just **12 measurements** to explore a response curve.

![Noisy experiment: best response trace and predictions with two kinds of uncertainty](docs/assets/uncertainty-demo.png)

The blue bands describe uncertainty about the underlying response
(*epistemic uncertainty*). The wider red bands also include measurement noise.
More data can reduce uncertainty about the curve; it cannot remove the
experiment's intrinsic noise. The dashed true curve is available only because
this is a simulation. Bands are normal-moment approximations, not exact
EpICL probability intervals.

Run [demo_tabularopt.m](demo_tabularopt.m).

### 2. Find a deep valley in six dimensions

**Question:** Can informed proposals find better settings than random guesses?
The standard **Hartmann-6** function has six inputs in `[0,1]`, several local
minima and a known global minimum near **-3.322368**. Each method receives eight
shared initial measurements and **60 evaluations total**, over **10 paired seeds**.
All `tabularopt` methods use 64 acquisition candidates per iteration;
EpICL and Kumo-Epi ran on GPU.

![Hartmann-6 benchmark: final objective, search time and convergence over 60 evaluations](docs/assets/hartmann6-benchmark-20261210.png)

| Method | Best objective: mean ± SD | Mean wall-clock search time | Wins / ties / losses vs `bayesopt` |
| --- | ---: | ---: | ---: |
| `tabularopt` (EpICL L) / GPU | -3.2759 ± 0.0800 | 24.38 s | 8 / 0 / 2 |
| `tabularopt` (EpICL S) / GPU | -3.2159 ± 0.1229 | 18.95 s | 5 / 0 / 5 |
| `tabularopt` (Kumo-Epi small) / GPU | -3.2675 ± 0.0461 | 13.68 s | 8 / 0 / 2 |
| `tabularopt` (Student-t) / CPU | -3.2346 ± 0.1109 | 1.39 s | 6 / 0 / 4 |
| `bayesopt` / CPU | -3.2273 ± 0.0571 | 6.54 s | baseline |
| Random search / CPU | -1.8388 ± 0.5179 | 0.005 s | 0 / 0 / 10 |

**Interpretation:** EpICL L and Kumo-Epi small achieved the lowest mean
objectives and each won eight paired runs against `bayesopt`. Student-t was
slightly better than `bayesopt` on mean objective and won six paired runs,
while taking about 1.39 s on CPU. The objective itself is cheap, so these
timings mainly measure search overhead—not acceleration of expensive
experiments or proof of a global optimum.

Run [example_hartmann6.m](example_hartmann6.m) for the example. To include
Student-t, add `'IncludeStudentT',true` to its benchmark call.

Inspect the [per-seed measurements](docs/assets/hartmann6-results-20261210.csv),
[convergence histories](docs/assets/hartmann6-history-20261210.csv) and
[paired comparisons](docs/assets/hartmann6-paired-20261210.csv).

### 3. Store sunshine for an expensive evening

**Question:** How big should a home battery be, and how much energy should it
save for peak-price hours? The optimizer tries **24 designs**, balancing the
electricity bill against battery capacity cost, efficiency losses and wear.

![Solar-home example: demand and solar, stored energy, grid imports and daily cost breakdown](docs/assets/solar-battery.png)

| Result in this synthetic sunny-day simulation | Measured value |
| --- | ---: |
| Battery capacity found | 8.91 kWh |
| Energy reserve before 17:00 | 68.1% |
| Daily cost: solar without a battery | $4.35 |
| Daily cost: solar with the selected battery | $1.78 |
| Daily saving, including capacity and wear costs | **$2.58** |

**How to read it:** the battery stores midday solar, then reduces grid purchases
when electricity costs $0.50/kWh. The cost panel includes ownership and wear,
not just a lower electricity bill. Both designs start with an empty battery.
The tariffs, demand, solar and ownership costs are explicitly synthetic;
this is a teaching simulation, **not an investment forecast or a proven optimum**.

Run [examples_tabularopt.m](examples_tabularopt.m) and open section 1.

### 4. Tune a classifier without a large grid search

**Question:** Can a small search budget find good SVM settings for radar-return
classification? This example uses MATLAB's real **ionosphere dataset** and
fixed five-fold cross-validation. Each method gets the same four initial
measurements and **24 evaluations total**, repeated over **10 paired search
seeds**. All `tabularopt` methods use 16 acquisition candidates per iteration.
`auto` selected the GPU for EpICL and Kumo-Epi; Student-t, `bayesopt` and
random search ran on the CPU.

![Radar benchmark: validation error, search time and progress versus evaluation count](docs/assets/radar-benchmark-20261210.png)

| Method | Best validation error: mean ± SD | Mean wall-clock search time | Wins / ties / losses vs `bayesopt` |
| --- | ---: | ---: | ---: |
| `tabularopt` (EpICL L) / GPU | 4.33% ± 0.29 pp | 8.01 s | 4 / 4 / 2 |
| `tabularopt` (EpICL S) / GPU | 4.50% ± 0.40 pp | 5.74 s | 4 / 4 / 2 |
| `tabularopt` (Kumo-Epi small) / GPU | 4.73% ± 0.73 pp | 4.47 s | 4 / 2 / 4 |
| `tabularopt` (Student-t) / CPU | 4.64% ± 0.70 pp | 0.96 s | 4 / 3 / 3 |
| `bayesopt` / CPU | 4.62% ± 0.52 pp | 1.84 s | baseline |
| Random search / CPU | 5.73% ± 1.19 pp | 0.69 s | 2 / 0 / 8 |

The EpICL and Kumo-Epi timings use GPU neural inference, while SVM evaluations and MATLAB
optimizer calculations run on the CPU. Times cover the complete search,
including objective evaluations, not GPU inference alone.

**Interpretation:** EpICL L achieved the lowest mean validation error here.
Student-t (4.64%) and Kumo-Epi small (4.73%) were close to `bayesopt`
(4.62%), with Kumo-Epi splitting its paired non-ties 4–4 against `bayesopt`.
Random search beat `bayesopt` in two paired runs, but had a higher mean error.
One dataset and one fixed fold split do **not** establish universal
superiority; cross-validation is a tuning score, not unbiased test accuracy.

Download the [per-seed measurements](docs/assets/benchmark-results-20261210.csv),
[per-evaluation histories](docs/assets/benchmark-history-20261210.csv), or
[paired comparisons](docs/assets/benchmark-paired-20261210.csv). Reproduce with:

```matlab
[runs,means,paired,history] = benchmark_tabularopt('Seeds',1:10,'Budget',24, ...
    'Devices',{'auto'},'NumCandidates',16,'IncludeStudentT',true);
```

`benchmark_tabularopt` includes Kumo-Epi small by default; select it alone
with `'Variants',{'kumo-small'}`.

### Reading the comparisons

Lower objective/error is better. SD is the sample standard deviation across
ten seeds, not a confidence interval; radar SD uses percentage points (pp).
Wins/ties/losses compare final scores for the **same seed**, with a `1e-12`
tie tolerance. The Hartmann-6 figure shows mean gaps to the known minimum on logarithmic
quality axes; gaps and lower standard-deviation whiskers below the labeled
floor are clipped. Other curves show mean best-so-far scores.

Times measure the complete timed search, including objective evaluations and
MATLAB optimizer calculations. GPU labels refer to **neural inference**;
the remaining work runs on CPU. Shared initial evaluation costs and warm-up
are excluded; random proposal generation is outside its timer. Equal
evaluation budgets do not imply equal acquisition-search effort or a
GPU-versus-CPU speedup for `tabularopt`.

Both comparisons were rerun on December 10, 2026 with serial objective
evaluations on MATLAB R2025b, Intel Core i9-13900H, NVIDIA RTX 4050 Laptop
GPU, ONNX Runtime 1.32.0 and CUDA 13.5.1. Acquisition refinement was off
(the default). These results do not measure parallel-evaluation speedup.
Timing varies with hardware, load and cache state. See
[benchmark methodology](IMPLEMENTATION.md#5-runtime-boundary-and-reproducibility)
for reproducible settings and limitations.

## Installation

Installation uses pre-exported ONNX models and JSON metadata from GitHub
release assets, **not Python**. Download the five `.onnx` models and their
matching `.json` files, and place all ten files in the project's `models\`
folder. To compile the MEX bridge, open MATLAB with the project folder as the
current folder, then run:

```matlab
build_mex
```

Requires MATLAB R2025b on Windows x64, Statistics and Machine Learning Toolbox
and a supported Visual C++ compiler. The build downloads ONNX Runtime 1.32.0
into versioned project folders. On an NVIDIA GPU, it uses locally available
CUDA 13/cuDNN 9 libraries or downloads CUDA 13.5.1 and cuDNN 9.29.0 into
`cuda-runtime-13.5.1\`. GPU inference also requires a compatible NVIDIA driver
and GPU; the download does not install a driver. See the
[installation guide](IMPLEMENTATION.md#14-python-free-release-installation)
for SDK prerequisites and GPU setup details.

## Supported interface

`tabularopt(ObjectiveFcn, optimizableVariables, Name, Value, ...)` returns
[InContextLearningOptimization](InContextLearningOptimization.m), a value class.
It supports real/integer/log/categorical domains, initial observations,
deterministic domain constraints, **noisy coupled inequalities**, callbacks,
prediction, five diagnostic plots, additional-budget resume, and optional
parallel objective evaluation through an existing MATLAB pool.

Acquisition uses the existing EpICL or Student-t posterior, noise-aware PI,
fixed-epistemic-SD LCB, and position-dependent log-time predictions. Local
pool refinement is opt-in via `RefineAcquisition`; small paired constrained
and conditional trials did not justify its extra cost. Refinement, Bull
amplitude inflation for Student-t and EpICL, and the epistemic-score `plus`
penalty for Kumo-Epi and custom surrogates are documented in
[IMPLEMENTATION.md](IMPLEMENTATION.md).

See [IMPLEMENTATION.md](IMPLEMENTATION.md) for all options and outputs,
constraint examples, the paper's referenced GPy implementation, numerical
approximations, compatibility limits, diagnostic plots and GPU/native details.
MATLAB-style function help is available with `help tabularopt`.

## References

1. Braun, S., Jordan, M. I., Bach, F., and Holzmuller, D. (2026).
   **[EpICL: Epistemic Tabular Foundation Models for Full Bayesian Inference](https://arxiv.org/abs/2612.04473)**.
   Pretrained surrogate and uncertainty decomposition.
   [Source code](https://github.com/ElSacho/EpICL) ·
   [Model weights](https://huggingface.co/PotoSacho/epicl).
2. Whitehead, T. M.
   **Beyond What's Normal: Bimodal and Heaviside Alternatives to Gaussian Process Regression**.
   Section 2.2 describes the Student-t process used by the fallback.
   [Referenced GPy fork](https://github.com/tangoed2whiskey/GPy) ·
   [Exact Student-t inference](https://github.com/tangoed2whiskey/GPy/blob/devel/GPy/inference/latent_function_inference/exact_studentt_inference.py).
3. Shah, A., Wilson, A., and Ghahramani, Z. (2014).
   **[Student-t Processes as Alternatives to Gaussian Processes](https://proceedings.mlr.press/v33/shah14.html)**.
   *AISTATS*, PMLR 33, 877-885. Foundational Student-t process regression,
   predictive covariance and Bayesian optimization.
4. MathWorks. **[bayesopt documentation](https://www.mathworks.com/help/stats/bayesopt.html)**.
   Reference interface and benchmark baseline; this project does not copy
   the MathWorks implementation.
5. Microsoft. **[ONNX Runtime documentation](https://onnxruntime.ai/docs/)**.
   CPU/CUDA execution of the exported neural models.
6. Simon Fraser University, Virtual Library of Simulation Experiments.
   **[Hartmann 6-Dimensional Function](https://www.sfu.ca/~ssurjano/hart6.html)**.
   Standard benchmark definition and reference minimum.
7. NVIDIA. **[Kumo Tabular](https://huggingface.co/nvidia/Kumo-Tabular)**.
   The [ONNX-Community small regressor](https://huggingface.co/onnx-community/kumo-tabular-small-regressor-ONNX)
   used here is converted from NVIDIA's released small regressor. Its weights
   are licensed under
   [OpenMDW-1.1](https://huggingface.co/onnx-community/kumo-tabular-small-regressor-ONNX/blob/main/LICENSE).

## Third-party components

EpICL upstream is BSD-3-Clause with Apache-2.0 components; its dependencies and
weights retain their upstream licenses/notices. Kumo weights are under
OpenMDW-1.1; see the [Kumo model license](https://huggingface.co/onnx-community/kumo-tabular-small-regressor-ONNX/blob/main/LICENSE).
ONNX Runtime is MIT licensed.
Dependencies stay in `.venv`, `.dependencies`, the versioned ONNX Runtime and
CUDA runtime folders, and the model cache; no licensed
MathWorks source is copied into the new implementation. Review upstream
licenses and model terms before redistribution.

