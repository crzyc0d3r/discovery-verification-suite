# Discovery verification suite

Compare research agents using fixed scoring rules across held-out settings. In the included synthetic example, a specialist wins on its best settings but loses to a more consistent method once the evaluator counts missing measurements.

## Run offline

Python 3.11 or newer includes everything needed. Run from the project root.

~~~sh
python -m verification
python -m verification --json
python -m unittest discover -s tests -v
~~~

For a new method use `python -m verification --measurements methods.json --json`. Supply a JSON list following [results.json](verification/fixtures/results.json). Use a unique method name. Only the method ID and its measured results are accepted. The bundled reference methods remain available. A missing setting scores zero. Unknown identifiers and repeated identifiers invalidate a submission. Malformed measurements fail only the affected setting.

## How it works

For each metric, let $`g(x)`$ be the gap between the observation and the attainable limit, clipped to zero at or beyond the limit. Let $`G`$ be the gap at zero skill and $`f`$ the positive noise floor. The metric score is

```math
s(x) = \min\left(1,\max\left(0, 1 -
  \frac{\log(1 + g(x)/f)}{\log(1 + G/f)}
\right)\right).
```

For a metric where higher is better, a limit of 99, a zero-skill value of 0 and a floor of 1 give $`s(90) = 0.5`$. An observation beyond the limit earns full credit and a review flag.

For each setting, multiply the weighted mean of the metric scores by $`\exp(-\sum_j v_j)`$. Each overrun $`v_j`$ is the excess above an upper bound or shortfall below a lower bound, divided by its tolerance. A satisfied constraint contributes zero.

The task score is 100 times the mean across its required settings. The final score weights all tasks equally. The method with the highest final score ranks first. Reference margins reflect the best reference for each task. Changing the references leaves the absolute scores unchanged.

![A fixed rubric scores every required setting, counting missing measurements as zero before averaging.](docs/architecture.svg)

## Practical Use Cases

Two offline scenarios show where the scoring rules change real decisions. Both are seeded, need no network access and use only the standard library.

~~~sh
python -m use_cases
python -m use_cases --json
python -m use_cases --json --seed 7
~~~

### Gaming-resistant leaderboard intake

[`use_cases/leaderboard_intake.py`](use_cases/leaderboard_intake.py) models a public leaderboard that receives 14 result files from research agents across three tasks: ticket routing with four settings, product recommendations with three and intent detection with two. The first two tasks enforce budget bounds on GPU hours, catalog coverage and p95 latency; intent detection has no resource bounds. Two agents omit their weakest setting in each task. Two others gain quality by exceeding the compute and latency limits while dropping catalog coverage below its 60-percent lower bound. One agent excels on a single setting per task. One logs a malformed value. One file injects its own `score`, and another reports a setting twice.

`intake()` parses the rubric with `verification.schema.parse_tasks`. It deep-copies each file and checks its structure with `verification.schema.parse_submission`, so one bad file cannot sink the batch. Invalid files are quarantined with the exact reason. The accepted files are scored and ranked once with `verification.evaluate.compare`. For every cherry-picking or overspending agent the scenario also scores the complete in-budget file it would have sent, then asks whether gaming improved its rank. The best-setting-only column uses the `naive` field returned by `verification.evaluate.evaluate`, which keeps per-setting budget penalties while taking each task's single highest-scoring setting.

| Ranking rule | Gaming agents whose rank improved (of 4) | Mean rank change from gaming | Specialist rank |
| --- | --- | --- | --- |
| Full evaluation (this package) | 0 | -4.0 | 7 |
| Mean of reported percentages | 2 | +2.5 | 12 |
| Best setting only (budget-penalized) | 0 | -1.75 | 1 |

Under the full rule, a missing setting counts as zero and overruns multiply the setting by $`\exp(-\sum_j v_j)`$, so neither tactic pays. Adding the stronger `frontier_2026` reference leaves every absolute score unchanged, a shift of 0.0. Scores expressed as a percentage of the best reference move by up to 18.17 points.

### Pilot-run noise-floor calibration

[`use_cases/floor_calibration.py`](use_cases/floor_calibration.py) models a maintainer freezing a rubric for two mature tasks. In document triage, accuracy has a limit of 99 percent across three settings. In spam screening, the false-positive rate has a limit of 0.1 percent across two settings. The best systems are already within noise of these limits. For setting $`k`$ with pilot repeats of sample deviation $`\hat\sigma_k`$ (in percentage points), clipped pilot proportion $`p_k \in [0, 1]`$ (pilot mean divided by 100), $`n_k`$ evaluation items and minimum floor $`\epsilon = 10^{-9}`$, `calibrate_floor()` calls `verification.metrics.calibrate` and keeps the largest per-setting value as the metric's single floor:

```math
f = \max_k \max\left(\epsilon,\ \hat\sigma_k,\ 100\sqrt{\frac{p_k(1-p_k)}{n_k}}\right).
```

The frozen rubric then scores 200 simulated re-runs of six systems, giving 1,200 files per policy. The same files are scored with an epsilon floor of $`10^{-9}`$ and a near-linear floor of $`10^{6}`$.

| Floor policy | Frontier re-run SD (points) | Best-to-worst spread | Min adjacent SNR | Adjacent order flips |
| --- | --- | --- | --- | --- |
| Epsilon floor | 11.06 | 41.64 | 1.18 | 1.6% |
| Calibrated floor | 2.72 | 50.01 | 3.18 | 0.4% |
| Near-linear floor | 0.17 | 10.08 | 3.14 | 0.9% |

The calibrated floor cuts frontier volatility by a factor of 4.1 relative to the epsilon floor. It separates adjacent systems as reliably as a linear score while spreading them across five times the score range.

## Benchmarks

~~~sh
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 30 --seed 7
~~~

The harness builds fixtures outside the timed loop, makes one warm-up call, then times each operation with `time.perf_counter`. It measures peak memory in a separate `tracemalloc` pass, so tracing does not affect latency. Quality metrics are deterministic for a given seed. The harness raises an error if a sanity check fails, for example if a cloned file scores differently from its original or the calibrated floor is no less volatile than the epsilon floor. The numbers below come from one default run with 20 timed repetitions (10 per scaling point), Python 3.13 on a Windows desktop. Timings vary between machines.

| Operation | Mean ms | p50 ms | p95 ms | ops/s | Peak KB |
| --- | --- | --- | --- | --- | --- |
| `leaderboard_intake`: validate, quarantine and rank 14 files | 0.91 | 0.91 | 0.94 | 1095 | 166.7 |
| Baseline: unvalidated mean-of-percentages table, same 14 files | 0.11 | 0.11 | 0.11 | 9223 | 3.8 |
| `floor_calibration`: score 1,200 re-run files, calibrated floor | 31.83 | 31.72 | 32.16 | 31 | 45.5 |
| Same audit with the epsilon floor | 31.90 | 31.81 | 32.33 | 31 | 45.5 |

Full validation and scoring costs about 0.8 ms more per batch than the naive table. The naive table is the one that rewarded gaming above. Intake cost scales roughly linearly across 14, 50 and 194 files (about 0.90, 3.12 and 15.56 ms vs 0.11, 0.39 and 1.37 ms for the unvalidated baseline). Scoring re-runs scales linearly at about 27 µs per file across 300, 1,200 and 4,800 files; the calibration step itself takes about 0.25 ms. The choice of floor does not change the cost.

## Code map

| Path | Responsibility |
| --- | --- |
| `verification/__init__.py` | Package description |
| `verification/schema.py` | Immutable rubric objects and result validation |
| `verification/metrics.py` | Log gaps, constraint violations and optional floor calibration |
| `verification/evaluate.py` | Evidence, penalties, full denominators and comparison |
| `verification/__main__.py` | JSON input, text and JSON reports |
| `verification/fixtures/rubric.json` | Fixed metrics and resource limits |
| `verification/fixtures/results.json` | Four synthetic methods across five settings |
| `tests/test_metrics.py` | Numerical anchors, floors, units and penalties |
| `tests/test_report.py` | Rankings, missing results, schema errors and CLI |
| `tests/test_regressions.py` | Huge integers, one-shot task iterables, string references and task element types |
| `use_cases/__init__.py` | Use-case registry and `run_all` |
| `use_cases/__main__.py` | `python -m use_cases` text and JSON output |
| `use_cases/_stats.py` | Input validation, Kendall tau and percentile helpers |
| `use_cases/leaderboard_intake.py` | Leaderboard intake, quarantine and gaming counterfactuals |
| `use_cases/floor_calibration.py` | Pilot floor calibration and re-run stability audit |
| `benchmarks/__init__.py` | Benchmark package marker |
| `benchmarks/bench_use_cases.py` | Latency, memory, scaling and quality benchmarks |
| `tests/test_use_cases.py` | Independent formula checks, edge cases, isolation, CLI and benchmark schema |

## Sources and scope

The [Berkeley AI Research overview](https://bair.berkeley.edu/blog/2026/12/05/fantasticml/), [FantasticML paper, section 4, equation 1](https://arxiv.org/html/2612.03329v1) and [upstream project](https://github.com/imbernoulli/fantastic-ml) motivate this data-only scoring exercise. The synthetic tasks, tolerance mapping and calibration by the maximum of sample deviation, sampling error and epsilon are local choices. The demonstration uses fixed floors and performs no training or submitted-code execution.
