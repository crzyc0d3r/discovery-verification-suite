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

## Sources and scope

The [Berkeley AI Research overview](https://bair.berkeley.edu/blog/2026/12/05/fantasticml/), [FantasticML paper, section 4, equation 1](https://arxiv.org/html/2612.03329v1) and [upstream project](https://github.com/imbernoulli/fantastic-ml) motivate this data-only scoring exercise. The synthetic tasks, tolerance mapping and calibration by the maximum of sample deviation, sampling error and epsilon are local choices. The demonstration uses fixed floors and performs no training or submitted-code execution.
