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

For each metric, let g(x) be the nonnegative distance to the attainable limit, G the same distance at zero skill, and f the positive noise floor. The evaluator clips `1 − log1p(g(x)/f) / log1p(G/f)` to the unit interval. At a limit of 99 and a floor of 1, the score at 90 is 0.5 when zero skill is 0. An observation beyond the limit earns full credit and a review flag.

The weighted average is multiplied by `exp(−sum(overruns))`, where each overrun is the excess above an upper bound or shortfall below a lower bound, divided by a tolerance. Scores are averaged first over required settings and then equally over tasks. The method with the highest final score ranks first. Reference margins reflect the best reference for each task. Changing the references leaves the absolute scores unchanged.

~~~mermaid
flowchart TD
  R[Frozen rubric] --> J[Join required settings]
  M[Measured results] --> J
  J -->|Incomplete| Z[Zero for that setting]
  J -->|Complete| G[Score metric gaps]
  G --> P[Apply resource penalties]
  P --> A[Average settings per task]
  Z --> A
  A --> F[Average task scores]
  A --> C[Compare with references]
~~~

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
