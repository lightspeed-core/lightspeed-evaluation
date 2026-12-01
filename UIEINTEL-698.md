# UIEINTEL-698 — approach A: prompt-only metric library

Spike branch. One evaluation criterion (`coverage`: three metrics, two
indicators) integrated into this framework from a prompt-only metric library.

The sibling branch `uieintel-698-lib-side` integrates the *same three metrics*,
with textually identical prompts and formulas, from a library of the other
architecture. The diff of each branch against `b9004d8` is that approach's
full integration cost, which is the measurement the spike exists to make.
Both branches carry the same generic groundwork, so what is left after that
shared base is the integration itself.

**Not proposed for upstream.** See "Upstreamable parts" below.

## What this branch adds

The metric library ships prompts, output schemas, pure scoring functions, the
result contract and the taxonomy. It holds no client, no credentials and no
I/O. This branch owns the LLM call and the orchestration — the same division
of labour as `CustomMetrics`.

| Path | Purpose |
|---|---|
| `core/metrics/uaem/common.py` | Trace mapping, the structured judge call, the native pass rule as text |
| `core/metrics/uaem/metrics.py` | The `uaem_client` handler |
| `core/metrics/uaem/rollup.py` | Metric → indicator → criterion → domain, from this run's results |
| `config/uaem_poc_*.yaml` | Spike config and dataset |

Plus registration: `pipeline/evaluation/evaluator.py` (handler table and
panel-judge factory), `core/system/validator.py` (`METRIC_REQUIREMENTS`),
`core/output/generator.py` (the `rollup` section of `summary.json`) and
`pyproject.toml` (the optional `uaem-client-side-poc` extra).

`UAEMClientMetrics.evaluate()` renders `spec.render(**trace)`, calls the judge
through `BaseCustomLLM`, parses with `spec.parse`, scores each trace with
`spec.score_trace`, and hands the per-trace scores back to `spec.score()`,
which aggregates them and restates the result on both scales with the
metric's own pass rule attached. Every one of those but the call is a pure
function the library supplies.

**The handler is stateless with respect to the judge.** A judge panel needs
no special handling beyond building one handler per judge, and nothing in the
metric library is bound to a client.

## Running it

```bash
uv sync --extra uaem-client-side-poc --group dev
export OPENAI_API_KEY=...

uv run lightspeed-eval \
    --system-config config/uaem_poc_system.yaml \
    --eval-data config/uaem_poc_eval_data.yaml \
    --output-dir results
```

One command. `results/*_summary.json` gains a `rollup` section holding the
UAEM-shaped tree, keyed by the agent under evaluation and then by evaluation
level. No intermediate file and no second CLI invocation: the rollup is built
from the native scores the results already carry. A run that never used
`uaem_client` gets no `rollup` key at all.

`uv sync` without `--extra uaem-client-side-poc` leaves the framework
unregistered; the handler imports `client_side` lazily, the rollup section is
silently omitted, and the UAEM tests skip. Nothing errors until a
`uaem_client:` metric is actually configured, which then fails validation
with the install command in the error.

### What the extra costs

**One package, and nothing transitive.** `metrics-lib-lse-poc` declares only
`pydantic>=2.0`, which this project already depends on, so the lock goes from
234 packages to 235 and gains 44 lines. The library's own `client-side` extra
is not requested, and would add nothing if it were: `client_side` vendors the
slice of UAEM it uses (`client_side/schema.py`, `hierarchy.py`,
`indicators.py`, `official_output.py`), so its core is pure Python and
pydantic. The host adapters under `client_side/integrations/` carry their own
extras, and this branch uses none of them — it judges through
`BaseCustomLLM`.

### The CI caveat

`[tool.uv.sources]` is project-wide, not scoped to the extra that uses it,
so a `uv sync` with no extras still has to resolve the path entry pointing at
the sibling `uieintel-698` checkout. On a GitHub-hosted runner, which has no
such checkout, that fails for *every* job, including `ruff`, `black` and
`pydocstyle`:

```
error: Failed to generate package metadata for `metrics-lib-lse-poc==0.0.0 @ editable+../uieintel-698`
  cause: Distribution not found at: file:///home/runner/work/lightspeed-evaluation/uieintel-698
```

Both branches carry the entry and both are affected identically, which is the
point: an asymmetry in how the two approaches install would contaminate the
diff. CI goes green again for both the moment the PoC repo is published and
the `[tool.uv.sources]` entry becomes a reachable git URL.

## Three findings the code encodes

**The score contract is `[0, 1]`, and one of these metrics is not.**
`granularity_fit_score_model` is `[-1, 1]` with a `BETWEEN(0, 0)` pass
condition. `MetricResult.score` is `ge=0, le=1` and pass/fail is
`score >= threshold`, so the reported score is `1 - |x|` and the config uses a
threshold of `1.00`. Semantically equivalent, but only because of that
transform. `raw_score` / `score_min` / `score_max` / `pass_condition` give
the native value and its rule an honest home on the result, so the transform
is visible in the output rather than only in a config comment.

**The transform belongs to the library, and must land exactly once.**
`1 - |x|` is both the normalization for a zero-centred metric *and* the
`topic_fidelity` indicator formula. `client_side` owns it (`spec.score()`
normalizes; `rollup_specs` aggregates), so this branch never writes it down.
The rollup therefore reads `raw_score`, never `score` — feeding the reported
score in applies the shape twice.

**Aggregation order is load-bearing.** `1 - |x|` is non-linear, so
mean-then-formula and formula-then-mean disagree: granularity rows of `-1`
and `+1` give `1.0` one way and `0.0` the other — opposite verdicts from the
same two judgments. The rollup means across rows before applying any formula.
Pinned by `tests/unit/core/metrics/test_uaem_rollup.py`.

## Where approach A differs from approach B, in this framework

Inside LSE the two integrations come out nearly the same size, and that is
itself a result: the framework's handler contract is the dominant cost, not
the library's architecture. Both libraries vendor the same slice of UAEM, so
both extras install one pydantic-only package and dependency weight is not a
differentiator. What survives:

- **Who calls the model.** Here the handler does, through `BaseCustomLLM`
  directly. On the lib-side branch an adapter class (`uaem/judge.py`)
  implements the library's `JudgeLLM` protocol over the same client, because
  the metric insists on holding one. That adapter is approach B's extra file.
- **What the library can be asked for without a client.** `client_side`
  answers `list_specs()` and the metric→indicator mapping from inert data.
  `lib_side` has to construct metrics with a `None` judge to read the same
  two things.
- **Portability past this framework.** `client_side.integrations.managed`
  can hand a metric to a host's *own* LLM-as-judge as prompt-plus-schema,
  with no code of ours in the loop. That is outside LSE's reach — LSE has no
  managed-judge concept — but it is the strongest argument for approach A,
  and it covers one of the three metrics; the metric library's
  `client_side/integrations/README.md` says exactly why the other two fall
  short.

## Upstreamable parts

Generic and independent of the spike; identical on both branches:

- `raw_score` / `score_min` / `score_max` / `pass_condition` on
  `MetricResult` — `score` stays normalised to `[0, 1]`, which statistics,
  `quality_score` and the charts all rely on; metrics with another native
  scale get somewhere honest to put the real value and its rule.
- `ScoredMetric` as a handler return — the `evaluate(...) -> tuple[float, str]`
  contract cannot carry those fields, so a handler that has them returns a
  typed result instead. `ScoredMetric.from_handler` keeps every existing
  2-tuple handler working untouched.
- `EvaluationResult.agent` — results grouped by the system scored rather than
  by the framework that scored it.
- `JudgeOrchestrator.aggregate_native_score` — a panel's native score needs
  its own rule per strategy; `max` follows the judge whose reported score won,
  `average` means on the native scale, `majority_vote` contributes nothing
  because its output is a vote with no corresponding score.
- `system_prompt` on `BaseCustomLLM.call` — the call previously sent one user
  message with no way to set a system role.

Everything else is spike-specific and stays on the branch.
