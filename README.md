# Lightspeed Evaluation Framework

[![License](https://img.shields.io/badge/license-Apache-blue)](https://github.com/lightspeed-core/lightspeed-evaluation/blob/main/LICENSE)
[![Required Python version](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Flightspeed-core%2Flightspeed-evaluation%2Frefs%2Fheads%2Fmain%2Fpyproject.toml)](https://www.python.org/)
[![Tag](https://img.shields.io/github/v/tag/lightspeed-core/lightspeed-evaluation)](https://github.com/lightspeed-core/lightspeed-evaluation/releases)

An evaluation framework for LLM-powered applications — evaluating responses, context quality, tool calls, conversation flows, and agentic workflow (OpenshiftAgenticRun) outcomes in both live and offline modes. Supports multiple evaluation metrics (Ragas, DeepEval, NLP, custom, script-based), user-defined evaluation criteria, multi-judge scoring, statistical analysis, and environment setup/cleanup scripts. Works with API-based and Agentic Lightspeed workflows out of the box, with extensible integrations. Available as a CLI tool and as a Python library.

## 🎯 Key Features

- **Multi-Framework Support**: Metrics from Ragas, DeepEval, NLP, script-based evaluation, and user-defined criteria — with extensible custom metric support
- **Turn & Conversation-Level Evaluation**: Support for both individual queries and multi-turn conversations
- **Evaluation types**: Response, Context, Tool Call, Overall Conversation, Agentic Workflow & Script-based evaluation
- **LLM Provider Flexibility**: OpenAI, Watsonx, Gemini, vLLM and others
- **Panel of Judges**: Use multiple LLMs as judges to reduce bias and improve evaluation accuracy with configurable aggregation strategies
- **API Integration**: Direct integration with external API for live data generation (if enabled)
- **OLS Chat Tool Approval**: Opt-in `auto_approve: true` for streaming tool requests, including mutating tools. See [configuration and safety requirements](docs/configuration.md#ols-chat-streaming-tool-approvals).
- **Agentic Lightspeed Evaluation**: Support for Agentic Lightspeed evaluation via AgenticRun CRD workflow
- **Setup/Cleanup Scripts**: Support for running setup and cleanup scripts before/after each conversation evaluation (applicable when API is enabled)
- **Token Usage Tracking**: Track input/output tokens for both API calls and Judge LLM evaluations (per-judge tracking for panel mode)
- **API Latency Tracking**: Measure and analyze API response times with percentile statistics (p50, p95, p99) for performance monitoring
- **Streaming Performance Metrics**: Capture time-to-first-token (TTFT), streaming duration, and tokens/second when using streaming endpoint
- **Statistical Analysis**: Statistics for every metric with score distribution analysis
- **Rich Output**: CSV, JSON, TXT reports + visualization graphs (pass rates, distributions, heatmaps)
- **Database Storage**: Optional persistence to SQLite, PostgreSQL, or MySQL for querying and analysis
- **Flexible Configuration**: Configurable environment & metric metadata, Global defaults with per-conversation/per-turn metric overrides
- **Early Validation**: Catch configuration errors before expensive LLM calls
- **Concurrent Evaluation**: Multi-threaded evaluation with configurable thread count
- **Caching**: LLM, embedding, and API response caching for faster re-runs
- **Skip on Failure**: Optionally skip remaining evaluations in a conversation when a turn evaluation fails (configurable globally or per conversation). When there is an error in API call/Setup script execution metrics are marked as ERROR always.
- **Usage Modes**: CLI for batch evaluation and programmatic API for integration with Python applications
- **Behavioral Evaluation (MxN)**: Compare live agent configurations across repeated runs with aggregate reports and pairwise comparisons. Required service or cluster APIs must be configured and reachable. See [Behavioral Evaluation](docs/behavioral_evaluation.md).

## 🚀 Quick Start

### Installation

**Note:** either use `pip` or `uv pip`.

#### From Git

Set `TAG` to the [latest release tag](https://github.com/lightspeed-core/lightspeed-evaluation/releases) before running the commands below.

```bash
TAG=v0.9.0  # latest released tag

# Install package (no dependencies)
pip install --no-deps git+https://github.com/lightspeed-core/lightspeed-evaluation.git@${TAG}

# Install dependencies (choose one variant)
pip install -r https://raw.githubusercontent.com/lightspeed-core/lightspeed-evaluation/${TAG}/requirements.txt                      # Runtime only
pip install -r https://raw.githubusercontent.com/lightspeed-core/lightspeed-evaluation/${TAG}/requirements-nlp-metrics.txt       # + nlp-metrics
pip install -r https://raw.githubusercontent.com/lightspeed-core/lightspeed-evaluation/${TAG}/requirements-local-embeddings.txt  # + local-embeddings (torch excluded, see below)
pip install -r https://raw.githubusercontent.com/lightspeed-core/lightspeed-evaluation/${TAG}/requirements-all-extras.txt        # + all extras (torch excluded, see below)
```

**From main branch:**
```bash
pip install --no-deps git+https://github.com/lightspeed-core/lightspeed-evaluation.git
pip install -r https://raw.githubusercontent.com/lightspeed-core/lightspeed-evaluation/main/requirements.txt
```

**CPU torch + local embeddings:**
```bash
TAG=v0.9.0  # latest released tag

# 1. Install package
pip install --no-deps git+https://github.com/lightspeed-core/lightspeed-evaluation.git@${TAG}

# 2. Install CPU torch
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

# 3. Install other dependencies
pip install -r https://raw.githubusercontent.com/lightspeed-core/lightspeed-evaluation/${TAG}/requirements-local-embeddings.txt
```

**GPU torch + local embeddings:**
```bash
TAG=v0.9.0  # latest released tag

# 1. Install package
pip install --no-deps git+https://github.com/lightspeed-core/lightspeed-evaluation.git@${TAG}

# 2. Install GPU torch (CUDA version from PyPI)
pip install torch==2.13.0

# 3. Install other dependencies
pip install -r https://raw.githubusercontent.com/lightspeed-core/lightspeed-evaluation/${TAG}/requirements-local-embeddings.txt
```

#### Local Development (clone, uv lock)

**Prerequisites:** Install [uv](https://docs.astral.sh/uv/) (fast Python package installer):

```bash
pip install uv
```

**Clone and install:**

```bash
git clone https://github.com/lightspeed-core/lightspeed-evaluation.git
cd lightspeed-evaluation

# Install (choose one)
uv sync                              # Core only
uv sync --extra nlp-metrics          # + nlp-metrics
uv sync --extra local-embeddings     # + local-embeddings (CPU, ~2GB)
uv sync --all-extras                 # + all extras
uv sync --all-extras --group dev     # + dev tools (for contributors)

# GPU local embeddings (~6GB)
cp uv-gpu.lock uv.lock && uv sync --extra local-embeddings --frozen
```

#### Maintainers: Regenerate locks and requirements

After changing `pyproject.toml`:
```bash
make sync-lock-and-requirements  # Regenerate uv.lock, uv-gpu.lock, requirements-*.txt
# A 7-day cooldown is applied by default (skips packages published < 7 days ago).
# Override: make sync-lock-and-requirements COOLDOWN_DAYS=0
```

### Basic Usage

```bash
# Set required environment variable(s) for Judge-LLM
export OPENAI_API_KEY="your-key"

# Optional: For script-based evaluations requiring Kubernetes access
export KUBECONFIG="/path/to/your/kubeconfig"

# Run evaluation
lightspeed-eval --system-config <CONFIG.yaml> --eval-data <EVAL_DATA.yaml> --output-dir <OUTPUT_DIR>

# Run subset of evaluations (filter by tag or conversation ID)
lightspeed-eval --system-config <CONFIG.yaml> --eval-data <EVAL_DATA.yaml> --tags basic advanced
lightspeed-eval --system-config <CONFIG.yaml> --eval-data <EVAL_DATA.yaml> --conv-ids conv_1 conv_2
# Filter by either (OR logic)
lightspeed-eval --system-config <CONFIG.yaml> --eval-data <EVAL_DATA.yaml> --tags basic --conv-ids special

# Clear and rebuild caches (applies when caching is enabled via core.cache_enabled)
lightspeed-eval --system-config <CONFIG.yaml> --eval-data <EVAL_DATA.yaml> --cache-warmup
```

### Dynamic Dataset Curator

Turn production traces into confidence-labelled evaluation datasets. Each turn
carries **signals** (e.g. `exit_reason`, `user_feedback`); the curator reconciles
them with the evaluation pass/fail to bucket turns into `positive` / `negative` /
`edge` / `unconfirmed`.

**1. Get batch data from Langfuse.** `trace-ingest` pulls observations and
writes an evaluation-data YAML, config-driven via
[`config/ingest.yaml`](config/ingest.yaml). Set `source.type: api` to fetch via
the Langfuse SDK (connection from `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY`, the same convention as the `langfuse` trace source), or `source.type: file` to read a
Langfuse `.json`/`.csv` export. The `api` source needs the `langfuse` extra
(`pip install 'lightspeed-evaluation[langfuse]'`).

```bash
export LANGFUSE_HOST=... LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=...
trace-ingest --config config/ingest.yaml --output eval_data.yaml
```

**2. Signals are parsed at ingest.** Each signal in `ingest.yaml` declares *where*
to read it (a JMESPath query) and *how* to interpret each value
(`polarity`/`strength`/`type`). Observations are first normalized through the
platform-agnostic `core/tracing` model, and queries run on that normalized trace:
`spans` (alias `observations`), each with `name`, `type`, `input`, `output`,
`attributes` and `metadata`. Ingest writes the interpreted signal onto every
turn, so adding or re-pointing a signal is a config edit:

```yaml
signals:
  exit_reason:
    query: "observations[?name=='LangGraph'].output.context.exit_reason | [-1]"
    role: model
    values:
      resolved:  {polarity: positive, strength: weak,   type: inferred}
      escalated: {polarity: negative, strength: strong, type: deterministic}
```

**3. Or set signals manually in the eval-data YAML.** If you aren't ingesting, add
the `signals` field to any turn yourself. Evaluation ignores it; the curator reads
`polarity` and `strength` (`strength` is numeric: `0.5` weak, `1.0` strong):

```yaml
- conversation_group_id: conv_1
  turns:
    - turn_id: t1
      query: "..."
      response: "..."
      signals:
        exit_reason:   {value: escalated, polarity: negative, strength: 1.0, type: deterministic}
        user_feedback: {value: thumbs_up, polarity: positive, strength: 1.0, type: human}
```

**4. Run the evaluation, then the curator.** Curate post-processes a finished run
(it does not re-run evaluation):

```bash
# a. Evaluate (turns carry signals, from ingest or set manually)
lightspeed-eval --system-config <CONFIG.yaml> --eval-data eval_data.yaml --output-dir output

# b. Curate: recommended run for arc signals like exit_reason
dataset-curator \
    --results output/evaluation_<timestamp>_summary.json \
    --eval-data eval_data.yaml \
    --output-dir output/curate \
    --conversation-scope \
    --drop-signal-turn
```

Outputs under `--output-dir`: one YAML per bucket (reusable eval-data with the
curate label embedded per turn) plus `curate_report.md` with bucket counts,
the confidence/strength distribution, signal reach, and the turns flagged for human
review (ranked by conflict magnitude). Optional overrides live in a separate
`curate.yaml` passed with `--curate-config`.

The two scope flags (used above) control how signals apply across a conversation:

- **(default, neither flag)** — signals are scoped per turn; only the turn
  carrying a signal is labelled.
- **`--conversation-scope`** — a signal propagates back over the turns leading up
  to it (the arc). Multiple signals split the conversation into segments: an
  `escalated` on turn 3 then a `resolved` on turn 8 label turns 1–3 and 4–8
  respectively; turns after the last signal stay `unconfirmed`.
- **`--drop-signal-turn`** — also exclude each segment's signal-bearing turn from
  the output (e.g. the trivial "yes, create it" → "case created" confirmation),
  keeping only the substantive turns of each arc.

The recommended run for arc-style signals is **both flags together** (as shown),
which labels whole arcs and drops the low-value terminal turns.

### Programmatic Usage (Library Mode)

Use the framework as a Python library for live integration with Python applications:

```python
from lightspeed_evaluation import evaluate, SystemConfig, LLMConfig, EvaluationData, TurnData

# Configure
config = SystemConfig(llm=LLMConfig(provider="openai", model="gpt-4o-mini"))

# Create evaluation data
data = EvaluationData(
    conversation_group_id="my_eval",
    turns=[TurnData(turn_id="t1", query="What is OCP?", response="OpenShift...")]
)

# Run evaluation
results = evaluate(config, [data])
```

### Usage Scenarios
**Resources:**
- **[examples/](examples/)** - Examples for specific use cases/scenarios
- **[config/](config/)** - Comprehensive reference with all available options
- **[docs/configuration.md](docs/configuration.md)** - Detailed configuration documentation
- **[docs/EVALUATION_GUIDE.md](docs/EVALUATION_GUIDE.md)** - Complete evaluation guide

Please make any necessary modifications to system configuration yaml and evaluation data yaml files.

#### 1. API-Enabled Live Data Collection
```bash
# Set required environment variable(s) for both Judge-LLM and API authentication (for MCP)
export OPENAI_API_KEY="your-evaluation-llm-key"

export API_KEY="your-api-endpoint-key"

# Ensure API is running at configured endpoint
# Default: http://localhost:8080/v1/

# Run with API-enabled configuration
uv run lightspeed-eval --system-config <CONFIG.yaml> --eval-data <EVAL_DATA.yaml>
```

#### 2. Static Data Evaluation (API Disabled)
```bash
# Set required environment variable(s) for Judge-LLM
export OPENAI_API_KEY="your-key"

# Use system configuration with api.enabled: false
# You have to pre-generate response, contexts & tool_calls data in the input evaluation data file
uv run lightspeed-eval --system-config <CONFIG.yaml> --eval-data <EVAL_DATA.yaml>
```

#### 3. Agentic Workflow Evaluation (CRD-based)
```bash
# Set required environment variable(s) for Judge-LLM and cluster access
export OPENAI_API_KEY="your-key"
export KUBECONFIG="/path/to/your/kubeconfig"

# Use system configuration with agents.enabled: true and an openshift_agentic_run agent
# Evaluation data should contain openshift_agentic_run_spec and expected_openshift_agentic_run_status
uv run lightspeed-eval --system-config <AGENTS_CONFIG.yaml> --eval-data <AGENTIC_RUN_EVAL_DATA.yaml>
```

## 📊 Supported Metrics

### Turn-Level (Single Query)
- **Ragas** -- [docs](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/) on Ragas website
  - Response Evaluation
    - [`faithfulness`](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)
    - [`response_relevancy`](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_relevance/)
    - [`factual_correctness`](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/factual_correctness/) - Claim-level overlap with `expected_response`; set `mode` (`precision`/`recall`/`f1`), `atomicity`, `coverage` in metadata
    - `quoted_spans_alignment` - Fraction of quoted spans in the response found verbatim in `contexts` (no LLM; 1.0 when the response has no quotes)
  - Context Evaluation
    - [`context_recall`](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_recall/)
    - [`context_relevance`](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/nvidia_metrics/#context-relevance)
    - [`context_utilization`](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/#context-precision-without-reference) (context precision without reference)
    - [`context_precision`](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/#context-precision-with-reference) (context precision with reference)
    - `context_precision_without_reference` — **Deprecated**, use `context_utilization`
    - `context_precision_with_reference` — **Deprecated**, use `context_precision`
- **DeepEval** -- [docs](https://deepeval.com/docs/metrics-introduction) on DeepEval website
  - [`deepeval:answer_relevancy`](https://deepeval.com/docs/metrics-answer-relevancy)
  - [`deepeval:faithfulness`](https://deepeval.com/docs/metrics-faithfulness) - Requires `contexts`; optional `penalize_ambiguous_claims`, `truths_extraction_limit` in metadata
  - `deepeval:faithfulness_penalize_ambiguous` - Same as `deepeval:faithfulness` with `penalize_ambiguous_claims: true` by default, so both variants can run on one turn
  - [`deepeval:prompt_alignment`](https://deepeval.com/docs/metrics-prompt-alignment) - Requires a `prompt_instructions` list in metadata (system or `turn_metrics_metadata`)
- **Custom**
  - Response Evaluation
    - [`answer_correctness`](src/lightspeed_evaluation/core/metrics/custom/custom.py)
    - [`intent_eval`](src/lightspeed_evaluation/core/metrics/custom/custom.py) - Evaluates whether the response demonstrates the expected intent or purpose
    - [`keywords_eval`](src/lightspeed_evaluation/core/metrics/custom/keywords_eval.py) - Keywords evaluation with alternatives (ALL keywords must match, case insensitive)
  - Tool Evaluation
    - [`tool_eval`](src/lightspeed_evaluation/core/metrics/custom/tool_eval.py) - Validates tool calls, arguments, and optional results with regex pattern matching
    - [`loop_eval`](src/lightspeed_evaluation/core/metrics/custom/loop_eval.py) - Detects exact tool loops and same-tool thrashing (no LLM)
  - Agentic Workflow Evaluation
    - [`openshift_agentic_run_status`](src/lightspeed_evaluation/core/metrics/custom/openshift_agentic_run_eval.py) - Deterministic assertions on AgenticRun CRD status (phase, timing, analysis, execution, verification)
    - [`openshift_agentic_run_evaluation_correctness`](src/lightspeed_evaluation/core/metrics/custom/custom.py) - LLM-as-judge evaluation of AgenticRun workflow outcomes (diagnosis, execution, verification). The workflow summary includes result-level and option-level diagnoses, including `NoActionRequired` results without remediation options; see the [AgenticRun evaluation guide](docs/agentic_lightspeed_evaluation.md#agenticrun-lifecycle).
- **Script-based**
  - Action Evaluation
    - [`script:action_eval`](src/lightspeed_evaluation/core/metrics/script.py) - Executes verification scripts to validate actions (e.g., infrastructure changes)
- **NLP** (No LLM required)
  - [`nlp:bleu`](https://en.wikipedia.org/wiki/BLEU) - BLEU score for n-gram precision
  - [`nlp:rouge`](https://en.wikipedia.org/wiki/ROUGE_(metric)) - ROUGE score for recall-oriented overlap
  - `nlp:mrr` - Mean Reciprocal Rank for retrieved-context ordering
  - **Installation**: `pip install 'lightspeed-evaluation[nlp-metrics]'` or `uv sync --extra nlp-metrics`

### Conversation-Level (Multi-turn)
- **DeepEval** -- [docs](https://deepeval.com/docs/metrics-introduction) on DeepEval website
  - [`conversation_completeness`](https://deepeval.com/docs/metrics-conversation-completeness)
  - [`conversation_relevancy`](https://deepeval.com/docs/metrics-turn-relevancy)
  - [`knowledge_retention`](https://deepeval.com/docs/metrics-knowledge-retention)

### User-Defined Evaluation Criteria

Define custom evaluation metrics in `system.yaml` under `metrics_metadata`. No code changes needed, internally uses GEval from DeepEval. **Criteria** is required; **evaluation_steps** and **rubrics** are optional. Score is 0–1.

```yaml
metrics_metadata:
  turn_level:
    "geval:custom_metric_name":
      criteria: |
        What to evaluate (required).
      evaluation_params: [query, response, expected_response]
      threshold: 0.7
      description: "Metric description"
```

## ⚙️ Configuration

### System Config

See [`docs/configuration.md`](docs/configuration.md) for the detailed description.

### Agents Config

The `agents:` block in `system.yaml` is a generic configuration layer for agent-based evaluation. It supports multiple agent types through pluggable drivers:

| Type | Description |
|------|-------------|
| `http_api` | Wraps the existing HTTP API client (query/streaming endpoint). This is the type that the legacy `api:` block auto-migrates to. |
| `openshift_agentic_run` | Manages the full lifecycle of AgenticRun CRDs on OpenShift clusters (create → poll → auto-approve → cleanup). Used for OpenShift Agentic Lightspeed. |

**Backward Compatibility:** When `agents:` is absent, the existing `api:` block auto-migrates to `agents:` with a single `http_api` agent. When both are present, `agents:` takes precedence.

**Config Resolution:** Agent configuration follows a 3-level priority chain (per-key merge):

```
eval_data.agent_config  >  agents.<name> explicit fields  >  agents.default.agent_config
(highest priority)         (agent definition)                 (fallback for unset fields)
```

Only explicitly configured agent fields override shared defaults, including across repeated and parallel runs. For example, an explicit per-agent `timeout: 300` overrides a shared `timeout: 900`.

#### HTTP API Agent

Use `type: http_api` to generate responses through a live HTTP API. The following OLS Chat example opts into automatic tool approval:

```yaml
core:
  cache_enabled: false
agents:
  enabled: true
  default:
    agent: [ols_api]
  ols_api:
    type: http_api
    api_base: https://localhost:8443
    endpoint_type: streaming
    provider: openai
    model: gpt-4o
    auto_approve: true
    extra_request_params:
      mode: troubleshooting
```

- **Opt-in:** `auto_approve` defaults to `null` (unset) for HTTP agents and only applies to `endpoint_type: streaming`. Other endpoints ignore explicitly configured values with a warning. Set it per agent or in a conversation's `agent_config` in the evaluation data—not inside `extra_request_params`. Avoid `agents.default.agent_config` for this option: AgenticRun uses the same key with a different meaning.
- **Ambiguous overrides:** if the selected agent's name makes `agent_config` ambiguous between a flat field and a keyed override, configuration fails explicitly. This also applies to default-agent selection; rename the agent to avoid the collision.
- **All tools:** enabling it approves every OLS tool request, **including writes and deletions**. It uses the same authenticated HTTP client as the query and does not bypass Kubernetes RBAC. Only enable it where those operations are authorized.
- **Approval behavior:** `null` or omitted logs a warning and ignores approval events; `true` approves; explicit `false` fails immediately without sending a rejection decision. A conversation's `agent_config: {auto_approve: null}` overrides an agent's `true` setting with warn-and-ignore behavior. Ignoring an event does not resolve approval, so the server may still wait until timeout.
- **Streaming format:** with auto-approval enabled, the client automatically requests `media_type: application/json`; incompatible explicit formats or response content types fail immediately. With explicit `auto_approve: false`, fail-fast applies only to structured `approval_required` events: explicitly set `extra_request_params.media_type: application/json` to receive them.
- **No replay after approval failure:** approval HTTP/transport errors stop the request without retrying the conversation, because a tool may already have executed. Keep caching disabled when evaluating real mutations.

See [OLS Chat streaming tool approvals](docs/configuration.md#ols-chat-streaming-tool-approvals) for the protocol, authentication/routing requirements, and local verification command. This option is separate from the AgenticRun driver's approval setting below, which requires a boolean; null conversation approval overrides are rejected with a `ConfigurationError` for AgenticRun.

#### OpenShift AgenticRun Agent
```yaml
agents:
  enabled: true
  default:
    agent: openshift_agentic_lightspeed
  openshift_agentic_lightspeed:
    type: openshift_agentic_run
    namespace: openshift-lightspeed
    auto_approve: true
    cleanup_openshift_agentic_runs: true
    timeout: 900
    poll_interval: 2
```

For OpenshiftAgenticRun agent configuration fields, evaluation data structure, assertion reference, and full examples, see **[Agentic Lightspeed Evaluation](docs/agentic_lightspeed_evaluation.md)**.

### Storage Configuration

The `storage` list in `system.yaml` selects where results go. You can use **several backends at once** (for example file outputs plus a database).

| Aspect | Summary |
|--------|---------|
| **File backend** | CSV, JSON, and TXT under `output_dir`; tune formats with `enabled_outputs` and columns with `csv_columns`. |
| **Database (optional)** | SQLite, PostgreSQL, or MySQL for querying and analysis; writes are **incremental** per conversation; storage errors are logged as warnings and **do not** abort the evaluation run. |
| **Langfuse (optional)** | Export evaluation scores to [Langfuse](https://langfuse.com) for observability and analytics. Writes per-turn traces with per-metric scores incrementally (CSV-shaped metadata), then a run-level aggregate summary at finalize (including eval status). Optionally set `dataset_name` to also link those turns into a Langfuse Dataset **run** (Datasets → Runs) for side-by-side comparison. Requires `pip install 'lightspeed-evaluation[langfuse]'` or `uv sync --extra langfuse`. |
| **MLflow (optional)** | Export metrics, traces, and results to [MLflow](https://mlflow.org) for experiment tracking. Logs incremental metrics, per-result traces, aggregates, a results table, and registered models (`provider>model`). Requires `pip install 'lightspeed-evaluation[mlflow]'` or `uv sync --extra mlflow`. |

For field tables, full YAML examples (file-only, file + SQLite, file + Postgres, file + MLflow), CSV column reference, and notes on API token columns, see **[Storage](docs/configuration.md#storage)** in the configuration guide. When upgrading an existing local MLflow `./mlruns` store to MLflow 3, migrate it to SQLite or temporarily enable `MLFLOW_ALLOW_FILE_STORE=true`; see the MLflow storage notes in the configuration guide.

### Input File Data Structure

```yaml
- conversation_group_id: "test_conversation"
  description: "Sample evaluation"
  tag: "basic"  # Optional: Tag for grouping eval conversations (default: "eval")
  
  # Optional: Environment setup/cleanup scripts, when API is enabled
  setup_script: "scripts/setup_env.sh"      # Run before conversation
  cleanup_script: "scripts/cleanup_env.sh"  # Run after conversation
  
  # Conversation-level metrics   
  conversation_metrics:
    - "deepeval:conversation_completeness"
  
  conversation_metrics_metadata:
    "deepeval:conversation_completeness":
      threshold: 0.8
  
  turns:
    - turn_id: id1
      query: What is OpenShift Virtualization?
      response: null                    # Populated by API if enabled, otherwise provide
      contexts:
        - OpenShift Virtualization is an extension of the OpenShift ...
      attachments: []                   # Attachments (Optional)
      expected_keywords: [["virtualization"], ["openshift"]]  # For keywords_eval evaluation
      expected_response: OpenShift Virtualization is an extension of the OpenShift Container Platform that allows running virtual machines alongside containers
      expected_intent: "explain a concept"  # Expected intent for intent evaluation
      
      # Per-turn metrics (overrides system defaults)
      turn_metrics:
        - "ragas:faithfulness"
        - "custom:keywords_eval"
        - "custom:answer_correctness"
        - "custom:intent_eval"
      
      # Per-turn metric configuration
      turn_metrics_metadata:
        "ragas:faithfulness": 
          threshold: 0.9  # Override system default
      # turn_metrics: null (omitted) → Use system defaults (metrics with default=true)
      
    - turn_id: id2
      query: Skip this turn evaluation
      turn_metrics: []                  # Skip evaluation for this turn

    - turn_id: id3
      query: Create a namespace called test-ns
      verify_script: "scripts/verify_namespace.sh"  # Script-based verification
      turn_metrics:
        - "script:action_eval"          # Script-based evaluation (if API is enabled)
```

### Input file Data Structure Details

#### Conversation Data Fields

| Field                           | Type           | Required | Description                                                          |
|---------------------------------|----------------|----------|----------------------------------------------------------------------|
| `conversation_group_id`         | string         | ✅       | Unique identifier for conversation                                   |
| `metadata`                      | ConversationMetadata | ❌ | User-defined metadata for traceability and quality grading           |
| `description`                   | string         | ❌       | Optional description                                                 |
| `tag`                           | string         | ❌       | Tag for grouping eval conversations (default: "eval")             |
| `setup_script`                  | string         | ❌       | Path to setup script (Optional, used when API is enabled)            |
| `cleanup_script`                | string         | ❌       | Path to cleanup script (Optional, used when API is enabled)          |
| `conversation_metrics`          | list[string]   | ❌       | Conversation-level metrics (Optional, if override is required)       |
| `conversation_metrics_metadata` | dict           | ❌       | Conversation-level metric config (Optional, if override is required) |
| `agent`                         | string         | ❌       | Agent to use for this conversation group (overrides default)         |
| `agent_config`                  | dict           | ❌       | Per-conversation agent config overrides                              |
| `turns`                         | list[TurnData] | ✅       | List of conversation turns           |

#### Turn Data Fields

| Field                 | Type             | Required | Description                          | API Populated         |
|-----------------------|------------------|----------|--------------------------------------|-----------------------|
| `turn_id`             | string           | ✅       | Unique identifier for the turn       | ❌                    |
| `query`               | string           | ✅       | The question/prompt to evaluate      | ❌                    |
| `response`            | string           | 📋       | Actual response from system          | ✅ (if API enabled)   |
| `contexts`            | list[string]     | 📋       | Context information for evaluation   | ✅ (if API enabled)   |
| `attachments`         | list[string]     | ❌       | Attachments                          | ❌                    |
| `expected_keywords`   | list[list[string]] | 📋     | Expected keywords for keyword evaluation (list of alternatives) | ❌ |
| `expected_response`   | string or list[string] | 📋       | Expected response for comparison     | ❌                    |
| `expected_intent`     | string           | 📋       | Expected intent for intent evaluation| ❌                    |
| `expected_tool_calls` | list[list[list[dict]]] | 📋 | Expected tool call sequences (multiple alternative sets) | ❌ |
| `tool_calls`          | list[list[dict]] | ❌       | Actual tool calls from API           | ✅ (if API enabled)   |
| `verify_script`       | string           | 📋       | Path to verification script          | ❌                    |
| `description`         | string           | ❌       | Human-readable label for reports (falls back to query) | ❌              |
| `openshift_agentic_run_spec` | dict      | 📋       | Inline AgenticRun spec for CRD-based agents | ❌                    |
| `expected_openshift_agentic_run_status` | dict | 📋  | Assertions to check against AgenticRun status | ❌                  |
| `expected_outcome`    | string           | 📋       | Expected outcome for AgenticRun evaluation correctness | ❌           |
| `expected_analysis_outcome` | string     | ❌       | Optional per-phase expected outcome for analysis/diagnosis | ❌     |
| `expected_execution_outcome` | string    | ❌       | Optional per-phase expected outcome for execution/actions | ❌      |
| `expected_verification_outcome` | string | ❌       | Optional per-phase expected outcome for verification | ❌           |
| `turn_metrics`        | list[string]     | ❌       | Turn-specific metrics to evaluate    | ❌                    |
| `turn_metrics_metadata` | dict           | ❌       | Turn-specific metric configuration   | ❌                    |

> 📋 **Required based on metrics**: Some fields are required only when using specific metrics

Examples
> - `expected_keywords`: Required for `custom:keywords_eval` (case insensitive matching)
> - `expected_response`: Required for `custom:answer_correctness`
> - `expected_intent`: Required for `custom:intent_eval`
> - `expected_tool_calls`: Required for `custom:tool_eval` (multiple alternative sets format)
> - `tool_calls`: Required for `custom:loop_eval` (empty list is valid: no loops). Also required for `custom:tool_eval`
> - `verify_script`: Required for `script:action_eval` (used when API is enabled)
> - `response`: Required for most metrics (auto-populated if API enabled)
> - `openshift_agentic_run_spec`: Required for `custom:openshift_agentic_run_status` (CRD-based agent workflows)
> - `expected_openshift_agentic_run_status`: Required for `custom:openshift_agentic_run_status`
> - `expected_outcome`: Required for `custom:openshift_agentic_run_evaluation_correctness`
> - `expected_analysis_outcome`, `expected_execution_outcome`, `expected_verification_outcome`: Optional per-phase outcomes for `custom:openshift_agentic_run_evaluation_correctness` (refine scoring precision)

**Multiple `expected responses`**: For metrics that include `expected_response` in their `required_fields` (defined in [`METRIC_REQUIREMENTS`](./src/lightspeed_evaluation/core/system/validator.py)), you can provide `expected_response` as a list of strings. The evaluator will test each expected response until one passes. If all fail, it returns the maximum `score` from all attempts and logs all scores with their reasons into `reason`. Note: This feature only works for metrics explicitly listed in [`METRIC_REQUIREMENTS`](./src/lightspeed_evaluation/core/system/validator.py). For other metrics (e.g. user-defined criteria), only the first item in the list will be used. See example config for multiple expected responses ([evaluation_data_multiple_expected_responses.yaml](./config/evaluation_data_multiple_expected_responses.yaml)).

#### Metrics override behavior

| Override Value | Behavior |
|---------------------|----------|
| `null` (or omitted) | Use system global metrics (metrics with `default: true`) |
| `[]` (empty list)   | Skip evaluation for this turn |
| `["metric1", ...]`  | Use specified metrics only, ignore global metrics |

#### Tool Evaluation

The `custom:tool_eval` metric supports flexible matching with multiple alternative patterns:

- **Format**: `[[[tool_calls, ...]], [[tool_calls]], ...]` (list of list of list)
- **Matching**: Tries each alternative until one matches
- **Use Cases**: Optional tools, multiple approaches, default arguments, skip scenarios, result validation
- **Empty Sets**: `[]` represents "no tools" and must come after primary alternatives
- **Result Validation**: Optionally validate tool outputs with regex patterns via the `result` field
- **Options**:
  - `ordered` (default: true) — sequence order must match when true, ignored when false
  - `full_match` (default: true) — exact 1:1 match when true, partial match when false

#### Tool Call Structure

  ```yaml
  # Multiple alternative sets format: [[[tool_calls, ...]], [[tool_calls]], ...]
  expected_tool_calls:
    - # Alternative 1: Primary approach
      - # Sequence 1
        - tool_name: oc_get
          arguments:
            kind: pod
            name: openshift-light*    # Regex patterns supported
          result: ".*Running.*"       # Optional: validate tool output (regex)
      - # Sequence 2 (if multiple parallel tool calls needed)
        - tool_name: oc_describe
          arguments:
            kind: pod
    - # Alternative 2: Different approach
      - # Sequence 1
        - tool_name: kubectl_get
          arguments:
            resource: pods
    - # Alternative 3: Skip scenario (optional)
      []  # When model has information from previous conversation
  ```

#### Tool Result Validation (Optional)

The `result` field allows validating the output returned by a tool call. This is useful for verifying that tools not only received the correct inputs but also produced the expected outputs.

- **Optional**: If `result` is not specified, result validation is skipped (only name and arguments are checked)
- **Regex Support**: Uses regex pattern matching for flexible validation
- **Use Cases**: Verify command outputs, check success/failure states, validate returned data

```yaml
# Example: Validate that a pod is in Running state
expected_tool_calls:
  - - tool_name: oc_get
      arguments:
        kind: pod
        name: nginx-.*
        namespace: default
      result: ".*Running.*"  # Verify pod status contains "Running"

# Example: Validate resource creation succeeded
expected_tool_calls:
  - - tool_name: oc_create
      arguments:
        kind: namespace
        name: test-ns
      result: ".*created"    # Verify creation was successful
```

#### Script-Based Evaluations

The framework supports script-based evaluations.
**Note: Scripts only execute when API is enabled** - they're designed to test with actual environment changes.

- **Setup scripts**: Run before conversation evaluation (e.g., create failed deployment for troubleshoot query)
- **Cleanup scripts**: Run after conversation evaluation (e.g., cleanup failed deployment)  
- **Verify scripts**: Run per turn for `script:action_eval` metric (e.g., validate if a pod has been created or not)

```yaml
# Example: evaluation_data.yaml
- conversation_group_id: infrastructure_test
  setup_script: ./scripts/setup_cluster.sh
  cleanup_script: ./scripts/cleanup_cluster.sh
  turns:
    - turn_id: turn_id
      query: Create a new cluster
      verify_script: ./scripts/verify_cluster.sh
      turn_metrics:
        - script:action_eval
```

**Script Path Resolution**

Script paths in evaluation data can be specified in multiple ways:

- **Relative Paths**: Resolved relative to the evaluation data YAML file location, not the current working directory
- **Absolute Paths**: Used as-is
- **Home Directory Paths**: Expands to user's home directory

#### Agentic Workflow Evaluation

The framework supports evaluation of event-driven agentic workflows via Kubernetes CRDs. The `openshift_agentic_run` agent type manages the full AgenticRun CR lifecycle: create, poll status, auto-approve, capture results, and cleanup.

```yaml
- conversation_group_id: full_lifecycle
  description: OOMKill remediation — full lifecycle
  setup_script: agentic/scripts/setup.sh
  cleanup_script: agentic/scripts/cleanup.sh
  turns:
    - turn_id: turn_1
      openshift_agentic_run_spec:
        request: >-
          A pod named oomkill-demo in namespace test-ns is in CrashLoopBackOff
          due to OOMKill. Analyze, fix, and verify.
        analysis: { agent: eval-default }
        execution: { agent: eval-default }
        verification: { agent: eval-default }
      expected_openshift_agentic_run_status:
        phase: Completed
        max_duration: "15m"
        execution: { phase: Succeeded }
        verification: { passed: true }
      turn_metrics:
        - custom:openshift_agentic_run_status
        - custom:openshift_agentic_run_evaluation_correctness
```

For prerequisites, configuration, assertion reference, and full examples, see **[Agentic Lightspeed Evaluation](docs/agentic_lightspeed_evaluation.md)**.

## 🔑 Authentication & Environment

### Required Environment Variables

#### For LLM as a Judge Evaluation (Always Required)
```bash
# Hosted vLLM (provider: hosted_vllm)
export HOSTED_VLLM_API_KEY="your-key"
export HOSTED_VLLM_API_BASE="https://your-vllm-endpoint/v1"

# OpenAI (provider: openai)
export OPENAI_API_KEY="your-openai-key"

# IBM Watsonx (provider: watsonx)
export WATSONX_API_KEY="your-key"
export WATSONX_API_BASE="https://us-south.ml.cloud.ibm.com"
export WATSONX_PROJECT_ID="your-project-id"

# Gemini (provider: gemini)
export GEMINI_API_KEY="your-key"

# Azure OpenAI (provider: azure)
export AZURE_API_KEY="your-azure-key"
export AZURE_API_BASE="https://your-resource.openai.azure.com/"
# AZURE_API_VERSION is optional
```

> **Note for Azure**: The `model` field should be **Azure deployment name**, not the model name (when these are different).

#### For Lightspeed Core API Integration (When `agents.enabled: true`)
```bash
# API authentication for external system (MCP)
export API_KEY="your-api-endpoint-key"
```

For `sca_stream` agents, refresh-token authentication can replace the static
`API_KEY`. Setting `SSO_REFRESH_TOKEN` enables it; access tokens are
regenerated after 80% of the server-provided `expires_in` lifetime. A positive
numeric `expires_in` value is required. Existing `API_KEY` authentication
remains unchanged when the refresh-token variable is absent.

```bash
export SSO_TOKEN_URL="https://sso.example.com/openid-connect/token"
export SSO_CLIENT_ID="your-client-id"
export SSO_REFRESH_TOKEN="your-refresh-token"
```

Keep the refresh token in the environment or a secret manager; do not place it
in evaluation YAML or logs. If SSO rotates the refresh token, the replacement
is used for subsequent refreshes.

#### For Agentic Workflow Evaluation (When using `openshift_agentic_run` agent type)
```bash
# Kubernetes cluster access
export KUBECONFIG="/path/to/your/kubeconfig"
```

> **Note:** The Agentic Lightspeed operator must be installed on the cluster and the user must have RBAC permissions for AgenticRun CRD operations in the target namespace. `oc` or `kubectl` must be available in PATH.

## 📈 Output & Visualization

### Generated Reports
- **CSV**: Detailed results with status, scores, reasons
- **JSON**: Summary statistics with score distributions
- **TXT**: Human-readable summary
- **PNG**: 4 visualization types (pass rates, score distributions, heatmaps, status breakdown)
- **Database**: Optional persistence to SQLite, PostgreSQL, or MySQL (see [Storage Configuration](#storage-configuration))
- **Langfuse / MLflow**: Optional export to observability and experiment-tracking backends (see [Storage Configuration](#storage-configuration))

### Key Metrics in Output
- **Status**: PASS/FAIL/ERROR/SKIPPED
- **Actual Reasons**: Reason for evaluation status/result
- **Score Statistics**: Mean, median, standard deviation, min/max for every metric

### Streaming Performance Metrics

When using the streaming endpoint (`agents.<name>.endpoint_type: streaming`), the framework captures additional performance metrics:

| Metric | Description |
|--------|-------------|
| `time_to_first_token` | Time in seconds from request start to first content token received |
| `streaming_duration` | Total time in seconds to receive all tokens |
| `tokens_per_second` | Output throughput (tokens generated per second, excluding TTFT) |

These metrics are included in:
- **CSV output**: Per-result columns for each metric
- **JSON output**: Per-result fields and aggregate statistics in `streaming_performance`
- **TXT output**: Aggregate statistics (mean, median, min/max) in the summary

## 🧪 Development

### Development Tools
```bash
# Install dev dependencies and git hooks
make install-deps-test

# Format code
make black-format

# Run all pre-commit checks at once (same as CI)
make pre-commit      # Runs: bandit, check-types, pyright, docstyle, ruff, pylint, black-check
# or Run each quality checks individually:
make bandit          # Security scan
make check-types     # Type check
make pyright         # Type check
make docstyle        # Docstring style
make ruff            # Lint check
make pylint          # Lint check
make black-check     # Check formatting

# Run tests
make test            # Or: uv run pytest tests --cov=src
```

## 🔧 Troubleshooting

| Issue | Solution |
|-------|----------|
| Parsing error with context-related metrics (e.g., `faithfulness`) | Increase `max_completion_tokens` in system.yaml to a higher value (e.g., 2048 or higher - depends on number of the context & size) |
| Expected changes not reflected in results (when caching is enabled) | Clear caches with the `--cache-warmup` flag, or manually delete `.caches/` folders |

**For comprehensive troubleshooting, see [Evaluation Guide - Troubleshooting](docs/EVALUATION_GUIDE.md#14-troubleshooting)**

## 📊 Web Dashboard (Proof of Concept)

An interactive web-based dashboard for visualizing and comparing evaluation results is available in the `dashboard/` directory. This is a **PoC implementation** built with React and Vite.

**See [dashboard/README.md](dashboard/README.md) for setup and usage instructions.**

## 📄 License & Contributing

This project is licensed under the Apache License 2.0. See the LICENSE file for details.

Contributions welcome - see development setup above for code quality tools.
