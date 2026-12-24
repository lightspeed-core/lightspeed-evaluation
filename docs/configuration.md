# Lightspeed Evaluation Configuration

The system configuration is driven by YAML file. The default config file is [config/system.yaml](../config/system.yaml).

## General evaluation settings
| Setting (core.) | Default | Description |
|-----------------|---------|-------------|
| max_threads    | `50` | Maximum number of threads, set to null for Python default. 50 is OK on a typical laptop. Check your Judge-LLM service for max requests per minute |
| fail_on_invalid_data | `true` | If `false` don't fail on invalid conversations (like missing `context` field for some metrics) |
| skip_on_failure | `false` | If `true`, skip remaining turns and conversation metrics when a turn evaluation fails (FAIL or ERROR). Can be overridden per conversation in the input data yaml file. |
| cache_enabled | `false` | Global caching toggle for embeddings, agent API, and LLM judge queries. Set to `true` to reuse cached responses across runs. (_Component-level cache settings are deprecated._) |
| cache_base_dir | `".caches"` | Base directory for all evaluation caches (embeddings, agent, LLM judge). Component-specific subdirectories are appended automatically (`/llm` for LLM-as-a-judge and `/agent` for agent API calls). |

**Note:** Cached responses are stored on disk. If you enable caching, prefer using a cache directory that is not shared with other users.

### Example
```yaml
core:
  max_threads: 50
  fail_on_invalid_data: true
  skip_on_failure: false      # Set to true to stop evaluation on first failure
  cache_enabled: false        # Global cache toggle (affects all components)
  cache_base_dir: ".caches"   # Base cache directory
```

## LLM Pool

Define a centralized pool of LLM configurations for the Judge Panel feature.

> **Note:** The `llm` config below will be deprecated. New deployments should use `llm_pool` + `judge_panel`.

| Setting | Description |
|---------|-------------|
| `llm_pool.defaults.cache_dir` | Cache directory (default: `.caches/llm_cache`) (_deprecated - use `core.cache_base_dir`_) |
| `llm_pool.defaults.timeout` | Request timeout in seconds (default: `300`) |
| `llm_pool.defaults.num_retries` | Retries after the first attempt for transient LLM failures — rate limits, timeouts, connection errors, and 5xx server errors (default: `3`, so up to 4 attempts total with exponential backoff). Client errors (e.g. 400, 404, 422) are not retried; `0` makes a single attempt. Applies uniformly to all metric stacks (Ragas, DeepEval, custom). Note: `parameters.max_retries` is rejected at config load — configure retries only via `num_retries`; DeepEval structured-output handling and Ragas malformed-output re-asks may issue extra requests outside this retry budget |
| `llm_pool.defaults.parameters.temperature` | Sampling temperature |
| `llm_pool.defaults.parameters.max_completion_tokens` | Max tokens in response |
| `llm_pool.defaults.parameters.*` | Any additional provider-supported LLM parameter (e.g., `top_p`, `frequency_penalty`) |
| `llm_pool.models.<id>.provider` | LLM provider (required) |
| `llm_pool.models.<id>.model` | Model name |
| `llm_pool.models.<id>.description` | Optional human-readable description of this model configuration |
| `llm_pool.models.<id>.parameters.*` | Model-specific parameter overrides (merged with defaults, model takes priority) |

**Dynamic Parameters:** The `parameters` dict accepts any key-value pair supported by the LLM provider. Known parameters: `temperature`, `max_completion_tokens`. Unsupported parameters are silently dropped by the provider.

**Removing Defaults:** To remove an inherited default parameter, set it to `null` in the model config:
```yaml
models:
  no-temp-model:
    provider: openai
    parameters:
      temperature: null  # Removes default temperature, won't be sent to API
```

```yaml
llm_pool:
  defaults:
    cache_dir: ".caches/llm_cache"
    num_retries: 2
    parameters:
      temperature: 0.0
      max_completion_tokens: 512
  models:
    judge-4o-mini:
      provider: openai
      model: gpt-4o-mini
    judge-4.1-mini:
      provider: openai
      model: gpt-4.1-mini
      parameters:
        temperature: 0.3                # Overrides default
```

## Judge Panel

Use multiple LLMs as judges to reduce bias and improve evaluation accuracy.

| Setting | Description |
|---------|-------------|
| `judge_panel.judges` | List of model IDs from `llm_pool.models` (required) |
| `judge_panel.enabled_metrics` | Metrics using full panel (if unset, all LLM metrics use panel) |
| `judge_panel.aggregation_strategy` | How to combine judge scores: `max`, `average`, or `majority_vote` (see below) |

**Aggregation strategies** (multiple judges only; errored judges are excluded):

| Strategy | Score | Pass / fail |
|----------|-------|-------------|
| `max` (default) | Highest score | Score vs metric threshold |
| `average` | Mean of scores | Mean vs metric threshold |
| `majority_vote` | Mean of scores | **Strict majority** of judges individually meet the metric threshold — more than half must pass (Ties fail). |

```yaml
judge_panel:
  judges:
    - judge-4o-mini
    - judge-4.1-mini
  aggregation_strategy: max
  # enabled_metrics: ["ragas:faithfulness"]  # Optional: limit to specific metrics
```

**Output:** Includes aggregated score and `judge_scores` JSON array with individual results.

---

## Judge LLM configuration (legacy)

> **Deprecation notice:** The `llm` section will be replaced by `llm_pool` + `judge_panel`.

This section configures LLM. It is used when `judge_panel` is not configured (even if `llm_pool` exists).

### LLM
| Setting (llm.) | Default | Description |
|----------------|---------|-------------|
| provider | `"openai"` | LLM provider: openai, hosted_vllm, watsonx, azure, gemini |
| model | `"gpt-4o-mini"` | Model name for the provider |
| ssl_verify | `true` | Verify SSL certificates for specified provider |
| ssl_cert_file | `null` | Path to custom CA certificate file (PEM format, merged with certifi defaults) |
| temperature | `0.0` | Generation temperature |
| max_tokens |  `512` | Maximum tokens in response |
| timeout | `300` | Request timeout in seconds |
| num_retries | `3` | Retries after the first attempt for transient LLM failures (rate limits, timeouts, connection errors, 5xx); see `llm_pool.defaults.num_retries` above |
| cache_dir | `".caches/llm_cache"` | Directory with cached LLM responses (_deprecated - use `core.cache_base_dir`_) |
| cache_enabled | `true` | Is LLM cache enabled? (_deprecated - use `core.cache_enabled`_) |

Dynamic LLM parameters are only supported through `llm_pool` config. To use dynamic parameters, migrate to `llm_pool`.

**Note**: For RHAIIS, models.corp, or other vLLM-based inference servers, use the `hosted_vllm` provider configuration. `models.corp` additionally requires certificate setup via `ssl_cert_file` configuration option.

### Embeddings
Some Ragas metrics use embeddings to compute similarity between generated answers (or variants)

| Setting (embedding.) | Default | Description |
|----------------------|---------|-------------|
| provider | `"openai"` | Supported providers: `"openai"`, `"gemini"` or `"huggingface"`. `"huggingface"` downloads the model to the local machine and runs inference locally (requires optional dependencies).  |
| model | `"text-embedding-3-small"` | Model name for the provider |
| provider_kwargs | `{}` | Optional arguments for the model |
| cache_dir | `".caches/embedding_cache"` | Directory with cached embeddings (_deprecated - use `core.cache_base_dir`_) |
| cache_enabled | `true` | Is embeddings cache enabled? (_deprecated - use `core.cache_enabled`_) |

#### Remote vs Local Embedding Models

By default, lightspeed-evaluation uses **remote embedding providers** (OpenAI, Gemini) which require no additional dependencies and are lightweight to install.

**Local embedding models** (HuggingFace/sentence-transformers) are **optional** and require additional packages including PyTorch (~6GB). This is to avoid long download times and wasted disk space for users who only need remote embeddings.

To use local HuggingFace embeddings, install the optional dependencies:
```bash
# Using pip
pip install 'lightspeed-evaluation[local-embeddings]'

# Using uv
uv sync --extra local-embeddings
```

### Example
```yaml
llm:
  provider: openai
  model: gpt-4o-mini
  ssl_verify: true
  ssl_cert_file: null
  temperature: 0.0
  max_tokens: 512
  timeout: 300
  num_retries: 3
  cache_dir: ".caches/llm_cache"
  cache_enabled: true

embedding:
  provider: "openai"
  model: "text-embedding-3-small"
  provider_kwargs: {}
  cache_dir: ".caches/embedding_cache"
  cache_enabled: true
```

### Example of Gemini + Hugging Face setup
```yaml
llm:
  provider: "gemini"      # Judge-LLM Google Gemini
  model: "gemini-1.5-pro"    
  temperature: 0.0  
  max_tokens: 512  
  timeout: 120        
  num_retries: 3

embedding:
  provider: "huggingface"
  model: "sentence-transformers/all-mpnet-base-v2"
  provider_kwargs:
    device: "cpu"  # Or "cuda" for NVIDIA GPUs, "mps" for Apple silicon; omit for auto-detection
    # Optional SentenceTransformer model-loading arguments:
    # model_kwargs:
    #   trust_remote_code: true  # Only for trusted model repositories that require it
    # cache_folder: /path/to/model/cache
```

## Lightspeed API for live data generation
This section configures the inference API for generating the responses. It can be any Lightspeed-Core compatible API.
Note that it can be easily integrated with other APIs with a minimal change.

For named HTTP agents, put connection fields under `agents.<name>` with
`type: http_api`; `agents.enabled` controls live execution. The table below
also documents the legacy `api:` block. See the
[HTTP API Agent example](../README.md#http-api-agent) for the named-agent layout.

| Setting (api.) | Default | Description |
|----------------|---------|-------------|
| enabled | `"true"` |  Enable/disable API calls |
| api_base | `"http://localhost:8080"` | Base API URL |
| ssl_verify | `true` | Verify TLS certificates for OLS/HTTP-agent HTTPS connections |
| ssl_cert_file | `null` | Path to a custom CA certificate file for verification (e.g. self-signed clusters); only used when `ssl_verify` is `true` |
| endpoint_type | `"streaming"` | Endpoint type: `streaming`, `query`, `responses`, `infer`, or `sca_stream` |
| auto_approve | `null` | Automatically approve every OLS tool approval request on `endpoint_type: streaming`; other endpoints ignore configured values with a warning |
| timeout | `300` | API request timeout in seconds  |
| provider | `"openai"` | LLM provider for API queries (optional) |
| model | `"gpt-4o-mini"` | Model to use for API queries (optional) |
| no_tools | `null` | Whether to bypass tools (_deprecated - use `extra_request_params` if needed_) |
| system_prompt | `null` | Custom system prompt (optional) |
| cache_dir | `".caches/api_cache"` | Directory with cached API responses (_deprecated - use `core.cache_base_dir`_) |
| cache_enabled | `true` | Is API cache enabled? (_deprecated - use `core.cache_enabled`_) |
| mcp_headers | `null` | MCP headers configuration for authentication (see below) |
| num_retries | `3` | Additional attempts for API calls on connection failures and 429/502/503/504 responses. Read timeouts are not retried |

### OLS Chat streaming tool approvals

For an OLS Chat evaluation that must execute tools requiring approval:

```yaml
core:
  cache_enabled: false
agents:
  enabled: true
  default:
    agent: [ols-chat]
  ols-chat:
    type: http_api
    api_base: https://localhost:8443
    endpoint_type: streaming
    auto_approve: true
    ssl_verify: true
    ssl_cert_file: /etc/pki/tls/certs/cluster-ca.pem
    extra_request_params:
      mode: troubleshooting
```

`auto_approve` is also supported in the legacy `api:` block. It defaults to
`null` (unset) for HTTP agents and is independent of AgenticRun's approval setting.

**TLS verification:** the client verifies the OLS server certificate by
default (`ssl_verify: true`). For self-signed cluster certificates, set
`ssl_cert_file` to the cluster CA bundle path. Setting `ssl_verify: false`
disables verification entirely (including `ssl_cert_file`) and is allowed for
trusted test environments but logs a warning when combined with `auto_approve`:
any party able to impersonate the OLS endpoint can trigger tool approvals with
this client's credentials.

On `endpoint_type: streaming`, structured `approval_required` events are handled as follows:

- `null` or omitted: log a warning, ignore the event, and continue reading the stream.
- `true`: validate the approval ID and approve each unique ID immediately.
- `false`: fail immediately with an automatic-approval-disabled error; no rejection
  decision is sent to OLS.

Ignoring an event does not resolve the pending approval: the server may still wait
until timeout. Stream errors and incomplete responses still fail the evaluation.
Other endpoints ignore explicit `true` or `false` values with a warning, without
changing request formats or cache keys; an unset value does not trigger this warning.

Set `auto_approve` per agent (`agents.<name>.auto_approve`) or per conversation
(`agent_config.auto_approve` in the evaluation data). 

### SCA stream endpoint (`sca_stream`)

The SCA stream doesn't include tool output, so after each reply the framework fetches the turn's tool results from the SCA trace API (`/api/<version>/traces`). It uses them to fill in the tool-call arguments and the turn's `contexts`:

- **Contexts are the retrieved article text.** Each article returned by `search_knowledge_base` becomes one context, in search rank order (`1. [Title](url)` followed by the article text). An article returned by more than one search in the same turn appears once. Context-based metrics (e.g. `ragas:faithfulness`) therefore judge the response against the text the agent actually retrieved.
- **Articles are identified from structured data.** Each search result lists its articles in `citation_sources` (title, URL, score), and the output text is split only at the headers of those articles, so titles containing brackets and numbered links inside an article body are handled correctly. If `citation_sources` is missing, header lines in the text are used instead. A warning is logged when the number of parsed articles doesn't match the output's "Found N relevant article(s)" line or `citation_sources`, which usually means SCA's output format has changed.
- **Late results are re-fetched.** SCA saves trace results asynchronously, so if a search ran but the trace API returns nothing yet, the framework retries with backoff (1, 2, 4, 8 and 15 seconds). A failed trace request (HTTP or parsing error) is not retried.
- **Results are scoped to the turn.** Trace results are fetched by the turn's `trace_id`. If the stream doesn't include one, a first turn is fetched by session instead; a follow-up turn isn't, since session-wide results would include earlier turns' searches, so it gets no article contexts and a warning is logged.
- **No text means no contexts.** If a search ran but no article text arrives after the retries, the turn gets no contexts and a warning is logged. Context-based metrics then report missing data instead of scoring against URLs.
- **Contexts in the evaluation data are not used.** For `sca_stream` turns, the agent's reply always determines `contexts`. If the reply yields none, any `contexts` supplied in the evaluation data are cleared for that turn rather than kept, so responses are never scored against contexts the agent didn't retrieve. Other endpoints keep dataset contexts when the API returns none.
- **Citation URLs are a fallback.** If no search ran, `contexts` falls back to the citation URLs from the reply's `chat_widgets`.
- **Only complete responses are cached.** With agent response caching enabled, a reply is cached only if every search has its trace results, so a turn with missing evidence is fetched again on the next run. SCA cache entries use their own key prefix, so entries written before article-text contexts were introduced are not reused.
- **Article text reaches the judge.** Metrics that read contexts (e.g. `ragas:faithfulness`, `deepeval:faithfulness`, `ragas:context_*`) send the retrieved article text to the configured judge LLM. If the articles are restricted, run those metrics only with a judge approved for that content. Metrics that don't read contexts (e.g. `ragas:response_relevancy`, `custom:retrieval_eval`) don't send it.

### MCP Server Authentication

The framework supports two methods for MCP server authentication:

#### 1. New MCP Headers Configuration (Recommended)
The `mcp_headers` configuration provides a flexible way to configure authentication for individual MCP servers:

| Setting (api.mcp_headers.) | Default | Description |
|----------------------------|---------|-------------|
| enabled | `true` | Enable/disable MCP headers functionality |
| servers | `{}` | Dictionary of MCP server configurations |

For each server in `servers`, you can configure:

| Setting (api.mcp_headers.servers.<server_name>.) | Default | Description |
|---------------------------------------------------|---------|-------------|
| env_var | required | Environment variable containing the authentication token |
| header_name | `"Authorization"` | Custom header name (optional) |

#### 2. Legacy Authentication (Fallback)
When `mcp_headers.enabled` is `false`, the system falls back to using the `API_KEY` environment variable for all MCP server authentication.

### Refreshable SCA authentication

An agent with `endpoint_type: sca_stream` can use a refresh-token grant to
generate short-lived bearer tokens. This mode is opt-in: without
`SSO_REFRESH_TOKEN`, the existing static `API_KEY` behavior is unchanged.

| Environment variable | Default | Description |
|----------------------|---------|-------------|
| `SSO_TOKEN_URL` | required | HTTPS OpenID Connect token endpoint. |
| `SSO_CLIENT_ID` | required | Client ID used in the refresh-token grant. |
| `SSO_REFRESH_TOKEN` | unset | Enables managed authentication and supplies the refresh token. Store it securely. |

```bash
export SSO_TOKEN_URL="https://sso.example.com/openid-connect/token"
export SSO_CLIENT_ID="your-client-id"
export SSO_REFRESH_TOKEN="your-refresh-token"
```

The client exchanges the token on first use and refreshes it on the first
request after 80% of the server-provided `expires_in` lifetime. A positive
numeric `expires_in` value is required. The same token is used for the SCA chat
stream and trace lookup. Refresh-token values and access-token values are never
logged. When SSO returns a replacement refresh token, it is retained for
subsequent requests; otherwise, the current refresh token is preserved.

### API Modes

#### With API Enabled (`agents.enabled: true`)
- **Live data generation**: Queries are sent to external API
- **Dynamic responses**: `response` and `tool_calls` fields populated by API
- **Conversation context**: Conversation context is maintained across turns
- **Authentication**: Use `API_KEY` environment variable
- **Data persistence**: Saves amended `response` and `tool_calls` to the output data file in the output directory so it can be re-used with API option disabled

#### With API Disabled (`agents.enabled: false`)
- **Static data mode**: Use pre-filled `response` and `tool_calls` from the input data
- **Faster execution**: No external API calls -- LLM as a judge are still called
- **Reproducible results**: Same response data used across runs

### Agent descriptions and multi-agent runs

Named agent configurations accept an optional `description` field for human-readable identification. LLM pool model entries also accept optional `description`; neither field changes evaluation behavior.

When `agents.default.agent` contains multiple agent names, the runner evaluates the configured MxN matrix. Set `repeat` for repeated trials and `parallel` to choose concurrent execution. See [Behavioral Evaluation (MxN)](behavioral_evaluation.md) for live API requirements, data selection, reports, and statistical caveats.

### Example

#### Example Configuration

```yaml
agents:
  enabled: true
  default:
    agent: ols_api
  ols_api:
    type: http_api
    api_base: http://localhost:8080
    endpoint_type: streaming
    timeout: 300
    provider: openai
    model: gpt-4o-mini
    system_prompt: null
    num_retries: 3
    extra_request_params:
      mode: troubleshooting
    # MCP Server Authentication Configuration
    mcp_headers:
      enabled: true                     # Enable MCP headers functionality
      servers:                          # MCP server configurations
        filesystem-tools:
          env_var: API_KEY              # Environment variable containing the token/key
        another-mcp-server:
          env_var: ANOTHER_API_KEY      # Use a different environment variable
```

#### Lightspeed Stack API Compatibility

**Important Note for lightspeed-stack API users**: To use the MCP headers functionality with the lightspeed-stack API, you need to modify the `llama_stack_api/openai_responses.py` file in your lightspeed-stack installation:

In the `OpenAIResponsesToolMCP` class, change the `authorization` parameter's `exclude` field from `True` to `False`:

```python
# In llama_stack_api/openai_responses.py
class OpenAIResponsesToolMCP:
    authorization: Optional[str] = Field(
        default=None,
        exclude=False  # Change this from True to False
    )
```

This change allows the authorization headers to be properly passed through to MCP servers.

## Metrics
Metrics are enabled globally (as described below) or within the input data for each individual conversation or individual turn (question/answer pair). To enable a metrics globally you need to set `default` meta data attribute to `true`

Metrics metadata are optional attributes for a given metric. Typically it contains the following:
- `default` -- `true` or `false`, Is this metric is applied by default when no turn_metrics specified?
- `threshold` -- numerical value, if the returned metric value is greater or equal than the threshold the metric
is marked a `PASS` in the results. If the returned metric value is lower it is marked as `FAIL`.
In case of error it is marked `ERROR`.
- `description` -- Description of the metric.

For **user-defined criteria** metrics (`geval:...`), you can define custom evaluation criteria without code changes. These use DeepEval’s GEval under the hood:

- **`criteria`** (required): Natural-language description of what to evaluate. Used to generate evaluation steps when `evaluation_steps` is not provided.
- **`evaluation_params`**: List of field names to include (e.g. `query`, `response`, `expected_response`). Auto-detect is not supported.
- **`evaluation_steps`** (optional): List of step-by-step instructions the LLM judge follows. If omitted, steps are generated from `criteria`. When provided together with `rubrics`, both are used: steps define how to evaluate, rubrics define score-range boundaries; neither overrides the other.
- **`rubrics`** (optional): List of `{ score_range: [min, max], expected_outcome: "..." }`. Score range is 0–10 inclusive; non-overlapping ranges are validated. Confines the judge’s output to these ranges. The final score is normalized to a 0–1 range.

User-defined criteria metrics return a score in **[0, 1]**. Set `verbose: true` to include available DeepEval judge diagnostics in `judge_scores[].verbose_logs`; this may include criteria, steps, or rubric text.

For **`custom:loop_eval`**, additional keys control exact repeats and same-tool thrashing:

- **`exact_loop_threshold`** (default `3`): Consecutive identical tool name + arguments that count as an exact loop.
- **`soft_loop_threshold`** (default `3`): Consecutive same tool name with any arguments that count as thrashing.
- **`threshold`** (default `1.0`): Score at or above this is PASS. `1.0` means any detected loop fails.

Detection is performed within each turn. Tool-call sequences are not concatenated across turns; the conversation score uses the worst per-turn finding.

```yaml
metrics_metadata:
  turn_level:
    "custom:loop_eval":
      threshold: 1.0
      exact_loop_threshold: 3
      soft_loop_threshold: 3
      default: false
```

By default no metrics are computed (`default` is set to `false`).

| Setting (metrics_metadata.) | Description |
|-----------------------------|-------------|
| turn_level | Turn level metrics metadata |
| conversation_level | Conversation level metrics metadata |

### Example
For complete example with all metrics see the default config file [config/system.yaml](../config/system.yaml).
```yaml
# Metrics Configuration with thresholds and defaults
metrics_metadata:
  turn_level:
    "ragas:response_relevancy":
      threshold: 0.8
      description: "How relevant the response is to the question"
      default: true   # Used by default when turn_metrics is null

    "ragas:faithfulness":
      threshold: 0.8
      description: "How faithful the response is to the provided context"
      default: false  # Only used when explicitly specified in the input data
  
  conversation_level:
    "deepeval:conversation_completeness":
      threshold: 0.8
      description: "How completely the conversation addresses user intentions"
```

## Quality Score

Compute an aggregated quality score from selected metrics using weighted averaging.

| Setting (quality_score.) | Default | Description |
|--------------------------|---------|-------------|
| metrics | required | List of metric identifiers (must be defined in metrics_metadata) |
| default | `false` | If `true`, auto-enable all listed metrics globally |

**Validation**: Metrics must exist in `default_turn_metrics_metadata` or `default_conversation_metrics_metadata`. Invalid metrics fail at config load time.

**Calculation**: Weighted average where each metric's weight = its sample_count / total_samples.

### Example
```yaml
# Define metrics
metrics_metadata:
  turn_level:
    "ragas:faithfulness":
      threshold: 0.7
    "ragas:answer_relevancy":
      threshold: 0.8

# Configure quality score
quality_score:
  metrics:
    - "ragas:faithfulness"
    - "ragas:answer_relevancy"
  default: true  # Auto-enable these metrics
```

## Storage
Lightspeed Evaluation can persist results to files, databases, and optional observability backends (Langfuse, MLflow). The `storage` section configures one or more storage backends.

### File Backend
The file backend generates CSV, JSON, and TXT reports.

| Setting (storage[type="file"].) | Default | Description |
|---------------------------------|---------|-------------|
| type | `"file"` | Backend type (required) |
| output_dir | `"./eval_output"` | Directory for output files |
| base_filename | `"evaluation"` | Prefix for output filenames |
| enabled_outputs | `["csv", "json", "txt"]` | Output types to generate |
| csv_columns | all listed below | Columns to include in CSV |
| summary_config_sections | `["llm", "embedding", "api"]` | Config sections in summary |

### Database Backend (Optional)
Save results to a database for querying and analysis. Supports SQLite, PostgreSQL, and MySQL.

| Setting (storage[type="sqlite/postgres/mysql"].) | Default | Description |
|--------------------------------------------------|---------|-------------|
| type | required | `"sqlite"`, `"postgres"`, or `"mysql"` |
| database | required | Database name or file path (SQLite) |
| table_name | `"evaluation_results"` | Table name for results |
| host | required* | Database host (*required for postgres/mysql) |
| port | default per type | Database port (5432 for postgres, 3306 for mysql) |
| user | required* | Database user (*required for postgres/mysql) |
| password | required* | Database password (*required for postgres/mysql) |

> **Note:** Database storage is incremental - results are saved as each conversation completes. Storage failures are logged as warnings but don't stop the evaluation.

### Langfuse Backend (Optional)
Export evaluation scores to [Langfuse](https://langfuse.com) for observability, analytics, and score tracking.

**Unified export (always):**
- One **per-turn** trace per unique `(conversation_group_id, turn_id)` with CSV-shaped metadata (written incrementally on each conversation `save_run`)
- One numeric score per metric result on that turn trace (metadata = full CSV row / `SUPPORTED_CSV_COLUMNS`)
- One **run-level aggregate** span at finalize with `aggregate/*` scores plus `eval_status` / `eval/success` from the evaluation outcome

**Optional `dataset_name`:** Also links the same per-turn traces into a [Langfuse Dataset](https://langfuse.com/docs/evaluation/experiments/datasets) **run** (visible under **Datasets → Runs**):
- Upserts one Dataset **item** per turn (stable input / expected output)
- Creates one Dataset **run** named `{run_label}__{run_id_prefix}`
- Creates one **run item** per turn linking the item to the turn trace

Reuse the same `dataset_name` across evaluations to compare two runs side-by-side in the Runs tab. Omit `dataset_name` (or leave it blank) to keep traces, scores, and aggregates without Dataset linking.

Requires the Langfuse SDK v4:
```bash
# Using pip
pip install 'lightspeed-evaluation[langfuse]'

# Using uv
uv sync --extra langfuse
```

| Setting (storage[type="langfuse"].) | Default | Description |
|-------------------------------------|---------|-------------|
| type | `"langfuse"` | Backend type (required) |
| host | `null` | Langfuse API host URL (falls back to `LANGFUSE_HOST` env var) |
| public_key | `null` | Langfuse public key (falls back to `LANGFUSE_PUBLIC_KEY` env var) |
| secret_key | `null` | Langfuse secret key (falls back to `LANGFUSE_SECRET_KEY` env var) |
| dataset_name | `null` | Optional Langfuse Dataset name. When set, also upserts items and creates a Dataset **run** (Datasets → Runs) linking the same per-turn traces. Blank/whitespace is treated as unset. |

> **Credentials:** Configure credentials via environment variables (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST`) or inline in the YAML config. Environment variables are the recommended approach — inline config fields take precedence when set.
> **Score handling:** Results with a numeric score (PASS/FAIL) are exported as `NUMERIC` scores on the turn trace. Results without a score (`score=None`, e.g. ERROR/SKIPPED) are skipped. Run-level `aggregate/*` scores and `eval/success` are written at finalize from the evaluation outcome. All Langfuse errors (including dataset link failures) are logged but never abort the evaluation; per-turn export and aggregates continue when Dataset linking fails.
> **Dataset comparison:** Keep the same `dataset_name` (for example `eval-baseline-v1`) across evaluations. Each evaluation becomes a separate run under **Datasets → Runs** (run names include a short `run_id` suffix). Open two runs to compare scores and CSV fields.

### Example: Langfuse via Environment Variables
```yaml
storage:
  - type: "file"
    output_dir: "./eval_output"
  - type: "langfuse"
```
```bash
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export LANGFUSE_HOST="https://cloud.langfuse.com"
```

### Example: Langfuse with Inline Credentials
```yaml
storage:
  - type: "file"
    output_dir: "./eval_output"
  - type: "langfuse"
    host: "https://cloud.langfuse.com"
    public_key: "pk-lf-..."
    secret_key: "sk-lf-..."
```

### Example: Langfuse with Optional Dataset Run Export
```yaml
storage:
  - type: "file"
    output_dir: "./eval_output"
  - type: "langfuse"
    host: "https://cloud.langfuse.com"
    # Also creates Dataset items + a Dataset run (compare under Datasets → Runs)
    dataset_name: "eval-baseline-v1"
```

Run evaluation twice against the same `dataset_name` (for example baseline vs candidate model). In Langfuse open **Datasets → eval-baseline-v1 → Runs** and select both runs to compare.

### MLflow Backend (Optional)
Export evaluation metrics, traces, and results to [MLflow](https://mlflow.org) for experiment tracking and comparison. Creates one MLflow run per evaluation run, logs metrics incrementally as each result arrives, and writes aggregates plus a results table at finalize.

Requires MLflow (`mlflow>=3.18.0`):
```bash
# Using pip
pip install 'lightspeed-evaluation[mlflow]'

# Using uv
uv sync --extra mlflow
```

| Setting (storage[type="mlflow"].) | Default | Description |
|-----------------------------------|---------|-------------|
| type | `"mlflow"` | Backend type (required) |
| tracking_uri | `null` | MLflow tracking server URI (falls back to `MLFLOW_TRACKING_URI` env var) |
| experiment_name | `"lightspeed_evaluation"` | MLflow experiment name to log runs under |

> **Tracking URI:** Set `tracking_uri` in YAML or via `MLFLOW_TRACKING_URI`. The YAML field takes precedence when set. If neither is set, MLflow uses its default local tracking store.
> **MLflow 3 local-store upgrade:** MLflow 3 does not enable the legacy FileStore by default. If an existing `./mlruns` FileStore is selected without a tracking URI, MLflow initialization can fail and this backend will not export data for that run. Follow the official [FileStore migration guide](https://mlflow.org/docs/latest/self-hosting/migrate-from-file-store) to migrate to a database backend (for example `mlflow migrate-filestore --source ./mlruns --target sqlite:///mlflow.db`), then configure `tracking_uri` accordingly. Pay attention to the guide's prerequisites — stop all writers before migrating, migrate into a fresh target, and retain access to the original artifact locations, since migration copies metadata only. As a temporary compatibility option, `MLFLOW_ALLOW_FILE_STORE=true` re-enables the FileStore for the process that opens it; prefer migration for ongoing use.
> **Error handling:** All MLflow SDK errors are caught and logged. MLflow failures never abort the evaluation pipeline; a failed backend initialization means that run's MLflow exports are skipped.

#### What is logged

| Logged item | When | Details |
|-------------|------|---------|
| **Incremental metrics** | Each result (`save_result` / `save_run`) | Per-metric score, pass/fail, latency, execution time, token usage, judge scores, streaming metrics — logged with an MLflow `step` index |
| **Per-result traces** | Each result | One span via `start_span()` with inputs (query, response, expected values), outputs (result, score, reason), and attributes (tokens, latency, metadata) |
| **Results table** | Finalize | Artifact `evaluation_results.json` — one row per evaluation result |
| **Aggregates** | Finalize | Overall and per-metric `mean_score`, `pass_rate`, `mean_latency`, total token counts |
| **`eval_status` tag** | Initialize → Finalize | `running` at start; `complete` (FINISHED) or `failed` (FAILED) at end |
| **Registered models** | Finalize | Judge, embedding, and agent models registered as `provider>model` (`>` replaces `/` because MLflow disallows `/` and `:` in registered model names) |

Results with `score=None` (ERROR/SKIPPED) are skipped from numeric scoring, but pass/fail status is still logged.

> **Sensitive data:** Per-result traces and the results table include queries, responses, expected values, reasons, and related metadata. That content may contain PII, secrets, or other confidential data. Treat your MLflow tracking store as a sensitive system: restrict access, apply retention/deletion policies appropriate for your environment, and redact or sanitize evaluation datasets before export when needed. There is no built-in redaction or per-field opt-out — omit the `mlflow` storage backend if you must not send evaluation content to MLflow.

#### Viewing results in the MLflow UI

Start the UI (local tracking) with:

```bash
mlflow ui
# If using a tracking server, open its UI at $MLFLOW_TRACKING_URI
# (do not pass a remote HTTP tracking URI to --backend-store-uri)
```

If you migrated a legacy `./mlruns` FileStore to a database (see the MLflow 3 local-store upgrade note above), the `mlruns` directory still exists, so bare `mlflow ui` selects the FileStore and fails unless the compatibility flag is set. Point the UI at the migrated database instead, for example `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Then open the experiment and run to inspect:

| UI area | What to look for |
|---------|------------------|
| **Metrics** | Incremental series (`score/<metric>`, `pass/<metric>`, …) and finalize aggregates (`aggregate/mean_score`, `aggregate/pass_rate`, …) |
| **Traces** | Per-result spans with query/response inputs and score/reason outputs |
| **Artifacts** | `evaluation_results.json` table; logged models (flat names starting with `registered_models_`) appear under the run's Models tab |
| **Tags** | `eval_status` (`running` / `complete` / `failed`) |
| **Registered models** | Entries named `provider>model` linked to the eval run |

### Tracking URI examples

Set the tracking server either in YAML or via environment variable (YAML takes precedence):

```yaml
tracking_uri: "http://localhost:5000"
```

```bash
export MLFLOW_TRACKING_URI="http://localhost:5000"
```

### Output types

| Output type (in `enabled_outputs`) | Description |
|------------------------------------|-------------|
| csv | Detailed results CSV |
| json | Summary JSON with statistics |
| txt | Human-readable summary |

### CSV columns configuration
| CSV column name | Description |
|-----------------|-------------|
| conversation_group_id | Conversation group id |
| tag | Tag(s) for grouping and filtering conversations (string or list of strings; stored as JSON array) |
| turn_id | Turn id |
| metric_identifier | Metric name |
| result | Result -- PASS/FAIL/ERROR/SKIPPED |
| score | Score returned by the metric |
| threshold | Threshold from the setup |
| reason | Human readable description of the result |
| query | Original input query |
| response | Original input response (could be generated by Lightspeed Core API) |
| execution_time | Total time for processing the metric |
| api_input_tokens | Number of input tokens used in API call (see below) |
| api_output_tokens | Number of output tokens from API call (see below) |
| judge_llm_input_tokens | Number of input tokens used by Judge LLM |
| judge_llm_output_tokens | Number of output tokens from Judge LLM |
| embedding_tokens | Number of tokens used for embedding calls |
| tool_calls | Tool calls made during the turn (JSON format) |
| contexts | Context documents used for evaluation |
| expected_response | Expected response for comparison |
| expected_intent | Expected intent for intent evaluation |
| expected_keywords | Expected keywords for keyword matching |
| expected_tool_calls | Expected tool calls for tool evaluation |
| metric_metadata |  Metric level metadata (excluding threshold & metric_identifier)|

For **turn-level** metrics, `api_input_tokens` and `api_output_tokens` reflect the token usage for that specific turn’s API call. For **conversation-level** metrics, these values are the **sum of token usage across all turns** in the conversation.

> **Note:** The `api_input_tokens` and `api_output_tokens` columns repeat the same value for every metric row belonging to the same turn (or conversation). Summing these columns across all CSV rows will **over-count**. For accurate API token totals, use the summary statistics in the JSON or TXT reports.

### Example: File Backend Only
```yaml
storage:
  - type: "file"
    output_dir: "./eval_output"
    base_filename: "evaluation"
    enabled_outputs:
      - "csv"
      - "json"
      - "txt"
    csv_columns:
      - "conversation_group_id"
      - "turn_id"
      - "metric_identifier"
      - "result"
      - "score"
      - "reason"
```

### Example: File + SQLite Database
```yaml
storage:
  - type: "file"
    output_dir: "./eval_output"
    base_filename: "evaluation"
    enabled_outputs:
      - csv
      - json
  - type: "sqlite"
    database: "./eval_results.db"
    table_name: "evaluation_results"
```

### Example: File + PostgreSQL Database
```yaml
storage:
  - type: "file"
    output_dir: "./eval_output"
  - type: "postgres"
    database: "evaluations"
    host: "localhost"
    port: 5432
    user: "admin"
    password: "secret"
```

### Example: File + MLflow
```yaml
storage:
  - type: "file"
    output_dir: "./eval_output"
  - type: "mlflow"
    tracking_uri: "http://localhost:5000"
    experiment_name: "lightspeed_evaluation"
```

## Visualization of the results
Several output graphs summarizing output results are provided. The graphs are generated by `matplotlib`.
Note, in some specific cases the generation is slowed down by connecting `matplotlib` to the local X-server.
To workaround this set `DISPLAY` variable to some non-existing value.

| Setting (visualization.) | Default | Description |
|--------------------------|---------|-------------|
|  figsize | `[12, 8]` | Graph size (width, height) in inches |
|  dpi | 300 | The resolution of the figure in dots-per-inch. |
|  enabled_graphs | all listed in the table below | List of the graphs to generate |

### Enabled graphs configuration
| Graph name | Description |
|-----------------|-------------|
| pass_rates | Pass rate bar chart |
| score_distribution | Score distribution box plot |
| conversation_heatmap | Heatmap of conversation performance |
| status_breakdown | Pie chart for pass/fail/error breakdown |

### Example
```yaml
visualization:
  figsize: [12, 8]
  dpi: 300
  enabled_graphs:
    - "pass_rates"
    - "score_distribution"
    - "conversation_heatmap"
    - "status_breakdown"
```
## Environment
The `environment:` block sets environment variables while loading the
system config — a single place for variables your setup needs. The
framework also sets these defaults automatically; entries here override
them key-by-key or add new variables:

| Default | Purpose |
|---------|---------|
| `DEEPEVAL_TELEMETRY_OPT_OUT=YES` | DeepEval (deepeval/geval metrics): disable telemetry |
| `RAGAS_DO_NOT_TRACK=true` | Ragas (ragas metrics): disable usage tracking |
| `SSL_CERTIFI_BUNDLE` | Generated certificate bundle (from `llm.ssl_cert_file`, `llm_pool` model CAs, and `SSL_CERT_FILE`; included when the effective `ssl_verify` is true, which is the default) |

```yaml
environment:
  RAGAS_DO_NOT_TRACK: "false"    # override a default
  MY_CUSTOM_VAR: "x"             # add a variable
```

> **Note:** this capability is currently inconsistent (see
> [#343](https://github.com/lightspeed-core/lightspeed-evaluation/issues/343)):
> entries apply only on the first config load per process, and overrides
> may not carry into parallel behavioral workers. Use this block to
> override framework defaults (a shell export is overwritten when the
> config loads); for other variables — which some libraries read before
> the config loads — export them in the shell before running the CLI:

```bash
export HF_HUB_OFFLINE=1             # Hugging Face offline mode
export TRANSFORMERS_OFFLINE=1       # Transformers offline mode
export LITELLM_LOG=ERROR            # LiteLLM: suppress verbose logging
export MLFLOW_DISABLE_AGENT_HINT=1  # MLflow: silence agent-hint banner
export SSL_CERT_FILE=/path/ca.pem   # custom CA for the certificate bundle
```

## Logging
Logging is highly configurable even for specific Python packages. Possible logging levels are:
- DEBUG, INFO, WARNING, ERROR, CRITICAL

| Setting (logging.) | Default | Description |
|--------------------|---------|-------------|
| source_level | `INFO` | Source code logging level |
| package_level | `ERROR` | Package logging level (imported libraries) |
| log_format | `"%(asctime)s - %(name)s - %(levelname)s - %(message)s"` | Log format and display options |
| show_timestamps | `true` | Show timestamps in logging messages? |
| package_overrides | none | List of specific package log levels (override package_level for specific libraries) |

### Example
```yaml
logging:
  source_level: INFO
  package_level: ERROR
  log_format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
  show_timestamps: true
  package_overrides:
    httpx: ERROR
    urllib3: ERROR
    requests: ERROR
    matplotlib: ERROR
    LiteLLM: WARNING
    DeepEval: WARNING
    ragas: WARNING
```
