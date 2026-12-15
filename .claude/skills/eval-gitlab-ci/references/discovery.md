# Discovery: the repo's CI conventions

Read `.gitlab-ci.yml` and everything it `include:`s (`local:`, `project:`).
Extract these; never invent a new one where an equivalent exists.

## Conventions to extract

- `stages:` and which job sits in which stage
- Runner `tags:`
- Hidden job templates (`.foo`) for base image, caching, install steps
- The "only on relevant changes" pattern (`rules: ... changes:`)
- The manual-trigger / escape-hatch convention (`when: manual`, an MR label, a
  `SKIP_X` variable)
- Existing report wiring (`artifacts.reports.junit`, `.codequality`)

Then grep the whole repo for `lightspeed-eval`, `lightspeed_evaluation`,
`ls-eval`, `eval_data`, `evaluation-data`, `system.yaml` to confirm the paths
Step 1 named and to find any homegrown eval harness.

## The per-MR endpoint job

Two shapes are valid:

- **Separate preview job** on `merge_request_event` that exposes the URL as a
  **dotenv artifact** (`PREVIEW_URL` or equivalent), wired via
  `needs:`/`artifacts: true`. This is what the template assumes.
- **Self-provisioning** — the eval job itself builds and starts the system
  under test from the MR's checked-out source (e.g. `docker compose up`)
  before calling `lightspeed-eval`, with no separate job at all. See
  [drafting.md](drafting.md) for the `before_script` rewrite this needs.

For the separate-preview-job shape, also read that job's **`rules:`** and
compare them with the `rules:` the drafted `evaluate-mr` will carry. The
template's `needs: [{job: <DEPLOY_PREVIEW_JOB>, artifacts: true}]` is not
optional, so any merge-request pipeline that includes `evaluate-mr` but not
the preview job fails at pipeline *creation* — no jobs run at all, and the
error names the missing `needs:` target rather than the eval job. Watch for a
preview job that is `when: manual`, restricted to a narrower `changes:` list,
or skipped on draft MRs.

If the preview job cannot be guaranteed to run whenever `evaluate-mr` does,
don't pick the resolution unilaterally — put both options to the adopter:
narrow `evaluate-mr`'s `rules:` to match the preview job's, or mark the
`needs:` entry `optional: true`. The second changes behavior: the eval job
then starts with no `PREVIEW_URL` and fails the `test -n` preflight instead of
being skipped.

A job that only sets `environment.url` with no dotenv export counts as
**neither**: `environment.url` is not readable by another job, so the template
has no way to read the endpoint. Treat it as a missing prerequisite — go back
to the user and ask them to add a dotenv export of `PREVIEW_URL` to that job —
rather than drafting a job that can never populate it.

Cross-check against Step 1. If the endpoint looks static either way, go back
to the user rather than guessing.

## Runner network egress

The template's install step fetches the pinned tag from `github.com` /
`raw.githubusercontent.com` at job time. A repo whose runners sit behind a
proxy or only reach an internal package index will fail on this on day one.

Look for an existing `pip.conf`, `PIP_INDEX_URL`, or a proxy/mirror job in
`.gitlab-ci.yml` already handling this for other jobs, and call it out in the
audit if nothing does. Mirroring the tag internally is then on the repo
owners, not something this skill does.

## Three template inputs that are easy to assume wrongly

- **The agent key** in `system.yaml` under `agents:` — the sample config calls
  it `ls_api`, repos rename it. A config with **no `agents:` section at all**,
  only the older top-level `api:` block, is still valid to the framework: it
  auto-migrates an enabled `api:` into `agents.enabled`, a single `http_api`
  agent and `agents.default.agent: [http_api]`
  (`SystemConfig.migrate_api_to_agents`). The template's render step reads the
  raw YAML before any of that runs, so it rejects such a config for having no
  `agents.default.agent`. Don't paper over it by dropping the check — ask the
  owners to write the equivalent explicit block, with the preview placeholder
  in place of the endpoint:

  ```yaml
  agents:
    default:
      agent: [http_api]
    http_api:
      type: http_api
      api_base: __EVAL_API_BASE__   # <- rendered per MR by the eval job
      # ...the rest of the former api: keys, minus `enabled`
  ```

  That keeps the template's endpoint checks (every agent plus
  `agents.default.agent_config` must hold the placeholder) doing real work,
  and it is what the framework ends up with internally anyway.
- **The tag used for the fast MR subset** — check it actually exists in the
  dataset and selects cases. `dataset_gap_review discover-tags` reports
  per-tag counts directly (see [dsets-lens.md](dsets-lens.md)).
- **`json` in the `file` storage backend's `enabled_outputs`** — the gate
  reads `*_summary.json`, only written when `json` is enabled. This lives
  under `storage: [{type: file, enabled_outputs: [...]}]` in the current
  schema (`output:` is the deprecated pre-storage form, still honored as a
  fallback). If no `file` backend entry is present, the framework default
  (`csv`/`json`/`txt`) applies and `json` is on. A repo that explicitly
  narrows `enabled_outputs` to exclude `json` would burn a full judge-LLM run
  and then fail on a missing summary file — the template's preflight check
  catches this before the run starts.

## Classify gaps

- **Evaluation stage present?** Does a job install and run `lightspeed-eval`,
  and do its results gate or reach the MR — or does it just always succeed?
- **Orphaned local eval** — a Makefile target, `scripts/`, or
  `tests/evaluation/` harness with no CI job invoking it. Surface it as an
  open decision for the repo owners (migrate / run alongside / leave
  dev-only). Don't decide it unilaterally.

## Trigger paths for `evaluate-mr`

A careless `changes:` glob either over-triggers (tokens burned on a docs-only
MR) or under-triggers (eval silently skipped on a change that moves model
behavior). Sort the repo's paths into three buckets and hand them to the repo
owners rather than deciding unilaterally:

- **Always trigger** — agent/prompt code, tool/function definitions,
  retrieval/context-building logic, judge/model config, and the eval inputs
  themselves (`<DATASET_PATH>`, `<SYSTEM_CONFIG_PATH>`).
- **Never trigger** — docs, CI config unrelated to the eval job, lint/format
  config, test-only files that are not the eval dataset.
- **Ask the owners** — dependency/lockfile bumps and infra/deployment
  manifests that could silently shift behavior or the preview endpoint.

Feed the confirmed "always trigger" / "ask the owners" paths into the
`changes:` list behind `<SOURCE_PATHS_THAT_AFFECT_AGENT_BEHAVIOR>`, and report
the three-bucket table for owners to edit before merging. Default broad (any
non-doc, non-test change under the main source tree) and let the team narrow
it once they see the false-positive rate.

These same paths matter independent of rollout stage. Even in Observe mode,
where nothing blocks, an MR touching the "always trigger" bucket is the one
most worth a reviewer actually reading the posted comment for — call that out
in the audit rather than leaving every comment looking equally routine.
