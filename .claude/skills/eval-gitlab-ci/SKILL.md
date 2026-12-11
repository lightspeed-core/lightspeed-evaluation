---
name: eval-gitlab-ci
description: Use when a GitLab CI repo should run lightspeed-eval on merge requests. Audits .gitlab-ci.yml for a missing evaluation stage and drafts the job plus a results-gating script for human review. GitLab CI only.
---

# eval-gitlab-ci: Add an Evaluation Stage to GitLab CI

Audit a repo's GitLab CI config for a missing `lightspeed-eval` stage, then
draft the job and its gating script. Everything produced is a draft for a
human-reviewed MR — this skill never opens, pushes, or merges anything, and
every job it drafts runs on the target repo's own runners and secrets.

Scope: draft `evaluate-mr` only — the fast, tagged-subset run against the
MR's own endpoint. Nothing else.

GitLab CI only. No GitHub Actions / Jenkins / Tekton translation.

## Invocation

`/eval-gitlab-ci [path]` — defaults to the current directory. If there is no
`.gitlab-ci.yml` (or an `include:`d equivalent), say so and stop.

## Step 1 — Confirm three prerequisites before reading the repo

Ask all three up front, before spending tokens on discovery. Don't infer an
answer, and don't accept "we could build one."

1. **Curated evaluation dataset** — "Where does your evaluation dataset live,
   and has your team curated and reviewed it?" May live in another repo.
2. **Evaluation configuration** — "Where does your `system.yaml` live?"
3. **Per-MR evaluation endpoint** — "Does opening an MR provision a live
   environment that `lightspeed-eval` can run against, built from the MR's own
   changes?" This can be a separate `deploy-preview`-style job, or the eval job
   itself standing up the system under test (e.g. `docker compose up` against
   the MR's checked-out source) before invoking `lightspeed-eval`. A static
   staging or prod URL is not tied to the MR's own changes and does not count.

**If any of the three is missing, unknown, or only an idea: stop here.** Report
the blocked table from [Output](#output) and end the run. Never substitute
offline mode, placeholder data, or a static non-MR endpoint to keep going —
`lightspeed-eval` needs real curated data to score against and the actual
proposed change to score. Point the user at the `eval-init` skill for a
dataset or config, or at their deployment tooling for a preview environment.

## Step 2 — Discover the repo's conventions

Read `.gitlab-ci.yml` and everything it `include:`s (`local:`, `project:`).
Extract these; never invent a new one where an equivalent exists:

- `stages:` and which job sits in which stage
- Runner `tags:`
- Hidden job templates (`.foo`) for base image, caching, install steps
- The "only on relevant changes" pattern (`rules: ... changes:`)
- The manual-trigger / escape-hatch convention (`when: manual`, an MR label, a
  `SKIP_X` variable)
- Existing report wiring (`artifacts.reports.junit`, `.codequality`)
- The job provisioning the per-MR endpoint. Two shapes are both valid: a
  separate `environment:` block or `deploy-preview`-style job on
  `merge_request_event` that exposes the URL (dotenv artifact,
  `environment.url`); or the eval job itself building and starting the system
  under test from the MR's checked-out source (e.g. a `docker compose up`
  step) before calling `lightspeed-eval`, with no separate job at all. Cross-
  check against Step 1; if the endpoint looks static either way, go back to
  the user rather than guessing.

Then grep the whole repo for `lightspeed-eval`, `lightspeed_evaluation`,
`ls-eval`, `eval_data`, `evaluation-data`, `system.yaml` to confirm the paths
Step 1 named and to find any homegrown eval harness.

Confirm two template inputs that are easy to assume wrongly:

- the agent key in `system.yaml` under `agents:` (the sample config calls it
  `ls_api`, repos rename it)
- the tag used for the fast MR subset — check it actually exists in the dataset

## Step 3 — Classify gaps

- **Evaluation stage present?** Does a job install and run `lightspeed-eval`,
  and do its results gate or reach the MR — or does it just always succeed?
- **Orphaned local eval** — a Makefile target, `scripts/`, or
  `tests/evaluation/` harness with no CI job invoking it. Surface it as an open
  decision for the repo owners (migrate / run alongside / leave dev-only).
  Don't decide it unilaterally.

## Step 4 — Four facts that drive the draft

These are behavioral and worth stating; for installation details, config keys,
and metric options read the framework's own `README.md` and `docs/` rather
than trusting a restatement here.

1. **The exit code lies.** `lightspeed-eval` returns 0 whenever a run
   *completes*, regardless of pass rate (`runner/evaluation.py`'s `main()`
   returns `0 if summary is not None else 1`). A bare CLI invocation never
   fails on a quality regression — it must be paired with a gating step.
2. **Installing needs two commands.** `pip install --no-deps git+…@<tag>`
   installs the package *without any dependencies*; it must be followed by
   `pip install -r …/requirements.txt` (or an extras variant). One command
   alone yields a CLI that dies on import. Always pin a release tag — judge
   prompts and metric definitions change between releases, which moves scores
   on their own.
3. **`system.yaml` does not expand environment variables.** It is read with a
   plain `yaml.safe_load`. A per-MR endpoint URL is runtime-known, so the job
   must render a copy of the config (the template uses a `__EVAL_API_BASE__`
   placeholder and `sed`) before invoking the CLI. The endpoint lives under
   `agents:` — `agents.<name>.api_base`, with `agents.enabled: true` — and the
   token comes from the `API_KEY` environment variable.
4. **Two different scales.** `pass_rate` and `error_rate` in `*_summary.json`
   are percentages (0–100). `quality_score` in `*_quality_report.json` is a
   weighted mean of metric scores (0–1). Never gate both on one number.

Report files land in `--output-dir`, timestamp-prefixed, so a gate must glob
rather than assume a fixed name: `*_summary.json` (overall plus
`by_metric` / `by_conversation` / `by_tag`), `*_quality_report.json` (only if
`quality_score` is configured), `*_detailed.csv` (one row per evaluation).

## Step 5 — Decide what should trigger `evaluate-mr`

A careless `changes:` glob either over-triggers (tokens burned on a docs-only
MR) or under-triggers (eval silently skipped on a change that moves model
behavior). Using Step 2's discovery, sort the repo's paths into three buckets
and hand them to the repo owners rather than deciding unilaterally:

- **Always trigger** — agent/prompt code, tool/function definitions,
  retrieval/context-building logic, judge/model config, and the eval inputs
  themselves (`<DATASET_PATH>`, `<SYSTEM_CONFIG_PATH>`).
- **Never trigger** — docs, CI config unrelated to the eval job, lint/format
  config, test-only files that are not the eval dataset.
- **Ask the owners** — dependency/lockfile bumps and infra/deployment
  manifests that could silently shift behavior or the preview endpoint.

Feed the confirmed "always trigger" / "ask the owners" paths into the
`changes:` list behind `<SOURCE_PATHS_THAT_AFFECT_AGENT_BEHAVIOR>`, and report
the three-bucket table in [Output](#output) for owners to edit before merging.
Default broad (any non-doc, non-test change under the main source tree) and
let the team narrow it once they see the false-positive rate.

These same paths matter independent of rollout stage (see Step 7). Even in
Observe mode, where nothing blocks, an MR touching the "always trigger" bucket
is the one most worth a reviewer actually reading the posted comment for —
call that out in the audit rather than leaving every comment looking equally
routine.

## Step 6 — Draft the stage

Copy, don't retype:

- [`templates/gitlab-ci-evaluate.yml`](templates/gitlab-ci-evaluate.yml) — the
  job definitions
- [`scripts/gate_eval_results.py`](scripts/gate_eval_results.py) — the gate,
  stdlib-only; drop it at `scripts/ci/gate_eval_results.py` in the target repo

Fill every `<PLACEHOLDER>` from Step 1's answers, Step 2's discovery, and
Step 5's trigger-path classification, never from a previous run against a
different repo. Where discovery was inconclusive, leave the placeholder with
an explicit `TODO` rather than guessing. Place the stage between functional
tests and release/build, named to fit the existing `stages:` list.

The template's `needs: [job: <DEPLOY_PREVIEW_JOB>]` wiring assumes a separate
deploy-preview job exposes `PREVIEW_URL` via a dotenv artifact. If Step 1/2
found the self-provisioning shape instead (the eval job builds and starts the
system under test itself), drop that `needs:` block and move the provisioning
steps (e.g. `docker compose up`, a liveness poll) into `evaluate-mr`'s own
`before_script`/`script`, using the MR's own checked-out source rather than a
separately deployed artifact.

Credentials the template expects the repo owners to supply, all masked:
`API_KEY` for the preview endpoint, a judge-LLM credential (reuse whatever
LLM-provider secret or WIF the pipeline already has; only ask for a new
variable if nothing is reusable), and `GITLAB_EVAL_TOKEN` with `api` scope if
MR comments are wanted. This skill never picks, provisions, or stores a secret.

`CI_JOB_TOKEN` cannot post MR notes — the notes endpoint is not on its
allowlist — which is why the comment feature needs its own token and degrades
to a warning when absent.

This draft is `evaluate-mr` only. Don't draft a full-dataset manual run or a
release-branch job even if the repo's rules/variables would make them easy to
add — out of scope for this skill.

## Step 7 — Rollout: Observe → Advise → Enforce

Most teams getting `evaluate-mr` for the first time have no eval history at
all. Don't draft straight into a blocking gate — the template defaults to the
first of three stages, named explicitly so the audit and the team share
vocabulary for "what stage are we at":

1. **Observe** (what the draft ships with) — `--report-only` makes the gate
   always exit 0; `--post-mr-comment` still posts pass rate, error rate, and
   quality score on every MR. Nothing blocks, but the team starts seeing what
   the system's numbers normally look like, and reviewers get a concrete
   signal on MRs touching the "always trigger" paths from Step 5. This stage
   is the point: it is how a team with zero eval history gets one.
2. **Advise** — remove `--report-only` from `evaluate-mr`'s script. The gate
   can now actually fail the job, but it keeps `allow_failure: true`, so
   GitLab shows a warning on the MR widget without blocking merge. Move here
   once Observe has produced enough comments that `--min-pass-rate` /
   `--max-error-rate` reflect the system's real behavior instead of a guess.
3. **Enforce** — flip `allow_failure: false`. Only once Advise-stage breaches
   have consistently lined up with real regressions rather than judge noise.

Tell the user which stage the draft is in and what the next step's edit looks
like — don't silently jump ahead to Advise or Enforce even if a threshold
seems obvious.

Regardless of stage:

- Pin the judge-LLM temperature to 0. An absolute pass-rate floor is already a
  blunt gate for a non-deterministic judge; don't stack sampling variance on
  top of the live endpoint's own run-to-run variance.
- Temperature 0 only removes noise the judge itself adds. It does nothing for
  metrics where the noise comes from the system under test's own run-to-run
  variance instead — e.g. an agent that doesn't call the same tools, in the
  same order, on every run of an identical prompt. Deterministic/programmatic
  metrics such as `custom:tool_eval` aren't judge-based at all (no LLM, no
  temperature to pin); whether they require exact order or an exact full match
  is a per-metric config choice (`ordered`, `full_match`), not something this
  skill should assume either way.
- Watch the error rate separately from the pass rate. Errors are excluded from
  `quality_score` rather than penalised by it, so a broken run can report a
  healthy score.
- Every MR run spends judge-LLM tokens. Keep the MR subset small and keep
  `interruptible: true`.

## Output

If any prerequisite is unconfirmed, report only this and stop:

```
## Eval GitLab CI Audit — <repo>

**Blocked: missing prerequisite(s)**

| Prerequisite | Status | Evidence |
|---|---|---|
| Curated eval dataset | CONFIRMED/MISSING | <path, or "not found / not curated"> |
| Evaluation configuration | CONFIRMED/MISSING | <path, or "not found"> |
| Per-MR evaluation endpoint | CONFIRMED/MISSING | <job/URL pattern, or "not found"> |

This skill cannot draft CI jobs without all three. See Step 1.
```

Otherwise report the audit before drafting anything:

```
## Eval GitLab CI Audit — <repo>

**Prerequisites**: dataset CONFIRMED, config CONFIRMED, per-MR endpoint CONFIRMED

| Check | Status | Evidence |
|-------|--------|----------|
| Evaluation stage | MISSING/PRESENT | <file:line or "not found"> |
| Orphaned local eval harness | FOUND/NONE | <path, if any> |

**Proposed `evaluate-mr` triggers** (edit before merging the draft MR — see
Step 5)

| Bucket | Paths |
|--------|-------|
| Always trigger | <paths> |
| Never trigger | <paths> |
| Ask the owners | <paths, with why each is ambiguous> |

**Rollout stage**: draft starts at Observe (report-only, no blocking) — see
Step 7 for Advise/Enforce.
```

Then the filled-in YAML and gate script, clearly marked as drafts for review —
never applied automatically.

## Constraints

- All three Step 1 prerequisites are hard gates, confirmed before any repo
  discovery. If one is missing, stop.
- GitLab CI only.
- Never bake a specific team's stage names, runner tags, dataset path, agent
  key, or dataset tag into the generated YAML — derive them in Step 2 or leave
  a `TODO`.
- Never invent a rule, escape hatch, or manual-trigger convention the repo
  already has an equivalent for.
- Don't pick the judge-LLM secret and don't decide the fate of an existing
  homegrown harness — surface both as questions for the repo owners.
- Don't finalize the `evaluate-mr` trigger-path policy unilaterally — propose
  the three-bucket classification from Step 5 and let the repo owners edit it
  before the draft MR is merged.
- Keep anything added under `scripts/ci/` stdlib-only, so the job doesn't grow
  install time.
