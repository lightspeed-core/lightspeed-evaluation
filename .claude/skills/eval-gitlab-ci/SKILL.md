---
name: eval-gitlab-ci
description: Use when a GitLab CI repo should run lightspeed-eval on merge requests. Audits .gitlab-ci.yml for a missing evaluation stage and drafts the job plus a results-gating script for human review. GitLab CI only.
---

# eval-gitlab-ci: Add an Evaluation Stage to GitLab CI

Audit a repo's GitLab CI config for a missing `lightspeed-eval` stage, then
draft the job and its gating script. Everything produced is a draft for a
human-reviewed MR — this skill never opens, pushes, or merges anything, and
every job it drafts runs on the target repo's own runners and secrets.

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
   preview environment that `lightspeed-eval` can run against?" A static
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
- The job provisioning the per-MR endpoint — an `environment:` block or a
  `deploy-preview`-style job on `merge_request_event` — and how it exposes the
  URL (dotenv artifact, `environment.url`). Cross-check against Step 1; if it
  looks static, go back to the user rather than guessing.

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

## Step 5 — Draft the stage

Copy, don't retype:

- [`templates/gitlab-ci-evaluate.yml`](templates/gitlab-ci-evaluate.yml) — the
  job definitions
- [`scripts/gate_eval_results.py`](scripts/gate_eval_results.py) — the gate,
  stdlib-only; drop it at `scripts/ci/gate_eval_results.py` in the target repo

Fill every `<PLACEHOLDER>` from Step 1's answers and Step 2's discovery, never
from a previous run against a different repo. Where discovery was
inconclusive, leave the placeholder with an explicit `TODO` rather than
guessing. Place the stage between functional tests and release/build, named to
fit the existing `stages:` list.

Credentials the template expects the repo owners to supply, all masked:
`API_KEY` for the preview endpoint, a judge-LLM credential (reuse whatever
LLM-provider secret or WIF the pipeline already has; only ask for a new
variable if nothing is reusable), and `GITLAB_EVAL_TOKEN` with `api` scope if
MR comments are wanted. This skill never picks, provisions, or stores a secret.

`CI_JOB_TOKEN` cannot post MR notes — the notes endpoint is not on its
allowlist — which is why the comment feature needs its own token and degrades
to a warning when absent.

## Step 6 — Rollout advice to give the user

- Start `evaluate-mr` at `allow_failure: true`. Don't block merges on day one;
  let the owners flip it once they trust the threshold against real MRs.
- An absolute pass-rate floor is a blunt gate for a non-deterministic judge.
  Recommend pinning the judge temperature to 0, and moving to the gate's
  `--baseline` / `--max-drop` comparison once a known-good summary exists.
- Watch the error rate separately from the pass rate. Errors are excluded from
  `quality_score` rather than penalised by it, so a broken run can report a
  healthy score.
- Every MR run spends judge-LLM tokens. Keep the MR subset small, keep
  `interruptible: true`, and keep full-dataset runs manual.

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
- Keep anything added under `scripts/ci/` stdlib-only, so the job doesn't grow
  install time.
