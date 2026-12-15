---
name: eval-gitlab-ci
description: Use when a GitLab CI repo should run lightspeed-eval on merge requests. Audits .gitlab-ci.yml for a missing evaluation stage and drafts the job plus a results-gating script for human review. GitLab CI only.
---

# eval-gitlab-ci: Add an Evaluation Stage to GitLab CI

Audit a repo's GitLab CI config for a missing `lightspeed-eval` stage, then
draft the job and its gating script. Everything produced is a draft for a
human-reviewed MR — this skill never opens, pushes, or merges anything, and
every job it drafts runs on the target repo's own runners and secrets.

Scope: draft `evaluate-mr` only — the fast, tagged-subset run against the MR's
own endpoint. GitLab CI only; no GitHub Actions / Jenkins / Tekton
translation.

## Invocation

`/eval-gitlab-ci [path]` — defaults to the current directory. If there is no
`.gitlab-ci.yml` (or an `include:`d equivalent), say so and stop.

## Step 1 — Confirm three prerequisites

Ask all three up front, before spending tokens on discovery. Don't infer an
answer, and don't accept "we could build one."

1. **Curated evaluation dataset** — "Where does your evaluation dataset live,
   and has your team curated and reviewed it?" It may live in another repo; if
   so the job needs a fetch step (see
   [references/drafting.md](references/drafting.md)).
   *Optional:* for evidence stronger than a verbal yes, and to confirm the
   fast-subset tag selects cases, generate a readiness report — see
   [references/dsets-lens.md](references/dsets-lens.md). A verbal
   confirmation still satisfies this prerequisite on its own.
2. **Evaluation configuration** — "Where does your `system.yaml` live?"
3. **Per-MR evaluation endpoint** — "Does opening an MR provision a live
   environment that `lightspeed-eval` can run against, built from the MR's own
   changes?" A static staging or prod URL is not tied to the MR's own changes
   and does not count.

**If any of the three is missing, unknown, or only an idea: stop here.** Report
the blocked table from [Output](#output) and end the run. Never substitute
offline mode, placeholder data, or a static non-MR endpoint to keep going —
`lightspeed-eval` needs real curated data to score against and the actual
proposed change to score. Point the user at the `eval-init` skill for a
missing dataset or config, or their deployment tooling for a preview
environment.

## Step 2 — Discover the repo's CI conventions

Read `.gitlab-ci.yml` and everything it `include:`s. Extract the repo's
`stages:`, runner `tags:`, base-job templates, `changes:` and escape-hatch
conventions, existing report wiring, and the job that provisions the per-MR
endpoint. Never invent a new convention where an equivalent exists.

Then classify the gaps: is there an evaluation stage at all, and is there an
orphaned local eval harness no CI job invokes?

**Read [references/discovery.md](references/discovery.md)** for what to
extract, the two valid preview-endpoint shapes (and the `environment.url`-only
shape that counts as neither), the runner-egress check, the three template
inputs that are easy to assume wrongly, and the three-bucket trigger-path
classification to propose to the owners.

Stop conditions in this step: if the preview endpoint turns out to be static,
or exposes its URL only via `environment.url` with no dotenv export, go back
to the user — don't draft a job that can never populate `PREVIEW_URL`.

## Step 3 — Draft the stage

Copy, don't retype:
[`templates/gitlab-ci-evaluate.yml`](templates/gitlab-ci-evaluate.yml) and
[`scripts/gate_eval_results.py`](scripts/gate_eval_results.py).

Fill every `<PLACEHOLDER>` from Step 1's answers and Step 2's discovery, never
from a previous run against a different repo. Where discovery was
inconclusive, leave the placeholder with an explicit `TODO` rather than
guessing.

The draft ships in the **Observe** stage — report-only, nothing blocks. Tell
the user which stage it is in and what the next step's edit looks like.

**Read [references/drafting.md](references/drafting.md)** for file placement,
the dataset-in-another-repo fetch step, the self-provisioning `before_script`
rewrite, and the credentials the repo owners must supply.
**Read [references/rollout.md](references/rollout.md)** for the
Observe → Advise → Enforce progression and the threshold/noise guidance that
applies at every stage.
**Read [references/framework-notes.md](references/framework-notes.md)** for
the three `lightspeed-eval` behaviors the draft depends on (the exit code
always being 0, the two-command install, and `system.yaml` not expanding
environment variables).

## Step 4 — Verify and hand off

Report the audit, then the filled-in YAML and gate script, clearly marked as
drafts. Hand the adopter this checklist — the draft is not ready to merge
until every line passes:

- [ ] Every `<PLACEHOLDER>` and `TODO` resolved; no value carried over from
      another repo.
- [ ] The merged GitLab configuration validates in the application project
      (CI Lint, or `/projects/:id/ci/lint` with `include:`s expanded).
- [ ] The preview job exports `PREVIEW_URL` as a dotenv artifact and
      `evaluate-mr`'s `needs:`/`artifacts: true` wiring actually receives it
      (or, in the self-provisioning shape, `PREVIEW_URL` is exported before
      the render step).
- [ ] The preview job's `rules:` fire on every pipeline where `evaluate-mr`'s
      do — a non-optional `needs:` on a job the pipeline doesn't contain fails
      pipeline creation outright. If that can't be guaranteed, the adopter
      picks: narrow `evaluate-mr`'s `rules:`, or make the `needs:` entry
      `optional: true` (which makes the job run and fail its `PREVIEW_URL`
      preflight instead of being skipped).
- [ ] `artifacts.reports.junit` picks up `eval-report.xml`, and `ls-eval-out/`
      is retained.
- [ ] `<FAST_SUBSET_TAG>` selects a non-empty set of cases in the real
      dataset — confirm with `dataset_gap_review discover-tags`
      ([references/dsets-lens.md](references/dsets-lens.md)), or by running
      the CLI with `--tags` once locally.
- [ ] Required CI variables exist and are masked: `API_KEY`, the judge-LLM
      credential, `GITLAB_EVAL_TOKEN` (`api` scope) if MR comments are wanted.
- [ ] One real MR run in Observe mode reaches the intended preview endpoint
      (not a static or `localhost:8080` fallback), completes, and produces a
      report — plus the MR comment, if MR comments are enabled (i.e.
      `GITLAB_EVAL_TOKEN` is configured; without it the gate logs a warning
      and skips the comment by design).
- [ ] Repo owners have reviewed and edited the `changes:` trigger list.

Only after that run is green does moving to Advise make sense.

## Output

If any prerequisite is unconfirmed, report only this and stop:

```
## Eval GitLab CI Audit — <repo>

**Blocked: missing prerequisite(s)**

| Prerequisite | Status | Evidence |
|---|---|---|
| Curated eval dataset | CONFIRMED/MISSING | <path, or "not found / not curated"; readiness report path/date/gate if one exists> |
| Evaluation configuration | CONFIRMED/MISSING | <path, or "not found"> |
| Per-MR evaluation endpoint | CONFIRMED/MISSING | <job/URL pattern, or "not found"> |

This skill cannot draft CI jobs without all three. See Step 1.
```

Otherwise report the audit before drafting anything:

```
## Eval GitLab CI Audit — <repo>

**Prerequisites**: dataset CONFIRMED (readiness report: <path, date, gate status, grade — if one exists>), config CONFIRMED, per-MR endpoint CONFIRMED

| Check | Status | Evidence |
|-------|--------|----------|
| Evaluation stage | MISSING/PRESENT | <file:line or "not found"> |
| Orphaned local eval harness | FOUND/NONE | <path, if any> |
| Runner egress to github.com | OK/UNKNOWN/BLOCKED | <pip.conf / proxy job, or "nothing found"> |

**Proposed `evaluate-mr` triggers** (edit before merging the draft MR)

| Bucket | Paths |
|--------|-------|
| Always trigger | <paths> |
| Never trigger | <paths> |
| Ask the owners | <paths, with why each is ambiguous> |

**Rollout stage**: draft starts at Observe (report-only, no blocking).
```

Then the filled-in YAML and gate script, plus the Step 4 checklist — never
applied automatically.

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
  the three-bucket classification and let the repo owners edit it.
- Don't draft a full-dataset or release-branch run, and don't start the draft
  above the Observe stage.
- Keep anything added under `scripts/ci/` stdlib-only, so the job doesn't grow
  install time.
