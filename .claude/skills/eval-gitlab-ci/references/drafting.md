# Drafting details

## Files to copy

- [`templates/gitlab-ci-evaluate.yml`](../templates/gitlab-ci-evaluate.yml) —
  the job definitions. Its inline comments are the reference for the render
  step and threshold coupling; don't retype them into the audit.
- [`scripts/gate_eval_results.py`](../scripts/gate_eval_results.py) — the
  gate, stdlib-only. Drop it at `scripts/ci/gate_eval_results.py` in the
  target repo.
- [`scripts/test_gate_eval_results.py`](../scripts/test_gate_eval_results.py)
  — stays in this skill, **not** the target repo. Run with
  `uv run pytest .claude/skills/eval-gitlab-ci/scripts/test_gate_eval_results.py`
  after changing the gate script.

Place the stage between functional tests and release/build, named to fit the
existing `stages:` list.

## Dataset in another repository

If Step 1 found the dataset in a different repo, `<DATASET_PATH>` is still a
local path — nothing fetches the dataset by itself. Add a step that retrieves
it (a `git clone` of the other repo with a usable credential, a cross-project
artifact download, etc.) before `lightspeed-eval` runs, and point
`<DATASET_PATH>` at wherever that step puts it. Confirm with the user how that
repo should be fetched and what credential is available; don't assume one.

## Self-provisioning variant

The template's `needs: [job: <DEPLOY_PREVIEW_JOB>]` wiring assumes a separate
deploy-preview job exposes `PREVIEW_URL` via a dotenv artifact. If discovery
found the self-provisioning shape instead, drop that `needs:` block.

`evaluate-mr` only inherits `.evaluate-base`'s `before_script` if it doesn't
define its own — a job-level `before_script` **replaces** the inherited one,
it does not append. So provisioning can't just be dropped into `evaluate-mr`'s
own `before_script`/`script`. Redefine `evaluate-mr`'s full `before_script` as
a copy of `.evaluate-base`'s, with the provisioning steps (e.g. `docker
compose up`, a liveness poll that `export`s `PREVIEW_URL` from the MR's own
checked-out source) inserted **before** the `test -n "${PREVIEW_URL}"` line.
Everything after that line depends on `PREVIEW_URL` already being set,
including the `python3 -c` render step, which reads it as a subprocess via
`os.environ` and only sees the variable if it was actually exported, not just
assigned in the shell.

## Credentials the repo owners supply

All masked. This skill never picks, provisions, or stores a secret.

- `API_KEY` — the preview endpoint
- a judge-LLM credential — reuse whatever LLM-provider secret or WIF the
  pipeline already has; only ask for a new variable if nothing is reusable
- `GITLAB_EVAL_TOKEN` with `api` scope, if MR comments are wanted

`CI_JOB_TOKEN` cannot post MR notes — the notes endpoint is not on its
allowlist — which is why the comment feature needs its own token and degrades
to a warning when absent.

## Out of scope

This draft is `evaluate-mr` only. Don't draft a full-dataset manual run or a
release-branch job even if the repo's rules/variables would make them easy to
add.
