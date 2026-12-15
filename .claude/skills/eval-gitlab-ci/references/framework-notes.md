# Framework behavior that drives the draft

Three `lightspeed-eval` behaviors shape the drafted job. For installation
details, config keys, and metric options read the framework's own `README.md`
and `docs/` rather than trusting a restatement here.

## 1. The exit code lies

`lightspeed-eval` returns 0 whenever a run *completes*, regardless of pass
rate (`runner/evaluation.py`'s `main()` returns `0 if summary is not None
else 1`). A bare CLI invocation never fails on a quality regression — it must
be paired with the gating step.

## 2. Installing needs two commands

`pip install --no-deps git+…@<tag>` installs the package *without any
dependencies*; it must be followed by `pip install -r …/requirements.txt` (or
an extras variant). One command alone yields a CLI that dies on import.

Always pin a release tag — judge prompts and metric definitions change between
releases, which moves scores on their own.

## 3. `system.yaml` does not expand environment variables

It is read with a plain `yaml.safe_load`. A per-MR endpoint URL is
runtime-known, so the job must render a copy of the config before invoking the
CLI. The template does this with a `__EVAL_API_BASE__` placeholder and a
`python3 -c` render step whose validation rules (agent lookup, `agents.enabled`,
`agents.default.agent`, every `api_base` checked against the placeholder) are
documented inline in
[`templates/gitlab-ci-evaluate.yml`](../templates/gitlab-ci-evaluate.yml) —
read them there, don't restate them.

What matters at skill level: `<SYSTEM_CONFIG_PATH>` and `<AGENT_NAME>` are
filled in once from Step 1/2 discovery as CI `variables:` and read via
`os.environ` in the render step, never interpolated into its Python source.

## Report file layout

Report files land in `--output-dir`, timestamp-prefixed, so a gate must glob
rather than assume a fixed name:

- `*_summary.json` — overall plus `by_metric` / `by_conversation` / `by_tag`
- `*_detailed.csv` — one row per evaluation

This skill's gate only reads `*_summary.json`. It does not gate on
`quality_score` (`*_quality_report.json`, only written if `quality_score:` is
configured) — out of scope here.
