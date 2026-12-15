# dsets-lens: optional dataset readiness report

> **Optional, and Red Hat internal.** `dsets-lens` is hosted on Red Hat's
> internal GitLab. If you can't reach it, skip this entirely — a verbal
> confirmation from the team that their dataset is curated and reviewed is
> enough to satisfy Step 1's first prerequisite and proceed with the draft.

Use this when a team hands over a dataset and you want evidence stronger than
"yes, we curated it" — a readiness report that grades coverage, flags gaps,
and gives the audit's Output table something citable.

It also answers a question the main flow needs anyway: **does the fast MR
subset tag actually select any cases?** `discover-tags` reports per-tag counts
directly, which is the cheapest way to confirm `<FAST_SUBSET_TAG>` before the
first pipeline run.

This is a one-time onboarding step, re-run when the dataset changes. It is
**never** wired into `.gitlab-ci.yml` — it runs on demand against the dataset
repo, not per MR.

Naming, because all three differ: the repo is `dsets-lens`, the CLI module is
`dataset_gap_review`, and the repo also ships its own agent skill at
`skills/dataset-gap-review/SKILL.md` (not needed for this workflow).

## Clone

```bash
git clone git@gitlab.cee.redhat.com:uie-evaluations/dsets-lens.git
# or, over HTTPS:
git clone https://gitlab.cee.redhat.com/uie-evaluations/dsets-lens.git
cd dsets-lens
```

## Set up

The CLI's only third-party dependency is PyYAML:

```bash
uv venv .venv
uv pip install --python .venv/bin/python pyyaml
```

The repo's own `requirements.md` installs a larger development set (pytest,
black, jupyter) and references a hardcoded personal path for an external
dataset repo. Neither is needed to produce a report — ignore both unless you
intend to work on `dsets-lens` itself.

## 1. Discover tags

Run this before writing a config. `--dataset-dir` points at a directory
containing `eval_data.yaml`.

```bash
.venv/bin/python -m dataset_gap_review discover-tags \
  --dataset-dir /path/to/dataset --format json
```

Output lists every observed tag with its `conversation_group_count` and
`turn_count`:

```json
{
  "conversation_group_count": 2,
  "turn_count": 2,
  "tags": [
    {"tag": "smoke", "conversation_group_count": 1, "turn_count": 1},
    {"tag": "negative", "conversation_group_count": 1, "turn_count": 1}
  ]
}
```

Use this to confirm `<FAST_SUBSET_TAG>` exists and is non-empty, and to see
how large the MR subset will be — every case in it spends judge-LLM tokens on
every triggering MR.

## 2. Write a dataset config

`assess` needs `--config`. Without it the CLI prints a "no dataset config"
notice and writes no report. Model it on
`demo/rhdh-mcp-config.yaml` in the clone, or start from:

```yaml
dataset:
  name: <dataset name>
  owner: <owning team>
  criticality: high        # low | medium | high | critical
  criticality_rationale: <why this tier>
  pii_reviewed: true       # null until the review is actually done
  license: <license>
  approved_generation: not_applicable
  human_verification:
    coverage: more_than_30_percent
    reviewer: <name>
    verification_date: "<YYYY-MM-DD>"
  reproducibility:
    environment: <or "None required.">
    setup: <or "None required.">
    cleanup: <or "None required.">

tag_mapping:                # map each tag from step 1 to a coverage bucket
  smoke: Core / Happy Path
  negative: Negative
```

Leave a field `null` rather than asserting something the team hasn't
confirmed — the mandatory gates are only meaningful if the metadata is honest.

## 3. Assess

```bash
.venv/bin/python -m dataset_gap_review assess \
  --dataset-dir /path/to/dataset \
  --config dataset-config.yaml \
  --skip-scorer \
  --output readiness-report.md
```

`--skip-scorer` skips the optional external rubric scorer; use it unless the
team already has that scorer available. Re-run later with
`--compare readiness-report.md` to get a delta; if neither the dataset nor the
config has changed, it reports "No dataset or config changes detected" and
writes nothing rather than regenerating an identical report.

## 4. Read the report

The report opens with YAML frontmatter — this is what to cite:

```yaml
dataset_name: Example evaluation dataset
dataset_hash: f287db06d841
config_hash: c12321aab2b5
assessed_at: '2026-12-15'
grade: Bronze
gate_status: passed
critical_gaps: 0
```

Then read the body in this order: mandatory gates, evidence health, coverage
units, gap register, proposed briefs, governance questions.

A report is only evidence if `gate_status: passed` **and** its `dataset_hash`
still matches the dataset's current state. A stale or failing report is worth
mentioning in the audit, but it does not block the draft.

The tool never writes cases into the source dataset. Any remediation it
proposes is authored by the product, QE, and domain owners.

## Feeding it back into the audit

- Cite `<report path>, <assessed_at>, gate <gate_status>, grade <grade>` in
  the dataset row of the Output table.
- Use the step-1 tag counts to tick the `<FAST_SUBSET_TAG>` item on the Step 4
  handoff checklist.
- If no report exists, or it's stale or failing, say so and move on. It is a
  recommended next step for the team, not a prerequisite for drafting
  `evaluate-mr`.
