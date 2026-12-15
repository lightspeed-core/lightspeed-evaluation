# Rollout: Observe → Advise → Enforce

Most teams getting `evaluate-mr` for the first time have no eval history at
all. Don't draft straight into a blocking gate. The template defaults to the
first of three stages, named explicitly so the audit and the team share
vocabulary for "what stage are we at".

Tell the user which stage the draft is in and what the next step's edit looks
like — don't silently jump ahead to Advise or Enforce even if a threshold
seems obvious.

## 1. Observe (what the draft ships with)

`--report-only` makes the gate exit 0 once it reaches the threshold check, but
it still exits 1 before that on a `GateError` (a missing or unreadable
`*_summary.json`), so `allow_failure: true` is load-bearing even in Observe —
not just a belt-and-suspenders setting for later stages.

`--post-mr-comment` posts pass rate and error rate on every MR, but only once
`GITLAB_EVAL_TOKEN` is configured; without it the comment step degrades to a
warning. Observe's reviewer signal depends on that token actually being set.

Nothing blocks, but the team starts seeing what the system's numbers normally
look like, and reviewers get a concrete signal on MRs touching the "always
trigger" paths. This stage is the point: it is how a team with zero eval
history gets one.

## 2. Advise

Remove `--report-only` from `evaluate-mr`'s script. The gate can now fail the
job, but it keeps `allow_failure: true`, so GitLab shows a warning on the MR
widget without blocking merge.

Move here once Observe has produced enough comments that `--min-pass-rate` /
`--max-error-rate` reflect the system's real behavior instead of a guess.

## 3. Enforce

Flip `allow_failure: false`. Only once Advise-stage breaches have
consistently lined up with real regressions rather than judge noise.

## Regardless of stage

- **Pin the judge-LLM temperature to 0.** An absolute pass-rate floor is
  already a blunt gate for a non-deterministic judge; don't stack sampling
  variance on top of the live endpoint's own run-to-run variance.
- **Temperature 0 only removes noise the judge itself adds.** It does nothing
  where the noise comes from the system under test — e.g. an agent that
  doesn't call the same tools, in the same order, on every run of an
  identical prompt. Deterministic/programmatic metrics such as
  `custom:tool_eval` aren't judge-based at all (no LLM, no temperature to
  pin); whether they require exact order or an exact full match is a
  per-metric config choice (`ordered`, `full_match`), not something this
  skill should assume either way.
- **Watch the error rate separately from the pass rate.** A PASS/FAIL comes
  from the judge scoring a completed run. ERROR is broader than "the run
  never completed": it also covers the agent responding fine but the judge or
  metric evaluation failing afterwards (an `EvaluationError` during scoring,
  not during the API call) — so a rising error rate doesn't always mean the
  endpoint is unhealthy; check the job log for which stage actually failed
  before chasing the preview deployment. Either way they are different
  failure modes from a FAIL, and `--min-pass-rate` / `--max-error-rate` are
  mathematically coupled through the shared `total` denominator. Pick values
  for both with that coupling in mind (see the threshold comment in
  [`templates/gitlab-ci-evaluate.yml`](../templates/gitlab-ci-evaluate.yml));
  don't tune one in isolation.
- **Every MR run spends judge-LLM tokens.** Keep the MR subset small and keep
  `interruptible: true`.
