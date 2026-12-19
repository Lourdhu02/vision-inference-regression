# Discovery

Discovery decides whether this project should be built and, if so, what the first version does. It follows the checklist in [PLAN.md](../../PLAN.md). Desk research on 18 December 2026 filled the documents with public sources; nothing is reproduced yet. See [docs/research/](../research/README.md).

## Process

1. State the problem as a hypothesis and say what would disprove it: [problem-statement.md](problem-statement.md).
2. Collect real regression cases with shareable fixtures: [regression-cases.md](regression-cases.md).
3. Talk to people who deploy vision models: [user-interviews.md](user-interviews.md).
4. List backends to evaluate and choose the first pair: [backend-candidates.md](backend-candidates.md).
5. Survey existing tools and record what they miss: [prior-art.md](prior-art.md).
6. Settle output matching, tolerances and measurement: [metrics-and-tolerances.md](metrics-and-tolerances.md).
7. Write the first-version spec: [first-version-spec.md](first-version-spec.md).

Steps 2 to 5 run in parallel. Each choice that closes an open question is recorded as an ADR in [docs/adr/](../adr/README.md).

## How evidence is marked

Every claim in a discovery document carries one of these marks.

| Mark | Meaning |
| --- | --- |
| `observed` | Checked directly by the maintainer, with a date and a source or reproduction steps. |
| `reported` | Stated by someone else and not yet reproduced. Record who reported it (issue link or anonymous ID) and when. |
| `hypothesis` | A belief that has not been checked. |
| `not verified` | An attempt to check failed or could not be made. Say why. |

Dates use `YYYY-MM-DD`. A claim moves from `reported` or `hypothesis` to `observed` only when the check is written down. Long-form notes and sources go in [docs/research/](../research/README.md), summarised in [RESEARCH.md](../../RESEARCH.md).

Research notes also mark the source of a claim: `[V]` read, `[S]` search summary only, `[W]` weak source, `[I]` inference. The two sets work together: a GitHub issue read in full is `[V]` and `reported`. See [research marks](../research/README.md#evidence-marks).

## Exit criteria

Discovery ends and the spec phase starts when all of these are recorded:

- [ ] A backend pair and one real model that runs on both, with exact versions and hardware, accepted in an ADR.
- [ ] At least two real regression cases with shareable, licence-clean fixtures, each marked `observed`.
- [ ] Output matching and tolerance rules for the chosen task type.
- [ ] A latency method with warm-up and hardware controls, tried once on both backends of the pair.
- [ ] A list of resource metrics that can be measured reliably on both backends.
- [ ] A prior-art survey that states what existing tools miss for the chosen pair.
- [ ] At least three conversations with people who ship vision models, or a written reason why the target user is clear without them.

## Stop condition

Discovery ends with a decision not to build if any of these holds after an honest search:

- No real regression case can be found or shared for any backend pair.
- An existing tool already covers the chosen pair and task well enough, as recorded in [prior-art.md](prior-art.md).
- Outputs cannot be compared with stable, explainable tolerances on the chosen pair.
- Nobody interviewed has the problem or would change how they work to solve it.

That decision is recorded in an ADR and the project is archived as described in [GOVERNANCE.md](../../GOVERNANCE.md#archiving).
