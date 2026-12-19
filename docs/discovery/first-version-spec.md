# First-version specification

Status: **Not started**. Writing begins only when the [discovery exit criteria](README.md#exit-criteria) are met. The spec is accepted through an ADR.

## Open decision (18 December 2026)

The evidence does not yet support writing this spec. Desk research found public cases and a narrow gap, but no case is reproduced and no interview is held. See [prior-art.md](prior-art.md#conclusion).

Before writing, decide between three outcomes, as set out in [ADR 0004](../adr/0004-reuse-polygraphy-before-building.md):

1. **Build** a small task-level comparison tool, if a Polygraphy prototype shows the gap is real and interviews confirm people would use it.
2. **Contribute** a detection-aware compare function or recipe to Polygraphy instead, if the gap closes inside it.
3. **Stop**, if no case reproduces or nobody interviewed has the problem.

The provisional code layout for outcome 1 is in [ARCHITECTURE.md](../ARCHITECTURE.md). It is not a decision.

Every section below is required. Write "None" rather than leaving a section out.

## 1. Problem and user

Who the first version is for and the problem it solves, linked to interview notes and regression cases.

## 2. Scope and non-goals

What the first version does, and what it deliberately does not do.

## 3. Backend pair

The two backends, exact versions, hardware and OS, linked to the ADR that chose them.

## 4. Model and task

The real model, its source and licence, the task type and the conversion steps.

## 5. Inputs

The input format: fixtures, model files, configuration. Where fixtures are stored.

## 6. Comparison rules

How outputs are matched and which tolerances apply, from [metrics-and-tolerances.md](metrics-and-tolerances.md).

## 7. Performance measurement

Warm-up, measured runs, statistics, hardware controls and resource metrics.

## 8. Output and exit codes

What the user sees, the machine-readable result format, and when the tool exits with pass or fail.

## 9. Public contracts

Command-line interface, configuration format and result schema that will be versioned under Semantic Versioning.

## 10. Errors and limits

Known limits, unsupported cases and how errors are reported.

## 11. Test plan

Which real fixtures are used, what is tested, and how tests run in CI.

## 12. Dependencies and code layout

Runtime dependencies with reasons, and the package layout. Tooling is uv, ruff, mypy and pytest as recorded in [docs/DEVELOPMENT.md](../DEVELOPMENT.md).

## 13. Security and licensing

Model-file safety, fixture licences and dependency licences.

## 14. Support statement

Supported platforms, Python versions and backend versions for the first release.

## 15. Open questions

Anything not settled, with an owner.

## 16. Acceptance

Link to the ADR that accepts this spec.
