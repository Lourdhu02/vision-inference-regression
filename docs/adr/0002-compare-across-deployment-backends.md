# 0002: Compare the same model across deployment backends

- Status: Accepted
- Date: 2026-12-18 (recorded; the choice was first made in PLAN.md)
- Deciders: @Lourdhu02

## Context

A vision model can change in many ways between development and production. The first version needs one clear comparison boundary so that its inputs, outputs and tests stay small. [PLAN.md](../../PLAN.md) marks the boundary "deployment backends" as chosen.

## Options considered

1. The same model on two deployment backends, or two versions of one backend.
2. Two versions of a model on one backend.
3. A broader tool covering both.

## Decision

The first version compares the same model across deployment backends. It checks for differences in outputs and in performance.

## Evidence

- The boundary is a scoping choice recorded in PLAN.md. (`observed`: the choice exists)
- That users need this boundary more than the others is a `hypothesis`. It is tested in [problem-statement.md](../discovery/problem-statement.md) and [user-interviews.md](../discovery/user-interviews.md).

## Consequences

- Comparing model versions on one backend is out of scope for the first version.
- The next decisions are the first backend pair, the model, and the matching and tolerance rules. Each gets its own ADR.
- If discovery shows that users need a different boundary, a new ADR supersedes this one.
