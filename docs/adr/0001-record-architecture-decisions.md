# 0001: Record architecture decisions

- Status: Accepted
- Date: 2026-12-18
- Deciders: @Lourdhu02

## Context

The project is in discovery. Choices about the backend pair, tolerances and scope will be made one at a time as evidence arrives. Without a record, the reasons for those choices are lost in issue threads, and later contributors cannot tell which choices were deliberate.

## Options considered

1. Keep decisions in issues only. Simple, but hard to find later.
2. Record each lasting decision as a short numbered Markdown file in the repository.

## Decision

Record lasting decisions as Architecture Decision Records in `docs/adr/`, using the template in `0000-template.md`.

## Evidence

None needed. This is a process choice.

## Consequences

- Scope, backend, measurement, contract and tooling decisions need an ADR.
- Accepted ADRs are not rewritten. A change of mind is a new ADR that supersedes the old one.
- Discovery documents link to the ADR that closes each open question.
