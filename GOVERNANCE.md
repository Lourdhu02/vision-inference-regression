# Governance

This is an independent project maintained through the personal GitHub account [@Lourdhu02](https://github.com/Lourdhu02). No employer or company controls its scope, releases or contributor access.

## Decisions

There is one maintainer, listed in [MAINTAINERS.md](MAINTAINERS.md). The maintainer sets scope, accepts discovery evidence, merges pull requests and publishes releases.

- Small decisions are made in the issue or pull request, with the reason written down.
- Decisions that change scope, the backend pair, the measurement method, public contracts or tooling are recorded as Architecture Decision Records in [docs/adr/](docs/adr/README.md). An ADR is proposed in a pull request and stays open for comment for at least seven days before it is accepted.
- An accepted ADR is not edited. It is replaced by a new ADR that supersedes it.

[PLAN.md](PLAN.md) is a starting point, not a promise. Evidence from discovery can change priorities or end the project.

## Maintainer responsibilities

- Explain decisions on issues and pull requests.
- Mark evidence honestly: what was observed, what was reported, and what is a hypothesis.
- Credit contributors in [CONTRIBUTORS.md](CONTRIBUTORS.md), release notes and Git history.
- Enforce the [Code of Conduct](CODE_OF_CONDUCT.md).
- Review licence, security and dependency risk before any release.

## Becoming a maintainer

A regular contributor may be invited to become a maintainer after sustained, reviewed contributions over several months and agreement on the project's scope. Before access is granted, their name, scope and permissions are added to [MAINTAINERS.md](MAINTAINERS.md) in a pull request. Write access starts with triage and grows with trust.

## Continuity

Repository ownership stays with the personal account unless a governance change is documented here and announced. If the maintainer becomes unavailable for an extended period, a status notice is added to the README. Anyone may fork the project under the [Apache-2.0](LICENSE) licence.

## Archiving

The project is archived when it is no longer maintained or when discovery ends with a decision not to build. Discovery may end that way, and that is a valid outcome.

Before archiving:

1. Record the decision and the evidence behind it in an ADR.
2. Update the README with a final status notice and the reason.
3. Leave the discovery documents in place so others can reuse the evidence.
4. Archive the repository on GitHub. An archived project is never described as maintained.
