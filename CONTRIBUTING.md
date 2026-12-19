# Contributing

Thanks for your interest. The project is in discovery, so there is no code to change yet. Read [PLAN.md](PLAN.md) and [docs/discovery/README.md](docs/discovery/README.md) first, then search existing issues.

## What helps most right now

| Contribution | How to submit | Where it ends up |
| --- | --- | --- |
| A real regression case: the same model behaving differently on two backends | Regression case issue form | [regression-cases.md](docs/discovery/regression-cases.md) |
| Experience with a backend: versions, hardware, conversion steps, known differences | Backend suggestion issue form | [backend-candidates.md](docs/discovery/backend-candidates.md) |
| Prior art: a tool, paper or write-up that already covers part of this | Prior art issue form | [prior-art.md](docs/discovery/prior-art.md) |
| A short conversation about how you check backend changes today | Start a Discussion in Ideas and say you are open to a chat | [user-interviews.md](docs/discovery/user-interviews.md) |
| A fix to the documentation | Documentation issue form, then a pull request | The file concerned |

### Regression cases

A case is only useful if someone else can reproduce it. Give the model, both backends with exact versions, the hardware, what differed and by how much, and how to get the fixture.

- Fixtures must be public and under a licence that allows redistribution. Say which licence.
- Do not attach model files or images to the issue until the maintainer confirms the case is in scope. Link to where they are published.
- Never share private datasets, personal data, employer material or model weights you have no right to share.
- A case you saw but cannot share is still worth reporting. It is recorded as "reported", not "observed".

See [SECURITY.md](SECURITY.md#fixtures-and-model-files) for model-file safety.

### Backend suggestions and prior art

Say what you have checked yourself and what you have only read about. The maintainer verifies each entry before it is marked "observed". See [how evidence is marked](docs/discovery/README.md#how-evidence-is-marked).

## Issue first

Open an issue before a pull request for anything beyond a typo. Changes to scope, the discovery documents or an ADR need agreement in the issue first. Security concerns go through [SECURITY.md](SECURITY.md), never a public issue.

## Pull requests

1. Fork the repository, or create a short-lived branch from `main`. See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
2. Keep one problem per pull request and link the issue.
3. Use the pull request template and fill in the evidence section.
4. Update [CHANGELOG.md](CHANGELOG.md) under Unreleased when readers will notice the change.
5. Respond to review with focused commits. Avoid force-pushing after review unless agreed.

Pull requests are squash-merged into `main`, so the pull request title becomes the commit message.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `type(scope): summary`.

- Types: `feat`, `fix`, `docs`, `chore`, `ci`, `test`, `refactor`.
- Scopes in discovery: `discovery`, `adr`, `github`, `docs`.
- Example: `docs(discovery): add backend selection criteria`.

## Licensing

Contributions are made under the repository licence, [Apache-2.0](LICENSE). There is no contributor licence agreement and no sign-off requirement. Do not submit material you do not have the right to share.

## Review

The maintainer reviews for scope, evidence, accuracy and licensing. Approval is not a promise of merge, and proposals that do not fit the current phase may be closed with a reason. See [docs/MAINTAINING.md](docs/MAINTAINING.md) for how submissions are triaged.

Contributors are credited in [CONTRIBUTORS.md](CONTRIBUTORS.md) and release notes.
