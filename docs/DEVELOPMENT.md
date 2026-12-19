# Development workflow

This guide defines the repository workflow. There is no code yet, so the tooling section describes what will be set up when the [first-version spec](discovery/first-version-spec.md) is accepted.

## Git identity

Commits to this repository must use the `Lourdhu02` identity. Before committing, check both values:

```sh
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
```

If either shows another name or email, set the identity for this repository only with `git config user.name` and `git config user.email`. Never rely on the machine's global Git author, and never change global Git configuration for this project.

## Data you must not publish

Never commit or link private datasets, credentials, model weights you have no right to share, or employer material. Fixture and model-file rules are in [SECURITY.md](../SECURITY.md#fixtures-and-model-files).

## Scope

Read [README.md](../README.md), [PLAN.md](../PLAN.md) and [RESEARCH.md](../RESEARCH.md) before changing scope. Research notes contain unverified claims; verify a claim before treating it as a product promise. Scope changes go through an ADR.

## Branches and parallel work

- `main` is the integration branch and should stay releasable once software exists.
- Use short-lived `feat/<topic>`, `fix/<topic>`, `docs/<topic>` or `chore/<topic>` branches, each with one purpose.
- Use a separate Git worktree for parallel tasks. Do not share a working tree between active branches.
- Pull requests are squash-merged into `main`. The pull request title must follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/).
- Create `release/vX.Y` only when a supported release line needs backports. Do not keep an idle release branch.
- Tag published versions as `vX.Y.Z`. Do not move a published tag.

Example from the repository root:

```sh
git fetch origin
git switch main
git pull --ff-only
git worktree add .worktrees/issue-123 -b fix/issue-123 main
git worktree list
```

Work and commit inside `.worktrees/issue-123`. After the pull request is merged and the worktree has no uncommitted changes:

```sh
git worktree remove .worktrees/issue-123
git branch -d fix/issue-123
git worktree prune
```

The `.worktrees/` directory is ignored. Keep worktrees inside their own repository so branches do not cross projects. Run `git status` before switching or removing a worktree.

## Pull requests

A change should have a clear problem, a focused diff, evidence that it is correct and updated documentation. Prefer a small follow-up pull request to unrelated cleanup. Resolve review comments before merging. Do not merge if a required check fails.

Once the repository is on GitHub, configure a ruleset for `main`: pull requests required, squash merge only, no force pushes, no deletion, and required checks only after those checks exist. A solo maintainer reviews their own pull requests in writing where GitHub cannot enforce a second reviewer.

## Backports and conflicts

Fix `main` first. If a supported release line also needs the fix, cherry-pick the reviewed commit to a branch from `release/vX.Y`, run that line's checks and open a separate backport pull request. Resolve conflicts in the backport branch and record any behaviour differences. Do not merge one release branch into another.

## Checks that exist now

- Markdown link check: `.github/workflows/docs.yml` runs lychee in offline mode on every pull request, so broken relative links fail the check.

## Planned tooling

These arrive with the accepted spec. None of them exist yet, and no gate is claimed until the command and workflow are present.

| Purpose | Tool | Planned command |
| --- | --- | --- |
| Environment and lock file | uv | `uv sync` |
| Format | ruff | `uv run ruff format --check .` |
| Lint | ruff | `uv run ruff check .` |
| Type check | mypy | `uv run mypy` |
| Tests | pytest | `uv run pytest` |
| Build | uv | `uv build` |

CI will run the same commands. When `uv.lock` is added, the `uv` ecosystem is added to `.github/dependabot.yml`.
