# Roadmap

This roadmap has no dates. The release schedule is set after discovery, as [PLAN.md](PLAN.md) states. Each phase starts only when the previous one meets its exit criteria.

## 1. Discovery (current)

Validate the problem, the first backend pair, real regression cases and the measurement method. Work lives in [docs/discovery/](docs/discovery/README.md).

Desk research is done (18 December 2026, [RESEARCH.md](RESEARCH.md)). It found public cases and a narrow gap next to Polygraphy. The remaining discovery steps are to reproduce one case, prototype the comparison on Polygraphy and hold interviews, as set out in [ADR 0004](docs/adr/0004-reuse-polygraphy-before-building.md).

Progress:

- [x] Desk research and prior-art survey (18 December 2026).
- [x] Detection comparison prototype: D-FINE decoder, per-class matching, tolerances, latency percentiles, environment record, JSON and Markdown reports, the `vir` command and a Polygraphy compare-function script (20 December 2026). Tested on synthetic outputs only. See [docs/USAGE.md](docs/USAGE.md).
- [ ] Run the prototype on real ONNX Runtime and TensorRT outputs on the maintainer's hardware.
- [ ] Reproduce PC-01 and record it as the first `RC-` case.
- [ ] Set tolerances from measured noise on real outputs.
- [ ] Hold three interviews.
- [ ] Record the outcome: build, contribute or stop.

Exit criteria: every item in the [discovery exit criteria](docs/discovery/README.md#exit-criteria) is met and recorded, and an ADR records one of three outcomes:

- **Build**: go to phase 2.
- **Contribute**: offer the comparison to Polygraphy or publish it as a recipe, keep the discovery evidence, and archive or repurpose this repository.
- **Stop**: record a decision not to build and go to [archiving](GOVERNANCE.md#archiving).

## 2. First-version specification

Only after a build outcome. Write [docs/discovery/first-version-spec.md](docs/discovery/first-version-spec.md) and accept it through an ADR. The provisional layout is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

Exit criteria:

- The spec names the backend pair, model, task type, input format, comparison rules, pass/fail output and non-goals.
- Dependencies and code layout are chosen in the spec, not before.
- The spec is accepted in an ADR under [docs/adr/](docs/adr/README.md).

`pyproject.toml`, `uv.lock`, the Python CI workflow (ruff, mypy, pytest) and the uv entry in Dependabot arrived with the prototype on 20 December 2026, so that it can be tested. These arrive with the accepted spec, not earlier: the release workflow with PyPI trusted publishing, and an OpenSSF Scorecard workflow.

## 3. v0.1 build

Implement the spec and nothing outside it.

Exit criteria:

- Repeatable checks pass on the real fixtures collected in discovery.
- Tests run in CI with the commands in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
- Installation and usage are documented.

## 4. Release gate

From [PLAN.md](PLAN.md): do not announce a release until the tool has a documented input format, repeatable checks on real fixtures, clear pass/fail output, tests, installation instructions and a support statement.

The release steps are in [docs/RELEASES.md](docs/RELEASES.md).
