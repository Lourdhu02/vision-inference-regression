# Vision Inference Regression

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

When the same computer-vision model runs on a different deployment backend, its predictions, latency and resource use can change without anyone noticing until it ships.

> Status: **discovery**. There is no code and no release. Nothing below is a promise of features.

## What is decided

- The comparison boundary: the same model compared across two deployment backends. See [ADR 0002](docs/adr/0002-compare-across-deployment-backends.md).
- The licence: Apache-2.0.
- The tooling once code exists: Python, uv, ruff, mypy and pytest. See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## What research found

Desk research on 18 December 2026, summarised in [RESEARCH.md](RESEARCH.md):

- Silent backend regressions are real. Ten public cases were found; the clearest is a DETR-family detector giving wrong results on TensorRT 11.1. None is reproduced here yet.
- [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy) already compares ONNX Runtime and TensorRT outputs, and Ultralytics `benchmark` covers its own models across formats.
- The gap is narrow: comparing final predictions (boxes, masks, labels) between backends, with latency percentiles and pass/fail, for other models.

## What is not decided

- Who has this problem badly enough to use a tool for it. No interviews yet.
- The first backend pair. ONNX Runtime and TensorRT on D-FINE is proposed in [ADR 0003](docs/adr/0003-first-backend-pair.md).
- How outputs are matched and what tolerances apply. Proposals are in [metrics-and-tolerances.md](docs/discovery/metrics-and-tolerances.md).
- Whether to build, to contribute to Polygraphy instead, or to stop. See [ADR 0004](docs/adr/0004-reuse-polygraphy-before-building.md).

Discovery may end with a decision not to build. The rules for that are in [docs/discovery/README.md](docs/discovery/README.md).

## How to help now

The most useful thing you can give is evidence, not code.

- **Share a real regression case.** A model that gave different outputs or performance on two backends, with a fixture you are allowed to share. Use the regression case issue form.
- **Suggest a backend pair** you deploy on and would want compared. Use the backend suggestion form.
- **Point to prior art.** A tool, paper or write-up that already tackles this. Use the prior art form.

Read [CONTRIBUTING.md](CONTRIBUTING.md) first. Questions go to [GitHub Discussions](https://github.com/Lourdhu02/vision-inference-regression/discussions).

## Documents

| Document | Purpose |
| --- | --- |
| [PLAN.md](PLAN.md) | Discovery checklist and first release gate |
| [RESEARCH.md](RESEARCH.md) | Research summary; details in [docs/research/](docs/research/README.md) |
| [ROADMAP.md](ROADMAP.md) | Phases and their exit criteria |
| [docs/discovery/](docs/discovery/README.md) | Discovery workspace: problem, backends, cases, prior art, metrics, spec |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Proposed layout if the project is built |
| [docs/README.md](docs/README.md) | Index of development, release, maintenance and decision records |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to submit evidence and changes |
| [GOVERNANCE.md](GOVERNANCE.md) | How decisions are made |
| [SUPPORT.md](SUPPORT.md) | Where to ask for help |
| [SECURITY.md](SECURITY.md) | Private reporting and fixture safety |
| [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) | Community standards |

## Ownership

Maintained under the personal GitHub account [Lourdhu02](https://github.com/Lourdhu02). This project is independent of any employer.

## Licence

Licensed under [Apache-2.0](LICENSE). Copyright 2026 Lourdhu02. See [NOTICE](NOTICE).
