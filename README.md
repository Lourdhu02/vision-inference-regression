# Vision Inference Regression

[![Licence: Apache-2.0](https://img.shields.io/badge/licence-Apache--2.0-blue.svg)](LICENSE)

When the same computer-vision model runs on a different deployment backend, its predictions, latency and resource use can change without anyone noticing until it ships.

> Status: **discovery, with a prototype**. The prototype compares saved detector outputs and latency from two backends. It has been tested only on synthetic outputs; it has not yet been run on a real model, real images or a GPU. There is no release. Nothing below is a promise of features.

## What is decided

- The comparison boundary: the same model compared across two deployment backends. See [ADR 0002](docs/adr/0002-compare-across-deployment-backends.md).
- The licence: Apache-2.0.
- The tooling: Python 3.11 or later, uv, ruff, mypy and pytest. See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
- The first pair to try: ONNX Runtime FP32 as reference against TensorRT, on a D-FINE detector. See [ADR 0003](docs/adr/0003-first-backend-pair.md).
- Prototype on Polygraphy before deciding to build. See [ADR 0004](docs/adr/0004-reuse-polygraphy-before-building.md).

## What research found

Desk research on 18 December 2026, summarised in [RESEARCH.md](RESEARCH.md):

- Silent backend regressions are real. Ten public cases were found; the clearest is a DETR-family detector giving wrong results on TensorRT 11.1. None is reproduced here yet.
- [Polygraphy](https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy) already compares ONNX Runtime and TensorRT outputs, and Ultralytics `benchmark` covers its own models across formats.
- The gap is narrow: comparing final predictions (boxes, masks, labels) between backends, with latency percentiles and pass/fail, for other models.

## What is not decided

- Who has this problem badly enough to use a tool for it. No interviews yet.
- Whether the maintainer's hardware runs the TensorRT versions in the first public case. Not verified.
- How outputs are matched and what tolerances apply. The prototype uses the proposals in [metrics-and-tolerances.md](docs/discovery/metrics-and-tolerances.md) as defaults; none is checked on real outputs.
- Whether to build, to contribute to Polygraphy instead, or to stop. See [ADR 0004](docs/adr/0004-reuse-polygraphy-before-building.md).

Discovery may end with a decision not to build. The rules for that are in [docs/discovery/README.md](docs/discovery/README.md).

## Prototype

What it does:

- Reads outputs saved as NumPy `.npz` files or as Polygraphy results (`polygraphy run --save-outputs`), or runs ONNX Runtime or TensorRT itself through optional extras.
- Decodes D-FINE outputs, in the deploy layout (`labels`, `boxes`, `scores`) or the raw layout (`logits`, `pred_boxes`), into boxes, scores and labels.
- Matches detections per class by IoU and reports lost, new, moved and rescored detections and NaN outputs, with pass or fail per image and overall.
- Summarises latency samples with warm-up excluded: median, p90, p95, p99 and a noise flag.
- Records OS, package versions, GPU and driver, and settings you give.
- Writes a JSON report and a short Markdown report, and exits 0 on pass, 1 on a regression and 2 on an error.
- Ships the same check as a Polygraphy compare-function script: [scripts/compare-detections.py](scripts/compare-detections.py).

Install from a clone (not on PyPI):

```sh
uv sync
uv run vir compare outputs/onnxruntime outputs/tensorrt --json report.json --markdown report.md
```

With Polygraphy saving both runners to one file:

```sh
polygraphy run model.onnx --onnxrt --trt --save-outputs results.json
uv run vir compare results.json results.json --markdown report.md
```

To run a backend yourself, install its extra (`uv sync --extra onnxruntime` or `uv sync --extra tensorrt`) and use `vir run`. Input formats, every option and the report are in [docs/USAGE.md](docs/USAGE.md).

Support: none yet. This is a discovery prototype. The CI workflow runs the tests on Python 3.11 to 3.13 on Linux, Windows and macOS, with synthetic data only.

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
| [docs/USAGE.md](docs/USAGE.md) | Install, input formats, commands, pass and fail rules |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Module layout of the prototype |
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
