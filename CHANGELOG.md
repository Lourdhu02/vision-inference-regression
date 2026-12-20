# Changelog

All notable changes to this project are recorded in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project will follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) once it has releases. See [docs/RELEASES.md](docs/RELEASES.md).

## [Unreleased]

### Added

- Prototype package `vision-inference-regression` with the `vir` command, tested on synthetic outputs only:
  - D-FINE decoder for the deploy layout (`labels`, `boxes`, `scores`) and the raw layout (`logits`, `pred_boxes`).
  - Per-class greedy IoU matching with lost, new, moved and rescored detections, a loose score threshold against threshold flicker, and failure on NaN or infinite outputs.
  - Tensor difference diagnostics that do not decide pass or fail.
  - Latency measuring loop with warm-up by count and time, and summaries with median, p90, p95, p99 and a noise flag.
  - Environment record: system, package versions from metadata, GPU details from `nvidia-smi`, and user settings.
  - Readers for NumPy `.npz` outputs and Polygraphy results files and folders, without importing Polygraphy.
  - ONNX Runtime and TensorRT runners behind the `onnxruntime` and `tensorrt` extras, imported only when used.
  - Versioned JSON report, Markdown report and exit codes 0, 1 and 2.
  - `vir compare`, `vir run` and `vir environment` commands.
- Polygraphy compare-function script `scripts/compare-detections.py`.
- `pyproject.toml`, `uv.lock`, CI workflow for ruff, mypy and pytest on Linux, Windows and macOS, and uv updates in Dependabot.
- `docs/USAGE.md` with input formats, commands, pass and fail rules and the report.

- Discovery workspace in `docs/discovery/` with templates for the problem statement, backend candidates, regression cases, prior art, user interviews, metrics and the first-version spec.
- Architecture Decision Records in `docs/adr/`, including the decision to compare across deployment backends.
- Roadmap, maintainers list, citation metadata and NOTICE file.
- Issue forms for regression cases, backend suggestions, prior art and documentation; discussion forms; label definitions; link checking for Markdown.
- Desk research in `docs/research/`: claims check, causes of backend differences, communities and name check.
- Prior-art survey, ten public regression cases, backend versions, and measurement evidence in the discovery documents.
- Proposed ADRs 0003 (first backend pair) and 0004 (prototype on Polygraphy before building).
- Provisional folder layout (`src/`, `cases/`, `tests/`, `examples/`, `scripts/`) with READMEs only, and `docs/ARCHITECTURE.md`.

### Changed

- `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT.md`, `README.md`, `PLAN.md` and `ROADMAP.md` describe the prototype. `timing` now comes before `runners` in the dependency order.
- Contribution guide now focuses on discovery evidence.
- Code of Conduct adopts Contributor Covenant 2.1.
- `RESEARCH.md` is now a summary pointing to `docs/research/` and `docs/discovery/`.
- `PLAN.md`, `ROADMAP.md` and `README.md` reflect the research: narrower problem, build, contribute or stop outcome.

### Removed

- Placeholder READMEs in `src/` and `tests/` folders that now hold code.

- Generic bug report and feature request forms, which do not apply before there is software.

[Unreleased]: https://github.com/Lourdhu02/vision-inference-regression/commits/main
