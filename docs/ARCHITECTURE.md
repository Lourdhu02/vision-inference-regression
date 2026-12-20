# Architecture

- Status: Proposed, 18 December 2026
- Depends on: the outcome of [ADR 0004](adr/0004-reuse-polygraphy-before-building.md). If the outcome is "contribute" or "stop", this layout is not used.

This maps folders to the modules a first version would need if the project is built. It follows the evidence in [docs/discovery/](discovery/README.md): the gap is task-level comparison of final predictions, so most of the design sits in `decoders` and `compare`, and running backends may be left to existing tools.

## Flow

1. **Inputs**: a model file, a few images, and the settings for each side.
2. **Runners** produce raw outputs on the reference and the candidate backend, or load outputs saved by another tool.
3. **Decoders** turn raw outputs into predictions for the model family.
4. **Compare** matches predictions and applies tolerances.
5. **Timing** measures latency on each side.
6. **Environment** records hardware, versions and settings.
7. **Report** writes the result, the summary and the exit code.

## Folders and modules

| Folder | Module | Responsibility | Evidence |
| --- | --- | --- | --- |
| [src/vision_inference_regression/runners/](../src/vision_inference_regression/runners/README.md) | runners | Run a backend or load saved outputs | Polygraphy already runs ONNX Runtime and TensorRT and saves results; [prior-art.md](discovery/prior-art.md) |
| [src/vision_inference_regression/decoders/](../src/vision_inference_regression/decoders/dfine.py) | decoders | Raw outputs to boxes, masks, labels | Final outputs differ in ways tensor checks miss; PC-05 |
| [src/vision_inference_regression/compare/](../src/vision_inference_regression/compare/detection.py) | compare | Task-level matching, pass/fail | Gap in every surveyed tool; [prior-art.md](discovery/prior-art.md#conclusion) |
| [src/vision_inference_regression/timing/](../src/vision_inference_regression/timing/statistics.py) | timing | Warm-up, timed runs, percentiles | Polygraphy reports averages only |
| [src/vision_inference_regression/environment/](../src/vision_inference_regression/environment/README.md) | environment | Run record | Build profile and GPU changed results in PC-01 |
| [src/vision_inference_regression/report/](../src/vision_inference_regression/report/README.md) | report | Schema, summary, exit codes | Public contract under [RELEASES.md](RELEASES.md) |
| [src/vision_inference_regression/cli/](../src/vision_inference_regression/cli/README.md) | cli | Entry point only | |
| [cases/](../cases/README.md) | none | Accepted case fixtures index | [regression-cases.md](discovery/regression-cases.md) |
| [tests/](../tests/README.md) | none | Unit, integration, fixtures | [DEVELOPMENT.md](DEVELOPMENT.md) |
| [examples/](../examples/README.md) | none | Walk-throughs per pair | |
| [scripts/](../scripts/README.md) | none | Maintainer helpers, prototype | ADR 0004 |

## Dependency order

`environment`, `report` schema, then `runners`, `decoders`, `compare`, `timing`, then `report` output, then `cli`. A module imports only modules earlier in this order. Backend packages are optional extras imported only inside `runners`.

## Open questions

- Does the first version run backends at all, or only read saved outputs? Decided by ADR 0004.
- Is Polygraphy a dependency, an optional input format, or neither? Its licence is Apache-2.0 `[V]`.
- One decoder per model family is assumed. Whether a generic decoder configured by file is enough is not known.
