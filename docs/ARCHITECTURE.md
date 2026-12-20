# Architecture

- Status: Prototype, 20 December 2026. The layout proposed on 18 December now holds the prototype that [ADR 0004](adr/0004-reuse-polygraphy-before-building.md) calls for.
- Depends on: the outcome of ADR 0004. If the outcome is "contribute" or "stop", this code is not taken further.

The prototype lives in `src/` as an installable package so that it can be tested and run from one place. That is a packaging choice, not a build decision. The gap found in [docs/discovery/](discovery/README.md) is task-level comparison of final predictions, so most of the code sits in `decoders` and `compare`. Running backends is optional: every comparison can start from outputs saved by Polygraphy or any other tool.

## Flow

1. **Inputs**: saved outputs for each side, or a model file and input arrays for `vir run`.
2. **Runners** load saved outputs (`.npz` or Polygraphy results), or run ONNX Runtime or TensorRT and save outputs, latency samples and the environment record.
3. **Decoders** turn D-FINE outputs into boxes, scores and labels per image.
4. **Compare** pairs images, matches detections per class and applies the tolerances. Tensor differences are kept as diagnostics.
5. **Timing** measures latency with warm-up by count and time, and summarises samples with percentiles.
6. **Environment** records system, package versions, GPU state and user-given settings.
7. **Report** writes the JSON and Markdown reports and sets the exit code.

## Folders and modules

| Folder | Module | Responsibility | Evidence |
| --- | --- | --- | --- |
| [src/vision_inference_regression/environment/](../src/vision_inference_regression/environment/record.py) | environment | Run record: `system`, `packages`, `gpu`, `record` | Build profile and GPU changed results in PC-01 |
| [src/vision_inference_regression/timing/](../src/vision_inference_regression/timing/statistics.py) | timing | Measuring loop (`measure`), statistics (`statistics`), samples file (`samples_file`) | Polygraphy reports averages only |
| [src/vision_inference_regression/runners/](../src/vision_inference_regression/runners/load.py) | runners | Saved outputs (`npz_results`, `polygraphy_results`), backends (`onnxruntime_runner`, `tensorrt_runner`), `execute` for `vir run` | Polygraphy already runs ONNX Runtime and TensorRT and saves results; [prior-art.md](discovery/prior-art.md) |
| [src/vision_inference_regression/decoders/](../src/vision_inference_regression/decoders/dfine.py) | decoders | Box formats and IoU (`boxes`), `Detections`, the D-FINE decoder (`dfine`) | Final outputs differ in ways tensor checks miss; PC-05 |
| [src/vision_inference_regression/compare/](../src/vision_inference_regression/compare/detection.py) | compare | Detection matching (`detection`), tensor diagnostics (`tensors`), run comparison (`pipeline`), Polygraphy compare function (`polygraphy_func`) | Gap in every surveyed tool; [prior-art.md](discovery/prior-art.md#conclusion) |
| [src/vision_inference_regression/report/](../src/vision_inference_regression/report/schema.py) | report | Schema version and exit codes (`schema`), JSON and Markdown output | Public contract under [RELEASES.md](RELEASES.md) |
| [src/vision_inference_regression/cli/](../src/vision_inference_regression/cli/main.py) | cli | The `vir` command: `compare`, `run`, `environment` | |
| [cases/](../cases/README.md) | none | Accepted case fixtures index | [regression-cases.md](discovery/regression-cases.md) |
| [tests/](../tests/README.md) | none | Unit and integration tests on generated data | [DEVELOPMENT.md](DEVELOPMENT.md) |
| [examples/](../examples/README.md) | none | Walk-throughs per pair | |
| [scripts/](../scripts/README.md) | none | Polygraphy compare-function script | ADR 0004 |

How to use each part is in [USAGE.md](USAGE.md).

## Dependency order

`environment`, `timing`, `runners`, `decoders`, `compare`, `report`, then `cli`. A module imports only modules earlier in this order. `report/schema.py` has no imports from the package. `timing` moved ahead of `runners` because `vir run` measures latency.

ONNX Runtime, TensorRT and Polygraphy are optional extras. They are imported only inside the backend classes in `runners`, when a backend is created. The tests check that importing the package loads none of them.

## Decisions taken in the prototype

These are the prototype's working choices. Each can change with evidence from a real run.

| Choice | Reason |
| --- | --- |
| Read Polygraphy results directly from JSON, without importing Polygraphy | `vir compare` then needs only NumPy and can run on a machine without a GPU |
| Pass and fail on final detections; tensor differences reported only | Proposal in [metrics-and-tolerances.md](discovery/metrics-and-tolerances.md#numeric-tolerances) |
| Greedy IoU matching per class, with a loose score threshold on the other side | Same source, detection section |
| Latency reported only unless a ratio limit is given | No latency tolerance is proposed in discovery |
| Non-finite detections fail by default | `trtexec` printed PASSED on all-NaN output in the PC-01 forum report |
| Runner backends behind extras and lazy imports | Backend packages are large and platform-specific |

## Open questions

- Whether the prototype answers the need well enough inside Polygraphy, which decides between build, contribute and stop. Needs PC-01 reproduced and three interviews.
- Default tolerances are untested on real outputs. They should be set from repeated reference runs and an FP32 against FP64 run, as the discovery notes propose.
- One decoder per model family is assumed. Whether a generic decoder configured by file is enough is not known.
- Classification and segmentation comparison are not started.
