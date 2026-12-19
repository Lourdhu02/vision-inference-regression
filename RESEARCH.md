# Vision Inference Regression: research notes

Desk research, checked on 18 December 2026. Nothing was run on hardware; every case is `reported`, none is `observed`. Marks: `[V]` read, `[S]` search summary only, `[W]` weak source, `[I]` inference. Details in [docs/research/README.md](docs/research/README.md).

## Findings

1. **Silent backend regressions are real and current.** Ten public cases were found. The strongest, D-FINE on TensorRT 11.1 against ONNX Runtime and TensorRT 10.13, is open, uses a public Apache-2.0 checkpoint and has datapoints from at least five people. `[V]` [regression-cases.md](docs/discovery/regression-cases.md)
2. **Much of the need is already covered.** Polygraphy compares ONNX Runtime and TensorRT outputs, across TensorRT versions and machines, with tolerances, layer-by-layer bisection and custom compare scripts. Ultralytics `benchmark` reports accuracy and speed per format for its own models. `[V]` [prior-art.md](docs/discovery/prior-art.md)
3. **The gap is narrow.** No surveyed tool compares final predictions (matched boxes, masks, labels) between two backends on unlabelled images with latency percentiles and pass/fail, for models outside Ultralytics and OpenMMLab. `[I]` [prior-art.md](docs/discovery/prior-art.md#conclusion)
4. **No evidence on resource regressions.** No public case of a memory or load-time regression between backends was found. `[V]` search log
5. **Demand is untested.** No interviews held. `not verified`

## Where the evidence is

| Topic | Document |
| --- | --- |
| Claims in project documents, checked | [docs/research/claims-check.md](docs/research/claims-check.md) |
| Why backends differ, with issue links | [docs/research/causes-of-differences.md](docs/research/causes-of-differences.md) |
| Communities, rules, name check | [docs/research/launch-and-community.md](docs/research/launch-and-community.md) |
| Existing tools and the gap | [docs/discovery/prior-art.md](docs/discovery/prior-art.md) |
| Public regression cases | [docs/discovery/regression-cases.md](docs/discovery/regression-cases.md) |
| Backends and the proposed first pair | [docs/discovery/backend-candidates.md](docs/discovery/backend-candidates.md) |
| Matching, tolerances, latency practice | [docs/discovery/metrics-and-tolerances.md](docs/discovery/metrics-and-tolerances.md) |
| Who has the problem | [docs/discovery/problem-statement.md](docs/discovery/problem-statement.md) |

## Decisions proposed

- [ADR 0003](docs/adr/0003-first-backend-pair.md): first pair ONNX Runtime FP32 against TensorRT, on D-FINE detection. Proposed.
- [ADR 0004](docs/adr/0004-reuse-polygraphy-before-building.md): prototype on Polygraphy before building; then build, contribute or stop. Proposed.

## Not verified

- Whether every TensorRT version in PC-01 runs on the DGX Spark GPU (GB10, Arm64).
- Any case on real hardware.
- What users want; no interviews.
- The rules of r/computervision; the page could not be fetched.
