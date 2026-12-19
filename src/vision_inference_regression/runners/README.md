# runners

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. It holds no code yet. See [ARCHITECTURE.md](../../../docs/ARCHITECTURE.md).

## What goes here

One adapter per backend that takes a model file and input arrays and returns raw output arrays. A second kind of adapter loads outputs saved by another tool, such as Polygraphy's saved results, so that the first version may not need to run any backend itself. [ADR 0004](../../../docs/adr/0004-reuse-polygraphy-before-building.md) decides which.

First candidates, from [ADR 0003](../../../docs/adr/0003-first-backend-pair.md): ONNX Runtime and TensorRT.

## Naming rules

- One file per backend, named after the backend's package: `onnxruntime_runner`, `tensorrt_runner`.
- One file per saved-output format: `polygraphy_results`.
- Backend packages are optional extras, never hard dependencies.
