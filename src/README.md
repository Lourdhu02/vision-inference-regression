# src

The Python package in the `src` layout: one folder, `vision_inference_regression/`, and nothing else. It holds the prototype described in [ARCHITECTURE.md](../docs/ARCHITECTURE.md); usage is in [USAGE.md](../docs/USAGE.md).

## Naming rules

- The import name is `vision_inference_regression`, matching the distribution name `vision-inference-regression`. Both were free on PyPI on 18 December 2026; see [launch-and-community.md](../docs/research/launch-and-community.md#name-check). The command is `vir`.
- Module and file names are lowercase with underscores.
- A module depends only on modules listed before it in [ARCHITECTURE.md](../docs/ARCHITECTURE.md#dependency-order).
- Backend packages are optional extras, imported only when a backend is created.
