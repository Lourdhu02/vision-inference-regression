# vision_inference_regression

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. It holds no code yet. See [ARCHITECTURE.md](../../docs/ARCHITECTURE.md).

## What goes here

The package root. One subfolder per module in [ARCHITECTURE.md](../../docs/ARCHITECTURE.md):

| Folder | Module |
| --- | --- |
| [runners/](runners/README.md) | Run a model on a backend, or load outputs saved by another tool |
| [decoders/](decoders/README.md) | Turn raw outputs into predictions for one model family |
| [compare/](compare/README.md) | Match predictions and decide pass or fail |
| [timing/](timing/README.md) | Measure latency |
| [environment/](environment/README.md) | Record hardware, versions and settings |
| [report/](report/README.md) | Result schema, text output and exit codes |
| [cli/](cli/README.md) | Command-line entry point |

## Naming rules

- Module and file names are lowercase with underscores.
- A module depends only on modules listed before it in [ARCHITECTURE.md](../../docs/ARCHITECTURE.md#dependency-order).
