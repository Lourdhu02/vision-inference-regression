# Scripts

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. See [ARCHITECTURE.md](../docs/ARCHITECTURE.md).

## What goes here

Maintainer helpers that are not part of the package: exporting a case model to ONNX, recording checksums, saving reference outputs. The Polygraphy prototype from [ADR 0004](../docs/adr/0004-reuse-polygraphy-before-building.md) may start here, outside `src/`.

## Naming rules

- Lowercase with hyphens, verb first: `export-dfine-onnx`, `record-checksums`.
- Each script states its inputs, outputs and the versions it was checked with at the top.
