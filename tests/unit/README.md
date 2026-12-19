# Unit tests

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. See [ARCHITECTURE.md](../../docs/ARCHITECTURE.md).

## What goes here

Tests of matching, decoding, statistics and the result schema, using small arrays written by hand. They run on any machine without a backend.

## Naming rules

- One test file per source file: `test_detection` for `compare/detection`.
- Each tolerance and each exit code has at least one test at its boundary.
