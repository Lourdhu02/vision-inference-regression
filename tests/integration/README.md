# Integration tests

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. See [ARCHITECTURE.md](../../docs/ARCHITECTURE.md).

## What goes here

Tests that run the first backend pair on a real fixture, or load real saved outputs, and check the end-to-end result. They are skipped when the backend or hardware is missing, and the skip reason is printed.

## Naming rules

- One file per backend pair: `test_onnxruntime_tensorrt`.
- Mark GPU tests so CI without a GPU skips them.
