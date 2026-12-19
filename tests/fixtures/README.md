# Test fixtures

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. See [ARCHITECTURE.md](../../docs/ARCHITECTURE.md).

## What goes here

Small synthetic inputs and expected outputs for unit tests: hand-made boxes, masks and logits. Real models and images belong to accepted cases in [cases/](../../cases/README.md), not here.

## Naming rules

- Names say what the fixture shows: `boxes_one_lost`, `mask_shifted_one_pixel`.
- Text formats such as JSON only; no model files, no images unless generated and tiny.
