# decoders

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. It holds no code yet. See [ARCHITECTURE.md](../../../docs/ARCHITECTURE.md).

## What goes here

Code that turns a model family's raw outputs into task predictions: boxes with classes and scores, masks, or ranked labels. Evidence shows final outputs differ even when raw tensors look close, and the reverse (PC-05 in [regression-cases.md](../../../docs/discovery/regression-cases.md)).

First candidate: the D-FINE family, whose outputs are labels, boxes and scores per query (PC-01).

## Naming rules

- One file per model family: `dfine`, `yolo`.
- Each decoder states its box format and coordinate convention; the reference is `xyxy` in input-image pixels.
