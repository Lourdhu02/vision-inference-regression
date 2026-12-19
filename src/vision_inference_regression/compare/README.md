# compare

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. It holds no code yet. See [ARCHITECTURE.md](../../../docs/ARCHITECTURE.md).

## What goes here

Task-level matching and the pass/fail decision, following [metrics-and-tolerances.md](../../../docs/discovery/metrics-and-tolerances.md):

- detection: per-class IoU matching, lost and new boxes, score changes;
- classification: top-1 and top-k agreement;
- segmentation: per-class mask IoU and pixel agreement;
- tensor statistics as diagnostics only.

## Naming rules

- One file per task: `detection`, `classification`, `segmentation`, plus `tensors` for diagnostics.
- Every tolerance has a name, a default and a written reason in the spec.
