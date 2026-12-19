# Architecture Decision Records

Each lasting decision about scope, backends, measurement, contracts or tooling is recorded here. The reason is explained in [ADR 0001](0001-record-architecture-decisions.md).

## How to write one

1. Copy [0000-template.md](0000-template.md) to the next number, for example `0003-short-title.md`.
2. Set the status to Proposed and open a pull request.
3. Leave it open for comment for at least seven days, as set out in [GOVERNANCE.md](../../GOVERNANCE.md#decisions).
4. On merge, set the status to Accepted or Rejected.
5. Never edit an accepted ADR's decision. Write a new ADR and mark the old one Superseded.

## Index

| ADR | Title | Status |
| --- | --- | --- |
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-compare-across-deployment-backends.md) | Compare the same model across deployment backends | Accepted |
| [0003](0003-first-backend-pair.md) | First backend pair: ONNX Runtime and TensorRT on a DETR-family detector | Accepted |
| [0004](0004-reuse-polygraphy-before-building.md) | Prototype on Polygraphy before building a tool | Accepted |
