# cli

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. It holds no code yet. See [ARCHITECTURE.md](../../../docs/ARCHITECTURE.md).

## What goes here

The command-line entry point that wires the other modules together. It holds no comparison logic.

Planned, not available: `vision-inference-regression compare --reference <results> --candidate <results>` (one-line sketch; the real interface is set in the spec).

## Naming rules

- Command and option names are lowercase with hyphens.
- A shorter command name, such as `cvparity`, is an open question in [launch-and-community.md](../../../docs/research/launch-and-community.md#name-check).
