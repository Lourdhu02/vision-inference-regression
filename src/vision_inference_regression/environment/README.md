# environment

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. It holds no code yet. See [ARCHITECTURE.md](../../../docs/ARCHITECTURE.md).

## What goes here

Collection of the run record: OS, CPU, GPU, driver, runtime versions, precision flags, engine build profile and clock state. PC-01 shows the build profile alone changing results, so the record is part of every result.

## Naming rules

- One file per source of facts: `system`, `gpu`, `packages`.
- Never record user names, host names or paths that reveal them.
