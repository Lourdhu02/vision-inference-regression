# Tests

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. See [ARCHITECTURE.md](../docs/ARCHITECTURE.md).

## What goes here

| Folder | What |
| --- | --- |
| [unit/](unit/README.md) | Fast tests of one module, no backend installed |
| [integration/](integration/README.md) | Tests that run a real backend or load real saved outputs |
| [fixtures/](fixtures/README.md) | Small synthetic test data |

Planned, not available: `uv run pytest`. See [DEVELOPMENT.md](../docs/DEVELOPMENT.md#planned-tooling).

## Naming rules

- Test files start with `test_` and mirror the module they test.
- Tests never download models or data at run time.
