# Regression case fixtures

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. See [ARCHITECTURE.md](../docs/ARCHITECTURE.md).

## What goes here

An index of accepted regression cases, one folder per case, each holding a short README with links to the model and images at their published location, SHA-256 checksums, licences and reproduction steps. Model files and images are not stored here until the first-version spec decides where fixtures live.

Candidate cases are listed in [regression-cases.md](../docs/discovery/regression-cases.md). None is accepted yet.

## Naming rules

- One folder per accepted case, named by its ID and a short slug: `rc-001-dfine-tensorrt`.
- Only `RC-` cases get a folder; `PC-` candidates stay in the discovery document.

## Licence rules

- Model and images must both be public under a licence that allows redistribution. Record both licences.
- No personal data, private datasets, employer material or weights you have no right to share.
- No untrusted pickles. ONNX or safetensors only, with a SHA-256 checksum. See [SECURITY.md](../SECURITY.md#fixtures-and-model-files).
- Check AGPL-3.0 models, such as Ultralytics YOLO, before use; they may not fit an Apache-2.0 project.
- The full rules are in [regression-cases.md](../docs/discovery/regression-cases.md#fixture-rules).
