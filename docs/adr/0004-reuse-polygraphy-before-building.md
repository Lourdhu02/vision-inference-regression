# 0004: Prototype on Polygraphy before building a tool

- Status: Accepted (2026-12-19)
- Date: 2026-12-18
- Deciders: @Lourdhu02

## Context

The prior-art survey found that Polygraphy already compares ONNX Runtime and TensorRT outputs, and Ultralytics `benchmark` already covers its own models across formats. The remaining gap is task-level comparison of final predictions, non-NVIDIA pairs and latency percentiles. See [prior-art.md](../discovery/prior-art.md#conclusion). Building a separate tool that repeats Polygraphy's work would cost months and serve few people.

## Options considered

1. **Build a new tool now.** Full control. Repeats runners, tolerances and per-layer bisection that Polygraphy has. No interview evidence of demand.
2. **Prototype first on Polygraphy.** Write the detection comparison as a Polygraphy compare-function script over saved outputs, reproduce PC-01 with it, and show the result to people from the public cases. Cheap and reversible.
3. **Contribute to Polygraphy directly.** Reaches TensorRT users where they already are. NVIDIA requires signed-off commits and owns the scope; acceptance of a task-specific compare function is not known.
4. **Stop.** Valid if the gap proves too narrow.

## Decision

Option 2. After the prototype and at least three interviews, record one of three outcomes in a new ADR: build a small task-level tool (option 1, scoped to the gap), contribute upstream (option 3), or stop (option 4).

## Evidence

- Polygraphy has a `--compare-func-script` option that takes a user comparison function. `observed` in local source, `[V]` `TensorRT/tools/Polygraphy/polygraphy/tools/args/comparator/comparator.py`
- Polygraphy loads outputs saved elsewhere and compares across runs, TensorRT versions and machines. `observed`, `[V]` local `examples/cli/run/02_comparing_across_runs/README.md` and `06_comparing_with_custom_output_data/README.md`
- Polygraphy has no detection matching, no OpenVINO, LiteRT or Core ML runner on the command line, and reports average latency only. `observed`, `[V]` local `polygraphy/comparator/`
- TensorRT maintainers point users to Polygraphy in accuracy issues. `reported`, `[V]` <https://github.com/NVIDIA/TensorRT/issues/4404>, <https://github.com/NVIDIA/TensorRT/issues/3999>
- Polygraphy contributions need a DCO sign-off on every commit. `observed`, `[V]` local `TensorRT/CONTRIBUTING.md`
- Ultralytics is AGPL-3.0, which limits building on it inside an Apache-2.0 project. `[V]` licence from GitHub API; consequence `[I]`
- Demand. `not verified`: no interviews.

## Consequences

- No package, dependencies or code layout are chosen until the outcome ADR. The skeleton in [ARCHITECTURE.md](../ARCHITECTURE.md) stays provisional.
- The prototype is a discovery artefact, kept outside `src/` until a build decision.
- If the outcome is "contribute", this repository keeps the discovery evidence and is archived as described in [GOVERNANCE.md](../../GOVERNANCE.md#archiving), or turns into a recipe collection.
