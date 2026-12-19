# timing

> Provisional. This folder is part of a proposed layout. Nothing here is decided until the discovery exit decision in [ADR 0004](../../../docs/adr/0004-reuse-polygraphy-before-building.md) chooses to build. It holds no code yet. See [ARCHITECTURE.md](../../../docs/ARCHITECTURE.md).

## What goes here

Latency measurement: warm-up by count and time, timed runs over a minimum duration, GPU synchronisation, and median, p90, p99 and spread. Practice drawn from trtexec, benchmark_app, perf_analyzer and MLPerf; see the latency section of [metrics-and-tolerances.md](../../../docs/discovery/metrics-and-tolerances.md#latency).

## Naming rules

- Separate files for the measuring loop and for statistics.
- Times are stored in milliseconds as floats, with the clock source named in the result.
