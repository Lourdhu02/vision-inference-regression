# Vision Inference Regression: plan

**Status:** discovery; a prototype exists and is tested on synthetic outputs only; no release.

## Problem to validate

The first version compares the same vision model across deployment backends. It should detect differences in model outputs and performance. The exact users, backend pair, metrics, and tolerances still need validation.

After research, the problem is narrower: tensor-level comparison for ONNX Runtime and TensorRT already exists in Polygraphy, and Ultralytics covers its own models. What is missing is a task-level comparison of final predictions, with latency percentiles and pass/fail, for models outside Ultralytics and OpenMMLab. See [RESEARCH.md](RESEARCH.md).

## Discovery checklist

- [x] Choose the comparison boundary: deployment backends.
- [ ] Choose an initial backend pair and a real model that runs on both. Proposed in [ADR 0003](docs/adr/0003-first-backend-pair.md): ONNX Runtime and TensorRT on D-FINE; needs hardware confirmed.
- [ ] Collect two or three real regression cases with shareable fixtures. Ten public candidates listed; none reproduced.
- [ ] Define output matching and tolerances, latency measurement, warm-up, and hardware controls. Proposals written; not tried.
- [ ] Decide which resource metrics can be measured reliably on both backends. No public resource case found; proposal is report-only.
- [x] Survey existing tools and document what they miss. Done 18 December 2026 in [prior-art.md](docs/discovery/prior-art.md).
- [ ] Reproduce PC-01 on the proposed pair and record it as the first `RC-` case.
- [x] Prototype the detection comparison as a Polygraphy compare-function script ([ADR 0004](docs/adr/0004-reuse-polygraphy-before-building.md)). Written on 20 December 2026 as [scripts/compare-detections.py](scripts/compare-detections.py) and the `vir` command; tested on synthetic outputs only, not yet run inside Polygraphy or on real outputs.
- [ ] Hold three interviews, starting with people from the public cases.
- [ ] Record the outcome: build, contribute to Polygraphy, or stop.
- [ ] Write a small first-version specification before selecting dependencies or code layout. Only if the outcome is build.

## First release gate

Do not announce a release until the tool has a documented input format, repeatable checks on real fixtures, clear pass/fail output, tests, installation instructions, and a support statement.

The release schedule will be set after discovery. This document does not claim that demand has been verified. The technical gap is verified only as narrow, from desk research.

## Changes after research, 18 December 2026

| Change | Why | Evidence |
| --- | --- | --- |
| Added a narrower problem paragraph | Polygraphy and Ultralytics `benchmark` already cover tensor-level and per-format comparison | [prior-art.md](docs/discovery/prior-art.md#conclusion) |
| Annotated the backend pair item with the proposal | One public case (PC-01) fits ONNX Runtime and TensorRT with a public Apache-2.0 model | [ADR 0003](docs/adr/0003-first-backend-pair.md), <https://github.com/NVIDIA/TensorRT/issues/4813> |
| Annotated the cases item | Ten public cases found, all `reported` | [regression-cases.md](docs/discovery/regression-cases.md) |
| Annotated the tolerances item | Practice from Polygraphy, trtexec, MLPerf and others collected; proposals written | [metrics-and-tolerances.md](docs/discovery/metrics-and-tolerances.md) |
| Annotated the resource item | No public resource regression case found | [prior-art.md](docs/discovery/prior-art.md#search-log) |
| Ticked the survey item | Survey done with a gap conclusion | [prior-art.md](docs/discovery/prior-art.md) |
| Added items: reproduce PC-01, Polygraphy prototype, three interviews, outcome decision | The gap may close inside Polygraphy; building first would repeat its work | [ADR 0004](docs/adr/0004-reuse-polygraphy-before-building.md) |
| Made the spec item conditional on a build outcome | Contributing upstream or stopping are now real options | ADR 0004 |
| Reworded the release gate's last sentence | The gap is now partly checked; demand is not | [claims-check.md](docs/research/claims-check.md) |

What to do now: confirm the PC-01 TensorRT and ONNX Runtime versions run on DGX Spark (GB10, Arm64); reproduce PC-01 with Polygraphy on ONNX Runtime and TensorRT; write the detection comparison as a compare-function script; show the result to people in issue 4813 and ask the interview questions. If Polygraphy plus the script answers their need, contribute or publish a recipe rather than build a tool.
