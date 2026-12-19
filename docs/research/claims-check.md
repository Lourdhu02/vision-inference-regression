# Claims check

Checked on 18 December 2026. The project documents made few factual claims; each one found is listed. Process rules (tooling choices, release steps, conduct) are choices, not claims, and are left out. Marks are explained in [README.md](README.md#evidence-marks).

| Claim | Where | Result | Evidence |
| --- | --- | --- | --- |
| Predictions can change when the same model runs on another backend | [README.md](../../README.md) | Confirmed, as reported cases | `[V]` PC-01 to PC-09 in [regression-cases.md](../discovery/regression-cases.md) |
| Latency can change | README.md | Confirmed, one reported case | `[V]` PC-10, <https://github.com/NVIDIA/TensorRT/issues/3896> |
| Resource use can change | README.md | Could not verify: no public case found | Search log in [prior-art.md](../discovery/prior-art.md#search-log) |
| Changes go unnoticed until it ships | README.md | Corrected to "can be silent". Cases show builds with no warning and `trtexec` printing PASSED on NaN output `[V]`. Whether any shipped unnoticed is not stated in the sources. | `[V]` <https://github.com/NVIDIA/TensorRT/issues/4813>; NVIDIA forum report in PC-01 |
| There is no code and no release | README.md, PLAN.md | Confirmed: no source files, no package, no tags in the working tree | `[V]` local repository listing |
| Licence is Apache-2.0 | README.md, CITATION.cff | Confirmed | `[V]` local `LICENSE` |
| The comparison boundary is recorded in PLAN.md | [ADR 0002](../adr/0002-compare-across-deployment-backends.md) | Confirmed | `[V]` local `PLAN.md` |
| "Whether an existing tool already covers the need" is open | README.md | Corrected: partly answered. Polygraphy and Ultralytics `benchmark` cover much of it; the gap is narrow | `[V]` [prior-art.md](../discovery/prior-art.md#conclusion) |
| Demand and a technical gap are not verified | PLAN.md | Still true for demand. The gap is now partly verified as narrow. | `[V]` prior-art; no interviews |
| LiteRT is TensorFlow Lite | [backend-candidates.md](../discovery/backend-candidates.md) | Confirmed: LiteRT describes itself as the successor to TensorFlow Lite | `[V]` <https://github.com/google-ai-edge/LiteRT> |
| Small score changes can add or remove boxes near the threshold | [metrics-and-tolerances.md](../discovery/metrics-and-tolerances.md) | Confirmed by a reported case: 12 detections to 0 at score 0.45 | `[V]` NVIDIA forum report in PC-01 |
| Precision (FP32, FP16, INT8) may need different tolerances | metrics-and-tolerances.md | Confirmed in part: Polygraphy says its defaults suit FP32 only. No source gives FP16 or INT8 values. | `[V]` local Polygraphy `examples/cli/run/01_comparing_frameworks/README.md` |
| The docs workflow runs lychee offline on Markdown | [DEVELOPMENT.md](../DEVELOPMENT.md) | Confirmed | `[V]` local `.github/workflows/docs.yml` |
| Research has not started | [RESEARCH.md](../../RESEARCH.md) | Corrected: desk research done on 18 December 2026 | This folder |

## Not checked

- Whether every TensorRT version in PC-01 runs on the maintainer's DGX Spark GPU (GB10, Arm64), which the first pair needs. `not verified`
- The licence of the TensorRT runtime library itself, as opposed to the open source repository. `not verified`
- The ONNX Runtime star count of 216, which looks wrong. `not verified`
