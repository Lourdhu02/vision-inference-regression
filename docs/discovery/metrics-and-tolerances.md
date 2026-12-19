# Metrics and tolerances

Status: evidence collected on 18 December 2026; proposals written; no decision made. Proposals are `[I]` until tried on a real pair. Marks are explained in [research marks](../research/README.md#evidence-marks).

## What existing tools do

| Tool | How it compares | Default tolerance | Evidence |
| --- | --- | --- | --- |
| Polygraphy | Element-wise or by mean, median, max or quantile of error, per output. An element fails only when both absolute and relative error exceed their limits. | `atol` 1e-5 and `rtol` 1e-5, meant for FP32; relax for reduced precision | `[V]` local `polygraphy/comparator/compare.py`; `examples/cli/run/01_comparing_frameworks/README.md` |
| Optimum ONNX export | All values close to PyTorch | Per-model `atol`; 1e-4 in the docs example | `[V]` <https://huggingface.co/docs/optimum/exporters/onnx/usage_guides/export_a_model> |
| onnx2tf | Every operation, ONNX against LiteRT, FP32 only | `-cotoa` threshold; docs example 1e-1 for MobileNetV2 | `[V]` onnx2tf README |
| Ultralytics `benchmark` | Dataset metric per format | Absolute floor set by the user, for example 0.25 | `[V]` <https://docs.ultralytics.com/modes/benchmark/> |
| MMDeploy regression | Dataset metric per backend against PyTorch | Per-metric tolerance in the config | `[V]` MMDeploy regression test guide |
| MLPerf Inference | Dataset metric against the FP32 reference | 99% or 99.9% of FP32; YOLO11l 95% and 99% | `[V]` MLPerf inference rules |
| Qualcomm AI Hub example | Top-5 labels side by side with PyTorch | None; suggests KL divergence or accuracy | `[V]` AI Hub inference docs |

Two scales of difference from PC-01, on seeded random input to a D-FINE-L model: eager FP32 against FP64 gave a mean absolute difference of 1.3e-5 on class logits with 100% top-1 agreement; TensorRT FP32 against eager FP32 gave 0.51 and 63%. `[V]` <https://github.com/NVIDIA/TensorRT/issues/4813>. This suggests a noise floor can be measured cheaply and a real failure sits far above it. `[I]`

## Output matching

### Classification

- Evidence: Polygraphy offers top-k index matching `[V]`; Qualcomm compares top-5 `[V]`.
- Proposal: fail on top-1 change; report top-k set overlap and the largest probability change. Treat near-ties (top-2 margin below a set value) as warnings, not failures. `[I]`

### Detection

- Evidence: PC-01 and the related forum report show failures as lost detections, moved boxes and collapsed recall `[V]`. A drop in max score from 0.92 to 0.31 removed all 12 detections at a 0.45 threshold `[V]` forum report linked in [regression-cases.md](regression-cases.md). PC-05 shows NMS inside the exported model changing final boxes `[V]`.
- Proposal `[I]`:
  - Match final boxes of backend B to backend A per class, greedily by IoU, with IoU 0.5 as the match threshold.
  - Report matched pairs (IoU and score change), boxes only in A, and boxes only in B.
  - To avoid threshold flicker, collect B's candidates at a lower score threshold than A's and count a box as lost only if it has no match even there.
  - Compare raw head outputs before NMS as a diagnostic when both backends expose them; judge pass/fail on final boxes, because users ship final boxes.
  - Reference box format: `xyxy` in input-image pixels.

### Segmentation

- Evidence: PC-08 shows resize handling shifting masks `[V]`; ONNX Resize has six coordinate modes `[V]` <https://onnx.ai/onnx/operators/onnx__Resize.html>.
- Proposal: per-class mask IoU and pixel agreement on the label map; report boundary-only disagreement separately, since resize differences concentrate at edges. `[I]`

Decision: not made.

## Numeric tolerances

- No source gives a general tolerance for FP16 or INT8. Polygraphy says its defaults suit FP32 only `[V]`.
- Proposal `[I]`: tensor tolerances are diagnostics, not pass/fail. Pass/fail is task-level. Derive any numeric limit from repeated runs of the reference backend and from an FP32 against FP64 run, as in PC-01, then add a margin per precision. Record the method with each tolerance.

Decision: not made.

## Latency

| Practice | trtexec | benchmark_app | perf_analyzer | MLPerf SingleStream | Ultralytics ProfileModels | PyTorch `benchmark.Timer` |
| --- | --- | --- | --- | --- | --- | --- |
| Warm-up | 200 ms | First inference timed separately | Stabilisation passes | No rule found | 10 runs | Handled by `blocked_autorange` |
| Run length | At least 10 runs or 3 s | 60 s in example log | 5000 ms windows | At least 600 s | At least 60 s; 100 runs ONNX | Adaptive |
| Statistics | min, max, mean, median, p90, p95, p99 | median, mean, min, max | p50, p90, p95, p99 | p90 early-stopping estimate | mean and std after sigma clipping | median, mean |
| GPU sync | Spin-wait on CUDA events by default | Not applicable on CPU | Server side | Not stated | Not stated | Synchronises CUDA |
| Evidence | `[V]` TensorRT benchmarking page | `[V]` OpenVINO benchmark tool page | `[V]` perf_analyzer metrics doc | `[V]` MLPerf rules | `[V]` `benchmarks.py` | `[V]` PyTorch benchmark recipe |

Proposal `[I]`: warm up by both count and time; measure at least a fixed duration; report median, p90, p99 and spread; time inference alone and end to end separately; synchronise GPU work before stopping the clock; use the same batch and input size on both sides.

Decision: not made.

## Hardware and environment controls

- trtexec docs say locked GPU clocks give more consistent numbers but may lower average performance, and ask users to record GPU, driver, CUDA version and clock state with every run. `[V]` TensorRT benchmarking page
- Power and thermal throttling change clocks during a run. `[V]` same page
- PC-01 shows the build profile (static against dynamic batch) changing results, so the engine build settings belong in the record. `[V]` issue 4813
- Proposal `[I]`: record OS, CPU, GPU, driver, runtime versions, precision flags, build profile and clock state with every result; flag a run as noisy when p99 over median exceeds a set ratio.

Decision: not made.

## Resource metrics

- Tools that report resources: Qualcomm profile jobs (memory and compute units) `[V]`; coremltools `MLModelBenchmarker` (load time) `[V]`; Triton Model Analyzer (memory) `[V]`.
- No public case of a memory regression between backends was found. `[V]` search log in [prior-art.md](prior-art.md#search-log)
- Proposal `[I]`: report model load time and peak process memory only; never fail a check on them in the first version.

Decision: not made.

## Answers

| Question | Answer | Evidence mark | Source or ADR | Date |
| --- | --- | --- | --- | --- |
| Where to judge detection pass/fail | Final boxes, with raw outputs as diagnostics | `hypothesis` | This page; PC-05 | 2026-12-18 |
| Are tensor tolerances pass/fail | No, diagnostics only | `hypothesis` | This page | 2026-12-18 |
| Is a memory check worth failing on | No, report only | `hypothesis` | No case found | 2026-12-18 |
