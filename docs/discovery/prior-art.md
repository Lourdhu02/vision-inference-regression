# Prior art

Status: survey done on 18 December 2026. Gap conclusion reached; it is narrow. Marks are explained in [research marks](../research/README.md#evidence-marks). Stars, licence and last push come from the GitHub API on that date `[V]`.

## Survey

### Output comparison across backends

| Tool | Link | Stars, licence, last push | What it covers | What it misses for this project | Evidence |
| --- | --- | --- | --- | --- | --- |
| Polygraphy 0.53.9 (in TensorRT repo) | <https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy> | Repo 13525, Apache-2.0, 2026-12-16 | `polygraphy run` compares TensorRT, ONNX Runtime and TensorFlow outputs. Tolerances `atol` and `rtol` default to 1e-5, per output, element-wise or by mean, median, max or quantile. Also top-k index match, L2, cosine, PSNR, SNR and LPIPS. Marks every layer as an output to find the first bad layer. Saves and loads outputs, so it compares across TensorRT versions, machines and outputs made outside Polygraphy. Custom compare function by script. Warm-up option. | No OpenVINO, LiteRT or Core ML runner on the command line; a PyTorch runner exists in the Python API only. No detection box matching or mask IoU. Timing reports an average only, no percentiles. | `[V]` local `polygraphy/comparator/compare.py`, `polygraphy/tools/args/comparator/comparator.py`, `polygraphy/tools/args/backend/runner_select.py`, `examples/cli/run/02_comparing_across_runs`, `examples/cli/run/06_comparing_with_custom_output_data` |
| Ultralytics `benchmark` mode | <https://docs.ultralytics.com/modes/benchmark/> | 64350, AGPL-3.0, 2026-12-18 | Exports one model to about 25 formats including ONNX, OpenVINO, TensorRT, Core ML, TFLite, NCNN. Reports mAP50-95 (or top-1, mIoU), inference ms and FPS per format on a labelled dataset. A float `verbose` asserts every format's metric is above a floor. `ProfileModels` times ONNX and TensorRT with 10 warm-up runs, at least 60 s, and sigma clipping. | Ultralytics models only for export. Needs a labelled dataset. No per-image or per-box comparison against a reference backend, so two formats with equal mAP can still disagree on individual boxes. One square image size. AGPL-3.0. | `[V]` docs page; `[V]` <https://github.com/ultralytics/ultralytics/blob/main/ultralytics/utils/benchmarks.py> |
| Hugging Face Optimum ONNX export | <https://huggingface.co/docs/optimum/exporters/onnx/usage_guides/export_a_model> | optimum 3547, Apache-2.0, 2026-12-14 | Validates exported ONNX outputs against PyTorch with `--atol` (model default, 1e-4 in the example). Supports image classification, object detection and segmentation tasks for Transformers models. | Export time only; one target (ONNX). No task-level matching, no latency, Hugging Face models only. | `[V]` docs page |
| MMDeploy regression test | <https://mmdeploy.readthedocs.io/en/latest/07-developer-guide/regression_test.html> | 3163, Apache-2.0, last push 2024-09-30, last release v1.3.1 (2023-12-25) | Converts OpenMMLab models to ONNX Runtime, TensorRT, OpenVINO, ncnn, TorchScript, SNPE and others, evaluates each on a dataset and passes if the metric is within a per-metric tolerance of PyTorch. | No activity since September 2024. OpenMMLab models only. Dataset metric, not per-image comparison. No speed in the regression test. | `[V]` docs page; repo dates from API |
| onnx2tf `-cotof` | <https://github.com/PINTO0309/onnx2tf> | 1007, MIT, 2026-09-14 | Checks every operation of an ONNX to LiteRT/TFLite conversion against ONNX, with threshold `-cotoa`. FP32 only. | One conversion path. Dummy inputs by default. No task-level matching, no latency. | `[V]` README via API |
| coremltools debugging utilities | <https://apple.github.io/coremltools/docs-guides/source/mlmodel-debugging-perf-utilities.html> | 5475, BSD-3-Clause, 2026-09-30 | `MLModelComparator` finds operations that differ between two Core ML builds (for example FP32 against FP16 or compute units). Torch comparators against PyTorch. `MLModelBenchmarker` measures load time, latency and per-operation time. Experimental namespace. | Core ML only. Comparison function is user-supplied. | `[V]` docs page |
| ExecuTorch Inspector | <https://docs.pytorch.org/executorch/stable/model-inspector> | executorch 5234, licence not recognised by API, 2026-12-18 | `calculate_numeric_gap` compares runtime intermediate outputs with the exported graph by MSE, L1 or SNR. | ExecuTorch only. | `[S]` search summary of docs |
| Google Model Explorer | <https://github.com/google-ai-edge/model-explorer> | 1615, Apache-2.0, 2026-12-14 | Graph viewer with per-node data overlays, for example error between a quantised and a float LiteRT model. | Visual inspection, no pass/fail, no runners. | `[S]` search summary of Google blog |
| ONNX Runtime `qdq_loss_debug` | <https://github.com/microsoft/onnxruntime/blob/main/onnxruntime/python/tools/quantization/qdq_loss_debug.py> | onnxruntime 216 (see note), MIT, 2026-12-18 | Saves intermediate activations so a float and a quantised model can be compared layer by layer. | Quantisation debugging in ONNX Runtime only. | `[V]` source docstring via API |
| Qualcomm AI Hub inference and profile jobs | <https://workbench.aihub.qualcomm.com/docs/hub/inference_examples.html> | ai-hub-models 1290, BSD-3-Clause, 2026-12-18 | Runs a model on hosted Snapdragon devices, returns outputs and per-layer timing. The docs compare on-device top-5 with PyTorch and suggest KL divergence or accuracy. | Hosted service needing an account; Qualcomm targets only. Comparison is a code example, not a check. | `[V]` docs page |
| Unified AI Runtime | <https://github.com/vnk8071/unified-ai-runtime> | 5, Apache-2.0, created 2026-10-05 | One C API over many runtimes. A benchmark script runs each backend, checks outputs against the original and ranks by latency. | Very new and small. Runtime wrapper first; no task-level matching seen. | `[V]` README via API |

### Performance only

| Tool | Link | Stars, licence, last push | What it covers | What it misses | Evidence |
| --- | --- | --- | --- | --- | --- |
| trtexec | <https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html> | In TensorRT repo | 200 ms warm-up, then at least 10 iterations or 3 s. Reports min, max, mean, median, p90, p95, p99, enqueue time and GPU compute time. Spin-wait on by default. | No output comparison. TensorRT only. | `[V]` docs page |
| OpenVINO `benchmark_app` | <https://docs.openvino.ai/2026/get-started/learn-openvino/openvino-samples/benchmark-tool.html> | openvino 13891, Apache-2.0, 2026-12-18 | Latency median, average, min, max and throughput. Times the first inference separately. Takes `.xml` or `.onnx`. | No output check. OpenVINO only. | `[V]` docs page |
| OpenVINO Accuracy Checker | <https://docs.openvino.ai/2026/documentation/legacy-features.html> | open_model_zoo 4452 | Was a dataset accuracy tool with launchers for several frameworks. | Removed or replaced; Open Model Zoo is no longer maintained. | `[V]` legacy features page |
| Triton perf_analyzer | <https://github.com/triton-inference-server/perf_analyzer> | 167, BSD-3-Clause, 2026-12-04 | Load generator for inference servers. Measurement windows of 5000 ms by default; reports p50, p90, p95, p99. | No output correctness check. Server-level, not model-level. | `[V]` `docs/measurements_metrics.md` |
| Triton Model Analyzer | <https://github.com/triton-inference-server/model_analyzer> | 531, Apache-2.0, 2026-12-11 | Searches Triton model configurations for throughput, latency and memory. | No output comparison. Triton only. | `[V]` README |
| Optimum-Benchmark | <https://github.com/huggingface/optimum-benchmark> | 340, Apache-2.0, 2026-11-10 | Multi-backend benchmarking for Transformers, timm and Diffusers models. | Performance focus; output comparison not seen. | `[V]` repo description via API |
| MLPerf Inference | <https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc> | inference 1677, Apache-2.0, 2026-12-08 | Accuracy must reach 99% (or 99.9%) of the FP32 reference metric; YOLO11l has 95% and 99% targets. SingleStream latency is a p90 early-stopping estimate over at least 600 s. | A benchmark rule set, not a user tool. | `[V]` rules page |

Note: the ONNX Runtime repository showed 216 stars on the page and in the API on 18 December 2026. That number looks wrong for the project's reach; the cause was not checked. `not verified`

## Search log

| Date | Where | Search terms | Result |
| --- | --- | --- | --- |
| 2026-12-18 | Local clone | Polygraphy source, examples, how-to guides | Runners, compare functions, defaults, save and load outputs, custom compare script |
| 2026-12-18 | Web | ultralytics benchmark verbose floor | Docs page and official `benchmarks.py` |
| 2026-12-18 | Web | OpenVINO Accuracy Checker deprecated removed | Legacy features pages 2023.3 to 2026 |
| 2026-12-18 | Web | trtexec warm-up percentile spin wait | TensorRT benchmarking page |
| 2026-12-18 | Web | mmdeploy regression test multiple backends | MMDeploy developer guide |
| 2026-12-18 | Web (extended) | open source tool compare model outputs and latency across runtimes | Unified AI Runtime; academic runtime benchmarks |
| 2026-12-18 | Web | ExecuTorch Inspector numeric gap; Model Explorer node data | ExecuTorch and Google docs summaries |
| 2026-12-18 | GitHub issues | TensorRT fp16 onnxruntime different output | PC-01, PC-03, PC-04, issue 3999 |
| 2026-12-18 | Web | OpenVINO GPU FP16 different results; ORT regression; TFLite delegate; Core ML NMS; resize align_corners; INT8 mAP drop; TensorRT 10 slower | PC-02, PC-05 to PC-10; no LiteRT case with a clear cross-backend difference |
| 2026-12-18 | Web | resource or memory regression across backends | No case found |

## Conclusion

A gap exists but it is narrow. `[I]` from the rows above.

- **Already covered.** Tensor-level comparison of ONNX Runtime against TensorRT, including across TensorRT versions and machines, is what Polygraphy does, and TensorRT maintainers point users to it in PC-03 and issue 3999 `[V]`. Ultralytics users get multi-format accuracy and speed with a pass floor from `benchmark` `[V]`. Each vendor has its own latency tool `[V]`.
- **Not covered.** A backend-neutral check that compares final predictions (matched boxes, masks, top-k labels) of a reference backend against a candidate backend or version, on a few user images without labels, with latency percentiles and a pass/fail result. No surveyed tool does all of that for models outside Ultralytics and OpenMMLab `[I]`. MMDeploy came closest and has been inactive since September 2024 `[V]`.
- **For whom.** Engineers deploying detectors that are not Ultralytics models, such as the DETR family, to TensorRT or other runtimes, and checking backend upgrades. PC-01 shows several such people writing their own comparison scripts `[V]`. Whether they would adopt a tool is untested: no interviews yet.
- **How narrow.** Polygraphy accepts saved outputs from any backend and custom compare functions `[V]`. A detection-aware compare function plus a way to save other backends' outputs would cover much of the gap inside Polygraphy, for TensorRT users. The remaining gap is non-NVIDIA pairs and latency percentiles. `[I]` See [ADR 0004](../adr/0004-reuse-polygraphy-before-building.md).
