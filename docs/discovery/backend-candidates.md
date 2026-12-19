# Backend candidates

Status: desk-checked on 18 December 2026; nothing installed or run. Versions are the latest GitHub releases seen that day `[V]` (GitHub API). Marks are explained in [research marks](../research/README.md#evidence-marks).

## Evaluation table

| Backend | Version | Hardware | Model support | How to run | Evidence mark | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| PyTorch (eager) | Not pinned | CPU or GPU | Source of the weights for every case in [regression-cases.md](regression-cases.md) | Model's own inference code | `hypothesis` | Polygraphy has a PyTorch runner in its Python API only `[V]` local `polygraphy/backend/pyt/runner.py` |
| ONNX Runtime | v1.32.0, 2026-11-13 | CPU; GPU through execution providers | ONNX export of the model | Python API; Polygraphy `--onnxrt` `[V]` local `runner_select.py` | `reported` | Reference side in PC-01, PC-03, PC-04 |
| TensorRT | v11.5, 2026-11-18 | NVIDIA GPU only | ONNX parsed into an engine | `trtexec`; Polygraphy `--trt` | `reported` | Most public cases (PC-01, PC-03, PC-04, PC-08, PC-09, PC-10) `[V]` |
| OpenVINO | 2026.5.1, 2026-12-09 | Intel CPU, GPU, NPU | ONNX directly or converted IR | `benchmark_app -m model.onnx` `[V]` docs | `reported` | GPU plugin runs f16 by default (PC-06) `[V]` |
| LiteRT (TensorFlow Lite) | v2.5.0, 2026-12-17 | CPU, GPU and NPU delegates | Converted with onnx2tf or litert-torch | LiteRT interpreter | `hypothesis` | LiteRT is the successor to TensorFlow Lite `[V]` repo description. No clear cross-backend case found |
| Core ML | coremltools 9.0, 2025-11-10 | Apple CPU, GPU, Neural Engine | Converted with coremltools | macOS or iOS only | `reported` | PC-05 (NMS) and coremltools issue 2620 `[V]` |

Column guide:

- **Version**: exact package and runtime version checked, plus driver versions where relevant.
- **Hardware**: CPU, GPU or accelerator used for the check.
- **Model support**: which real model ran, its format, and any conversion step.
- **How to run**: the shortest reproducible command or link to written steps.
- **Evidence mark**: see [how evidence is marked](README.md#how-evidence-is-marked).

Suggest a backend with the backend suggestion issue form.

## Criteria for the first pair

Checked against the proposed pair, ONNX Runtime FP32 as reference and TensorRT as candidate, on D-FINE.

- [x] One real, openly licensed model runs on both backends from the same weights. D-FINE checkpoints on Hugging Face are Apache-2.0 `[V]` <https://huggingface.co/ustc-community/dfine-large-obj2coco-e25>; reporters ran them on both `[V]` PC-01.
- [x] Any conversion between the two is documented and repeatable. One ONNX file feeds both `[V]` PC-01.
- [x] Both backends can be pinned to exact versions. Both ship versioned wheels; PC-01 pins `tensorrt==11.1.0.106` and `onnxruntime==1.21.1` `[V]`.
- [x] The maintainer has the hardware to run both: two DGX Spark machines with NVIDIA GB10 GPUs (Arm64). Whether every TensorRT version in PC-01 supports GB10 is `not verified`.
- [x] At least one real regression case exists for the pair. PC-01, PC-03, PC-04 `[V]`, all `reported`.
- [x] Raw outputs are accessible on both, before any backend-specific post-processing. Polygraphy reads both `[V]` local source.
- [x] Both licences allow use in a public test setup. ONNX Runtime is MIT `[V]`; TensorRT's open source parts are Apache-2.0 `[V]`. The TensorRT runtime library licence was not checked. `not verified`
- [ ] Interviews or reported cases suggest people use this pair. Reported cases do `[V]`; no interviews yet.

## Alternative if there is no NVIDIA GPU

ONNX Runtime CPU against OpenVINO CPU needs only an x86 machine. `[I]` OpenVINO reads ONNX directly `[V]` docs. Public evidence for this pair is weaker: PC-02 and PC-06 involve the OpenVINO GPU path, not CPU. `[V]`

## Decision

Accepted in [ADR 0003](../adr/0003-first-backend-pair.md) on 2026-12-19.
