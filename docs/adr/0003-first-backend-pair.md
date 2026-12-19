# 0003: First backend pair: ONNX Runtime and TensorRT on a DETR-family detector

- Status: Accepted (2026-12-19)
- Date: 2026-12-18
- Deciders: @Lourdhu02

## Context

[ADR 0002](0002-compare-across-deployment-backends.md) set the boundary: the same model on two backends, or two versions of one backend. Discovery needs one pair and one real model to reproduce a case and try the measurement method. Evidence is in [backend-candidates.md](../discovery/backend-candidates.md) and [regression-cases.md](../discovery/regression-cases.md).

## Options considered

1. **ONNX Runtime FP32 (reference) against TensorRT (candidate), D-FINE detector.** Most public cases involve TensorRT. Covers a backend switch and a TensorRT version upgrade with one model. Needs an NVIDIA GPU.
2. **ONNX Runtime CPU against OpenVINO CPU.** Needs only an x86 machine. Public cases for OpenVINO found so far are on the GPU plugin, not CPU.
3. **PyTorch against Core ML.** One clear case (PC-05). Needs Apple hardware; Core ML runs only on Apple platforms.

## Decision

Option 1. ONNX Runtime FP32 on CPU is the reference; TensorRT is the candidate, compared at two TensorRT versions. The model is a D-FINE checkpoint from Hugging Face.

The hardware is the maintainer's two DGX Spark machines (NVIDIA GB10 GPU, Arm64). The first step is to confirm that the ONNX Runtime and TensorRT versions in PC-01 install and run there. If an older TensorRT release does not support GB10, compare the earliest and latest releases that do, and record the exact versions. `not verified` until that step is done. Option 2 stays the fallback if TensorRT cannot run on that platform.

## Evidence

- PC-01: D-FINE gives wrong results on TensorRT 11.1 against ONNX Runtime and TensorRT 10.13, open since 1 July 2026, with reports on five GPU types. `reported`, `[V]` <https://github.com/NVIDIA/TensorRT/issues/4813>
- A public checkpoint reproduces it without private files and is Apache-2.0. `reported`, `[V]` <https://huggingface.co/ustc-community/dfine-large-obj2coco-e25>
- Polygraphy reads both backends, so tensor-level diagnosis needs no new code. `observed` in local source, `[V]` `TensorRT/tools/Polygraphy/polygraphy/tools/args/backend/runner_select.py`
- Six of ten public cases involve TensorRT. `[V]` regression-cases.md
- Maintainer hardware. `not verified`

## Consequences

- The first fixture is a D-FINE ONNX export plus a few licence-clean images. Image licences still need choosing.
- Detection matching rules in [metrics-and-tolerances.md](../discovery/metrics-and-tolerances.md) are tried first; classification and segmentation wait.
- TensorRT's pace of releases means the version pair must be pinned in every result.
- Next: confirm hardware, reproduce PC-01, then accept or reject this ADR.
