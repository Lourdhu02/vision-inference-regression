# Causes of backend differences

Checked on 18 December 2026. Each cause is backed by at least one public report. Case IDs (`PC-nn`) point to [regression-cases.md](../discovery/regression-cases.md). Marks are explained in [README.md](README.md#evidence-marks).

## 1. Reduced precision turned on by default

- TensorRT 10.14 built a D-FINE detector with TF32 by default. Detections at score 0.45 or above fell from 12 to 0 on one frame; `--noTF32` brought back 11. `[V]` <https://forums.developer.nvidia.com/t/tensorrt-10-14-silently-produces-wrong-detection-scores-for-d-fine-detr-style-models-on-rtx-5090-sm-120-default-build-drops-12-detections-to-0/380512> (PC-01)
- In the same model family, one commenter measured eager TF32 against eager FP32 at a mean absolute difference of 0.57 on class logits, with seeded random input. `[V]` <https://github.com/NVIDIA/TensorRT/issues/4813> (PC-01)
- The OpenVINO GPU plugin runs models in f16 by default while the CPU plugin runs f32, according to an OpenVINO maintainer. That explained a classifier giving different results on CPU and GPU. `[V]` <https://github.com/openvinotoolkit/openvino/issues/24779> (PC-06)

## 2. FP16 overflow and large activations

- GroundingDINO converted to a TensorRT FP16 engine gave large output differences. A commenter recovered accuracy by keeping the encoder and decoder in FP32, at a speed cost. `[V]` <https://github.com/NVIDIA/TensorRT/issues/3413> (PC-04)
- A TensorRT maintainer said FP16 accuracy is best on normalised data and suggested scaling large-magnitude subgraphs down. `[V]` <https://github.com/NVIDIA/TensorRT/issues/3999>
- Polygraphy's guide gives the same advice: normalise inputs and fall back problem layers to FP32. `[V]` local `TensorRT/tools/Polygraphy/how-to/work_with_reduced_precision.md`

## 3. Kernel and tactic changes between versions

- D-FINE gave correct results on TensorRT 10.13.3.9 and wrong ones on 11.1.0.106 with an FP32 strongly typed engine and no build warning. Later comments report the same on 10.14, 10.16 and 11.4, NaN outputs on 11.4, and different results for identical rows in one batch. `[V]` <https://github.com/NVIDIA/TensorRT/issues/4813> (PC-01)
- A TensorRT 10.0 engine gave wrong results where 8.6 was correct; a reviewer noted the two versions chose different tactics. `[V]` <https://github.com/NVIDIA/TensorRT/issues/3999>
- NAFNet ran much slower on TensorRT 10.0 than 8.6 on a T4. The workaround was builder optimisation level 5; the fix shipped in 10.3. `[V]` <https://github.com/NVIDIA/TensorRT/issues/3896> (PC-10)

## 4. Specific operators

- In the D-FINE case, replacing `GridSample` with an equivalent bilinear sampling built from gathers made TensorRT match PyTorch. This is the reporter's workaround, not a confirmed root cause. `[V]` <https://github.com/NVIDIA/TensorRT/issues/4813>
- DINO converted through MMDeploy with a custom `grid_sampler` plugin gave totally different boxes on TensorRT 10.3 in both FP16 and FP32. `[V]` <https://github.com/NVIDIA/TensorRT/issues/4404> (PC-03)

## 5. Resize and interpolation

- An HRNet segmentation model gave shifted, smaller masks on TensorRT 7 than in PyTorch, linked to `align_corners` handling in Resize. `[V]` <https://github.com/onnx/onnx-tensorrt/issues/457> (PC-08)
- ONNX Resize has six coordinate transformation modes and four nearest-rounding modes, with defaults `half_pixel` and `round_prefer_floor`. A converter that maps a mode wrongly changes every resized pixel. `[V]` <https://onnx.ai/onnx/operators/onnx__Resize.html>, `[I]` for the consequence.
- A Core ML user asked which resize algorithm Core ML uses, after 10% differences against PyTorch on some heads. `[V]` <https://github.com/apple/coremltools/issues/2620>

## 6. Non-maximum suppression and post-processing

- A YOLO11 model exported to Core ML (ML Program) with NMS returned no boxes or boxes outside the image, while TFLite was correct. The behaviour depended on the number of classes. Ultralytics 8.3.207 pads class scores to a multiple of 80 as a workaround. `[V]` <https://github.com/ultralytics/ultralytics/issues/22309> (PC-05)
- TensorRT release notes are reported to list a 10.x latency regression for networks with data-dependent shapes such as NMS, addressed in 10.8. `[S]` <https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/release-notes-10/10.8.0.html>

## 7. Preprocessing mismatch

- A YOLOv9s TensorRT engine on Jetson Orin Nano gave one giant box while ONNX in OpenCV was correct. An NVIDIA engineer suspected the inputs were not identical. Unresolved. `[V]` <https://forums.developer.nvidia.com/t/tensorrt-engine-produces-incorrect-yolo-detections-vs-onnx-on-jetson-orin-nano/340752> (PC-09)
- A maintainer noted that TensorFlow export paths normalise pixel indices in a way the ONNX path did not, which changed quantisation results. `[V]` <https://github.com/microsoft/onnxruntime/issues/10787> (PC-07)

## 8. Export settings

- A ResNet-18 gave different logits after ONNX export. The reporter fixed it by changing export settings (eval training mode, constant folding, TorchScript exporter). `[V]` <https://github.com/microsoft/onnxruntime/issues/26504>

## 9. INT8 quantisation range and calibration

- YOLOv5s quantised with ONNX Runtime static quantisation scored 0 mAP. The maintainer found tensors near the output ranged up to about 736, too wide for 8 bits; excluding those nodes fixed it. `[V]` <https://github.com/microsoft/onnxruntime/issues/10787> (PC-07)
- An Ultralytics blog reports that entropy calibration recovered TensorRT INT8 accuracy compared with max calibration for YOLOv8m. `[S]` <https://www.ultralytics.com/blog/yolo-tensorrt-int8-entropy-calibration>

## 10. Execution provider and plugin bugs

- `onnxruntime-openvino` 1.16 on GPU disagreed with PyTorch for a small convolution model where 1.14 agreed. Closed as stale without a fix. `[V]` <https://github.com/microsoft/onnxruntime/issues/20357> (PC-02)

## 11. Synthetic inputs hide or exaggerate differences

- trtexec documentation warns that random inputs can misrepresent models with data-dependent shapes and suggests real data. `[V]` <https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/benchmarking.html>
- Polygraphy's accuracy guide starts by asking whether real input data makes a difference. `[V]` local `TensorRT/tools/Polygraphy/how-to/debug_accuracy.md`

## What this means for the project

- Most failures above were silent: the build or export succeeded and only a comparison found them. `[I]` from PC-01, PC-04, PC-05.
- Several causes are settings, not bugs (TF32, GPU f16 default, export flags). A useful report names the settings in force on both sides. `[I]`
- Detection failures show up as missing or moved boxes and collapsed recall, which element-wise tensor checks report as one large number. A task-level comparison would say what changed. `[I]`
