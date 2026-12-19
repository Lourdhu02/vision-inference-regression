# Regression cases

Status: ten public candidate cases found on 18 December 2026; none reproduced. A case is a real instance where the same model behaved differently on two backends or two backend versions. Submit one with the regression case issue form.

## Accepted cases

None yet. IDs are `RC-001`, `RC-002` and so on, assigned by the maintainer when a case is accepted and reproduced.

| ID | Title | Task | Backend A | Backend B | Hardware | Evidence mark | Fixture status | Issue |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | | |

Fixture status is one of: `public` (linked and licence-clean), `pending` (submitter is checking rights), `private` (cannot be shared, recorded as `reported` only).

## Public candidate cases

Found in public issues and forums. Each was read in full (`[V]`, see [research marks](../research/README.md#evidence-marks)) and is `reported`: stated by the issue author, not reproduced here. `PC-` IDs are for this list only. A candidate becomes an `RC-` case when the maintainer reproduces it with a licence-clean fixture.

| ID | Model and task | Backend A | Backend B | Symptom | Cause | Fixture | Source |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PC-01 | D-FINE (DETR family), detection | ONNX Runtime 1.21.1, FP32; also TensorRT 10.13.3.9 | TensorRT 11.1.0.106, FP32 strongly typed | Scores off by up to 0.15, boxes by up to 597 px; recall 0.49 to 0.34 on VisDrone | Unknown; `GridSample` rewrite fixes it for the reporter | `pending`: public Apache-2.0 checkpoint | [#4813](https://github.com/NVIDIA/TensorRT/issues/4813) |
| PC-02 | Small PyTorch conv net, regression output | onnxruntime-openvino 1.14.0, GPU | onnxruntime-openvino 1.16.0, GPU | Output disagrees with PyTorch for one of three models | Unknown; closed as stale | `pending`: synthetic script in issue | [#20357](https://github.com/microsoft/onnxruntime/issues/20357) |
| PC-03 | DINO via MMDeploy, detection | ONNX Runtime with custom op | TensorRT 10.3.0, FP16 and FP32 | Scores an order of magnitude lower, boxes totally different | Unknown; custom `grid_sampler` plugin involved | `private`: custom-trained model | [#4404](https://github.com/NVIDIA/TensorRT/issues/4404) |
| PC-04 | GroundingDINO, detection | ONNX Runtime, FP16 | TensorRT 8.6.1.6, FP16 | Large output difference | FP16 range in encoder and decoder; FP32 there recovers accuracy | `pending`: ONNX file shared by a commenter | [#3413](https://github.com/NVIDIA/TensorRT/issues/3413) |
| PC-05 | YOLO11, custom classes, detection | TFLite and PyTorch | Core ML ML Program with NMS | No boxes, or boxes outside the image | Core ML NMS behaviour depends on class count; padded in Ultralytics 8.3.207 | `private`: user model | [#22309](https://github.com/ultralytics/ultralytics/issues/22309) |
| PC-06 | Custom Keras CNN, classification | OpenVINO 2024.1.0, CPU | OpenVINO 2024.1.0, GPU | Completely different results after upgrading from 2023.x | GPU plugin defaults to f16 inference precision | `pending`: synthetic script in issue | [#24779](https://github.com/openvinotoolkit/openvino/issues/24779) |
| PC-07 | YOLOv5s, detection | ONNX Runtime 1.10.0, FP32 | ONNX Runtime 1.10.0, static INT8 | 0 mAP after quantisation | Output tensors too wide for 8 bits | `pending`: AGPL-3.0 model, COCO images | [#10787](https://github.com/microsoft/onnxruntime/issues/10787) |
| PC-08 | HRNet, semantic segmentation | PyTorch 1.5 | TensorRT 7.0.0.11 via ONNX opset 10 | Masks shifted and smaller | Resize `align_corners` handling | `private`: custom-trained model | [onnx-tensorrt #457](https://github.com/onnx/onnx-tensorrt/issues/457) |
| PC-09 | YOLOv9s, detection | ONNX in OpenCV C++ | TensorRT 8.5.2 on Jetson Orin Nano | One giant box, infinities in output | Suspected preprocessing mismatch; unresolved | `private`: not shared | [NVIDIA forum](https://forums.developer.nvidia.com/t/tensorrt-engine-produces-incorrect-yolo-detections-vs-onnx-on-jetson-orin-nano/340752) |
| PC-10 | NAFNet, image restoration (latency) | TensorRT 8.6 | TensorRT 10.0 | Much slower; mean GPU compute about 540 ms on 10.0 | Fixed in 10.3; builder optimisation level 5 as workaround | `pending`: public model, licence not checked | [#3896](https://github.com/NVIDIA/TensorRT/issues/3896) |

All facts in this table are `[V]` from the linked page, read on 18 December 2026. Causes are as stated in the thread, not confirmed here.

### Notes on the strongest candidates

**PC-01** is the best first case. `[I]`

- It is current: opened 1 July 2026, still open, with datapoints from at least five people on RTX 5070 Ti, RTX 4060 Laptop, A16, RTX 5060 Ti and H100. `[V]` <https://github.com/NVIDIA/TensorRT/issues/4813>
- It needs no private files. One commenter used the public checkpoint `ustc-community/dfine-large-obj2coco-e25` on TensorRT 11.4.0.106, H100 and torch 2.15.0. `[V]` same issue. The checkpoint is Apache-2.0. `[V]` <https://huggingface.co/ustc-community/dfine-large-obj2coco-e25>
- It covers both boundaries in [ADR 0002](../adr/0002-compare-across-deployment-backends.md): a backend switch (ONNX Runtime to TensorRT) and a version upgrade (10.13 to 11.1).
- A related forum report shows the same family failing on TensorRT 10.14.1.48 against 10.8.0.43 on an RTX 5090, with `trtexec` still printing PASSED on all-NaN output. `[V]` <https://forums.developer.nvidia.com/t/tensorrt-10-14-silently-produces-wrong-detection-scores-for-d-fine-detr-style-models-on-rtx-5090-sm-120-default-build-drops-12-detections-to-0/380512>
- Reproducing it needs an NVIDIA GPU. The maintainer's DGX Spark machines (GB10, Arm64) are the planned hardware; support for each TensorRT version in the report is `not verified`.

**PC-05** shows a mobile case where final outputs differ because of NMS inside the exported model, which a tensor-level check before NMS would miss. `[I]`

**PC-10** is the only latency case found. No case about memory or other resource use was found. `[V]` search log in [prior-art.md](prior-art.md#search-log)

## Case template

Copy this section for each accepted case.

```markdown
### RC-000: short title

- Evidence mark:
- Submitted by: issue link, or anonymous ID with permission
- Date reported:
- Date reproduced:

**Model**: name, source, format, licence, SHA-256 of the weights.

**Task**: classification, detection, segmentation or other.

**Backend A**: name, exact version, precision, settings.

**Backend B**: name, exact version, precision, settings.

**Hardware and OS**:

**Conversion steps**: how the model got from one backend to the other.

**What differed**: outputs, latency or resource use, with numbers.

**How it was noticed**:

**Fixture**: link, licence, size, number of images.

**Reproduction steps**:

**Notes**: what could not be verified.
```

## Fixture rules

- Public and under a licence that allows redistribution. Record the licence for both images and model.
- No personal data, such as faces or number plates, without consent and a licence that allows it.
- No private datasets, employer material or weights you have no right to share.
- Model files must not be untrusted pickles. Prefer ONNX or safetensors and give a SHA-256 checksum. See [SECURITY.md](../../SECURITY.md#fixtures-and-model-files).
- Keep fixtures small: the fewest images that show the difference.
- Fixtures stay at their published location for now. Where fixtures are stored inside the project is decided in the first-version spec. The provisional index is [cases/README.md](../../cases/README.md).
- Ultralytics models are AGPL-3.0 `[V]` <https://github.com/ultralytics/ultralytics>. Check what that means for a fixture before using one. `[I]`
