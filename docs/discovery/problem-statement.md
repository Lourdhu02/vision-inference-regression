# Problem statement

Status: draft, updated with desk research on 18 December 2026. Statements are `hypothesis` unless marked otherwise. Source marks are explained in [research marks](../research/README.md#evidence-marks).

## Hypothesis

When a team moves the same computer-vision model from one deployment backend to another, or upgrades a backend version, predictions and performance can change. Teams lack a repeatable way to see those changes before the new backend ships. (`hypothesis`)

Narrowed after research: the missing piece is a task-level comparison of final predictions (boxes, masks, labels) between a reference and a candidate backend, for models outside Ultralytics and OpenMMLab. Tensor-level comparison already exists in Polygraphy. (`hypothesis`, see [prior-art.md](prior-art.md#conclusion))

## Who might have the problem

| Candidate group | Why they might have it | Evidence mark | Source |
| --- | --- | --- | --- |
| Engineers deploying DETR-family detectors to TensorRT | Silent wrong results across TensorRT versions and against ONNX Runtime, found only by hand-written comparison scripts | `reported` | `[V]` PC-01, PC-03, PC-04 in [regression-cases.md](regression-cases.md) |
| Teams upgrading a backend or driver version | Outputs or latency changed after upgrades of TensorRT, OpenVINO and ONNX Runtime | `reported` | `[V]` PC-01, PC-02, PC-06, PC-10 |
| Teams moving a model to edge or mobile targets | Core ML NMS and Jetson engines gave wrong boxes where another format was correct | `reported` | `[V]` PC-05, PC-09 |
| Teams quantising to INT8 | Accuracy collapsed after quantisation | `reported` | `[V]` PC-07 |
| Ultralytics users | Already served by `benchmark` mode for accuracy and speed per format | `reported` | `[V]` [prior-art.md](prior-art.md) |

The first group is the clearest: one open issue has datapoints from at least five people on five GPU types. `[V]` <https://github.com/NVIDIA/TensorRT/issues/4813>. Ultralytics users are listed to show who probably does not need this tool. `[I]`

## What a good outcome looks like for them

To be filled from interviews. Do not guess.

What the cases suggest, to test in interviews `[I]`: a clear statement of which boxes changed and by how much, the settings in force on each side, and the backend version where the change started.

## What would disprove it

Assessed against the evidence on 18 December 2026.

| Condition | Status |
| --- | --- |
| People who deploy vision models say backend differences are rare, small or already caught | Not tested; no interviews held |
| No real regression case can be found for any backend pair | Not met: ten public cases found, none reproduced `[V]` |
| An existing tool already gives repeatable output and performance comparisons for the common pairs | Partly met: Polygraphy for ONNX Runtime and TensorRT tensors, Ultralytics for its own models `[V]` |
| Differences are too hardware- or data-dependent for fixed tolerances | Open: PC-01 results changed with batch profile and GPU `[V]` |

## Open questions

- Is the main pain output drift, latency change, resource change, or something else? Cases found: nine about outputs, one about latency, none about resources. `[V]`
- Do people check differences at export time, at upgrade time, or in CI? Not known.
- Which task type matters most first? Six of ten cases are detection, one classification, one segmentation. `[V]` This reflects what people report publicly, not demand. `[I]`
- Would TensorRT users accept a Polygraphy add-on instead of a new tool? Not known.

## Change log

| Date | Change | Evidence |
| --- | --- | --- |
| 2026-12-18 | Filled candidate groups with sources; narrowed the hypothesis; assessed disproof conditions | [docs/research/](../research/README.md) |
