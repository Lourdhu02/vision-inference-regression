import base64
import io
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

Arrays = dict[str, npt.NDArray[Any]]
RunnerIterations = list[tuple[Arrays, float | None]]
save_archive: Callable[..., None] = np.savez


@dataclass(frozen=True)
class Scene:
    boxes: npt.NDArray[np.float64]
    scores: npt.NDArray[np.float64]
    labels: npt.NDArray[np.int64]
    width: float
    height: float

    def shifted(self, index: int, dx: float, dy: float) -> "Scene":
        boxes = self.boxes.copy()
        boxes[index] += [dx, dy, dx, dy]
        return replace(self, boxes=boxes)

    def nudged(self, index: int, fraction: float) -> "Scene":
        width = self.boxes[index, 2] - self.boxes[index, 0]
        height = self.boxes[index, 3] - self.boxes[index, 1]
        return self.shifted(index, width * fraction, height * fraction)

    def without(self, index: int) -> "Scene":
        keep = np.arange(len(self.scores)) != index
        return replace(
            self, boxes=self.boxes[keep], scores=self.scores[keep], labels=self.labels[keep]
        )

    def with_scores(self, scores: npt.ArrayLike) -> "Scene":
        return replace(self, scores=np.asarray(scores, dtype=np.float64))

    def jittered(self, seed: int, box_sigma: float, score_sigma: float) -> "Scene":
        rng = np.random.default_rng(seed)
        return replace(
            self,
            boxes=self.boxes + rng.normal(0.0, box_sigma, self.boxes.shape),
            scores=np.clip(self.scores + rng.normal(0.0, score_sigma, self.scores.shape), 0, 1),
        )


def make_scene(
    seed: int, count: int = 6, width: float = 640.0, height: float = 480.0, classes: int = 80
) -> Scene:
    rng = np.random.default_rng(seed)
    sizes = rng.uniform(40.0, 160.0, (count, 2))
    left = rng.uniform(0.0, width - sizes[:, 0])
    top = rng.uniform(0.0, height - sizes[:, 1])
    boxes = np.stack([left, top, left + sizes[:, 0], top + sizes[:, 1]], axis=1)
    scores = np.sort(rng.uniform(0.6, 0.98, count))[::-1].copy()
    labels = rng.integers(0, classes, count).astype(np.int64)
    return Scene(boxes, scores, labels, width, height)


def postprocessed_outputs(scenes: list[Scene], queries: int = 300) -> Arrays:
    labels = np.zeros((len(scenes), queries), dtype=np.int64)
    boxes = np.zeros((len(scenes), queries, 4), dtype=np.float32)
    scores = np.full((len(scenes), queries), 0.01, dtype=np.float32)
    for index, scene in enumerate(scenes):
        count = len(scene.scores)
        labels[index, :count] = scene.labels
        boxes[index, :count] = scene.boxes
        scores[index, :count] = scene.scores
    return {"labels": labels, "boxes": boxes, "scores": scores}


def raw_outputs(scenes: list[Scene], queries: int = 300, classes: int = 80) -> Arrays:
    logits = np.full((len(scenes), queries, classes), -9.0, dtype=np.float32)
    pred_boxes = np.full((len(scenes), queries, 4), 0.05, dtype=np.float32)
    for index, scene in enumerate(scenes):
        scale = np.array([scene.width, scene.height, scene.width, scene.height])
        normalised = scene.boxes / scale
        centres = (normalised[:, :2] + normalised[:, 2:]) / 2.0
        sizes = normalised[:, 2:] - normalised[:, :2]
        count = len(scene.scores)
        pred_boxes[index, :count] = np.concatenate([centres, sizes], axis=1)
        with np.errstate(divide="ignore"):
            logit = np.log(scene.scores / (1.0 - scene.scores))
        logits[index, np.arange(count), scene.labels] = logit
    return {"logits": logits, "pred_boxes": pred_boxes}


def encode_array(array: npt.NDArray[Any], legacy: bool = False) -> dict[str, Any]:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=False)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    if legacy:
        return {"array": encoded, "__polygraphy_encoded_ndarray": "polygraphy_serialized_json_type"}
    return {"array": encoded, "polygraphy_class": "ndarray"}


def polygraphy_document(
    runs: dict[str, RunnerIterations], lazy: bool = True, legacy: bool = False
) -> dict[str, Any]:
    entries = []
    for runner_name, iterations in runs.items():
        encoded_iterations = []
        for outputs, runtime in iterations:
            encoded_outputs: dict[str, Any] = {}
            for name, array in outputs.items():
                encoded = encode_array(array, legacy)
                encoded_outputs[name] = (
                    {"values": encoded, "polygraphy_class": "LazyArray"} if lazy else encoded
                )
            encoded_iterations.append(
                {
                    "outputs": encoded_outputs,
                    "runtime": runtime,
                    "runner_name": runner_name,
                    "polygraphy_class": "IterationResult",
                }
            )
        entries.append([runner_name, encoded_iterations])
    return {"lst": entries, "polygraphy_class": "RunResults"}


def write_polygraphy_results(
    path: Path, runs: dict[str, RunnerIterations], lazy: bool = True, legacy: bool = False
) -> Path:
    path.write_text(json.dumps(polygraphy_document(runs, lazy, legacy)), encoding="utf-8")
    return path


def write_npz_outputs(path: Path, outputs: Arrays) -> Path:
    with path.open("wb") as handle:
        save_archive(handle, **outputs)
    return path
