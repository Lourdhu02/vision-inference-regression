from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from vision_inference_regression.decoders.boxes import BoxFormat, to_xyxy
from vision_inference_regression.decoders.detections import Detections

FloatArray = npt.NDArray[np.float64]
AnyArray = npt.NDArray[np.generic]


class DecodeError(ValueError):
    pass


class Layout(StrEnum):
    AUTO = "auto"
    POSTPROCESSED = "postprocessed"
    RAW = "raw"


@dataclass(frozen=True)
class DFineOutputNames:
    labels: str = "labels"
    boxes: str = "boxes"
    scores: str = "scores"
    logits: str = "logits"
    pred_boxes: str = "pred_boxes"


@dataclass(frozen=True)
class DFineDecoder:
    layout: Layout = Layout.AUTO
    names: DFineOutputNames = field(default_factory=DFineOutputNames)
    box_format: BoxFormat = BoxFormat.XYXY
    image_size: tuple[float, float] = (1.0, 1.0)
    top_k: int = 300

    def __post_init__(self) -> None:
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        width, height = self.image_size
        if not (width > 0 and height > 0):
            raise ValueError("image_size values must be positive")

    def resolve_layout(self, outputs: Mapping[str, npt.ArrayLike]) -> Layout:
        if self.layout is not Layout.AUTO:
            return self.layout
        if all(name in outputs for name in self._required_names(Layout.POSTPROCESSED)):
            return Layout.POSTPROCESSED
        if all(name in outputs for name in self._required_names(Layout.RAW)):
            return Layout.RAW
        raise DecodeError(
            "outputs match neither D-FINE layout: expected "
            f"{', '.join(self._required_names(Layout.POSTPROCESSED))} or "
            f"{', '.join(self._required_names(Layout.RAW))}, "
            f"found {', '.join(sorted(outputs)) or 'none'}"
        )

    def describe(self) -> dict[str, object]:
        return {
            "family": "dfine",
            "layout": self.layout.value,
            "names": {
                "labels": self.names.labels,
                "boxes": self.names.boxes,
                "scores": self.names.scores,
                "logits": self.names.logits,
                "pred_boxes": self.names.pred_boxes,
            },
            "box_format": self.box_format.value,
            "image_size": list(self.image_size),
            "top_k": self.top_k,
            "decoded_box_format": BoxFormat.XYXY.value,
        }

    def decode(self, outputs: Mapping[str, npt.ArrayLike]) -> list[Detections]:
        layout = self.resolve_layout(outputs)
        missing = [name for name in self._required_names(layout) if name not in outputs]
        if missing:
            raise DecodeError(f"missing outputs for {layout.value} layout: {', '.join(missing)}")
        if layout is Layout.POSTPROCESSED:
            return self._decode_postprocessed(outputs)
        return self._decode_raw(outputs)

    def _required_names(self, layout: Layout) -> tuple[str, ...]:
        if layout is Layout.POSTPROCESSED:
            return (self.names.labels, self.names.boxes, self.names.scores)
        return (self.names.logits, self.names.pred_boxes)

    def _decode_postprocessed(self, outputs: Mapping[str, npt.ArrayLike]) -> list[Detections]:
        labels = _with_batch(np.asarray(outputs[self.names.labels]), 2, self.names.labels)
        boxes = _with_batch(np.asarray(outputs[self.names.boxes]), 3, self.names.boxes)
        scores = _with_batch(np.asarray(outputs[self.names.scores]), 2, self.names.scores)
        if boxes.shape[-1] != 4:
            raise DecodeError(f"{self.names.boxes} must end in 4 values, got {boxes.shape}")
        if not (labels.shape == scores.shape == boxes.shape[:2]):
            raise DecodeError(
                "labels, scores and boxes disagree on batch or query count: "
                f"{labels.shape}, {scores.shape}, {boxes.shape}"
            )
        xyxy = to_xyxy(boxes, self.box_format)
        return [
            Detections.from_arrays(xyxy[index], scores[index], _as_labels(labels[index]))
            for index in range(labels.shape[0])
        ]

    def _decode_raw(self, outputs: Mapping[str, npt.ArrayLike]) -> list[Detections]:
        logits = _with_batch(np.asarray(outputs[self.names.logits]), 3, self.names.logits)
        pred_boxes = _with_batch(
            np.asarray(outputs[self.names.pred_boxes]), 3, self.names.pred_boxes
        )
        if pred_boxes.shape[-1] != 4:
            raise DecodeError(
                f"{self.names.pred_boxes} must end in 4 values, got {pred_boxes.shape}"
            )
        if logits.shape[:2] != pred_boxes.shape[:2]:
            raise DecodeError(
                f"logits {logits.shape} and pred_boxes {pred_boxes.shape} disagree on queries"
            )
        width, height = self.image_size
        scale = np.array([width, height, width, height], dtype=np.float64)
        xyxy = to_xyxy(pred_boxes, BoxFormat.CXCYWH) * scale
        probabilities = _sigmoid(logits.astype(np.float64))
        class_count = probabilities.shape[2]
        decoded = []
        for index in range(probabilities.shape[0]):
            flat = probabilities[index].reshape(-1)
            ranking = np.where(np.isfinite(flat), flat, -np.inf)
            order = np.argsort(-ranking, kind="stable")[: min(self.top_k, flat.shape[0])]
            queries = order // class_count
            decoded.append(
                Detections.from_arrays(xyxy[index][queries], flat[order], order % class_count)
            )
        return decoded


def _with_batch(array: AnyArray, rank: int, name: str) -> AnyArray:
    if array.ndim == rank - 1:
        return array[None, ...]
    if array.ndim != rank:
        raise DecodeError(f"{name} must have {rank - 1} or {rank} dimensions, got {array.shape}")
    return array


def _as_labels(labels: AnyArray) -> npt.NDArray[np.int64]:
    as_float = labels.astype(np.float64)
    return np.where(np.isfinite(as_float), as_float, -1.0).astype(np.int64)


def _sigmoid(values: FloatArray) -> FloatArray:
    with np.errstate(over="ignore"):
        result: FloatArray = 1.0 / (1.0 + np.exp(-values))
    return result
