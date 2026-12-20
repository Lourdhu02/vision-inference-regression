from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True, eq=False)
class Detections:
    boxes: FloatArray
    scores: FloatArray
    labels: IntArray

    def __post_init__(self) -> None:
        if self.scores.ndim != 1:
            raise ValueError("scores must be one-dimensional")
        count = self.scores.shape[0]
        if self.boxes.shape != (count, 4):
            raise ValueError(f"boxes must have shape ({count}, 4), got {self.boxes.shape}")
        if self.labels.shape != (count,):
            raise ValueError(f"labels must have shape ({count},), got {self.labels.shape}")

    @classmethod
    def from_arrays(
        cls, boxes: npt.ArrayLike, scores: npt.ArrayLike, labels: npt.ArrayLike
    ) -> "Detections":
        return cls(
            boxes=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
            scores=np.asarray(scores, dtype=np.float64).reshape(-1),
            labels=np.asarray(labels).astype(np.int64).reshape(-1),
        )

    @classmethod
    def empty(cls) -> "Detections":
        return cls.from_arrays(np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.scores.shape[0])

    def finite_mask(self) -> npt.NDArray[np.bool_]:
        mask: npt.NDArray[np.bool_] = np.isfinite(self.scores) & np.isfinite(self.boxes).all(axis=1)
        return mask

    def nonfinite_count(self) -> int:
        return int((~self.finite_mask()).sum())

    def select(self, score_threshold: float) -> "Detections":
        finite_scores = np.where(np.isfinite(self.scores), self.scores, -np.inf)
        keep = self.finite_mask() & (finite_scores >= score_threshold)
        order = np.argsort(-self.scores[keep], kind="stable")
        return Detections(
            boxes=self.boxes[keep][order],
            scores=self.scores[keep][order],
            labels=self.labels[keep][order],
        )
