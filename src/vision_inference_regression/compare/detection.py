import math
from dataclasses import asdict, dataclass

import numpy as np

from vision_inference_regression.decoders import Detections, pairwise_iou


@dataclass(frozen=True)
class DetectionTolerances:
    score_threshold: float = 0.5
    loose_score_threshold: float = 0.3
    match_iou: float = 0.5
    min_matched_iou: float = 0.9
    max_score_change: float = 0.05
    max_lost: int = 0
    max_new: int = 0
    fail_on_nonfinite: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.loose_score_threshold <= self.score_threshold:
            raise ValueError("loose_score_threshold must be between 0 and score_threshold")
        if not 0.0 < self.match_iou <= 1.0:
            raise ValueError("match_iou must be in (0, 1]")
        if not self.match_iou <= self.min_matched_iou <= 1.0:
            raise ValueError("min_matched_iou must be between match_iou and 1")
        if not (math.isfinite(self.max_score_change) and self.max_score_change >= 0.0):
            raise ValueError("max_score_change must be a non-negative number")
        if self.max_lost < 0 or self.max_new < 0:
            raise ValueError("max_lost and max_new must not be negative")

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MatchedPair:
    label: int
    reference_box: tuple[float, float, float, float]
    candidate_box: tuple[float, float, float, float]
    iou: float
    reference_score: float
    candidate_score: float

    @property
    def score_change(self) -> float:
        return self.candidate_score - self.reference_score

    @property
    def largest_corner_shift(self) -> float:
        return max(
            abs(candidate - reference)
            for reference, candidate in zip(self.reference_box, self.candidate_box, strict=True)
        )


@dataclass(frozen=True)
class UnmatchedDetection:
    label: int
    box: tuple[float, float, float, float]
    score: float


@dataclass(frozen=True)
class ImageComparison:
    image_id: str
    reference_count: int
    candidate_count: int
    matched: tuple[MatchedPair, ...]
    lost: tuple[UnmatchedDetection, ...]
    new: tuple[UnmatchedDetection, ...]
    reference_nonfinite: int
    candidate_nonfinite: int
    reasons: tuple[str, ...]

    moved_count: int
    score_changed_count: int

    @property
    def passed(self) -> bool:
        return not self.reasons


def greedy_match(
    first: Detections, second: Detections, iou_threshold: float
) -> list[tuple[int, int, float]]:
    candidates: list[tuple[float, int, int]] = []
    for label in np.intersect1d(first.labels, second.labels):
        first_indices = np.flatnonzero(first.labels == label)
        second_indices = np.flatnonzero(second.labels == label)
        iou = pairwise_iou(first.boxes[first_indices], second.boxes[second_indices])
        for row, column in zip(*np.nonzero(iou >= iou_threshold), strict=True):
            candidates.append(
                (float(iou[row, column]), int(first_indices[row]), int(second_indices[column]))
            )
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_first: set[int] = set()
    used_second: set[int] = set()
    pairs: list[tuple[int, int, float]] = []
    for value, first_index, second_index in candidates:
        if first_index in used_first or second_index in used_second:
            continue
        used_first.add(first_index)
        used_second.add(second_index)
        pairs.append((first_index, second_index, value))
    pairs.sort(key=lambda item: item[0])
    return pairs


def compare_detections(
    image_id: str,
    reference: Detections,
    candidate: Detections,
    tolerances: DetectionTolerances,
) -> ImageComparison:
    reference_strict = reference.select(tolerances.score_threshold)
    reference_loose = reference.select(tolerances.loose_score_threshold)
    candidate_strict = candidate.select(tolerances.score_threshold)
    candidate_loose = candidate.select(tolerances.loose_score_threshold)

    reference_pairs = greedy_match(reference_strict, candidate_loose, tolerances.match_iou)
    matched = tuple(
        MatchedPair(
            label=int(reference_strict.labels[reference_index]),
            reference_box=_box(reference_strict, reference_index),
            candidate_box=_box(candidate_loose, candidate_index),
            iou=iou,
            reference_score=float(reference_strict.scores[reference_index]),
            candidate_score=float(candidate_loose.scores[candidate_index]),
        )
        for reference_index, candidate_index, iou in reference_pairs
    )
    matched_reference = {pair[0] for pair in reference_pairs}
    lost = tuple(
        _unmatched(reference_strict, index)
        for index in range(len(reference_strict))
        if index not in matched_reference
    )
    candidate_pairs = greedy_match(candidate_strict, reference_loose, tolerances.match_iou)
    matched_candidate = {pair[0] for pair in candidate_pairs}
    new = tuple(
        _unmatched(candidate_strict, index)
        for index in range(len(candidate_strict))
        if index not in matched_candidate
    )
    reference_nonfinite = reference.nonfinite_count()
    candidate_nonfinite = candidate.nonfinite_count()
    moved = [pair for pair in matched if pair.iou < tolerances.min_matched_iou]
    changed = [pair for pair in matched if abs(pair.score_change) > tolerances.max_score_change]
    reasons = _reasons(
        tolerances, moved, changed, lost, new, reference_nonfinite, candidate_nonfinite
    )
    return ImageComparison(
        image_id=image_id,
        reference_count=len(reference_strict),
        candidate_count=len(candidate_strict),
        matched=matched,
        lost=lost,
        new=new,
        reference_nonfinite=reference_nonfinite,
        candidate_nonfinite=candidate_nonfinite,
        reasons=reasons,
        moved_count=len(moved),
        score_changed_count=len(changed),
    )


def _reasons(
    tolerances: DetectionTolerances,
    moved: list[MatchedPair],
    changed: list[MatchedPair],
    lost: tuple[UnmatchedDetection, ...],
    new: tuple[UnmatchedDetection, ...],
    reference_nonfinite: int,
    candidate_nonfinite: int,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if tolerances.fail_on_nonfinite and candidate_nonfinite:
        reasons.append(
            f"candidate has {candidate_nonfinite} detections with NaN or infinite values"
        )
    if tolerances.fail_on_nonfinite and reference_nonfinite:
        reasons.append(
            f"reference has {reference_nonfinite} detections with NaN or infinite values"
        )
    if len(lost) > tolerances.max_lost:
        reasons.append(f"{len(lost)} reference detections lost (allowed {tolerances.max_lost})")
    if len(new) > tolerances.max_new:
        reasons.append(f"{len(new)} new candidate detections (allowed {tolerances.max_new})")
    if moved:
        lowest = min(pair.iou for pair in moved)
        reasons.append(
            f"{len(moved)} matched detections moved: IoU as low as {lowest:.3f} "
            f"(minimum {tolerances.min_matched_iou})"
        )
    if changed:
        largest = max(abs(pair.score_change) for pair in changed)
        reasons.append(
            f"{len(changed)} matched detections changed score by up to {largest:.3f} "
            f"(maximum {tolerances.max_score_change})"
        )
    return tuple(reasons)


def _box(detections: Detections, index: int) -> tuple[float, float, float, float]:
    left, top, right, bottom = (float(value) for value in detections.boxes[index])
    return (left, top, right, bottom)


def _unmatched(detections: Detections, index: int) -> UnmatchedDetection:
    return UnmatchedDetection(
        label=int(detections.labels[index]),
        box=_box(detections, index),
        score=float(detections.scores[index]),
    )
