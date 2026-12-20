import numpy as np
import pytest

from vision_inference_regression.compare import (
    DetectionTolerances,
    compare_detections,
    greedy_match,
)
from vision_inference_regression.decoders import Detections

REFERENCE_BOXES = np.array(
    [[10, 10, 60, 60], [100, 100, 180, 160], [200, 40, 260, 120], [20, 200, 90, 260]],
    dtype=np.float64,
)
REFERENCE_SCORES = np.array([0.95, 0.88, 0.71, 0.62])
REFERENCE_LABELS = np.array([1, 1, 5, 9])


def reference() -> Detections:
    return Detections.from_arrays(REFERENCE_BOXES, REFERENCE_SCORES, REFERENCE_LABELS)


def candidate(
    boxes: np.ndarray | None = None,
    scores: np.ndarray | None = None,
    labels: np.ndarray | None = None,
) -> Detections:
    return Detections.from_arrays(
        REFERENCE_BOXES.copy() if boxes is None else boxes,
        REFERENCE_SCORES.copy() if scores is None else scores,
        REFERENCE_LABELS.copy() if labels is None else labels,
    )


def test_identical_detections_pass() -> None:
    result = compare_detections("img", reference(), candidate(), DetectionTolerances())
    assert result.passed
    assert len(result.matched) == 4
    assert result.reference_count == result.candidate_count == 4
    assert all(pair.iou == pytest.approx(1.0) for pair in result.matched)
    assert result.lost == result.new == ()


def test_small_numeric_noise_passes() -> None:
    rng = np.random.default_rng(7)
    noisy_boxes = REFERENCE_BOXES + rng.normal(0.0, 0.01, REFERENCE_BOXES.shape)
    noisy_scores = REFERENCE_SCORES + rng.normal(0.0, 1e-4, REFERENCE_SCORES.shape)
    result = compare_detections(
        "img", reference(), candidate(noisy_boxes, noisy_scores), DetectionTolerances()
    )
    assert result.passed, result.reasons


def test_box_shifted_beyond_match_iou_is_lost_and_new() -> None:
    shifted = REFERENCE_BOXES.copy()
    shifted[1] += 60.0
    result = compare_detections("img", reference(), candidate(shifted), DetectionTolerances())
    assert not result.passed
    assert [item.label for item in result.lost] == [1]
    assert [item.label for item in result.new] == [1]
    assert any("lost" in reason for reason in result.reasons)
    assert any("new candidate" in reason for reason in result.reasons)


def test_box_moved_within_match_iou_fails_min_matched_iou() -> None:
    moved = REFERENCE_BOXES.copy()
    moved[0] += 4.0
    result = compare_detections("img", reference(), candidate(moved), DetectionTolerances())
    assert not result.passed
    assert result.moved_count == 1
    assert result.lost == ()
    assert result.matched[0].largest_corner_shift == pytest.approx(4.0)
    assert "moved" in result.reasons[0]


def test_score_change_above_tolerance_fails() -> None:
    scores = REFERENCE_SCORES.copy()
    scores[0] -= 0.15
    result = compare_detections("img", reference(), candidate(scores=scores), DetectionTolerances())
    assert not result.passed
    assert result.score_changed_count == 1
    assert result.matched[0].score_change == pytest.approx(-0.15)


def test_dropped_detection_is_lost() -> None:
    keep = [0, 1, 3]
    result = compare_detections(
        "img",
        reference(),
        candidate(REFERENCE_BOXES[keep], REFERENCE_SCORES[keep], REFERENCE_LABELS[keep]),
        DetectionTolerances(),
    )
    assert not result.passed
    assert [item.label for item in result.lost] == [5]
    assert result.new == ()


def test_label_change_counts_as_lost_and_new() -> None:
    labels = REFERENCE_LABELS.copy()
    labels[3] = 2
    result = compare_detections("img", reference(), candidate(labels=labels), DetectionTolerances())
    assert [item.label for item in result.lost] == [9]
    assert [item.label for item in result.new] == [2]


def test_threshold_flicker_is_not_a_loss() -> None:
    scores = REFERENCE_SCORES.copy()
    scores[3] = 0.45
    tolerances = DetectionTolerances(max_score_change=0.5)
    result = compare_detections("img", reference(), candidate(scores=scores), tolerances)
    assert result.passed, result.reasons
    assert result.candidate_count == 3
    assert len(result.matched) == 4


def test_drop_below_loose_threshold_is_a_loss() -> None:
    scores = REFERENCE_SCORES.copy()
    scores[3] = 0.2
    tolerances = DetectionTolerances(max_score_change=1.0)
    result = compare_detections("img", reference(), candidate(scores=scores), tolerances)
    assert [item.label for item in result.lost] == [9]


def test_nan_candidate_outputs_fail_even_with_nothing_to_match() -> None:
    nan_scores = np.full(4, np.nan)
    empty_reference = Detections.from_arrays(REFERENCE_BOXES, np.zeros(4), REFERENCE_LABELS)
    result = compare_detections(
        "img", empty_reference, candidate(scores=nan_scores), DetectionTolerances()
    )
    assert not result.passed
    assert result.candidate_nonfinite == 4
    assert "NaN" in result.reasons[0]
    allowed = DetectionTolerances(fail_on_nonfinite=False)
    assert compare_detections("img", empty_reference, candidate(scores=nan_scores), allowed).passed


def test_nonfinite_reference_is_reported() -> None:
    boxes = REFERENCE_BOXES.copy()
    boxes[0, 0] = np.inf
    broken_reference = Detections.from_arrays(boxes, REFERENCE_SCORES, REFERENCE_LABELS)
    result = compare_detections("img", broken_reference, candidate(), DetectionTolerances())
    assert result.reference_nonfinite == 1
    assert any(reason.startswith("reference has 1") for reason in result.reasons)


def test_allowed_lost_and_new_counts() -> None:
    keep = [0, 1, 2]
    tolerances = DetectionTolerances(max_lost=1)
    result = compare_detections(
        "img",
        reference(),
        candidate(REFERENCE_BOXES[keep], REFERENCE_SCORES[keep], REFERENCE_LABELS[keep]),
        tolerances,
    )
    assert result.passed
    assert len(result.lost) == 1


def test_greedy_match_prefers_highest_iou() -> None:
    first = Detections.from_arrays([[0, 0, 10, 10], [1, 0, 11, 10]], [0.9, 0.8], [0, 0])
    second = Detections.from_arrays([[1, 0, 11, 10]], [0.9], [0])
    pairs = greedy_match(first, second, 0.5)
    assert [(first_index, second_index) for first_index, second_index, _ in pairs] == [(1, 0)]
    assert pairs[0][2] == pytest.approx(1.0)


def test_greedy_match_never_crosses_labels() -> None:
    first = Detections.from_arrays([[0, 0, 10, 10]], [0.9], [0])
    second = Detections.from_arrays([[0, 0, 10, 10]], [0.9], [1])
    assert greedy_match(first, second, 0.5) == []


@pytest.mark.parametrize(
    "settings",
    [
        {"loose_score_threshold": 0.6},
        {"match_iou": 0.0},
        {"min_matched_iou": 0.4},
        {"max_score_change": -1.0},
        {"max_score_change": float("nan")},
        {"max_lost": -1},
    ],
)
def test_invalid_tolerances(settings: dict[str, float]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        DetectionTolerances(**settings)  # type: ignore[arg-type]


def test_tolerances_as_dict_round_trip() -> None:
    tolerances = DetectionTolerances(score_threshold=0.4, loose_score_threshold=0.2)
    assert DetectionTolerances(**tolerances.as_dict()) == tolerances  # type: ignore[arg-type]
