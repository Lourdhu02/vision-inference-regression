import numpy as np
import pytest

from vision_inference_regression.decoders import BoxFormat, Detections, pairwise_iou, to_xyxy


def test_xyxy_is_copied_unchanged() -> None:
    boxes = np.array([[1.0, 2.0, 3.0, 4.0]])
    converted = to_xyxy(boxes, BoxFormat.XYXY)
    assert np.array_equal(converted, boxes)
    converted[0, 0] = 99.0
    assert boxes[0, 0] == 1.0


def test_xywh_and_cxcywh_convert_to_xyxy() -> None:
    assert np.allclose(to_xyxy([[10, 20, 30, 40]], BoxFormat.XYWH), [[10, 20, 40, 60]])
    assert np.allclose(to_xyxy([[0.5, 0.5, 0.2, 0.4]], BoxFormat.CXCYWH), [[0.4, 0.3, 0.6, 0.7]])


def test_to_xyxy_rejects_wrong_width() -> None:
    with pytest.raises(ValueError, match="last dimension of 4"):
        to_xyxy(np.zeros((2, 3)), BoxFormat.XYXY)


def test_pairwise_iou_known_values() -> None:
    first = [[0, 0, 10, 10], [0, 0, 2, 2]]
    second = [[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]]
    iou = pairwise_iou(first, second)
    assert iou.shape == (2, 3)
    assert iou[0, 0] == pytest.approx(1.0)
    assert iou[0, 1] == pytest.approx(50 / 150)
    assert iou[0, 2] == 0.0
    assert iou[1, 0] == pytest.approx(4 / 100)


def test_pairwise_iou_handles_degenerate_and_nan_boxes() -> None:
    iou = pairwise_iou([[0, 0, 0, 0], [np.nan, 0, 1, 1]], [[0, 0, 0, 0]])
    assert np.array_equal(iou, [[0.0], [0.0]])


def test_pairwise_iou_empty_inputs() -> None:
    assert pairwise_iou(np.zeros((0, 4)), [[0, 0, 1, 1]]).shape == (0, 1)


def test_detections_select_filters_sorts_and_drops_nonfinite() -> None:
    detections = Detections.from_arrays(
        boxes=[[0, 0, 1, 1], [0, 0, 2, 2], [np.nan, 0, 1, 1], [0, 0, 3, 3]],
        scores=[0.6, 0.9, 0.95, np.nan],
        labels=[1, 2, 3, 4],
    )
    assert detections.nonfinite_count() == 2
    selected = detections.select(0.5)
    assert list(selected.labels) == [2, 1]
    assert list(selected.scores) == [0.9, 0.6]
    assert len(detections.select(0.95)) == 0


def test_detections_validates_shapes() -> None:
    with pytest.raises(ValueError, match="boxes must have shape"):
        Detections(boxes=np.zeros((2, 4)), scores=np.zeros(3), labels=np.zeros(3, dtype=np.int64))
    with pytest.raises(ValueError, match="labels must have shape"):
        Detections(boxes=np.zeros((3, 4)), scores=np.zeros(3), labels=np.zeros(2, dtype=np.int64))
    with pytest.raises(ValueError, match="one-dimensional"):
        Detections(
            boxes=np.zeros((1, 4)), scores=np.zeros((1, 1)), labels=np.zeros(1, dtype=np.int64)
        )
    assert len(Detections.empty()) == 0
