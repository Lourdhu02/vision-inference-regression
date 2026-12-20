import numpy as np
import pytest

from vision_inference_regression.decoders import (
    BoxFormat,
    DecodeError,
    DFineDecoder,
    DFineOutputNames,
    Layout,
)


def postprocessed_outputs() -> dict[str, np.ndarray]:
    return {
        "labels": np.array([[3, 7, 1], [0, 0, 0]], dtype=np.int64),
        "boxes": np.array(
            [
                [[10, 10, 50, 50], [60, 60, 100, 120], [0, 0, 5, 5]],
                [[1, 1, 2, 2], [1, 1, 2, 2], [1, 1, 2, 2]],
            ],
            dtype=np.float32,
        ),
        "scores": np.array([[0.9, 0.7, 0.1], [0.2, 0.2, 0.2]], dtype=np.float32),
    }


def test_postprocessed_layout_is_detected_and_split_per_image() -> None:
    decoder = DFineDecoder()
    outputs = postprocessed_outputs()
    assert decoder.resolve_layout(outputs) is Layout.POSTPROCESSED
    decoded = decoder.decode(outputs)
    assert len(decoded) == 2
    first = decoded[0]
    assert list(first.labels) == [3, 7, 1]
    assert np.allclose(first.boxes[1], [60, 60, 100, 120])
    assert first.scores.dtype == np.float64


def test_postprocessed_without_batch_dimension() -> None:
    outputs = {name: value[0] for name, value in postprocessed_outputs().items()}
    decoded = DFineDecoder().decode(outputs)
    assert len(decoded) == 1
    assert len(decoded[0]) == 3


def test_postprocessed_box_format_conversion() -> None:
    outputs = postprocessed_outputs()
    outputs["boxes"] = np.array([[[30, 30, 40, 40], [0, 0, 1, 1], [0, 0, 1, 1]]] * 2)
    decoded = DFineDecoder(box_format=BoxFormat.CXCYWH).decode(outputs)
    assert np.allclose(decoded[0].boxes[0], [10, 10, 50, 50])


def test_float_labels_with_nan_become_minus_one() -> None:
    outputs = postprocessed_outputs()
    outputs["labels"] = np.array([[3.0, np.nan, 1.0], [0.0, 0.0, 0.0]])
    decoded = DFineDecoder().decode(outputs)
    assert list(decoded[0].labels) == [3, -1, 1]


def test_raw_layout_takes_top_k_over_queries_and_classes() -> None:
    logits = np.full((1, 3, 4), -10.0, dtype=np.float32)
    logits[0, 0, 2] = 4.0
    logits[0, 2, 1] = 2.0
    logits[0, 2, 3] = 1.0
    pred_boxes = np.array(
        [[[0.5, 0.5, 0.2, 0.2], [0.1, 0.1, 0.1, 0.1], [0.25, 0.25, 0.5, 0.5]]], dtype=np.float32
    )
    decoder = DFineDecoder(image_size=(200.0, 100.0), top_k=3)
    decoded = decoder.decode({"logits": logits, "pred_boxes": pred_boxes})
    assert decoder.resolve_layout({"logits": logits, "pred_boxes": pred_boxes}) is Layout.RAW
    detections = decoded[0]
    assert len(detections) == 3
    assert list(detections.labels) == [2, 1, 3]
    assert detections.scores[0] == pytest.approx(1 / (1 + np.exp(-4.0)))
    assert np.allclose(detections.boxes[0], [80, 40, 120, 60])
    assert np.allclose(detections.boxes[1], [0, 0, 100, 50])


def test_raw_layout_ranks_nan_logits_last_and_keeps_them_visible() -> None:
    logits = np.array([[[np.nan, 0.0], [1.0, -1.0]]])
    pred_boxes = np.full((1, 2, 4), 0.5)
    detections = DFineDecoder(top_k=4).decode({"logits": logits, "pred_boxes": pred_boxes})[0]
    assert detections.labels[0] == 0
    assert detections.scores[0] == pytest.approx(1 / (1 + np.exp(-1.0)))
    assert detections.nonfinite_count() == 1


def test_top_k_is_capped_by_available_scores() -> None:
    decoded = DFineDecoder(top_k=300).decode(
        {"logits": np.zeros((2, 2, 3)), "pred_boxes": np.full((2, 2, 4), 0.5)}
    )
    assert [len(item) for item in decoded] == [6, 6]


def test_custom_output_names() -> None:
    names = DFineOutputNames(labels="l", boxes="b", scores="s")
    outputs = {"l": np.array([1]), "b": np.array([[0, 0, 1, 1]]), "s": np.array([0.8])}
    decoded = DFineDecoder(names=names).decode(outputs)
    assert list(decoded[0].labels) == [1]
    assert DFineDecoder(names=names).describe()["names"] == {
        "labels": "l",
        "boxes": "b",
        "scores": "s",
        "logits": "logits",
        "pred_boxes": "pred_boxes",
    }


def test_unknown_layout_is_reported() -> None:
    with pytest.raises(DecodeError, match="neither D-FINE layout"):
        DFineDecoder().decode({"output0": np.zeros(3)})


def test_forced_layout_reports_missing_outputs() -> None:
    with pytest.raises(DecodeError, match="missing outputs for raw layout: pred_boxes"):
        DFineDecoder(layout=Layout.RAW).decode({"logits": np.zeros((1, 2, 3))})


@pytest.mark.parametrize(
    ("outputs", "message"),
    [
        (
            {"labels": np.zeros((1, 2)), "boxes": np.zeros((1, 2, 3)), "scores": np.zeros((1, 2))},
            "must end in 4 values",
        ),
        (
            {"labels": np.zeros((1, 2)), "boxes": np.zeros((1, 3, 4)), "scores": np.zeros((1, 2))},
            "disagree",
        ),
        (
            {"labels": np.zeros((1, 1, 2)), "boxes": np.zeros((1, 2, 4)), "scores": np.zeros(2)},
            "dimensions",
        ),
        ({"logits": np.zeros((1, 2, 3)), "pred_boxes": np.zeros((1, 3, 4))}, "disagree"),
        ({"logits": np.zeros((1, 2, 3)), "pred_boxes": np.zeros((1, 2, 2))}, "must end in 4"),
    ],
)
def test_shape_errors(outputs: dict[str, np.ndarray], message: str) -> None:
    with pytest.raises(DecodeError, match=message):
        DFineDecoder().decode(outputs)


def test_invalid_settings() -> None:
    with pytest.raises(ValueError, match="top_k"):
        DFineDecoder(top_k=0)
    with pytest.raises(ValueError, match="image_size"):
        DFineDecoder(image_size=(0.0, 10.0))
