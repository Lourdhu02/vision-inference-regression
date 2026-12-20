import numpy as np
import pytest

from vision_inference_regression.compare import TensorDiagnostics


def test_identical_outputs_have_zero_difference() -> None:
    diagnostics = TensorDiagnostics()
    outputs = {"scores": np.linspace(0, 1, 10, dtype=np.float32)}
    diagnostics.add(outputs, outputs)
    (result,) = diagnostics.results()
    assert result.name == "scores"
    assert result.max_abs_diff == 0.0
    assert result.mean_abs_diff == 0.0
    assert result.compared_values == 10
    assert result.note is None


def test_differences_accumulate_across_iterations() -> None:
    diagnostics = TensorDiagnostics()
    diagnostics.add({"x": np.zeros(4)}, {"x": np.full(4, 0.5)})
    diagnostics.add({"x": np.zeros(4)}, {"x": np.array([0.0, 0.0, 0.0, 2.0])})
    (result,) = diagnostics.results()
    assert result.max_abs_diff == pytest.approx(2.0)
    assert result.mean_abs_diff == pytest.approx(4.0 / 8)
    assert result.as_dict()["reference_shape"] == [4]


def test_nonfinite_values_are_counted_and_excluded() -> None:
    diagnostics = TensorDiagnostics()
    diagnostics.add({"x": np.array([1.0, 2.0, 3.0])}, {"x": np.array([1.0, np.nan, np.inf])})
    (result,) = diagnostics.results()
    assert result.candidate_nonfinite == 2
    assert result.reference_nonfinite == 0
    assert result.compared_values == 1
    assert result.max_abs_diff == 0.0


def test_all_nonfinite_leaves_no_statistics() -> None:
    diagnostics = TensorDiagnostics()
    diagnostics.add({"x": np.ones(2)}, {"x": np.full(2, np.nan)})
    (result,) = diagnostics.results()
    assert result.max_abs_diff is None
    assert result.mean_abs_diff is None


def test_shape_mismatch_and_missing_outputs_are_noted() -> None:
    diagnostics = TensorDiagnostics()
    diagnostics.add(
        {"boxes": np.zeros((1, 3, 4)), "only_reference": np.zeros(1)},
        {"boxes": np.zeros((1, 2, 4)), "only_candidate": np.zeros(1)},
    )
    results = {item.name: item for item in diagnostics.results()}
    assert list(results) == ["boxes", "only_reference", "only_candidate"]
    assert results["boxes"].note == "shapes differ"
    assert results["only_reference"].candidate_shape is None
    assert results["only_candidate"].note == "output present on one side only"


def test_integer_and_non_numeric_outputs() -> None:
    diagnostics = TensorDiagnostics()
    diagnostics.add(
        {"labels": np.array([1, 2], dtype=np.int64), "names": np.array(["a", "b"])},
        {"labels": np.array([1, 3], dtype=np.int64), "names": np.array(["a", "b"])},
    )
    results = {item.name: item for item in diagnostics.results()}
    assert results["labels"].max_abs_diff == 1.0
    assert results["names"].note == "not numeric"
