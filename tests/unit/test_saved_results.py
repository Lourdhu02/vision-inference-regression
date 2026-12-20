import json
from pathlib import Path

import numpy as np
import pytest
from synthetic import (
    encode_array,
    make_scene,
    postprocessed_outputs,
    write_npz_outputs,
    write_polygraphy_results,
)

from vision_inference_regression.runners import (
    NPZ_FORMAT,
    POLYGRAPHY_FORMAT,
    InputError,
    Iteration,
    detect_format,
    load_saved_run,
    read_npz,
    read_polygraphy_results,
    runner_names,
    select_runner,
    write_npz,
)
from vision_inference_regression.runners.polygraphy_results import decode_array


def outputs_for(seed: int) -> dict[str, np.ndarray]:
    return postprocessed_outputs([make_scene(seed)])


def test_npz_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "a.npz"
    write_npz(path, {"x": [1, 2, 3]})
    assert np.array_equal(read_npz(path)["x"], [1, 2, 3])


def test_npz_with_object_arrays_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "objects.npz"
    with path.open("wb") as handle:
        np.savez(handle, x=np.array([{"a": 1}], dtype=object))
    with pytest.raises(InputError, match=r"not a readable NumPy \.npz"):
        read_npz(path)


def test_npz_directory_with_latency_and_environment(tmp_path: Path) -> None:
    write_npz_outputs(tmp_path / "image-b.npz", outputs_for(2))
    write_npz_outputs(tmp_path / "image-a.npz", outputs_for(1))
    (tmp_path / "latency.json").write_text(
        json.dumps({"unit": "ms", "samples_ms": [9.0, 1.0], "warmup_count": 1}), encoding="utf-8"
    )
    (tmp_path / "environment.json").write_text(json.dumps({"settings": {}}), encoding="utf-8")
    run = load_saved_run(tmp_path)
    assert detect_format(tmp_path) == NPZ_FORMAT
    assert [item.iteration_id for item in run.iterations] == ["image-a", "image-b"]
    assert run.latency is not None
    assert run.latency.warmup_count == 1
    assert run.environment == {"settings": {}}
    assert run.describe()["outputs"] == ["boxes", "labels", "scores"]


def test_single_npz_file_ignores_sidecar_files(tmp_path: Path) -> None:
    path = write_npz_outputs(tmp_path / "one.npz", outputs_for(1))
    (tmp_path / "latency.json").write_text("[1.0]", encoding="utf-8")
    run = load_saved_run(path)
    assert len(run.iterations) == 1
    assert run.latency is None


def test_bad_latency_sidecar_is_an_input_error(tmp_path: Path) -> None:
    write_npz_outputs(tmp_path / "one.npz", outputs_for(1))
    (tmp_path / "latency.json").write_text("{", encoding="utf-8")
    with pytest.raises(InputError, match="not valid JSON"):
        load_saved_run(tmp_path)


def test_npz_runner_name_is_rejected(tmp_path: Path) -> None:
    path = write_npz_outputs(tmp_path / "one.npz", outputs_for(1))
    with pytest.raises(InputError, match="only to Polygraphy"):
        load_saved_run(path, "trt-runner")


@pytest.mark.parametrize("lazy", [True, False])
@pytest.mark.parametrize("legacy", [True, False])
def test_polygraphy_results_file(tmp_path: Path, lazy: bool, legacy: bool) -> None:
    path = write_polygraphy_results(
        tmp_path / "results.json",
        {
            "onnxrt-runner-N0": [(outputs_for(1), 0.012), (outputs_for(2), 0.011)],
            "trt-runner-N0": [(outputs_for(1), 0.004), (outputs_for(2), 0.003)],
        },
        lazy=lazy,
        legacy=legacy,
    )
    assert detect_format(path) == POLYGRAPHY_FORMAT
    assert runner_names(path) == ["onnxrt-runner-N0", "trt-runner-N0"]
    run = load_saved_run(path, "trt")
    assert run.runner_name == "trt-runner-N0"
    assert [item.iteration_id for item in run.iterations] == ["iteration-0", "iteration-1"]
    assert run.latency is not None
    assert run.latency.samples_ms == pytest.approx((4.0, 3.0))
    expected = outputs_for(2)
    for name, array in expected.items():
        assert np.array_equal(run.iterations[1].outputs[name], array)


def test_polygraphy_directory_of_iterations(tmp_path: Path) -> None:
    directory = tmp_path / "outputs"
    directory.mkdir()
    for index in range(3):
        write_polygraphy_results(
            directory / f"{index:010d}.json", {"trt-runner": [(outputs_for(index), None)]}
        )
    run = load_saved_run(directory)
    assert len(run.iterations) == 3
    assert run.latency is None
    assert np.array_equal(run.iterations[2].outputs["boxes"], outputs_for(2)["boxes"])


def test_select_runner_rules() -> None:
    results: dict[str, list[Iteration]] = {
        "onnxrt-runner-a": [],
        "trt-runner-a": [],
        "trt-runner-b": [],
    }
    assert select_runner(results, "onnxrt") == "onnxrt-runner-a"
    assert select_runner(results, "trt-runner-b") == "trt-runner-b"
    with pytest.raises(InputError, match="several runners"):
        select_runner(results, None)
    with pytest.raises(InputError, match="ambiguous"):
        select_runner(results, "trt")
    with pytest.raises(InputError, match="not found"):
        select_runner(results, "openvino")
    assert select_runner({"only": []}, None) == "only"


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ("{", "not valid JSON"),
        (json.dumps([{"x": 1}]), "does not hold Polygraphy RunResults"),
        (json.dumps({"lst": [["r"]], "polygraphy_class": "RunResults"}), "malformed runner"),
        (
            json.dumps({"lst": [["r", [{"a": 1}]]], "polygraphy_class": "RunResults"}),
            "malformed iteration",
        ),
        (json.dumps({"tensor": "x", "polygraphy_class": "Tensor"}), "unsupported saved type"),
        (json.dumps({"lst": [], "polygraphy_class": "RunResults"}), "no runner results"),
        (json.dumps({"polygraphy_class": "ndarray"}), "not a Polygraphy results file"),
    ],
)
def test_polygraphy_errors(tmp_path: Path, document: str, message: str) -> None:
    path = tmp_path / "bad.json"
    path.write_text(document, encoding="utf-8")
    with pytest.raises(InputError, match=message):
        read_polygraphy_results(path)


def test_non_array_output_is_rejected(tmp_path: Path) -> None:
    document = {
        "lst": [
            [
                "r",
                [
                    {
                        "outputs": {"x": 3},
                        "runtime": None,
                        "runner_name": "r",
                        "polygraphy_class": "IterationResult",
                    }
                ],
            ]
        ],
        "polygraphy_class": "RunResults",
    }
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(InputError, match="is not an array"):
        read_polygraphy_results(path)


def test_decode_array_variants() -> None:
    array = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert np.array_equal(decode_array(encode_array(array)["array"]), array)
    with pytest.raises(InputError, match="could not decode"):
        decode_array("bm90IGFuIGFycmF5")


def test_format_detection_errors(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="does not exist"):
        detect_format(tmp_path / "missing.npz")
    with pytest.raises(InputError, match=r"neither \.npz nor \.json"):
        detect_format(tmp_path)
    other = tmp_path / "outputs.txt"
    other.write_text("x", encoding="utf-8")
    with pytest.raises(InputError, match=r"neither a \.npz file"):
        detect_format(other)
    with pytest.raises(InputError, match="does not exist"):
        read_polygraphy_results(tmp_path / "missing.json")
