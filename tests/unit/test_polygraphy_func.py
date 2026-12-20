import importlib.util
import json
import logging
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from synthetic import make_scene, postprocessed_outputs, raw_outputs

from vision_inference_regression.compare import DetectionTolerances
from vision_inference_regression.compare.polygraphy_func import (
    DetectionCompareFunc,
    compare_outputs,
)
from vision_inference_regression.decoders import DFineDecoder

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare-detections.py"


class LazyIterationResult(OrderedDict[str, npt.NDArray[Any]]):
    def items(self) -> Iterator[tuple[str, npt.NDArray[Any]]]:  # type: ignore[override]
        for name, value in super().items():
            yield name, np.array(value)


def load_script_function() -> Any:
    spec = importlib.util.spec_from_file_location("compare_detections_script", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compare_outputs


def test_identical_outputs_pass() -> None:
    outputs = postprocessed_outputs([make_scene(1)])
    assert compare_outputs(outputs, outputs) == {"detections": True}


def test_regression_fails_and_logs_reasons(caplog: pytest.LogCaptureFixture) -> None:
    scene = make_scene(2)
    candidate = postprocessed_outputs([scene.shifted(0, 250.0, 0.0)])
    with caplog.at_level(logging.WARNING, logger="vision_inference_regression"):
        verdict = compare_outputs(postprocessed_outputs([scene]), candidate)
    assert verdict == {"detections": False}
    assert "detections: 1 reference detections lost" in caplog.text


def test_batched_outputs_get_one_key_per_image() -> None:
    scenes = [make_scene(seed) for seed in range(3)]
    reference = raw_outputs(scenes)
    candidate = raw_outputs([scenes[0], scenes[1].without(2), scenes[2]])
    function = DetectionCompareFunc(DFineDecoder(image_size=(640.0, 480.0)))
    assert function(reference, candidate) == {
        "detections[0]": True,
        "detections[1]": False,
        "detections[2]": True,
    }


def test_nan_candidate_fails() -> None:
    reference = postprocessed_outputs([make_scene(3)])
    candidate = {**reference, "scores": np.full_like(reference["scores"], np.nan)}
    assert compare_outputs(reference, candidate) == {"detections": False}


def test_decode_errors_and_batch_mismatch_fail(caplog: pytest.LogCaptureFixture) -> None:
    good = postprocessed_outputs([make_scene(4)])
    with caplog.at_level(logging.ERROR, logger="vision_inference_regression"):
        assert compare_outputs(good, {"other": np.zeros(2)}) == {"detections": False}
        two = postprocessed_outputs([make_scene(4), make_scene(5)])
        assert compare_outputs(good, two) == {"detections": False}
    assert "could not decode outputs" in caplog.text
    assert "batch sizes differ: 1 and 2" in caplog.text


def test_script_loads_like_polygraphy_and_writes_log(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    log_path = tmp_path / "detections.jsonl"
    monkeypatch.setenv("VIR_DETECTIONS_LOG", str(log_path))
    function = load_script_function()
    scene = make_scene(6)
    reference = LazyIterationResult(postprocessed_outputs([scene]))
    candidate = LazyIterationResult(postprocessed_outputs([scene.without(0)]))
    assert function(reference, reference) == {"detections": True}
    assert function(reference, candidate) == {"detections": False}
    lines = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [line["verdict"] for line in lines] == ["pass", "fail"]
    assert lines[1]["lost"] == 1


def test_script_without_log_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VIR_DETECTIONS_LOG", raising=False)
    function = load_script_function()
    assert function.log_path is None
    assert function.tolerances == DetectionTolerances()
