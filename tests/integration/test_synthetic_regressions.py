import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from synthetic import (
    Scene,
    make_scene,
    postprocessed_outputs,
    raw_outputs,
    write_npz_outputs,
    write_polygraphy_results,
)

from vision_inference_regression.cli import main as cli_main

Arrays = dict[str, npt.NDArray[Any]]
IMAGE_COUNT = 5


@pytest.fixture(autouse=True)
def fixed_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_collect(settings: Mapping[str, str] | None = None) -> dict[str, object]:
        return {"system": {"os": "Test"}, "gpus": None, "packages": {}, "settings": {}}

    monkeypatch.setattr(cli_main, "collect_environment", fake_collect)


def scenes() -> list[Scene]:
    return [make_scene(seed) for seed in range(IMAGE_COUNT)]


def unchanged(outputs: Arrays) -> Arrays:
    return outputs


def write_pair(
    tmp_path: Path,
    candidate_scenes: list[Scene],
    edit: Callable[[Arrays], Arrays] = unchanged,
    fmt: str = "npz",
) -> list[str]:
    reference_scenes = scenes()
    if fmt == "polygraphy":
        path = write_polygraphy_results(
            tmp_path / "results.json",
            {
                "onnxrt-runner-N0": [
                    (postprocessed_outputs([scene]), 0.020) for scene in reference_scenes
                ],
                "trt-runner-N0": [
                    (edit(postprocessed_outputs([scene])), 0.008) for scene in candidate_scenes
                ],
            },
        )
        return [str(path), str(path)]
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    for index, (left, right) in enumerate(zip(reference_scenes, candidate_scenes, strict=True)):
        write_npz_outputs(reference / f"frame-{index:03d}.npz", postprocessed_outputs([left]))
        write_npz_outputs(
            candidate / f"frame-{index:03d}.npz", edit(postprocessed_outputs([right]))
        )
    return [str(reference), str(candidate)]


def compare(tmp_path: Path, paths: list[str], *extra: str) -> tuple[int, dict[str, Any]]:
    report_path = tmp_path / "report.json"
    code = cli_main.main(["compare", *paths, "--json", str(report_path), *extra])
    return code, json.loads(report_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("fmt", ["npz", "polygraphy"])
def test_numeric_noise_passes(tmp_path: Path, fmt: str) -> None:
    candidate = [
        scene.jittered(seed=index, box_sigma=0.05, score_sigma=0.001)
        for index, scene in enumerate(scenes())
    ]
    code, report = compare(tmp_path, write_pair(tmp_path, candidate, fmt=fmt))
    assert code == 0
    assert report["verdict"] == "pass"
    assert report["summary"]["images"] == IMAGE_COUNT


@pytest.mark.parametrize("fmt", ["npz", "polygraphy"])
def test_shifted_box_is_detected(tmp_path: Path, fmt: str) -> None:
    candidate = scenes()
    candidate[3] = candidate[3].shifted(2, 200.0, 150.0)
    code, report = compare(tmp_path, write_pair(tmp_path, candidate, fmt=fmt))
    assert code == 1
    failed = [image for image in report["images"] if image["verdict"] == "fail"]
    assert len(failed) == 1
    assert failed[0]["lost_count"] == 1
    assert failed[0]["new_count"] == 1


def test_small_box_drift_is_reported_as_moved(tmp_path: Path) -> None:
    candidate = scenes()
    candidate[1] = candidate[1].nudged(0, 0.08)
    code, report = compare(tmp_path, write_pair(tmp_path, candidate))
    assert code == 1
    assert report["summary"]["moved"] == 1
    assert report["summary"]["lost"] == 0


def test_dropped_detection_is_detected(tmp_path: Path) -> None:
    candidate = scenes()
    candidate[0] = candidate[0].without(4)
    code, report = compare(tmp_path, write_pair(tmp_path, candidate))
    assert code == 1
    assert report["images"][0]["lost_count"] == 1
    assert report["summary"]["new"] == 0


def test_nan_outputs_are_detected(tmp_path: Path) -> None:
    def all_nan(outputs: Arrays) -> Arrays:
        return {**outputs, "scores": np.full_like(outputs["scores"], np.nan)}

    code, report = compare(tmp_path, write_pair(tmp_path, scenes(), all_nan))
    assert code == 1
    assert report["summary"]["failed"] == IMAGE_COUNT
    assert report["summary"]["candidate_nonfinite"] == IMAGE_COUNT * 300
    scores = next(item for item in report["tensors"] if item["name"] == "scores")
    assert scores["candidate_nonfinite"] == IMAGE_COUNT * 300


def test_collapsed_scores_lose_every_detection(tmp_path: Path) -> None:
    candidate = [scene.with_scores(scene.scores * 0.25) for scene in scenes()]
    code, report = compare(tmp_path, write_pair(tmp_path, candidate))
    assert code == 1
    assert report["summary"]["matched"] == 0
    assert report["summary"]["lost"] == sum(len(scene.scores) for scene in scenes())


def test_score_drift_within_loose_threshold_fails_on_score_change(tmp_path: Path) -> None:
    candidate = scenes()
    candidate[2] = candidate[2].with_scores(candidate[2].scores - 0.1)
    code, report = compare(tmp_path, write_pair(tmp_path, candidate))
    assert code == 1
    assert report["images"][2]["score_changed_count"] == len(candidate[2].scores)
    assert report["images"][2]["lost_count"] == 0
    relaxed, _ = compare(
        tmp_path,
        [str(tmp_path / "reference"), str(tmp_path / "candidate")],
        "--max-score-change",
        "0.2",
    )
    assert relaxed == 0


def test_raw_layout_regression_with_batched_outputs(tmp_path: Path) -> None:
    reference_scenes = scenes()
    candidate_scenes = list(reference_scenes)
    candidate_scenes[4] = candidate_scenes[4].shifted(0, 0.0, 300.0)
    reference = write_npz_outputs(tmp_path / "reference.npz", raw_outputs(reference_scenes))
    candidate = write_npz_outputs(tmp_path / "candidate.npz", raw_outputs(candidate_scenes))
    code, report = compare(tmp_path, [str(reference), str(candidate)], "--image-size", "640", "480")
    assert code == 1
    assert [image["id"] for image in report["images"] if image["verdict"] == "fail"] == [
        "reference[4]"
    ]
    assert report["decoder"]["image_size"] == [640.0, 480.0]


def test_latency_regression_from_polygraphy_runtimes(tmp_path: Path) -> None:
    paths = write_pair(tmp_path, scenes(), fmt="polygraphy")
    code, report = compare(tmp_path, paths, "--max-latency-ratio", "0.5")
    assert code == 0
    assert report["latency"]["comparison"]["median_ratio"] == pytest.approx(0.4)
    assert report["latency"]["comparison"]["passed"] is True
    slow_code, slow_report = compare(
        tmp_path,
        paths,
        "--reference-runner",
        "trt",
        "--candidate-runner",
        "onnxrt",
        "--max-latency-ratio",
        "1.5",
    )
    assert slow_code == 1
    assert slow_report["latency"]["comparison"]["passed"] is False
