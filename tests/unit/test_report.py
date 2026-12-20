import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from synthetic import make_scene, postprocessed_outputs

from vision_inference_regression.compare import (
    ComparisonResult,
    DetectionTolerances,
    LatencyOptions,
    run_comparison,
)
from vision_inference_regression.decoders import DFineDecoder
from vision_inference_regression.report import (
    SCHEMA_VERSION,
    ExitCode,
    build_report,
    render_markdown,
    write_json_report,
    write_markdown_report,
)
from vision_inference_regression.runners import Iteration, SavedRun
from vision_inference_regression.timing import LatencySamples

CREATED = datetime(2026, 12, 20, 9, 30, tzinfo=UTC)
ENVIRONMENT = {
    "system": {"os": "Linux", "machine": "aarch64", "python": "3.12.8"},
    "gpus": [{"name": "NVIDIA GB10", "driver_version": "580.95.05"}],
    "packages": {"numpy": "2.2.0", "tensorrt": None},
    "settings": {"precision": "fp32"},
}


def run(
    outputs: list[dict[str, npt.NDArray[Any]]], latency: LatencySamples | None = None
) -> SavedRun:
    return SavedRun(
        source="outputs",
        source_format="npz",
        runner_name=None,
        iterations=tuple(Iteration(f"image-{i}", item) for i, item in enumerate(outputs)),
        latency=latency,
        environment=None,
    )


def comparison(regressed: bool) -> ComparisonResult:
    scenes = [make_scene(seed) for seed in range(3)]
    candidate_scenes = list(scenes)
    if regressed:
        candidate_scenes[1] = scenes[1].shifted(0, 300.0, 0.0).nudged(1, 0.05)
    reference_latency = LatencySamples((20.0, *([10.0] * 50)), 1, "test", "ref")
    candidate_latency = LatencySamples(tuple([25.0] * 50), 0, "test", "cand")
    return run_comparison(
        run([postprocessed_outputs([scene]) for scene in scenes], reference_latency),
        run([postprocessed_outputs([scene]) for scene in candidate_scenes], candidate_latency),
        DFineDecoder(),
        DetectionTolerances(),
        LatencyOptions(),
    )


def test_report_schema_for_a_passing_run() -> None:
    report = build_report(comparison(regressed=False), ENVIRONMENT, CREATED)
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["verdict"] == "pass"
    assert report["created"] == "2026-12-20T09:30:00+00:00"
    summary = report["summary"]
    assert isinstance(summary, dict)
    assert summary["images"] == 3
    assert summary["failed"] == 0
    latency = report["latency"]
    assert isinstance(latency, dict)
    assert latency["reference"]["warmup_excluded"] == 1
    assert latency["comparison"]["median_ratio"] == 2.5
    assert json.loads(json.dumps(report, allow_nan=False)) == report


def test_report_lists_failures() -> None:
    report = build_report(comparison(regressed=True), None, CREATED)
    assert report["verdict"] == "fail"
    assert report["reasons"] == ["1 of 3 images failed"]
    images = report["images"]
    assert isinstance(images, list)
    failed = images[1]
    assert failed["verdict"] == "fail"
    assert failed["lost_count"] == 1
    assert failed["new_count"] == 1
    assert failed["moved_count"] == 1
    assert report["environment"] == {"comparison": None, "reference": None, "candidate": None}


def test_non_finite_values_become_null(tmp_path: Path) -> None:
    result = comparison(regressed=False)
    zero = LatencySamples((0.0, 0.0), 0, "test", "zero")
    slow = LatencySamples((1.0, 1.0), 0, "test", "slow")
    with_inf = run_comparison(
        result.reference,
        result.candidate,
        DFineDecoder(),
        DetectionTolerances(),
        reference_latency=zero,
        candidate_latency=slow,
    )
    report = build_report(with_inf, None, CREATED)
    assert report["latency"]["comparison"]["median_ratio"] is None  # type: ignore[index]
    path = tmp_path / "report.json"
    write_json_report(path, report)
    assert json.loads(path.read_text(encoding="utf-8"))["verdict"] == "pass"


def test_markdown_for_passing_and_failing_runs(tmp_path: Path) -> None:
    passing = render_markdown(comparison(regressed=False), ENVIRONMENT, "2026-12-20")
    assert passing.startswith("# Backend comparison: PASS")
    assert "## Failed images" not in passing
    assert "NVIDIA GB10 (driver 580.95.05)" in passing
    assert "numpy 2.2.0" in passing
    assert "tensorrt" not in passing.split("## Environment")[1]
    assert "Report only." in passing
    failing = render_markdown(comparison(regressed=True))
    assert failing.startswith("# Backend comparison: FAIL")
    assert "### image-1" in failing
    assert "| lost |" in failing
    assert "| new |" in failing
    assert "- comparison: not recorded" in failing
    path = tmp_path / "report.md"
    write_markdown_report(path, failing)
    assert path.read_text(encoding="utf-8") == failing


def test_markdown_shows_latency_gate_and_missing_latency() -> None:
    result = comparison(regressed=False)
    gated = run_comparison(
        result.reference,
        result.candidate,
        DFineDecoder(),
        DetectionTolerances(),
        LatencyOptions(max_median_ratio=1.5),
    )
    text = render_markdown(gated)
    assert "Limit 1.5: fail." in text
    assert "candidate median is 2.50 times" in text
    missing = render_markdown(
        run_comparison(
            run([postprocessed_outputs([make_scene(1)])]),
            run([postprocessed_outputs([make_scene(1)])]),
            DFineDecoder(),
            DetectionTolerances(),
        )
    )
    assert "| reference | 0 | n/a" in missing
    assert "Note: latency missing on one side." in missing


def test_many_failures_are_truncated() -> None:
    scenes = [make_scene(seed) for seed in range(12)]
    broken = [{**postprocessed_outputs([scene]), "scores": np.zeros((1, 300))} for scene in scenes]
    result = run_comparison(
        run([postprocessed_outputs([scene]) for scene in scenes]),
        run(broken),
        DFineDecoder(),
        DetectionTolerances(),
    )
    text = render_markdown(result)
    assert "2 more failed images are listed in the JSON report." in text


def test_exit_codes_are_stable() -> None:
    assert [ExitCode.PASSED, ExitCode.FAILED, ExitCode.ERROR] == [0, 1, 2]
