from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from synthetic import Scene, make_scene, postprocessed_outputs, raw_outputs

from vision_inference_regression.compare import (
    DetectionTolerances,
    LatencyOptions,
    pair_iterations,
    run_comparison,
)
from vision_inference_regression.decoders import DFineDecoder
from vision_inference_regression.runners import InputError, Iteration, SavedRun
from vision_inference_regression.timing import LatencySamples


def saved_run(
    outputs: list[dict[str, npt.NDArray[Any]]],
    ids: list[str] | None = None,
    latency: LatencySamples | None = None,
) -> SavedRun:
    names = ids or [f"image-{index}" for index in range(len(outputs))]
    return SavedRun(
        source="memory",
        source_format="npz",
        runner_name=None,
        iterations=tuple(Iteration(name, item) for name, item in zip(names, outputs, strict=True)),
        latency=latency,
        environment=None,
    )


def scenes() -> list[Scene]:
    return [make_scene(seed) for seed in range(4)]


def test_identical_runs_pass() -> None:
    outputs = [postprocessed_outputs([scene]) for scene in scenes()]
    result = run_comparison(
        saved_run(outputs), saved_run(outputs), DFineDecoder(), DetectionTolerances()
    )
    assert result.passed
    assert len(result.images) == 4
    assert all(item.max_abs_diff == 0.0 for item in result.tensors)
    assert result.reference_latency is None
    assert result.latency.reason == "latency missing on one side"


def test_one_regressed_image_fails_the_run() -> None:
    reference_scenes = scenes()
    candidate_scenes = list(reference_scenes)
    candidate_scenes[2] = candidate_scenes[2].without(0)
    result = run_comparison(
        saved_run([postprocessed_outputs([scene]) for scene in reference_scenes]),
        saved_run([postprocessed_outputs([scene]) for scene in candidate_scenes]),
        DFineDecoder(),
        DetectionTolerances(),
    )
    assert not result.passed
    assert [image.image_id for image in result.failed_images] == ["image-2"]
    assert result.reasons == ("1 of 4 images failed",)


def test_batched_iterations_get_indexed_image_ids() -> None:
    batch = raw_outputs(scenes())
    decoder = DFineDecoder(image_size=(640.0, 480.0))
    result = run_comparison(saved_run([batch]), saved_run([batch]), decoder, DetectionTolerances())
    assert [image.image_id for image in result.images] == [f"image-0[{i}]" for i in range(4)]
    assert result.passed


def test_latency_is_summarised_with_file_warmup_and_override() -> None:
    outputs = [postprocessed_outputs([make_scene(1)])]
    reference_samples = LatencySamples((100.0, 10.0, 10.0, 10.0), 1, "test", "ref")
    candidate_samples = LatencySamples((31.0, 30.0, 30.0, 30.0), None, "test", "cand")
    result = run_comparison(
        saved_run(outputs, latency=reference_samples),
        saved_run(outputs),
        DFineDecoder(),
        DetectionTolerances(),
        LatencyOptions(max_median_ratio=2.0),
        candidate_latency=candidate_samples,
    )
    assert result.reference_latency is not None
    assert result.reference_latency.warmup_excluded == 1
    assert result.candidate_latency is not None
    assert result.candidate_latency.warmup_excluded == 0
    assert result.latency.passed is False
    assert not result.passed
    assert "3.00 times" in result.reasons[-1]
    forced = run_comparison(
        saved_run(outputs, latency=reference_samples),
        saved_run(outputs, latency=candidate_samples),
        DFineDecoder(),
        DetectionTolerances(),
        LatencyOptions(warmup_count=2),
    )
    assert forced.candidate_latency is not None
    assert forced.candidate_latency.count == 2


def test_pairing_by_id_then_by_position() -> None:
    outputs = [postprocessed_outputs([scene]) for scene in scenes()[:2]]
    reference = saved_run(outputs, ["b", "a"])
    candidate = saved_run(list(reversed(outputs)), ["a", "b"])
    pairs = pair_iterations(reference, candidate)
    assert [(left.iteration_id, right.iteration_id) for left, right in pairs] == [
        ("b", "b"),
        ("a", "a"),
    ]
    positional = pair_iterations(reference, saved_run(outputs, ["x", "y"]))
    assert [right.iteration_id for _, right in positional] == ["x", "y"]
    with pytest.raises(InputError, match="cannot be paired"):
        pair_iterations(reference, saved_run(outputs[:1]))


def test_decode_errors_and_batch_mismatch_are_input_errors() -> None:
    good = saved_run([postprocessed_outputs([make_scene(1)])])
    with pytest.raises(InputError, match="image-0: outputs match neither"):
        run_comparison(good, saved_run([{"y": np.zeros(1)}]), DFineDecoder(), DetectionTolerances())
    batch_of_two = saved_run([postprocessed_outputs([make_scene(1), make_scene(2)])])
    with pytest.raises(InputError, match="batch sizes differ"):
        run_comparison(good, batch_of_two, DFineDecoder(), DetectionTolerances())


def test_empty_runs_fail() -> None:
    result = run_comparison(saved_run([]), saved_run([]), DFineDecoder(), DetectionTolerances())
    assert not result.passed
    assert result.reasons == ("no images were compared",)


@pytest.mark.parametrize(
    "settings",
    [{"warmup_count": -1}, {"warmup_ms": -1.0}, {"noisy_ratio": 0.5}, {"max_median_ratio": 0.0}],
)
def test_invalid_latency_options(settings: dict[str, float]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        LatencyOptions(**settings)  # type: ignore[arg-type]
