from dataclasses import dataclass

from vision_inference_regression.compare.detection import (
    DetectionTolerances,
    ImageComparison,
    compare_detections,
)
from vision_inference_regression.compare.tensors import TensorDiagnostics, TensorDifference
from vision_inference_regression.decoders import DecodeError, DFineDecoder
from vision_inference_regression.runners import InputError, Iteration, SavedRun
from vision_inference_regression.timing import (
    LatencyComparison,
    LatencySamples,
    LatencySummary,
    compare_latency,
    summarise_latency,
)


@dataclass(frozen=True)
class LatencyOptions:
    warmup_count: int | None = None
    warmup_ms: float = 0.0
    noisy_ratio: float = 1.5
    max_median_ratio: float | None = None

    def __post_init__(self) -> None:
        if self.warmup_count is not None and self.warmup_count < 0:
            raise ValueError("warmup_count must not be negative")
        if self.warmup_ms < 0.0:
            raise ValueError("warmup_ms must not be negative")
        if self.noisy_ratio < 1.0:
            raise ValueError("noisy_ratio must be at least 1")
        if self.max_median_ratio is not None and self.max_median_ratio <= 0.0:
            raise ValueError("max_median_ratio must be positive")


@dataclass(frozen=True)
class ComparisonResult:
    reference: SavedRun
    candidate: SavedRun
    decoder: DFineDecoder
    tolerances: DetectionTolerances
    latency_options: LatencyOptions
    images: tuple[ImageComparison, ...]
    tensors: tuple[TensorDifference, ...]
    reference_latency: LatencySummary | None
    candidate_latency: LatencySummary | None
    latency: LatencyComparison

    @property
    def failed_images(self) -> tuple[ImageComparison, ...]:
        return tuple(image for image in self.images if not image.passed)

    @property
    def reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if not self.images:
            reasons.append("no images were compared")
        if self.failed_images:
            reasons.append(f"{len(self.failed_images)} of {len(self.images)} images failed")
        if self.latency.passed is False and self.latency.reason:
            reasons.append(self.latency.reason)
        return tuple(reasons)

    @property
    def passed(self) -> bool:
        return not self.reasons


def pair_iterations(reference: SavedRun, candidate: SavedRun) -> list[tuple[Iteration, Iteration]]:
    reference_ids = [item.iteration_id for item in reference.iterations]
    candidate_ids = [item.iteration_id for item in candidate.iterations]
    if len(set(reference_ids)) == len(reference_ids) and set(reference_ids) == set(candidate_ids):
        by_id = {item.iteration_id: item for item in candidate.iterations}
        return [(item, by_id[item.iteration_id]) for item in reference.iterations]
    if len(reference_ids) == len(candidate_ids):
        return list(zip(reference.iterations, candidate.iterations, strict=True))
    raise InputError(
        f"reference has {len(reference_ids)} iterations and candidate has {len(candidate_ids)}; "
        "they cannot be paired"
    )


def summarise_side(
    samples: LatencySamples | None, options: LatencyOptions
) -> LatencySummary | None:
    if samples is None:
        return None
    if options.warmup_count is not None:
        warmup_count = options.warmup_count
    else:
        warmup_count = samples.warmup_count or 0
    return summarise_latency(
        samples.samples_ms, warmup_count, options.warmup_ms, options.noisy_ratio
    )


def run_comparison(
    reference: SavedRun,
    candidate: SavedRun,
    decoder: DFineDecoder,
    tolerances: DetectionTolerances,
    latency_options: LatencyOptions | None = None,
    reference_latency: LatencySamples | None = None,
    candidate_latency: LatencySamples | None = None,
) -> ComparisonResult:
    options = latency_options or LatencyOptions()
    diagnostics = TensorDiagnostics()
    images: list[ImageComparison] = []
    for reference_iteration, candidate_iteration in pair_iterations(reference, candidate):
        diagnostics.add(reference_iteration.outputs, candidate_iteration.outputs)
        try:
            reference_detections = decoder.decode(reference_iteration.outputs)
            candidate_detections = decoder.decode(candidate_iteration.outputs)
        except DecodeError as error:
            raise InputError(f"{reference_iteration.iteration_id}: {error}") from error
        if len(reference_detections) != len(candidate_detections):
            raise InputError(
                f"{reference_iteration.iteration_id}: batch sizes differ "
                f"({len(reference_detections)} and {len(candidate_detections)})"
            )
        single = len(reference_detections) == 1
        for index, (reference_image, candidate_image) in enumerate(
            zip(reference_detections, candidate_detections, strict=True)
        ):
            image_id = (
                reference_iteration.iteration_id
                if single
                else f"{reference_iteration.iteration_id}[{index}]"
            )
            images.append(
                compare_detections(image_id, reference_image, candidate_image, tolerances)
            )
    reference_summary = summarise_side(reference_latency or reference.latency, options)
    candidate_summary = summarise_side(candidate_latency or candidate.latency, options)
    return ComparisonResult(
        reference=reference,
        candidate=candidate,
        decoder=decoder,
        tolerances=tolerances,
        latency_options=options,
        images=tuple(images),
        tensors=tuple(diagnostics.results()),
        reference_latency=reference_summary,
        candidate_latency=candidate_summary,
        latency=compare_latency(reference_summary, candidate_summary, options.max_median_ratio),
    )
