import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

from vision_inference_regression import __version__
from vision_inference_regression.compare import (
    ComparisonResult,
    ImageComparison,
    MatchedPair,
    UnmatchedDetection,
)
from vision_inference_regression.report.schema import SCHEMA_VERSION, TOOL_NAME


def _clean(value: object) -> object:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return _clean_mapping(value)
    if isinstance(value, list | tuple):
        return [_clean(item) for item in value]
    return value


def _clean_mapping(value: Mapping[str, object]) -> dict[str, object]:
    return {str(key): _clean(item) for key, item in value.items()}


def _pair(pair: MatchedPair) -> dict[str, object]:
    return {
        "label": pair.label,
        "iou": pair.iou,
        "reference_score": pair.reference_score,
        "candidate_score": pair.candidate_score,
        "score_change": pair.score_change,
        "largest_corner_shift": pair.largest_corner_shift,
        "reference_box": list(pair.reference_box),
        "candidate_box": list(pair.candidate_box),
    }


def _unmatched(item: UnmatchedDetection) -> dict[str, object]:
    return {"label": item.label, "score": item.score, "box": list(item.box)}


def _image(image: ImageComparison) -> dict[str, object]:
    return {
        "id": image.image_id,
        "verdict": "pass" if image.passed else "fail",
        "reasons": list(image.reasons),
        "reference_count": image.reference_count,
        "candidate_count": image.candidate_count,
        "matched_count": len(image.matched),
        "lost_count": len(image.lost),
        "new_count": len(image.new),
        "moved_count": image.moved_count,
        "score_changed_count": image.score_changed_count,
        "reference_nonfinite": image.reference_nonfinite,
        "candidate_nonfinite": image.candidate_nonfinite,
        "matched": [_pair(pair) for pair in image.matched],
        "lost": [_unmatched(item) for item in image.lost],
        "new": [_unmatched(item) for item in image.new],
    }


def build_report(
    result: ComparisonResult,
    environment: Mapping[str, object] | None = None,
    created: datetime | None = None,
) -> dict[str, object]:
    timestamp = (created or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")
    images = result.images
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "tool": {"name": TOOL_NAME, "version": __version__},
        "created": timestamp,
        "verdict": "pass" if result.passed else "fail",
        "reasons": list(result.reasons),
        "reference": result.reference.describe(),
        "candidate": result.candidate.describe(),
        "decoder": result.decoder.describe(),
        "tolerances": result.tolerances.as_dict(),
        "summary": {
            "images": len(images),
            "passed": sum(image.passed for image in images),
            "failed": len(result.failed_images),
            "matched": sum(len(image.matched) for image in images),
            "lost": sum(len(image.lost) for image in images),
            "new": sum(len(image.new) for image in images),
            "moved": sum(image.moved_count for image in images),
            "score_changed": sum(image.score_changed_count for image in images),
            "reference_nonfinite": sum(image.reference_nonfinite for image in images),
            "candidate_nonfinite": sum(image.candidate_nonfinite for image in images),
        },
        "images": [_image(image) for image in images],
        "tensors": [item.as_dict() for item in result.tensors],
        "latency": {
            "options": {
                "warmup_count": result.latency_options.warmup_count,
                "warmup_ms": result.latency_options.warmup_ms,
                "noisy_ratio": result.latency_options.noisy_ratio,
            },
            "reference": None
            if result.reference_latency is None
            else result.reference_latency.as_dict(),
            "candidate": None
            if result.candidate_latency is None
            else result.candidate_latency.as_dict(),
            "comparison": result.latency.as_dict(),
        },
        "environment": {
            "comparison": dict(environment) if environment is not None else None,
            "reference": result.reference.environment,
            "candidate": result.candidate.environment,
        },
    }
    return _clean_mapping(report)


def write_json_report(path: Path, report: Mapping[str, object]) -> None:
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
