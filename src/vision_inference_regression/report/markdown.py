import math
from collections.abc import Iterable, Mapping
from pathlib import Path

from vision_inference_regression.compare import (
    ComparisonResult,
    DetectionTolerances,
    ImageComparison,
)
from vision_inference_regression.timing import LatencySummary

DETAIL_LIMIT = 10


def _number(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if math.isinf(value):
        return "inf"
    return f"{value:.{digits}f}"


def _scientific(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3g}"


def _escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: Iterable[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines.extend("| " + " | ".join(_escape(cell) for cell in row) + " |" for row in rows)
    return lines


def _box(box: tuple[float, float, float, float]) -> str:
    return "[" + ", ".join(f"{value:.1f}" for value in box) + "]"


def _image_row(image: ImageComparison) -> list[str]:
    return [
        image.image_id,
        "pass" if image.passed else "FAIL",
        str(image.reference_count),
        str(image.candidate_count),
        str(len(image.matched)),
        str(len(image.lost)),
        str(len(image.new)),
        str(image.moved_count),
        str(image.score_changed_count),
        str(image.candidate_nonfinite),
    ]


def _failure_details(image: ImageComparison, tolerances: DetectionTolerances) -> list[str]:
    lines = [f"### {image.image_id}", ""]
    lines.extend(f"- {reason}" for reason in image.reasons)
    rows: list[list[str]] = []
    for item in image.lost[:DETAIL_LIMIT]:
        rows.append(["lost", str(item.label), _number(item.score), _box(item.box), ""])
    for item in image.new[:DETAIL_LIMIT]:
        rows.append(["new", str(item.label), _number(item.score), _box(item.box), ""])
    outside = [
        pair
        for pair in image.matched
        if pair.iou < tolerances.min_matched_iou
        or abs(pair.score_change) > tolerances.max_score_change
    ]
    for pair in outside[:DETAIL_LIMIT]:
        rows.append(
            [
                "matched",
                str(pair.label),
                f"{_number(pair.reference_score)} to {_number(pair.candidate_score)}",
                f"{_box(pair.reference_box)} to {_box(pair.candidate_box)}",
                _number(pair.iou),
            ]
        )
    if rows:
        lines.append("")
        lines.extend(_table(["Kind", "Label", "Score", "Box (xyxy)", "IoU"], rows))
    lines.append("")
    return lines


def _latency_row(side: str, summary: LatencySummary | None) -> list[str]:
    if summary is None:
        return [side, "0", "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"]
    return [
        side,
        str(summary.count),
        str(summary.warmup_excluded),
        _number(summary.median_ms),
        _number(summary.p90_ms),
        _number(summary.p99_ms),
        _number(summary.max_ms),
        "yes" if summary.noisy else "no",
    ]


def _environment_lines(label: str, environment: Mapping[str, object] | None) -> list[str]:
    if not environment:
        return [f"- {label}: not recorded"]
    parts: list[str] = []
    system = environment.get("system")
    if isinstance(system, Mapping):
        parts.append(f"{system.get('os')} {system.get('machine')}, Python {system.get('python')}")
    gpus = environment.get("gpus")
    if isinstance(gpus, list) and gpus:
        names = [
            f"{gpu.get('name')} (driver {gpu.get('driver_version')})"
            for gpu in gpus
            if isinstance(gpu, Mapping)
        ]
        parts.append("GPU " + ", ".join(names))
    packages = environment.get("packages")
    if isinstance(packages, Mapping):
        present = [f"{name} {version}" for name, version in packages.items() if version]
        if present:
            parts.append(", ".join(present))
    settings = environment.get("settings")
    if isinstance(settings, Mapping) and settings:
        parts.append(", ".join(f"{key}={value}" for key, value in settings.items()))
    return [f"- {label}: " + ("; ".join(parts) or "recorded")]


def render_markdown(
    result: ComparisonResult,
    environment: Mapping[str, object] | None = None,
    created: str | None = None,
) -> str:
    verdict = "PASS" if result.passed else "FAIL"
    reference = result.reference
    candidate = result.candidate
    lines = [f"# Backend comparison: {verdict}", ""]
    if created:
        lines.append(f"- Created: {created}")
    lines.extend(
        [
            f"- Reference: `{reference.source}`"
            + (f", runner `{reference.runner_name}`" if reference.runner_name else ""),
            f"- Candidate: `{candidate.source}`"
            + (f", runner `{candidate.runner_name}`" if candidate.runner_name else ""),
            f"- Images: {len(result.images)} compared, {len(result.failed_images)} failed",
            "",
        ]
    )
    if result.reasons:
        lines.extend(["## Reasons", ""])
        lines.extend(f"- {reason}" for reason in result.reasons)
        lines.append("")
    lines.extend(["## Images", ""])
    lines.extend(
        _table(
            [
                "Image",
                "Result",
                "Reference",
                "Candidate",
                "Matched",
                "Lost",
                "New",
                "Moved",
                "Score changed",
                "Non-finite",
            ],
            (_image_row(image) for image in result.images),
        )
    )
    lines.append("")
    if result.failed_images:
        lines.extend(["## Failed images", ""])
        for image in result.failed_images[:DETAIL_LIMIT]:
            lines.extend(_failure_details(image, result.tolerances))
        hidden = len(result.failed_images) - DETAIL_LIMIT
        if hidden > 0:
            lines.extend([f"{hidden} more failed images are listed in the JSON report.", ""])
    lines.extend(["## Latency", ""])
    lines.extend(
        _table(
            [
                "Side",
                "Runs",
                "Warm-up excluded",
                "Median ms",
                "p90 ms",
                "p99 ms",
                "Max ms",
                "Noisy",
            ],
            [
                _latency_row("reference", result.reference_latency),
                _latency_row("candidate", result.candidate_latency),
            ],
        )
    )
    latency = result.latency
    lines.append("")
    lines.append(
        f"Median ratio (candidate over reference): {_number(latency.median_ratio, 2)}; "
        f"p99 ratio: {_number(latency.p99_ratio, 2)}. "
        + (
            "Report only."
            if latency.max_median_ratio is None
            else f"Limit {latency.max_median_ratio}: "
            + ({True: "pass", False: "fail", None: "not judged"}[latency.passed])
            + "."
        )
    )
    if latency.reason:
        lines.append(f"Note: {latency.reason}.")
    lines.extend(["", "## Tensor diagnostics", ""])
    lines.append("Diagnostics only. They do not decide pass or fail.")
    lines.append("")
    lines.extend(
        _table(
            ["Output", "Max abs diff", "Mean abs diff", "Non-finite (ref, cand)", "Note"],
            (
                [
                    item.name,
                    _scientific(item.max_abs_diff),
                    _scientific(item.mean_abs_diff),
                    f"{item.reference_nonfinite}, {item.candidate_nonfinite}",
                    item.note or "",
                ]
                for item in result.tensors
            ),
        )
    )
    lines.extend(["", "## Tolerances", ""])
    lines.extend(f"- {key}: {value}" for key, value in result.tolerances.as_dict().items())
    lines.extend(["", "## Environment", ""])
    lines.extend(_environment_lines("comparison", environment))
    lines.extend(_environment_lines("reference run", reference.environment))
    lines.extend(_environment_lines("candidate run", candidate.environment))
    lines.append("")
    return "\n".join(lines)


def write_markdown_report(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")
