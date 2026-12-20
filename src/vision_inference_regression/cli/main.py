import argparse
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from vision_inference_regression import __version__
from vision_inference_regression.compare import (
    ComparisonResult,
    DetectionTolerances,
    LatencyOptions,
    run_comparison,
)
from vision_inference_regression.decoders import BoxFormat, DFineDecoder, DFineOutputNames, Layout
from vision_inference_regression.environment import collect_environment, parse_settings
from vision_inference_regression.report import (
    ExitCode,
    build_report,
    render_markdown,
    write_json_report,
    write_markdown_report,
)
from vision_inference_regression.runners import (
    BACKENDS,
    POLYGRAPHY_FORMAT,
    InputError,
    create_backend,
    detect_format,
    load_saved_run,
    read_inputs,
    run_backend,
    runner_names,
)
from vision_inference_regression.timing import (
    LatencySamples,
    TimingSettings,
    read_latency_samples,
)

PROGRAM = "vir"


def _positive_float(text: str) -> float:
    value = float(text)
    if not value > 0.0:
        raise argparse.ArgumentTypeError(f"{text} must be greater than 0")
    return value


def _non_negative_float(text: str) -> float:
    value = float(text)
    if not value >= 0.0:
        raise argparse.ArgumentTypeError(f"{text} must not be negative")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"{text} must not be negative")
    return value


def _add_compare_parser(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    defaults = DetectionTolerances()
    names = DFineOutputNames()
    parser = subparsers.add_parser(
        "compare",
        help="compare saved outputs of a reference and a candidate backend",
        description="Compare detections and latency of a reference run against a candidate run. "
        "Each run is a .npz file, a folder of .npz files, or Polygraphy results saved as JSON.",
    )
    parser.add_argument("reference", type=Path, help="reference outputs")
    parser.add_argument("candidate", type=Path, help="candidate outputs")
    parser.add_argument("--reference-runner", help="Polygraphy runner name or unique prefix")
    parser.add_argument("--candidate-runner", help="Polygraphy runner name or unique prefix")

    decoding = parser.add_argument_group("decoding")
    decoding.add_argument(
        "--layout", choices=[item.value for item in Layout], default=Layout.AUTO.value
    )
    decoding.add_argument("--labels-output", default=names.labels)
    decoding.add_argument("--boxes-output", default=names.boxes)
    decoding.add_argument("--scores-output", default=names.scores)
    decoding.add_argument("--logits-output", default=names.logits)
    decoding.add_argument("--pred-boxes-output", default=names.pred_boxes)
    decoding.add_argument(
        "--box-format",
        choices=[item.value for item in BoxFormat],
        default=BoxFormat.XYXY.value,
        help="format of the boxes output in the postprocessed layout",
    )
    decoding.add_argument(
        "--image-size",
        nargs=2,
        type=_positive_float,
        metavar=("WIDTH", "HEIGHT"),
        default=(1.0, 1.0),
        help="scale for normalised boxes in the raw layout",
    )
    decoding.add_argument("--top-k", type=int, default=300)

    tolerances = parser.add_argument_group("tolerances")
    tolerances.add_argument("--score-threshold", type=float, default=defaults.score_threshold)
    tolerances.add_argument(
        "--loose-score-threshold", type=float, default=defaults.loose_score_threshold
    )
    tolerances.add_argument("--match-iou", type=float, default=defaults.match_iou)
    tolerances.add_argument("--min-matched-iou", type=float, default=defaults.min_matched_iou)
    tolerances.add_argument("--max-score-change", type=float, default=defaults.max_score_change)
    tolerances.add_argument("--max-lost", type=_non_negative_int, default=defaults.max_lost)
    tolerances.add_argument("--max-new", type=_non_negative_int, default=defaults.max_new)
    tolerances.add_argument(
        "--allow-nonfinite",
        action="store_true",
        help="do not fail when decoded detections contain NaN or infinite values",
    )

    latency = parser.add_argument_group("latency")
    latency.add_argument("--reference-latency", type=Path, help="latency samples JSON file")
    latency.add_argument("--candidate-latency", type=Path, help="latency samples JSON file")
    latency.add_argument(
        "--warmup-count",
        type=_non_negative_int,
        help="leading samples to exclude; defaults to the count recorded with the samples, or 0",
    )
    latency.add_argument("--warmup-ms", type=_non_negative_float, default=0.0)
    latency.add_argument("--noisy-ratio", type=float, default=1.5)
    latency.add_argument(
        "--max-latency-ratio",
        type=_positive_float,
        help="fail when the candidate median exceeds this multiple of the reference median",
    )

    output = parser.add_argument_group("output")
    output.add_argument("--json", type=Path, dest="json_path", help="write the JSON report here")
    output.add_argument(
        "--markdown", type=Path, dest="markdown_path", help="write the Markdown report here"
    )
    output.add_argument(
        "--setting",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="record a setting, such as precision=fp32, with the comparison",
    )


def _add_environment_parser(
    subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    parser = subparsers.add_parser("environment", help="print the environment record as JSON")
    parser.add_argument("--setting", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output", type=Path, help="write the record to this file")


def _add_run_parser(subparsers: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    defaults = TimingSettings()
    parser = subparsers.add_parser(
        "run",
        help="run a model on one backend and save outputs and latency samples",
        description="Run a model on ONNX Runtime or TensorRT. Inputs are a .npz file or a folder "
        "of .npz files, each holding the arrays for one inference. Needs the matching extra.",
    )
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("model", type=Path, help="ONNX model, or a TensorRT engine file")
    parser.add_argument("inputs", type=Path, help="input .npz file or folder of .npz files")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--provider",
        action="append",
        dest="providers",
        help="ONNX Runtime execution provider; repeat in order of preference",
    )
    parser.add_argument("--fp16", action="store_true", help="TensorRT: allow FP16 when building")
    parser.add_argument("--tf32", action="store_true", help="TensorRT: allow TF32 when building")
    parser.add_argument("--warmup-count", type=_non_negative_int, default=defaults.warmup_count)
    parser.add_argument(
        "--warmup-seconds", type=_non_negative_float, default=defaults.warmup_seconds
    )
    parser.add_argument("--min-runs", type=int, default=defaults.min_runs)
    parser.add_argument("--min-seconds", type=_non_negative_float, default=defaults.min_seconds)
    parser.add_argument("--max-runs", type=int, default=defaults.max_runs)
    parser.add_argument("--setting", action="append", default=[], metavar="KEY=VALUE")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROGRAM,
        description="Compare one vision model's outputs and latency across two backends.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_compare_parser(subparsers)
    _add_run_parser(subparsers)
    _add_environment_parser(subparsers)
    return parser


def _default_runners(arguments: argparse.Namespace) -> tuple[str | None, str | None]:
    reference_runner: str | None = arguments.reference_runner
    candidate_runner: str | None = arguments.candidate_runner
    same_file = arguments.reference.resolve() == arguments.candidate.resolve()
    if (
        same_file
        and reference_runner is None
        and candidate_runner is None
        and detect_format(arguments.reference) == POLYGRAPHY_FORMAT
    ):
        names = runner_names(arguments.reference)
        if len(names) == 2:
            return names[0], names[1]
    return reference_runner, candidate_runner


def _optional_samples(path: Path | None) -> LatencySamples | None:
    if path is None:
        return None
    return read_latency_samples(path)


def _print_summary(result: ComparisonResult) -> None:
    verdict = "PASS" if result.passed else "FAIL"
    print(f"{verdict}: {len(result.images)} images compared, {len(result.failed_images)} failed")
    for image in result.failed_images:
        for reason in image.reasons:
            print(f"  {image.image_id}: {reason}")
    if result.reference_latency and result.candidate_latency:
        print(
            "latency median ms: "
            f"reference {result.reference_latency.median_ms:.3f}, "
            f"candidate {result.candidate_latency.median_ms:.3f}"
        )
    if result.latency.passed is False and result.latency.reason:
        print(f"  latency: {result.latency.reason}")


def run_compare(arguments: argparse.Namespace) -> int:
    decoder = DFineDecoder(
        layout=Layout(arguments.layout),
        names=DFineOutputNames(
            labels=arguments.labels_output,
            boxes=arguments.boxes_output,
            scores=arguments.scores_output,
            logits=arguments.logits_output,
            pred_boxes=arguments.pred_boxes_output,
        ),
        box_format=BoxFormat(arguments.box_format),
        image_size=(arguments.image_size[0], arguments.image_size[1]),
        top_k=arguments.top_k,
    )
    tolerances = DetectionTolerances(
        score_threshold=arguments.score_threshold,
        loose_score_threshold=arguments.loose_score_threshold,
        match_iou=arguments.match_iou,
        min_matched_iou=arguments.min_matched_iou,
        max_score_change=arguments.max_score_change,
        max_lost=arguments.max_lost,
        max_new=arguments.max_new,
        fail_on_nonfinite=not arguments.allow_nonfinite,
    )
    latency_options = LatencyOptions(
        warmup_count=arguments.warmup_count,
        warmup_ms=arguments.warmup_ms,
        noisy_ratio=arguments.noisy_ratio,
        max_median_ratio=arguments.max_latency_ratio,
    )
    settings = parse_settings(arguments.setting)
    reference_runner, candidate_runner = _default_runners(arguments)
    reference = load_saved_run(arguments.reference, reference_runner)
    candidate = load_saved_run(arguments.candidate, candidate_runner)
    result = run_comparison(
        reference,
        candidate,
        decoder,
        tolerances,
        latency_options,
        _optional_samples(arguments.reference_latency),
        _optional_samples(arguments.candidate_latency),
    )
    environment = collect_environment(settings)
    created = datetime.now(UTC)
    if arguments.json_path is not None:
        write_json_report(arguments.json_path, build_report(result, environment, created))
    if arguments.markdown_path is not None:
        text = render_markdown(
            result, environment, created.astimezone(UTC).isoformat(timespec="seconds")
        )
        write_markdown_report(arguments.markdown_path, text)
    _print_summary(result)
    return int(ExitCode.PASSED if result.passed else ExitCode.FAILED)


def run_run(arguments: argparse.Namespace) -> int:
    settings = TimingSettings(
        warmup_count=arguments.warmup_count,
        warmup_seconds=arguments.warmup_seconds,
        min_runs=arguments.min_runs,
        min_seconds=arguments.min_seconds,
        max_runs=arguments.max_runs,
    )
    run_settings = parse_settings(arguments.setting)
    inputs = read_inputs(arguments.inputs)
    providers = tuple(arguments.providers or ("CPUExecutionProvider",))
    backend = create_backend(
        arguments.backend, arguments.model, providers, arguments.fp16, arguments.tf32
    )
    try:
        outcome = run_backend(
            backend, inputs, arguments.output_dir, settings, run_settings, collect_environment
        )
    finally:
        backend.close()
    print(
        f"saved {outcome.images} outputs and {outcome.measured_runs} timed runs "
        f"({outcome.warmup_runs} warm-up) to {outcome.output_dir}"
    )
    return int(ExitCode.PASSED)


def run_environment(arguments: argparse.Namespace) -> int:
    text = json.dumps(collect_environment(parse_settings(arguments.setting)), indent=2) + "\n"
    if arguments.output is not None:
        arguments.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return int(ExitCode.PASSED)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = parser.parse_args(argv)
    handlers = {"compare": run_compare, "run": run_run, "environment": run_environment}
    try:
        return handlers[arguments.command](arguments)
    except (InputError, ValueError, OSError) as error:
        print(f"{PROGRAM}: error: {error}", file=sys.stderr)
        return int(ExitCode.ERROR)
