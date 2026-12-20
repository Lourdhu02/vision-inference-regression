import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from synthetic import make_scene, postprocessed_outputs, write_npz_outputs, write_polygraphy_results

from vision_inference_regression.cli import main as cli_main
from vision_inference_regression.cli.main import build_parser, main

FAKE_ENVIRONMENT = {"system": {"os": "Test"}, "gpus": None, "packages": {}, "settings": {}}


@pytest.fixture(autouse=True)
def no_real_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_collect(settings: Mapping[str, str] | None = None) -> dict[str, object]:
        return {**FAKE_ENVIRONMENT, "settings": dict(settings or {})}

    monkeypatch.setattr(cli_main, "collect_environment", fake_collect)


def write_runs(tmp_path: Path, regressed: bool) -> tuple[Path, Path]:
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    for seed in range(3):
        scene = make_scene(seed)
        write_npz_outputs(reference / f"image-{seed}.npz", postprocessed_outputs([scene]))
        changed = scene.without(0) if regressed and seed == 1 else scene
        write_npz_outputs(candidate / f"image-{seed}.npz", postprocessed_outputs([changed]))
    return reference, candidate


def test_compare_pass_writes_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reference, candidate = write_runs(tmp_path, regressed=False)
    json_path = tmp_path / "report.json"
    markdown_path = tmp_path / "report.md"
    code = main(
        [
            "compare",
            str(reference),
            str(candidate),
            "--json",
            str(json_path),
            "--markdown",
            str(markdown_path),
            "--setting",
            "precision=fp32",
        ]
    )
    assert code == 0
    assert capsys.readouterr().out.startswith("PASS: 3 images compared, 0 failed")
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["verdict"] == "pass"
    assert report["environment"]["comparison"]["settings"] == {"precision": "fp32"}
    assert markdown_path.read_text(encoding="utf-8").startswith("# Backend comparison: PASS")


def test_compare_fail_returns_one(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reference, candidate = write_runs(tmp_path, regressed=True)
    assert main(["compare", str(reference), str(candidate)]) == 1
    output = capsys.readouterr().out
    assert output.startswith("FAIL: 3 images compared, 1 failed")
    assert "image-1: 1 reference detections lost" in output


def test_tolerance_flags_change_the_verdict(tmp_path: Path) -> None:
    reference, candidate = write_runs(tmp_path, regressed=True)
    assert main(["compare", str(reference), str(candidate), "--max-lost", "1"]) == 0


def test_same_polygraphy_file_uses_first_two_runners(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs = postprocessed_outputs([make_scene(4)])
    path = write_polygraphy_results(
        tmp_path / "results.json",
        {"onnxrt-runner-N0": [(outputs, 0.010)], "trt-runner-N0": [(outputs, 0.004)]},
    )
    json_path = tmp_path / "report.json"
    assert main(["compare", str(path), str(path), "--json", str(json_path)]) == 0
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["reference"]["runner"] == "onnxrt-runner-N0"
    assert report["candidate"]["runner"] == "trt-runner-N0"
    assert "latency median ms: reference 10.000, candidate 4.000" in capsys.readouterr().out


def test_latency_files_and_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reference, candidate = write_runs(tmp_path, regressed=False)
    reference_latency = tmp_path / "reference-latency.json"
    candidate_latency = tmp_path / "candidate-latency.json"
    reference_latency.write_text(json.dumps([50.0] + [10.0] * 20), encoding="utf-8")
    candidate_latency.write_text(json.dumps([50.0] + [14.0] * 20), encoding="utf-8")
    arguments = [
        "compare",
        str(reference),
        str(candidate),
        "--reference-latency",
        str(reference_latency),
        "--candidate-latency",
        str(candidate_latency),
        "--warmup-count",
        "1",
    ]
    assert main([*arguments, "--max-latency-ratio", "1.2"]) == 1
    assert "candidate median is 1.40 times" in capsys.readouterr().out
    assert main([*arguments, "--max-latency-ratio", "1.5"]) == 0


def test_raw_layout_flags(tmp_path: Path) -> None:
    path = write_npz_outputs(
        tmp_path / "raw.npz",
        {
            "out_logits": postprocessed_outputs([make_scene(1)])["scores"][..., None] * 0.0,
            "out_boxes": postprocessed_outputs([make_scene(1)])["boxes"] * 0.0 + 0.5,
        },
    )
    code = main(
        [
            "compare",
            str(path),
            str(path),
            "--layout",
            "raw",
            "--logits-output",
            "out_logits",
            "--pred-boxes-output",
            "out_boxes",
            "--image-size",
            "640",
            "480",
            "--top-k",
            "10",
        ]
    )
    assert code == 0


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["missing-a", "missing-b"], "does not exist"),
        (["{ref}", "{ref}", "--setting", "broken"], "key=value"),
        (["{ref}", "{ref}", "--score-threshold", "0.2"], "loose_score_threshold"),
        (["{ref}", "{ref}", "--reference-runner", "trt"], "only to Polygraphy"),
        (["{ref}", "{ref}", "--layout", "raw"], "missing outputs for raw layout"),
    ],
)
def test_input_errors_return_two(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], arguments: list[str], message: str
) -> None:
    reference, _ = write_runs(tmp_path, regressed=False)
    filled = [item.replace("{ref}", str(reference)) for item in arguments]
    assert main(["compare", *filled]) == 2
    error = capsys.readouterr().err
    assert error.startswith("vir: error:")
    assert message in error


def test_usage_errors_exit_two(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["compare", "a", "b", "--max-lost", "-1"])
    assert raised.value.code == 2
    with pytest.raises(SystemExit) as raised:
        main(["compare", "a", "b", "--max-latency-ratio", "0"])
    assert raised.value.code == 2
    with pytest.raises(SystemExit) as raised:
        main(["compare", "a", "b", "--warmup-ms", "-3"])
    assert raised.value.code == 2
    with pytest.raises(SystemExit) as raised:
        main([])
    assert raised.value.code == 2
    capsys.readouterr()


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        build_parser().parse_args(["--version"])
    assert raised.value.code == 0
    assert capsys.readouterr().out.startswith("vir ")


def test_environment_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["environment", "--setting", "clocks=locked"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["settings"] == {"clocks": "locked"}
    output = tmp_path / "environment.json"
    assert main(["environment", "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["system"] == {"os": "Test"}
