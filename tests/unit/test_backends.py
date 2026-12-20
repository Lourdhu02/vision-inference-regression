import json
import subprocess
import sys
import types
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from synthetic import make_scene, postprocessed_outputs, write_npz_outputs

from vision_inference_regression.cli import main as cli_main
from vision_inference_regression.runners import (
    InputError,
    Iteration,
    MissingBackendError,
    create_backend,
    load_saved_run,
    read_inputs,
    run_backend,
)
from vision_inference_regression.runners.onnxruntime_runner import OnnxRuntimeBackend
from vision_inference_regression.runners.tensorrt_runner import TensorRTBackend
from vision_inference_regression.timing import TimingSettings

FAST = TimingSettings(warmup_count=2, warmup_seconds=0.0, min_runs=3, min_seconds=0.0)


def detector_outputs(feed: Mapping[str, npt.NDArray[Any]]) -> dict[str, npt.NDArray[Any]]:
    seed = int(np.asarray(feed["images"]).sum()) % 1000
    return postprocessed_outputs([make_scene(seed)])


class FakeSession:
    def __init__(self, path: str, providers: list[str]) -> None:
        self.path = path
        self.providers = providers

    def get_outputs(self) -> list[types.SimpleNamespace]:
        return [types.SimpleNamespace(name=name) for name in ("labels", "boxes", "scores")]

    def get_providers(self) -> list[str]:
        return self.providers

    def run(self, names: list[str], feed: dict[str, npt.NDArray[Any]]) -> list[npt.NDArray[Any]]:
        outputs = detector_outputs(feed)
        return [outputs[name] for name in names]


class FakeTrtRunner:
    activated = 0
    deactivated = 0

    def __init__(self, loader: object) -> None:
        self.loader = loader

    def activate(self) -> None:
        FakeTrtRunner.activated += 1

    def deactivate(self) -> None:
        FakeTrtRunner.deactivated += 1

    def infer(self, feed: dict[str, npt.NDArray[Any]]) -> dict[str, npt.NDArray[Any]]:
        return detector_outputs(feed)


def install_fake_onnxruntime(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("onnxruntime")
    module.__dict__.update(InferenceSession=FakeSession, __version__="9.9.9")
    monkeypatch.setitem(sys.modules, "onnxruntime", module)


def install_fake_tensorrt(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, object]]:
    created: list[tuple[str, object]] = []

    def recorder(kind: str) -> Any:
        def build(*arguments: object, **keywords: object) -> tuple[str, object]:
            item = (kind, {"arguments": arguments, **keywords})
            created.append(item)
            return item

        return build

    tensorrt = types.ModuleType("tensorrt")
    tensorrt.__dict__["__version__"] = "11.4.0"
    polygraphy = types.ModuleType("polygraphy")
    backend = types.ModuleType("polygraphy.backend")
    trt_backend = types.ModuleType("polygraphy.backend.trt")
    trt_backend.__dict__.update(
        EngineFromNetwork=recorder("EngineFromNetwork"),
        NetworkFromOnnxPath=recorder("NetworkFromOnnxPath"),
        CreateConfig=recorder("CreateConfig"),
        EngineFromPath=recorder("EngineFromPath"),
        TrtRunner=FakeTrtRunner,
    )
    for name, module in [
        ("tensorrt", tensorrt),
        ("polygraphy", polygraphy),
        ("polygraphy.backend", backend),
        ("polygraphy.backend.trt", trt_backend),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    return created


def write_inputs(directory: Path, count: int = 3) -> Path:
    directory.mkdir()
    for index in range(count):
        write_npz_outputs(
            directory / f"image-{index}.npz",
            {
                "images": np.full((1, 3, 8, 8), index + 1, dtype=np.float32),
                "orig_target_sizes": np.array([[640, 480]], dtype=np.int64),
            },
        )
    return directory


def fake_collect(settings: Mapping[str, str] | None) -> dict[str, object]:
    return {"settings": dict(settings or {})}


def test_package_import_does_not_load_backends() -> None:
    code = (
        "import sys, vision_inference_regression.cli.main, vision_inference_regression.runners;"
        "print(sorted(m for m in ('onnxruntime', 'tensorrt', 'polygraphy') if m in sys.modules))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert completed.stdout.strip() == "[]"


def test_missing_onnxruntime_names_the_extra(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"not a real model")
    with pytest.raises(MissingBackendError, match=r"vision-inference-regression\[onnxruntime\]"):
        create_backend("onnxruntime", model)


def test_missing_tensorrt_names_the_extra(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "tensorrt", None)
    model = tmp_path / "model.engine"
    model.write_bytes(b"x")
    with pytest.raises(MissingBackendError, match=r"\[tensorrt\]"):
        create_backend("tensorrt", model)


def test_create_backend_checks_model_and_name(tmp_path: Path) -> None:
    with pytest.raises(InputError, match="does not exist"):
        create_backend("onnxruntime", tmp_path / "missing.onnx")
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    with pytest.raises(InputError, match="unknown backend"):
        create_backend("openvino", model)


def test_onnxruntime_backend_with_fake_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_fake_onnxruntime(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    backend = create_backend("onnxruntime", model, ("CUDAExecutionProvider",))
    assert isinstance(backend, OnnxRuntimeBackend)
    outputs = backend.infer({"images": np.ones((1, 3, 8, 8), dtype=np.float32)})
    assert set(outputs) == {"labels", "boxes", "scores"}
    assert backend.describe() == {
        "backend": "onnxruntime",
        "model": "model.onnx",
        "version": "9.9.9",
        "providers": ["CUDAExecutionProvider"],
    }
    backend.close()


def test_tensorrt_backend_builds_from_onnx_or_loads_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    created = install_fake_tensorrt(monkeypatch)
    onnx_model = tmp_path / "model.onnx"
    onnx_model.write_bytes(b"x")
    backend = create_backend("tensorrt", onnx_model, fp16=True)
    assert isinstance(backend, TensorRTBackend)
    assert [kind for kind, _ in created] == [
        "NetworkFromOnnxPath",
        "CreateConfig",
        "EngineFromNetwork",
    ]
    assert created[1][1] == {"arguments": (), "fp16": True, "tf32": False}
    assert backend.describe()["fp16"] is True
    assert set(backend.infer({"images": np.ones(2)})) == {"labels", "boxes", "scores"}
    backend.close()
    backend.close()
    assert FakeTrtRunner.deactivated >= 1
    engine = tmp_path / "model.engine"
    engine.write_bytes(b"x")
    engine_backend = create_backend("tensorrt", engine)
    assert created[-1][0] == "EngineFromPath"
    assert engine_backend.describe()["fp16"] is None
    assert engine_backend.describe()["version"] == "11.4.0"


def test_run_backend_writes_outputs_latency_and_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_fake_onnxruntime(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    inputs = read_inputs(write_inputs(tmp_path / "inputs"))
    output_dir = tmp_path / "out" / "onnxruntime"
    outcome = run_backend(
        create_backend("onnxruntime", model),
        inputs,
        output_dir,
        FAST,
        {"precision": "fp32"},
        fake_collect,
    )
    assert outcome.images == 3
    assert outcome.warmup_runs == 2
    assert outcome.measured_runs == 3
    saved = load_saved_run(output_dir)
    assert [item.iteration_id for item in saved.iterations] == ["image-0", "image-1", "image-2"]
    assert saved.latency is not None
    assert saved.latency.warmup_count == 2
    assert len(saved.latency.samples_ms) == 5
    assert saved.environment is not None
    assert saved.environment["settings"] == {"precision": "fp32"}
    assert saved.environment["backend"]["backend"] == "onnxruntime"  # type: ignore[index]
    with pytest.raises(InputError, match="already holds results"):
        run_backend(create_backend("onnxruntime", model), inputs, output_dir, FAST)


def test_run_backend_rejects_bad_output_dir_and_empty_inputs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    install_fake_onnxruntime(monkeypatch)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    backend = create_backend("onnxruntime", model)
    with pytest.raises(InputError, match="no inputs"):
        run_backend(backend, [], tmp_path / "out", FAST)
    a_file = tmp_path / "file.txt"
    a_file.write_text("x", encoding="utf-8")
    item = Iteration("image-0", {"images": np.ones(1)})
    with pytest.raises(InputError, match="not a folder"):
        run_backend(backend, [item], a_file, FAST)


def test_run_then_compare_through_the_command_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    install_fake_onnxruntime(monkeypatch)
    install_fake_tensorrt(monkeypatch)
    monkeypatch.setattr(cli_main, "collect_environment", fake_collect)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    inputs = write_inputs(tmp_path / "inputs")
    timing = [
        "--warmup-count",
        "1",
        "--warmup-seconds",
        "0",
        "--min-runs",
        "2",
        "--min-seconds",
        "0",
    ]
    for backend in ("onnxruntime", "tensorrt"):
        code = cli_main.main(
            [
                "run",
                backend,
                str(model),
                str(inputs),
                "--output-dir",
                str(tmp_path / backend),
                *timing,
            ]
        )
        assert code == 0
    assert "saved 3 outputs and 2 timed runs (1 warm-up)" in capsys.readouterr().out
    report = tmp_path / "report.json"
    code = cli_main.main(
        [
            "compare",
            str(tmp_path / "onnxruntime"),
            str(tmp_path / "tensorrt"),
            "--json",
            str(report),
        ]
    )
    assert code == 0
    document = json.loads(report.read_text(encoding="utf-8"))
    assert document["latency"]["reference"]["warmup_excluded"] == 1
    assert document["environment"]["candidate"]["backend"]["backend"] == "tensorrt"


def test_run_command_reports_missing_backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"x")
    inputs = write_inputs(tmp_path / "inputs")
    code = cli_main.main(
        ["run", "onnxruntime", str(model), str(inputs), "--output-dir", str(tmp_path / "out")]
    )
    assert code == 2
    assert "pip install 'vision-inference-regression[onnxruntime]'" in capsys.readouterr().err
