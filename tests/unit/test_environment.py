import getpass
import json
import platform
import socket
from collections.abc import Sequence
from importlib import metadata
from pathlib import Path

import pytest

from vision_inference_regression.environment import (
    collect_environment,
    collect_gpus,
    collect_packages,
    collect_system,
    parse_gpu_query,
    parse_settings,
    read_environment,
    write_environment,
)
from vision_inference_regression.environment.gpu import run_command

SMI_OUTPUT = (
    "NVIDIA GB10, 580.95.05, [N/A], 2405, 3003, [N/A], [Not Supported], Enabled\n\nbroken line\n"
)


def test_system_record_has_no_host_or_user_names() -> None:
    record = collect_system()
    assert record["os"] == platform.system()
    serialised = json.dumps(record)
    assert socket.gethostname() not in serialised
    try:
        user = getpass.getuser()
    except OSError:
        return
    if len(user) > 3:
        assert user not in serialised


def test_packages_use_metadata_without_importing() -> None:
    def lookup(name: str) -> str:
        if name == "numpy":
            return "2.0.0"
        raise metadata.PackageNotFoundError(name)

    versions = collect_packages(["numpy", "tensorrt"], lookup)
    assert versions == {"numpy": "2.0.0", "tensorrt": None}


def test_installed_numpy_version_is_found() -> None:
    assert collect_packages(["numpy"])["numpy"] is not None


def test_parse_gpu_query_maps_fields_and_missing_values() -> None:
    (gpu,) = parse_gpu_query(SMI_OUTPUT)
    assert gpu["name"] == "NVIDIA GB10"
    assert gpu["driver_version"] == "580.95.05"
    assert gpu["memory.total"] is None
    assert gpu["clocks.max.sm"] == "3003"
    assert gpu["power.limit"] is None
    assert gpu["persistence_mode"] == "Enabled"


def test_collect_gpus_with_and_without_nvidia_smi() -> None:
    commands: list[Sequence[str]] = []

    def fake_runner(command: Sequence[str]) -> str | None:
        commands.append(command)
        return SMI_OUTPUT

    gpus = collect_gpus(fake_runner)
    assert gpus is not None
    assert len(gpus) == 1
    assert commands[0][0] == "nvidia-smi"
    assert collect_gpus(lambda command: None) is None


def test_run_command_returns_none_for_missing_program() -> None:
    assert run_command(["a-program-that-does-not-exist-vir"]) is None


def test_environment_round_trip(tmp_path: Path) -> None:
    environment = collect_environment({"precision": "fp32"}, runner=lambda command: None)
    assert environment["gpus"] is None
    assert environment["settings"] == {"precision": "fp32"}
    path = tmp_path / "environment.json"
    write_environment(path, environment)
    assert read_environment(path) == json.loads(json.dumps(environment))


def test_read_environment_errors(tmp_path: Path) -> None:
    path = tmp_path / "environment.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_environment(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        read_environment(path)


def test_parse_settings() -> None:
    assert parse_settings(["precision=fp16", " profile = static=1 "]) == {
        "precision": "fp16",
        "profile": "static=1",
    }
    with pytest.raises(ValueError, match="key=value"):
        parse_settings(["novalue"])
    with pytest.raises(ValueError, match="key=value"):
        parse_settings(["=x"])
