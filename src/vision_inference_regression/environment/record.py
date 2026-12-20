import json
from collections.abc import Mapping
from pathlib import Path

from vision_inference_regression.environment.gpu import CommandRunner, collect_gpus, run_command
from vision_inference_regression.environment.packages import collect_packages
from vision_inference_regression.environment.system import collect_system

ENVIRONMENT_FILE_NAME = "environment.json"


def collect_environment(
    settings: Mapping[str, str] | None = None,
    runner: CommandRunner = run_command,
) -> dict[str, object]:
    return {
        "system": collect_system(),
        "packages": collect_packages(),
        "gpus": collect_gpus(runner),
        "settings": dict(settings or {}),
    }


def write_environment(path: Path, environment: Mapping[str, object]) -> None:
    path.write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")


def read_environment(path: Path) -> dict[str, object]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path} is not valid JSON: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return document


def parse_settings(pairs: list[str]) -> dict[str, str]:
    settings: dict[str, str] = {}
    for pair in pairs:
        key, separator, value = pair.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"setting {pair!r} must look like key=value")
        settings[key.strip()] = value.strip()
    return settings
