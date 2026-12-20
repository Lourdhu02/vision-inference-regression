import shutil
import subprocess
from collections.abc import Callable, Sequence

GPU_FIELDS = (
    "name",
    "driver_version",
    "memory.total",
    "clocks.sm",
    "clocks.max.sm",
    "clocks.mem",
    "power.limit",
    "persistence_mode",
)

CommandRunner = Callable[[Sequence[str]], str | None]


def run_command(command: Sequence[str]) -> str | None:
    if shutil.which(command[0]) is None:
        return None
    try:
        completed = subprocess.run(
            list(command), capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout


def parse_gpu_query(output: str) -> list[dict[str, str | None]]:
    gpus = []
    for line in output.splitlines():
        if not line.strip():
            continue
        values = [value.strip() for value in line.split(",")]
        if len(values) != len(GPU_FIELDS):
            continue
        gpus.append(
            {
                field: None if value in {"", "[N/A]", "N/A", "[Not Supported]"} else value
                for field, value in zip(GPU_FIELDS, values, strict=True)
            }
        )
    return gpus


def collect_gpus(runner: CommandRunner = run_command) -> list[dict[str, str | None]] | None:
    output = runner(
        [
            "nvidia-smi",
            f"--query-gpu={','.join(GPU_FIELDS)}",
            "--format=csv,noheader,nounits",
        ]
    )
    if output is None:
        return None
    return parse_gpu_query(output)
