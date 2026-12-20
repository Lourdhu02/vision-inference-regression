from enum import IntEnum

SCHEMA_VERSION = "0.1.0"
TOOL_NAME = "vision-inference-regression"


class ExitCode(IntEnum):
    PASSED = 0
    FAILED = 1
    ERROR = 2
