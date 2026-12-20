# Tests

| Folder | What |
| --- | --- |
| `unit/` | Fast tests of one module, no backend installed |
| [integration/](integration/README.md) | End-to-end runs of the command line on generated outputs |
| [fixtures/](fixtures/README.md) | Small synthetic test data |

Run them with `uv run pytest`. See [DEVELOPMENT.md](../docs/DEVELOPMENT.md).

## Rules

- Test files start with `test_` and mirror the module they test.
- Tests never download models or data and never need a GPU. Outputs, boxes and latency samples are generated with NumPy at run time.
- ONNX Runtime, TensorRT and Polygraphy are not installed in the test environment. Tests replace them with stand-in modules.
