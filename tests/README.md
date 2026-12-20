# Tests

| Path | What |
| --- | --- |
| `unit/` | Fast tests of one module each |
| `integration/` | End-to-end runs of `vir compare` on generated outputs with deliberate regressions |
| [synthetic.py](synthetic.py) | Generators for detection scenes, D-FINE outputs in both layouts, `.npz` files and Polygraphy results files |

Run them with `uv run pytest`. See [DEVELOPMENT.md](../docs/DEVELOPMENT.md).

## Rules

- Test files start with `test_` and mirror the module they test.
- Tests never download models or data and never need a GPU. Outputs, boxes and latency samples are generated with NumPy at run time, in pytest's temporary folders.
- ONNX Runtime, TensorRT and Polygraphy are not installed in the test environment. Tests replace them with stand-in modules, or mark them as missing.
- Each tolerance and each exit code has at least one test at its boundary.
- Tests on real models, images and GPUs are not written yet. They wait for an accepted regression case in [cases/](../cases/README.md).
