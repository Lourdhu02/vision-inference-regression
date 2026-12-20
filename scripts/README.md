# Scripts

Helpers that are not part of the installed command. Each needs the package installed in the same environment, for example with `uv sync`.

| Script | Inputs | Output | Checked with |
| --- | --- | --- | --- |
| [compare-detections.py](compare-detections.py) | Two sets of D-FINE outputs passed in by `polygraphy run` | One pass or fail value per image, warnings for each failure, and an optional JSON Lines log | Synthetic outputs in the unit tests only; not yet run inside Polygraphy |

## compare-detections.py

The detection comparison as a Polygraphy compare-function script, as [ADR 0004](../docs/adr/0004-reuse-polygraphy-before-building.md) proposes. Polygraphy passes the outputs of two runners; the script decodes both with the D-FINE decoder and applies the default tolerances from the package.

```sh
polygraphy run model.onnx --onnxrt --trt \
    --compare-func-script scripts/compare-detections.py
```

- The first runner on the command line is the reference.
- Set `VIR_DETECTIONS_LOG` to a file path to append one JSON line per image with counts and reasons.
- To change the decoder or tolerances, copy the script and change the arguments to `DetectionCompareFunc`.
- Polygraphy re-imports the script for every comparison, so the script holds no state between calls.

## Naming rules

- Lowercase with hyphens, verb first: `compare-detections`, `export-dfine-onnx`.
- The table above states each script's inputs, outputs and the versions it was checked with.
