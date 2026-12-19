# Launch and community

Checked on 18 December 2026. Marks are explained in [README.md](README.md#evidence-marks).

## When to launch

Not yet. The release gate in [PLAN.md](../../PLAN.md#first-release-gate) still applies. Before any announcement, the project needs one reproduced case and an outcome from [ADR 0004](../adr/0004-reuse-polygraphy-before-building.md). `[I]`

The first public post should be a reproducible write-up of a case, not a tool announcement. Deployment forums are built around reproducible reports. `[I]`

## Where deployment engineers gather

| Place | Who is there | Rules that matter | Evidence |
| --- | --- | --- | --- |
| NVIDIA Developer Forums, TensorRT category | TensorRT users and NVIDIA staff | Site-wide guidelines; a topic titled "Best practices for reporting an issue or bug relating to TensorRT" is listed. Its content was not read. | `[V]` <https://forums.developer.nvidia.com/c/ai-data-science/deep-learning/tensorrt/92> |
| NVIDIA/TensorRT GitHub issues | Reporters of PC-01, PC-03, PC-04, PC-10 | Issue template asks for versions, model link and a Polygraphy comparison with ONNX Runtime | `[V]` issue bodies, for example <https://github.com/NVIDIA/TensorRT/issues/3413> |
| ONNX Runtime GitHub Discussions | ONNX Runtime users | Categories include Show and Tell, Ideas, and Q&A split by area (EP, Performance, Mobile) | `[V]` <https://github.com/microsoft/onnxruntime/discussions> |
| PyTorch Forums | PyTorch users, including export questions | No spam, no cross-posting the same thing, post in the right category | `[V]` <https://discuss.pytorch.org/faq> |
| Ultralytics forum, Discord and r/ultralytics | YOLO users exporting to many formats | Rules not read | `[V]` links in <https://github.com/ultralytics/ultralytics> README |
| D-FINE and D-FINE-seg repositories | DETR-family users; D-FINE-seg's author worked around PC-01 | Rules not read | `[V]` <https://github.com/Peterande/D-FINE> (3445 stars, Apache-2.0), <https://github.com/ArgoHA/D-FINE-seg> (248 stars, Apache-2.0) |
| OpenVINO GitHub issues and Intel community forum | OpenVINO users | Rules not read | `[S]` Intel community threads in search results |
| r/computervision | General computer vision practitioners | Rules could not be read: reddit.com blocked fetching | `not verified` |

## How to approach them

- Ask about a case they already posted, in the same thread, and only after reproducing it. `[I]`
- Do not cross-post. PyTorch Forums forbids it `[V]`; assume the same elsewhere until rules are read. `[I]`
- Offer a finding (a reproduced case, a smaller repro) before asking for an interview. `[I]`
- Follow the consent rules in [user-interviews.md](../discovery/user-interviews.md).

## Name check

`https://pypi.org/project/<name>/` returns a bot-check page with HTTP 200 for any name, so it cannot show "not found". The PyPI JSON API at `https://pypi.org/pypi/<name>/json` was used instead; it returned 404 for a made-up control name and 200 for `requests`. `[V]` GitHub counts are repositories with the name in their name.

| Name | PyPI | GitHub repositories | Note |
| --- | --- | --- | --- |
| `vision-inference-regression` | Not registered (404) | 0 | Matches the repository name |
| `cvparity` | Not registered (404) | 0 | Short, says what it checks |
| `vision-parity` | Not registered (404) | 0 | |
| `backend-parity` | Not registered (404) | 6, all unrelated with 0 stars | Generic |
| `vireg` | Not registered (404) | 28, small and unrelated | Crowded |
| `visreg` | Not registered (404) | Not checked | Other package registries not checked |
| `xbackend` | Registered (200) | Not checked | Taken |

Proposal: keep `vision-inference-regression` as the distribution name and `vision_inference_regression` as the import name. Consider `cvparity` as a short command name. Nothing has been registered; registering a name is a maintainer decision for the spec. `[I]`
