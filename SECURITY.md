# Security policy

There is no released software yet. Supported versions and a response policy will be published with the first release.

## Private reporting

Report vulnerabilities privately to [b.lourdhuraju1234@gmail.com](mailto:b.lourdhuraju1234@gmail.com). Once private vulnerability reporting is enabled on GitHub, you may also use [the private reporting form](https://github.com/Lourdhu02/vision-inference-regression/security/advisories/new). Do not put exploit details, credentials or private datasets in a public issue.

The maintainer will acknowledge a private report, investigate its impact, and coordinate a fix and disclosure. No response time is guaranteed before a support policy is published. Private vulnerability reporting must be enabled and tested before the first release.

## Fixtures and model files

Regression cases depend on shared models and images. These rules apply to every fixture linked from an issue, a discussion or this repository.

- Never commit or attach untrusted pickled model files, such as PyTorch `.pt`, `.pth` or `.pkl` checkpoints from an unknown source. Loading a pickle can run arbitrary code.
- Prefer formats that do not run code on load, such as ONNX or safetensors, and give a checksum (SHA-256) for every model file.
- Only use fixtures whose licence allows redistribution, and state the licence.
- Do not share images that contain personal data, such as faces or number plates, unless the subject has consented and the licence allows it.
- Never include credentials, private datasets, employer material or model weights you have no right to share.

If you find a fixture linked from this project that breaks these rules, report it privately using the address above.

## Scope

Reports should concern this repository, its documents, its GitHub configuration, linked fixtures or, later, its release artefacts. For a vulnerability in a backend or another dependency, contact that project's security team as well.
