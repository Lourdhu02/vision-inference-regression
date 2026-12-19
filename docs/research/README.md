# Research

Desk research for the discovery phase, checked on 18 December 2026. It fills the discovery templates in [docs/discovery/](../discovery/README.md) with sources. Nothing here was reproduced on hardware: no model was run and no case was confirmed by the maintainer.

## Index

| Document | What it holds |
| --- | --- |
| [claims-check.md](claims-check.md) | Every factual claim in the project documents, marked confirmed, corrected or could not verify |
| [causes-of-differences.md](causes-of-differences.md) | Known causes of output and latency differences between backends, with issue links |
| [launch-and-community.md](launch-and-community.md) | Where deployment engineers gather, their rules, and the package name check |
| [../discovery/prior-art.md](../discovery/prior-art.md) | Survey of existing tools and the gap conclusion |
| [../discovery/regression-cases.md](../discovery/regression-cases.md) | Ten public regression cases from issues and forums |
| [../discovery/backend-candidates.md](../discovery/backend-candidates.md) | Backend versions, run paths and the proposed first pair |
| [../discovery/metrics-and-tolerances.md](../discovery/metrics-and-tolerances.md) | How others match outputs, set tolerances and time inference |
| [../discovery/problem-statement.md](../discovery/problem-statement.md) | Who the evidence says has the problem |

## Method

1. Read the local Polygraphy source, version 0.53.9, in the sibling clone `TensorRT/tools/Polygraphy` (read-only). Upstream: <https://github.com/NVIDIA/TensorRT/tree/main/tools/Polygraphy>.
2. Read each tool's own documentation page or source file. Where a page could not be fetched, the finding is marked `[S]`.
3. Took star counts, licences, last push dates and latest releases from the GitHub REST API on 18 December 2026.
4. Found regression cases with web and GitHub issue searches, then read each issue body and its comments through the GitHub API.
5. Checked package names against the PyPI JSON API and GitHub repository search.

Search terms and dates are in the search log in [prior-art.md](../discovery/prior-art.md#search-log).

## Evidence marks

Research documents mark the source of each factual claim.

| Mark | Meaning |
| --- | --- |
| `[V]` | The page, issue or file was opened and read. A URL or local path follows. |
| `[S]` | Seen only in a search result summary. The page itself was not read. |
| `[W]` | Weak source: a forum post, blog or mirror of unknown version. |
| `[I]` | Inference by the research, not stated by any source. |

These marks describe the source. The discovery marks in [docs/discovery/README.md](../discovery/README.md#how-evidence-is-marked) describe the status. A GitHub issue read in full is `[V]` as a source but stays `reported` as a case, because the maintainer has not reproduced it.

## Limits

- No backend was installed or run. Every case is `reported`, none is `observed`.
- No interviews were held. Statements about what users want are `[I]` or `hypothesis`.
- Star counts change daily and are a rough signal of reach, not of quality.
- The ONNX Runtime repository showed 216 stars on 18 December 2026, both on the page and in the API. That is far below what its use suggests. The cause was not checked.
