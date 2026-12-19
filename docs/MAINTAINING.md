# Maintaining

How the maintainer handles issues, pull requests and discovery submissions.

## Labels

Labels are defined in [.github/labels.yml](../.github/labels.yml). That file is the source of truth; change it in a pull request, then apply the change on GitHub.

| Group | Labels | Use |
| --- | --- | --- |
| Type | `type/bug`, `type/feature`, `type/docs`, `type/chore` | What kind of change |
| Status | `status/needs-triage`, `status/needs-info`, `status/accepted`, `status/blocked` | Where it stands |
| Area | `area/discovery`, `area/backends`, `area/fixtures`, `area/metrics`, `area/spec` | Which part of the project |
| Community | `good first issue`, `help wanted` | Open for outside help |
| Closing | `duplicate`, `wontfix` | Why it was closed |

Every open issue has exactly one status label.

## Triage

1. New issues arrive with `status/needs-triage` from the issue forms.
2. Check the issue is in scope for the current phase. If not, explain why and close with `wontfix`.
3. Check for duplicates. Link the original and close with `duplicate`.
4. If details are missing, ask a specific question and set `status/needs-info`. Close after 30 days without a reply, with a note that it can be reopened.
5. Otherwise add the area label and set `status/accepted`, or `status/blocked` with the blocker linked.

## Response targets

These are aims, not guarantees.

| Item | Target |
| --- | --- |
| First response to a new issue or discussion | 7 days |
| First review of a pull request | 7 days |
| Acknowledgement of a private security or conduct report | 7 days |

If the maintainer will be away for longer, a note goes in the README.

## Reviewing discovery submissions

### Regression case

1. Check the fixture rules in [regression-cases.md](discovery/regression-cases.md#fixture-rules) and [SECURITY.md](../SECURITY.md#fixtures-and-model-files). Ask for changes before downloading anything that breaks them.
2. Do not load pickled model files from submissions.
3. Try to reproduce on the stated versions and hardware. Record the result and date.
4. Assign an `RC-` ID, add the case to the index and mark it `observed`, `reported` or `not verified`.
5. Credit the submitter in [CONTRIBUTORS.md](../CONTRIBUTORS.md) if they agree.

### Backend suggestion

1. Add the backend to [backend-candidates.md](discovery/backend-candidates.md) as `to evaluate` if it is not listed.
2. Fill in cells only from direct checks. Record the submitter's claims as `reported`.

### Prior art

1. Read the tool's own documentation or code at a recorded version.
2. Add a row to [prior-art.md](discovery/prior-art.md) with the date checked and a specific statement of what it misses.

### Interview offer

Reply in the discussion, agree a time privately and follow the consent rules in [user-interviews.md](discovery/user-interviews.md).

## Decisions

When a submission closes an open question, write or update an ADR in [adr/](adr/README.md) and link it from the discovery document.
