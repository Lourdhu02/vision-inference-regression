# User interviews

Status: no interviews held (checked 18 December 2026). The aim is to learn how people check backend changes today, not to sell the idea.

Where to find people: the participants in the public cases in [regression-cases.md](regression-cases.md), and the communities in [launch-and-community.md](../research/launch-and-community.md). Ask in the place they already posted, follow that community's rules, and ask about the case they reported. Add a question on whether they tried Polygraphy and what it did not tell them.

## Consent and anonymity

- Ask for consent before the conversation and again before anything is written here.
- Record no names, employers, emails or project names unless the person agrees in writing.
- Use an anonymous ID (`U-001`, `U-002`) and a generalised role, such as "ML engineer, small team".
- Do not record confidential details, internal metrics or employer material, even if offered.
- Paraphrase. Quote only with permission.
- Delete a person's notes on request.

## Interview guide

Ask about past events, not opinions about a future tool.

1. What vision models do you deploy, and on which backends and hardware?
2. Tell me about the last time you moved a model to a new backend or upgraded one. What happened?
3. How did you check that outputs were still correct? What about latency and memory?
4. Have you seen outputs or performance change after a backend change? How did you find out?
5. How long did it take to find and fix? What did it cost?
6. What do you use today for this check, if anything? What is missing from it?
7. How do you decide whether a difference in outputs is acceptable?
8. Who else on your team cares about this?
9. Could you share a case with a public model and data? Can I follow up?

## Notes

| ID | Date | Role | Backends and hardware | Has the problem? | Current approach | Key points (paraphrased) | Evidence mark |
| --- | --- | --- | --- | --- | --- | --- | --- |
| | | | | | | | |

"Has the problem?" is one of: `yes, recent`, `yes, past`, `no`, `unsure`.

## Patterns

Write patterns only after at least three interviews, and link the rows that support each one.
