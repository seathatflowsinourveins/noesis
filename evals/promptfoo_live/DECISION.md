# Gemini pool and scheduled evaluations

**Decision of 13 December 2026, item 827.** Keep both timers and the matching
Dagster schedules stopped. EDGAR has a one-request Google path. Funded Google
Promptfoo refuses with `GOOGLE_HTTP_STATUS_UNAVAILABLE` before looking up the
key, probing a binary, reserving funds or dispatching a case. Dry runs still
price all 40 cases. Only synthetic tests exercise the case runner.

## Why Promptfoo stays blocked

In pinned Promptfoo 0.127.0, `google:gemini-3.5-flash-lite` selects
`AIStudioChatProvider` and non-streaming `generateContent`. The
[native provider](https://github.com/promptfoo/promptfoo/blob/1f5cf5df0c3820f6b33b5a4eb7e37939a66c5d37/src/providers/google/ai.studio.ts#L381-L421)
discards the HTTP status returned by its fetch layer. A valid-looking candidate
can hide a billing failure. Neither the row's success flag nor its usage proves
the transport succeeded.

The e26737 fixture on WSL with Node 24.23.0, isolated networking and mocked
fetch made one mock POST in each of 12 cases. Eight passed and four failed.
HTTP 402, 403 and 500 with a candidate and HTTP 200 with both a candidate and
an error all appeared successful. A later native release must preserve status
and pass these cases before reconsideration. No alternate adapter or provider
substitution is authorized.

## Accounting and release

The shared ledger caps the two jobs at USD 25 per UTC calendar month. Other use
of the same key requires a signed adjustment with a reason. The synthetic EDGAR
reference projects USD 0.0037573 against a daily USD 0.50 budget. The suite
projects USD 0.1367453 against USD 1.00. These are reservations at the pinned
[Standard prices](https://aistudio.google.com/docs/pricing) recorded 11 December.
Measured token costs remain estimates until reconciled. Missing usage keeps
the full reservation. A reused workflow does not establish another completion.
Google observations stay out of the incompatible v1 live meter.

Each job requires separate evidence of necessity, funding and authority,
including credit exhaustion, auto-reload and zero card liability. Resolve
cold recovery, signal delivery and receipt currency before activation.
Require independent review and a separately authorized supervised receipt
for each job. Roll back by reverting the change with funding paused and
preserving the ledger and all prior receipts.
