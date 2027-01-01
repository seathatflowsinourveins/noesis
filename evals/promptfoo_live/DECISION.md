# Gemini pool and scheduled evaluations

**Decision of 13 December 2026, item 827.** Keep both timers and the matching
Dagster schedules stopped. EDGAR has a one-request Google path. Funded Google
Promptfoo refuses with `GOOGLE_HTTP_STATUS_UNAVAILABLE` before looking up the
key, probing a binary, reserving funds or dispatching a case. Dry runs still
price all 40 cases. Only synthetic tests exercise the case runner.

**Amendment of 31 December 2026.** Dagster no longer defines the Promptfoo
run. Its job and its stopped schedule repeated the timer. Both timers and the
EDGAR schedule stay stopped.

## Why Promptfoo stays blocked

In pinned Promptfoo 0.127.0, every `google:<model>` provider ID (frontier
`google:gemini-4-neon` in `promptfooconfig.live.neon.yaml` and
`google:gemini-4-hydrogen` in `promptfooconfig.live.hydrogen.yaml`, as well as
the retired Dec-13 legacy fixture models) selects `AIStudioChatProvider` and
non-streaming `generateContent`. The
[native provider](https://github.com/promptfoo/promptfoo/blob/1f5cf5df0c3820f6b33b5a4eb7e37939a66c5d37/src/providers/google/ai.studio.ts#L381-L421)
discards the HTTP status returned by its fetch layer. A valid-looking candidate
can hide a billing failure. Neither the row's success flag nor its usage proves
the transport succeeded.

### Wave 36B frontier model migration (PR #429 + post-#429 atomic cutover)

Approved active Google frontier suites are strictly
`promptfooconfig.live.neon.yaml` (`google:gemini-4-neon`, quality-first default)
and `promptfooconfig.live.hydrogen.yaml` (`google:gemini-4-hydrogen`,
`maxOutputTokens: 4096`, `thinkingLevel: LOW`). Runtime status:

- On `main`, `load_paid_google_suite(promptfooconfig.live.hydrogen.yaml, model="gemini-4-hydrogen")`
  fails closed because `evals/decimal_meter.py` does not yet price/bound
  `gemini-4-hydrogen`.
- On open PR `#429`, `evals/decimal_meter.py` prices and bounds
  `gemini-4-hydrogen`, so the suite passes `load_paid_google_suite` **only with
  explicit `--config evals/promptfoo_live/promptfooconfig.live.hydrogen.yaml`**
  because `scripts/run_promptfoo_live.py` (`DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL`)
  does not map `"gemini-4-hydrogen"` yet.
- The retired legacy config `promptfooconfig.live.flash38.yaml` has been removed
  in Wave 44B, `promptfooconfig.live.anthropic.yaml` raised from `512` to `4096`
  (`claude-opus-5-5` adaptive reasoning headroom), and in Wave 45C (post-`#456`)
  BOTH `promptfooconfig.live.yaml` (`google:gemini-4-hydrogen`) and
  `promptfooconfig.live.neon.yaml` (`google:gemini-4-neon`) were upgraded from
  starvation-prone `512` to W42C-proven `maxOutputTokens: 5120` +
  `thinkingBudget: 3072` (`>= 2,048` visible headroom), matching
  `promptfooconfig.live.neon.budget3072.yaml` and `scripts/run_promptfoo_live.py`
  bounded `thinkingBudget` + opt-in explicit-slug `omniroute-direct` support.

The e26737 fixture on WSL with Node 24.23.0, isolated networking and mocked
fetch made one mock POST in each of 12 cases. Eight passed and four failed.
HTTP 402, 403 and 500 with a candidate and HTTP 200 with both a candidate and
an error all appeared successful. A later native release must preserve status
and pass these cases before reconsideration. No alternate adapter or provider
substitution is authorized.

## EDGAR model evidence

Google workflow receipts use `tier0.edgar-catalyst-workflow.v2`. In v1,
`google_response.served_model` held the SDK name, which could come from the
request. Preserve those receipts as written. In v2, `served_model` holds the
observed `modelVersion` or `UNKNOWN` when absent, null, blank or unobserved.
The workflow and the nested schedule report carry `requested_model`,
`sdk_model_name` and `sdk_fallback_used` alongside it.

Pydantic AI 2.79.0 substitutes the requested name for an absent, null or
empty version. It keeps whitespace-only strings, so their fallback flag is
false even though the observed version is unknown. With no raw response hook
the flag is `UNKNOWN`. The existing comparison uses the SDK name. An OK status
alone cannot confirm the served version. Pricing, settlement and activation
rules stay unchanged.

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
