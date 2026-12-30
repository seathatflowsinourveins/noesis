# Evals, Metering & Banked-API Fail-Closed Review Contract (`evals/`)

Folder-scoped review contract for Claude Code `/code-review`, `/eval-builder`, and opposite-family reviewers whenever files under `evals/` (spend metering, `PoolLedger`, OTel receipts, advisory contracts, DSPy/GEPA, Inspect AI, Promptfoo, EDGAR catalyst workflows, or formal proofs) are modified. Inherits all root invariants in `REVIEW.md` and enforces the stricter off-hot-path accounting, determinism, and budget-isolation checks below.

## Severity & Merge Policy

- **P0 / P1 (Block Before Merge):** Any invariant guarded only by `assert` (broken under `python -O`), non-offline/non-deterministic unit test, `float`/non-finite/`bool` money or token arithmetic, unreserved paid API call or pricing-boundary under-reservation in `PoolLedger`, split settlement clock between ledger and telemetry, missing/loose `schema_version` or non-strict `bool` `deduplicated` check, raw secret read/emit or Google key-isolation bypass, banned legacy model ID in active defaults/configs, conflation of `claude-opus-5-6` with the Fable-only `<= 50%` weekly cap, or any LLM import entering the trading hot path.
- **P2 (Fix or Explicitly Track):** Narrow edge-case test gaps, receipt attribute cleanup, or non-blocking docstring drift.

## Fail-Closed Review Checklist

### 1. Offline Deterministic Execution Under Both Normal `python` and `python -O`
- Unit and contract tests covering `evals/` MUST run 100% offline with zero live network calls, deterministic injected clocks/seeds, and canonical JSON serialization (`sort_keys=True`, `allow_nan=False`).
- **Zero runtime `assert` statements for invariants, validation, or security gates in production `evals/` code.** All guards MUST raise explicit exceptions (`ValueError`, `TypeError`, `PoolLedgerError`, `PoolLedgerCapExceededError`, `DailyBudgetExceededError`) so behavior is identical under both normal `python` and `python -O` (`__debug__ == False`).
- Verify affected test suites under BOTH `uv run --no-sync pytest` and `uv run --no-sync python -O -m pytest`.

### 2. Strict `Decimal` `PoolLedger` Pre-Call Liability Bounding Across Pricing Boundaries
- All USD costs, token rates, multipliers, budgets, and ledger balances (`evals/decimal_meter.py`, `evals/banked_api_pool_ledger.py`, `evals/advisory_contract.py`) MUST use exact finite `Decimal` arithmetic. Explicitly reject `float`, `NaN`, `Infinity`, negative values, and `bool` (remember `isinstance(True, int)` is `True`).
- Every paid Lane-2 API call MUST reserve its **projected worst-case USD liability** in `PoolLedger` **before** dispatching any provider network request, failing closed (`PoolLedgerCapExceededError` / `DailyBudgetExceededError`) if the reservation would exceed either:
  - The UTC monthly pool cap (`TIER0_BANKED_API_POOL_MONTHLY_CAP_USD`: defaults to `$25.00` via `BANKED_API_POOL_MONTHLY_CAP_USD` when unset for legacy pools, or `$200.00` via `BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD` when explicitly configured on frontier systemd pools, with a non-blocking `80%` soft rotation alert), or
  - The per-job daily runaway-loop breaker (`$20.00/day`).
- **Pricing boundary transitions (`ModelPricing.for_input_tokens` / `long_context_threshold_tokens`):** Pre-call worst-case bounding MUST compute liability at the **higher long-context tier rate** whenever worst-case total input tokens (system + cached + uncached + tool schemas + worst-case expansion) can cross `long_context_threshold_tokens` (e.g., `100_000` / `200_000` tokens), and MUST fail closed if `total_input_tokens > max_input_tokens` or if long-context pricing is unpinned.
- Unsettled reserves count in full against the cap; missing or unparseable provider usage settles at the reserved worst-case (`USAGE_SOURCE_WORST_CASE`).
- Ledger mutations MUST hold POSIX `fcntl.flock` locks across read-verify-append and fail closed on corrupt JSON lines, wrong pool label, orphan/duplicate settles, negative reserves/settles, or month/timestamp mismatches.

### 3. Single Settlement Clock for Ledger + Telemetry
- Settling a `PoolLedger` reservation (`settled_at_utc`) and recording the corresponding OTel / meter receipt (`evals/genai_meter_receipt.py`: `provider_event_at_utc`, `source_generated_at_utc`, `published_at_utc`, `observed_at_utc`) MUST capture **one single timezone-aware UTC settlement timestamp** per completed call and thread that exact instant into both writes.
- Reject split-clock implementations that call `datetime.now(UTC)` separately for ledger settlement and telemetry publication (which causes UTC month-boundary splits where ledger books month `M` while telemetry books month `M+1`, or `observed_at_utc > published_at_utc` rejections).
- Reject naive datetimes and future-dated receipt clocks (`receipt clocks <= write time`; `DEFAULT_RECEIPT_MAX_AGE_SECONDS = 3600`).

### 4. Fail-Closed `schema_version` & Strict `bool` `deduplicated` Checks
- Every serialized artifact, receipt, decision card, commitment, prompt registry, and cache record MUST check exact `schema_version` equality against its pinned constant (e.g., `tier0.genai-otel-meter-receipt.v1`, `tier0.advisory-decision-card.v2`, `tier0.salted-commitment.v1`, `tier0.frozen-champion-prompts.v1`, `tier0.dspy-gepa-compile.v1`) and fail closed on missing, `None`, wrong-type, or unknown versions.
- Every boolean accounting/control field — especially **`deduplicated`** (e.g., `evals/edgar_catalyst_workflow.py` cache-hit deduplication vs fresh billable execution) as well as `is_batch` and `soft_alert_triggered` — MUST enforce **strict `type(value) is bool`** (`_validate_strict_bool`). Reject `0`/`1` ints, `"true"`/`"false"` strings, and `None` so truthy coercion can never skip reservation or misreport billable calls.
- Receipt verification MUST validate canonical `content_sha256` (`allow_nan=False`), strict source/workload/operation allowlists, low-cardinality OTel attributes, and stable `observation_id` deduplication without secret-like prefixes.

### 5. Zero Raw Secret Reads / Emits, Google Key Isolation & Hot-Path Airgap
- Never read, log, print, raise in exception messages, embed in receipts/OTel attributes, or commit raw secrets (`.env*`, `age.txt`, API keys, tokens, `config.json`, secret-like prefixes `sk-`, `sk_`, `pk-`, `rk-`, `ghp_`, `xox`, `akia`, `eyj`, hardcoded home paths, or broker account IDs).
- Lane-2 credentials enter strictly via per-command `fnox exec --profile banked_api --no-defaults -- <cmd>` (zero global shell exports, zero consumer OAuth on OmniRoute, loopback `127.0.0.1` only, `OMNIROUTE_EMERGENCY_FALLBACK=false`, zero `combo/*`).
- Google Gemini banked runs MUST accept **`GEMINI_API_KEY` exclusively** and fail closed if `GOOGLE_API_KEY`, `PALM_API_KEY`, `VERTEX_API_KEY`, or `GOOGLE_GENAI_USE_VERTEXAI` is present (even empty) in the local SDK environment.
- Keep `evals/` 100% off the synchronous trading hot path (`ast-grep` rule `no-llm-on-execution-hot-path`, immutable `src/tier0_sota/risk.py` SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`, `LIVE_EXECUTION_ENABLED="false"`, `paper_only=True`).

### 6. Zero Legacy Model IDs & Fable-Only `<= 50%` Weekly Cap Decoupled from `claude-opus-5-6`
- Reject banned legacy model IDs (`gemini-3*`, retired pre-6.3 GPT/Codex families, `claude-3*`, `claude-4*`, `opus-4*`, `sonnet-4*`, `haiku-4*`) across all active defaults, configs, promptfoo YAMLs, workflows, and new eval code. Exemptions are restricted strictly to historical pricing/label-canonicalization catalogs (`evals/decimal_meter.py`, `src/tier0_sota/live/genai_model_labels.py`), ban-list definitions (`scripts/sota_upstream_convergence_gate.py`), `REVIEW.md` contracts, `docs/adr/`, `tests/`, `policy/testdata/`, and `.test_durations`.
- Use current Dec-2026 frontier models: `claude-opus-5-6` and `claude-sonnet-5-6` for review recipes and pricing/label catalogs alongside `gemini-4-neon`, `gpt-6.3-astra`, `claude-haiku-5-5`, and `claude-fable-5-2`. Active `evals/` / `scripts/` runtime workloads gated by `evals/banked_api_sota/planner.py` (`ALLOWED_FRONTIER_MODELS_BY_PROVIDER`) use `claude-opus-5-6` and `claude-sonnet-5-6`. In `evals/`, keep `claude-opus-5-5` and `claude-sonnet-5-5` only in historical pricing entries and receipts, and in the `evals/dspy_self_reflect.py` OmniRoute allowlist until `src/tier0_sota/catalyst_research.py`, which passes them to that check, moves to 5.6.
- **Fable Weekly Cap Decoupling (Owner Policy):** The **`<= 50%` weekly quota cap applies strictly to Claude Fable (`claude-fable-5-2`)** and is **completely decoupled from `claude-opus-5-6`**. Never couple Opus 5.6 eligibility or accounting to Fable weekly quota exhaustion, and never route `claude-opus-5-6` workloads onto Fable. Keep `fastMode = false` independently per cost/budget hygiene.

## Required Verification Commands

```bash
shasum -a 256 src/tier0_sota/risk.py
uv run --no-sync pytest -q tests/test_banked_api_pool_ledger.py tests/test_prompt_cache_bank.py tests/test_formal_and_evals.py tests/test_sota_upstream_convergence_gate.py
uv run --no-sync python -O -m pytest -q tests/test_banked_api_pool_ledger.py tests/test_prompt_cache_bank.py tests/test_formal_and_evals.py tests/test_sota_upstream_convergence_gate.py
uv run --no-sync python scripts/sota_upstream_convergence_gate.py --report-only --json
uv run --no-sync ruff check evals/ && uv run --no-sync ruff format --check evals/
uv run --no-sync ty check evals/
ast-grep scan --config sgconfig.yml --threads 4 < /dev/null
gitleaks detect --no-git --source . --config .gitleaks.toml --no-banner
```
