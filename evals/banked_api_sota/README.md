# Banked-API SOTA Workloads & Fail-Closed Admission Planner

Declarative catalog (`workloads.json`) and fail-closed admission planner (`planner.py`) for
productive off-hot-path utilization of banked multi-provider API credits (`WSL-A01..A04`,
`WSL-G01..G05` including `$1,393.36` across `G01..G04`, and `WSL-O01..O02`) without mixing
interactive OAuth seats or exceeding the Fable `<= 50%` weekly cap.

## Upstream Workload Categories

1. **Harness & PR Regression Evals (`promptfoo`):**
   Historical PR `/eval-builder` and trading-prompt adversarial regression suites on
   `claude-opus-5-5`, `gpt-6.3-astra`, and `gemini-4-neon` (`scripts/run_promptfoo_live.py`).
2. **Safety & Multi-Turn Trading Agent Evals (`inspect_ai`):**
   Risk-bypass (`risk.py` immutability), Item #111 lookahead-trap, and tool-boundary safety
   benchmarks (`evals/tier0_inspect_eval.py`, `evals/catalyst_research_eval.py`).
3. **Durable Filing & Catalyst Research (`pydantic-ai` + `dbos`):**
   SEC EDGAR and news catalyst structured extraction strictly bounded by `known_at_ns` causal
   cutoffs, `max_recovery_attempts=0`, and `max_retries=0` (`evals/edgar_catalyst_workflow.py`).
4. **Semantic Memory & Trading Knowledge RAG (`gemini-embedding-2` + DuckDB / Qdrant / LanceDB):**
   Causal 3072-dim embedding indexing of historical trade postmortems, ADR evidence, and
   alert-after catalyst transcripts on Google banked credits.
5. **DSPy Prompt & Rubric Calibration (`dspy`):**
   Offline calibration of review rubrics and catalyst classifiers on `gemini-4-hydrogen` and
   `claude-sonnet-5-5` with disk cache disabled (`enable_disk_cache=False`) and Decimal spend
   metering (`evals/dspy_self_reflect.py`).

## Non-Negotiable Fail-Closed Guardrails

- **Direct `api-key` Only (`fnox exec --profile banked_api --no-defaults`):**
  Rejects `interactive-oauth`, `omniroute-direct`, non-`false` `OMNIROUTE_EMERGENCY_FALLBACK`,
  consumer OAuth env overrides, conflicting Google keys (`GOOGLE_API_KEY`, `PALM_API_KEY`,
  `VERTEX_API_KEY`, `GOOGLE_GENAI_USE_VERTEXAI`), and `.env` leakage (`DOTENV_PATH=/dev/null`).
- **Zero Legacy Models:**
  Rejects `gemini-2.*`, `gemini-3.*`, `gemini-4-argon`, `gpt-6.[0-2]*`, `claude-4*`, `opus-4*`,
  `sonnet-4*`, `haiku-4*`, `claude-fable-5-1`, `ada-002`, `text-embedding-3-small`, and
  `combo/*` models fail-closed.
- **Google / Gemini 4 Thinking-Token Output Floors (Fail-Closed, `-O`-Safe):**
  Live `WSL-G01` ablation proved `gemini-4-hydrogen` and `gemini-4-neon` exhaust `1024..1920`
  output tokens in mandatory internal `thoughts_tokens` (returning `candidates_tokens=0` /
  `FinishReason.MAX_TOKENS`) even with `thinkingLevel='LOW'` and `includeThoughts=False`. The
  planner and catalog reject any single-case Google generative workload (`gemini-4-*` or any
  non-allowlisted Google model) with `max_output_tokens < 4096` and any multi-symbol or batch
  synthesis Google generative workload with `max_output_tokens < 8192`, while keeping explicitly
  allowlisted embedding models (`gemini-embedding-2`, `text-embedding-3-large`) strictly at
  `max_output_tokens=0`.
- **Exact Decimal Metering & Pool Ledger Integration:**
  Delegates all pricing, budget caps (`$20.00/day` runaway cap), `$25.00` pool floor checks,
  and monthly `PoolLedger` validation directly to `evals.decimal_meter` and
  `evals.banked_api_pool_ledger`.
- **Fable `<= 50%` Weekly Cap & Paper-Only Safety Lock:**
  Enforces `fable_weekly_utilization_pct <= 50` whenever `claude-fable-5-2` is requested,
  locks `paper_only=True` / `live_execution_enabled=False` / `order_eligible=False`, and
  verifies immutable `src/tier0_sota/risk.py` SHA-256 (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`).

## CLI Usage

```bash
# Deterministic zero-network dry-run cost & utilization projection
uv run --no-sync python -m evals.banked_api_sota.planner --dry-run

# Fail-closed live admission check against an opened PoolLedger & configured $25 floor headroom
fnox exec --profile banked_api --no-defaults -- \
  uv run --no-sync python -m evals.banked_api_sota.planner --admit --workload w27-promptfoo-trading-regression-google
```
