# Wave 37C Compounding `REVIEW.md` Upgrade Patch Package (Zero-Overlap Additive Spec)

> **Purpose:** Consolidates every empirical rule gap proved in Wave 36E (`#69`/`#78`/`#80`) and Wave 37C (`#99`) into exact, copy-paste-ready additive sections for `REVIEW.md`, `evals/REVIEW.md`, and `src/tier0_sota/tv/REVIEW.md` **without** touching those three files directly while Wave 33 (`feat/w33-sota-folder-reviews-and-convergence-gate` @ `5e7c5bff`) is pending merge (preserving `0` file overlap across all open PRs and sibling worktrees).

---

## 1. Additive Rules for Root `REVIEW.md`

### Insert under `### 1. Immutable Risk Kernel & Live-Execution Airgap` (after line 16)
- **P0 — Zero Human-Confirmation Phrase Oracle & Mandatory Recorded Clearance (`629B`, PR `#439`):** Preview endpoints and HTTP `4xx` error `detail` strings MUST NEVER return, echo, or hint `_FINOS_629B_CONFIRM_PHRASE` or `confirm_phrase_required`. Every `dry_run=False` paper-order submit path MUST fail closed (`HTTP 403`) unless a symlink-checked, schema-validated operator clearance manifest (`finos_629b_paper_enablement.json` with all 5 required 64-hex `receipt_sha256` entries) confirms `enabled is True` on each submit. Submit responses MUST return only sanitized fields (`{status, preset_sha256}`), never raw broker receipt dicts.

### Insert under `### 2. SEC Reg SHO Rule 201 SSR (T -> T+1) & Rule 612 Tick Grid` (after line 21)
- **P1 — Guard Publication Evidence Ordering, Exhaustive `UNVERIFIED` Diagnostics & Retry Verdict Retention (PR `#437`):** Preflight/health validators MUST emit normalized UTC publication stamps (`generated.isoformat()`, `flush=True`) *before* calling fail-closed age exits (`unsafe()`), capture the single validated stamp without reopening mutable manifests, pin `GIT_HEAD` to full 40-char `git rev-parse --verify HEAD`, enumerate every `UNVERIFIED` sub-cause distinctly (`not_checked`, absent/invalid timestamp, mismatch, `checked > generated`, stale `checked > max_age`), and retain failed first-pass attempt verdicts across same-systemd-`INVOCATION_ID` `--reconcile` retries instead of clobbering `$MANIFEST_PATH`.
- **P1 — Fail-Closed Unclassified Broker Activities & Incomplete-Notional Fee Drag (PR `#435`):** TCA/profit-factor reconcilers MUST classify every broker activity into explicit `_COSTS` or `_NON_COSTS` sets and raise `ValueError` on unknown/unclassified types (never `continue` silently dropping `PTC`/`PTR`/`DIVFEE`/`INTNRA`/`INTTW`), and MUST return `fee_drag_bps = None` (never fabricate `0.0`) when entry notional is missing or zero.

### Insert under `### 4. Causality, Pre-Wall PIT & ADR-0041 / ADR-0046 Scarcity` (after line 30)
- **P0 — Causal Forecast Clock Monotonicity & Strict Non-Bool Numeric Bounds (PR `#434`):** Every conformal/statistical forecast entry point MUST require explicit `as_of_utc` and reject `as_of_utc > fit_cutoff` or `as_of_utc <= last_label_utc` (zero look-ahead); every numeric hyperparameter range guard (`0 < gamma <= 1`) MUST explicitly reject `bool` (`isinstance(gamma, bool)`).
- **P0 — Single-Clock Monotonicity & Prefix-Eviction Parity (PR `#406`):** Rate-budget writers and headroom readers MUST share one monotonic/pass clock source (never mix wall `datetime.now(UTC)` with pass `now_dt` into prefix-evicted deques) and compute used slots with identical prefix-eviction semantics so entry headroom cannot erode the 10% ADR-0041 exit reserve.
- **P1 — Atomic Primary Publication Before Bounded Advisory Writes (PR `#424`):** Primary movers JSON (`tmp.replace(output_path)`) MUST publish *before* optional Tab-6 advisory Parquet persistence under a strict cooperative deadline; advisory read endpoints MUST mask unverified/stale prices, sort nulls last, and emit explicit status rows when empty.
- **P0 — Unconditional `disarm_reasons` Precedence, Same-NY-Session `H130`, & Resting Entry TTL (PR `#425`):** Every admission `elif` branch MUST block on non-empty `disarm_reasons` regardless of `total_score >= 65`; `H130` opposite-side close exemptions MUST bind to today's NY session unless superseded by a newer same-side close; exhausting `max_repegs` MUST NOT retire resting-order TTL supervision.

### Insert under `### 5. Zero Self-Invention, 0 Custom Repo Hooks & Declarative Cross-CLI Parity` (after line 36)
- **P1 — Offline Unit-Test Host & Socket Airgap (PR `#438`):** Unit tests in `tests/` MUST inject mocked `http_transport` callables (zero live `127.0.0.1` loopback HTTP/TCP probes and zero conditional `if endpoint_reachable(...)` silent no-op skips) and install an autouse scratch-`HOME` + `sys.addaudithook` host guard blocking real `~/.gemini`, `~/.claude`, `~/.codex`, `~/.orca`, subprocesses, and sockets.

### Insert under `### 6. Supply-Chain, 3-Family GitHub Actions CI & Zero-Secret Hygiene` (after line 41)
- **P0 — Canonical IPv4 SSRF Validation & Isolated Python Trust (PR `#410`):** Validate remote `OMNIROUTE_BASE_URL` hosts via `socket.inet_aton` (blocking BSD shorthand `127.1`, hex/octal/integer IPv4, userinfo, and whitespace), reject leading-`-` model overrides (`^[A-Za-z0-9][A-Za-z0-9._:/-]*$`), and execute inline CI Python exclusively with `python3 -I` after fail-closed `.env`/symlink checks.

---

## 2. Additive Rules for `evals/REVIEW.md`

### Insert under `### 2. Strict Decimal PoolLedger Pre-Call Liability Bounding Across Pricing Boundaries` (after line 24)
- **P0 — Ban Ad-Hoc Headroom Heuristics & Unify Frontier Pricing SSOT:** Every live eval runner MUST enforce exact `Decimal` worst-case pre-call reservation (`bounded_input_tokens * in_rate + max_output_tokens * out_rate`) before every call (`WorstCaseDecimalBudgetGuard` / `evals/decimal_meter.py`) so cumulative spend mathematically cannot overshoot the budget cap (empirically validated by Wave 36E's `+$0.0168` overshoot when `gemini-4-neon` emitted `2,927` hidden thoughts). Register `gpt-6.3-astra` (`$5.00/$30.00`) alongside `gemini-4-hydrogen` (`$1.50/$7.50`, added in PR `#429`) in `evals/decimal_meter.py` to eliminate split pricing tables.

### Insert under `### 6. Zero Legacy Model IDs & Fable-Only <= 50% Weekly Cap Decoupled from claude-opus-5-5` (after line 45)
- **P1 — Thinking-Model Output Floors (`>= 4096`, `gemini-4-neon MEDIUM >= 8192` + `thinking_budget` Cap, `HIGH >= 16384`) & Standalone PR-Reviewer Effort Floor:** Enforce `max_output_tokens >= 4096` for `openai/gpt-6.3-astra` (`high`) and `anthropic/claude-opus-5-5` (`adaptive` — proven live in Wave 36E where `1536` truncated JSON mid-string; `openai/gpt-6.3-astra` achieved `4/4` `100%` Recall / `0%` FPR across opaque `case-01..case-04` at `$0.021/PR`, and `anthropic/claude-opus-5-5` achieved `2/2` `100%` Recall / `0%` FPR on `case-01..case-02` with `0%` Fable). For `gemini-4-neon`, enforce **`max_output_tokens >= 8192` for `thinking_level=MEDIUM`** (`2/2` on `case-01..case-02` in W40A) AND **`max_output_tokens >= 16384` for `thinking_level=HIGH`/`xhigh`** (after W38B `4096` and W39C `8192` both starved `100%` on `case-01`). **Wave 41C Empirical Starvation Warning:** Expanding to `n=4` (`case-03`, PR `#423` multi-branch session/schedule diff, `in=2,629`) proved even `gemini-4-neon MEDIUM 8192` can still starve `100%` (`vis=0 / th=8,192 / MAX_TOKENS`, `$0.130767`, `50.56s`); standalone `gemini-4-neon` PR-review callers MUST therefore pair `MEDIUM` with an explicit `thinking_budget` cap (reserving `>= 2,048` visible tokens) or `max_output_tokens >= 16384`, keeping `openai/gpt-6.3-astra` (`high/4096`) + `anthropic/claude-opus-5-5` (`adaptive/4096`) as the zero-starvation primary reviewers. Ban `gemini-4-hydrogen` at `thinking_level=LOW` from standalone adversarial PR-review gates (`0/8` empirical recall in Wave 36E); require high/adaptive/medium effort plus separate non-compensable `Bug Recall` and `FPR` gates.
- **P1 — `/eval-builder` Opaque Case-ID, Syntax-Valid Unified-Diff Hygiene & Mechanism-First Grader Coupling:** Enforce strictly opaque case IDs (`^(?:case|udiff|eval)-\d{2,4}$` with zero verdict/label tokens such as `bug`, `clean`, `control`, `defect`, `hardening` in `case_id` or Line-1 headers — closing Wave 38B's P0-1 leak), identical neutral diff headers across bug and clean controls, syntax-valid (`ast.parse` / `bash -n`) post-diff blocks (zero unmarked elision splices), and mechanism-first grading (`mechanism_hit=False -> score=0.0`).

---

## 3. Additive Rules for `src/tier0_sota/tv/REVIEW.md`

### Insert under `### 2. Strictly Causal request.security() & Non-Repainting Invariants` (after line 26)
- **P1 — Fail-Closed Overnight Mechanism & Naive-Timestamp Rejection (PR `#426`):** `_execution_mechanism_details` and TV ticket formatters MUST validate `venue_profile` and reject `ts_utc is None`, naive `tzinfo is None`, `CLOSED`, and `03:50-04:00 ET` pause windows with explicit non-executable `CLOSED`/`UNKNOWN` metadata — never falling through into an executable `20:00-21:00 BOATS-ONLY` `else` branch.

### Insert under `### 5. Semi-Auto Staging, Advisory Boundary & Paper-Only Airgap` (after line 46)
- **P0 — 629B TV-Preset Staging to OpenBB Submit Airgap (PR `#439`):** Every TV preset staged for OpenBB 629B paper execution MUST bind `preset_sha256` and `risk_kernel_sha256` under lock, never reflect human confirmation phrases in preview or HTTP `4xx` responses, enforce `_629b_paper_submit_enabled()` on `dry_run=False`, and emit sanitized `{status, preset_sha256}` receipts only.
