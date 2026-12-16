# Code Review Contract (`seathatflowsinourveins/noesis`)

Canonical fail-closed review contract for `seathatflowsinourveins/noesis`. Every finding must cite an exact file path, line range, and reproducible verification command or counterexample. Presence of this file does not by itself prove runtime application, independent approval, or GitHub submission.

## Review State Separation & Hosted Base-Branch Semantics

Never conflate the following four distinct review states; each requires its own explicit evidence:

1. **(a) Guide Presence:** `REVIEW.md` exists on `main` (the repository default/base branch). File presence alone is zero evidence that any PR was reviewed under it.
2. **(b) Proven Per-Runtime Application:** Concrete evidence (run transcript, log, or verified runtime config) that the reviewing runtime actually loaded `REVIEW.md`. Hosted Claude Code (`/code-review`) reads `REVIEW.md` exclusively from the eligible **base/default branch**, never from incoming PR edits to `REVIEW.md` itself (so a PR adding or modifying `REVIEW.md` is reviewed against the prior base-branch copy). CI Gemini jobs explicitly include `"REVIEW.md"` in `context.fileName`, whereas local `.gemini/settings.json` loads `["AGENTS.md", "GEMINI.md"]`; local Codex (`codex review` / `codex exec`), Claude Code, and Gemini CLI reviews must explicitly read and cite `REVIEW.md` when applying it.
3. **(c) Independent Final-Commit Verdict:** An explicit opposite-family or independent review verdict naming the **exact final head SHA**. Never equate passing CI, GitHub branch/environment settings, or a connector/router summary with independent approval.
4. **(d) GitHub Submission:** A recorded GitHub review or comment ID on the PR, or an explicit `"not submitted"` / external-seal disposition — never conflated with verification or merge.

## Severity & Merge Policy

- **P0 / P1 (Block Before Merge):** Any violation of the fail-closed invariants below, mutation of `src/tier0_sota/risk.py`, live-execution or forbidden-port regression, SSR / Rule 612 / IBKR routing defect, causality/PIT leak, unsealed manifest/ADR drift, custom hook introduction, supply-chain regression, or secret exposure.
- **P2 (Fix or Explicitly Track):** Narrow edge-case precision gaps, missing negative-control tests, or stale non-blocking documentation references.
- **Repository Merge Policy vs. GitHub Ruleset:** Repository policy requires merging via **`--squash --delete-branch`** only after an independent final-commit verdict on the exact head SHA; never bypass `prek` (`--no-verify`), branch rulesets (`--admin`), or unresolved review threads. Keep this stricter policy distinct from `.github/rulesets/protect-main.json` (which permits `merge`, `squash`, and `rebase` and sets `required_approving_review_count: 0`, `dismiss_stale_reviews_on_push: false`, and `require_last_push_approval: false` — so passing ruleset checks never substitutes for independent final-commit approval).

## Fail-Closed Review Invariants

### 1. Immutable Risk Kernel & Live-Execution Airgap
- `src/tier0_sota/risk.py` MUST remain byte-immutable at SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` (`just z3` -> `Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1`).
- Keep `LIVE_EXECUTION_ENABLED="false"` as the immutable fail-closed default (`ARCHITECTURE_MANIFEST.json`, runtime launchers, and scripts).
- Forbidden live broker ports (`4001`, `7496`, `8798`, `8796`) MUST have **`0` listeners**, and `MAC_BROKER_PORTS=0` holds on Apple Silicon macOS.

### 2. SEC Reg SHO Rule 201 SSR (`T -> T+1`) & Rule 612 Tick Grid
- `src/tier0_sota/live/scanner.py` tracks RTH-only `-10.0%` triggers vs `prior_close` using exact `Decimal` comparison (`_ssr_drop_breached`, gated by `bar_sess_match` during `RTH` so `09:29` pre-market bars never false-trigger at `09:30 ET`), preserves same-day RTH triggers through `AFTER_HOURS`, computes XNYS `T -> T+1` carry-over matching `sim_modules.RegShoRule201SsrModule` (non-session dates advance once via `date_to_session(..., direction="next")`), and persists `ssr_rule201_state.json` via `fcntl.flock` locked read-merge-write while raising `SsrStateCorruptError` on corrupt JSON, duplicate/case-duplicate/blank keys, or trailing date garbage (`^\d{4}-\d{2}-\d{2}$`).
- `src/tier0_sota/live/paper_farm.py` and `src/tier0_sota/live/execution.py` enforce fail-closed pre-trade short-entry SSR gating across pre-routing manifest/ledger merge (`live_whole_market_movers_manifest.json`), inverse ETF fallback routing, direct submissions, passive short repegs (checking shared `evidence_dir` + post-fetch `datetime` NBBO freshness `0 <= age_s <= 5`), house-money pyramid add-ons, pending reverses, and TV presets — while **NEVER** blocking longs, protective exits, or long-closing orders.
- `evaluate_pretrade_ssr_short_entry` enforces Reg-NMS Rule 612 price-dependent ticks (`$0.0001` below `$1.00`, `$0.01` at/above `$1.00`, rejecting off-grid sub-penny prices `>= $1.00` and ignoring untrusted row-dict `ssr_uptick_exempt`). Explicit `"ssr_active_symbols": null`, non-mapping manifests, malformed expiry strings, and corrupt ledgers MUST fail closed (`True`), never truncate via `[:10]`.

### 3. IBKR Post-Dec-6 `SMART` Overnight Routing & Synthetic Stop Rollover
- `src/tier0_sota/live/ibkr_submitter.py` routes post-Dec-6 `OVERNIGHT` (`21:00–03:50 ET`) entries and synthetic protective exits to `venue="SMART"` with `outsideRth=True` (`omit_outside_rth=False`, `include_overnight=False`) and fails closed on deprecated `include_overnight_smart=True` (`IBKR_INCLUDE_OVERNIGHT_DEPRECATED_POST_DEC6`).
- `EARLY` (`Sun 18:00–21:00 ET`, `Mon–Thu 20:00–21:00 ET`) routes to `venue="EARLY"` with `omit_outside_rth=True`.
- `trigger_synthetic_protective_exit` resolves `_classify_active_ibkr_session_at_et(ref_now)` when `session is None` so stops armed in `EARLY` roll seamlessly into `OVERNIGHT` (`SMART` + `outsideRth=True`), while `_is_synthetic_exit_route_verified_locked` fails closed during the `03:50–04:00 ET` transition pause.

### 4. Causality, Pre-Wall PIT & `ADR-0041` / `ADR-0046` Scarcity
- Preserve **`Sim == Paper == Live`** parity, strict FIT calibration cutoff **`<= 2026-10-01`** (`FIT_END_ISO = "2026-10-01"`, `STRICT_FIT_CUTOFF_ISO = "2026-10-01"`), sealed holdout **`2026-10-02..2026-10-15`**, and causal wall **`2026-10-15`** (`WALL_TRADE_DATE`); reject any look-ahead bias or holdout/post-wall leakage into FIT calibration.
- Respect `ADR-0041` (`1,000 RPM` configured Alpaca rate-budget capacity, protective exit-reserve priority, and zero uncovered shares across stop replacements and pyramids) alongside `ADR-0046` / `ADR-0048` (`LIVE_ORDER_LIMIT_OF_RECORD = 200` `CONSERVATIVE_200` live clamp).

### 5. Zero Self-Invention, `0` Custom Repo Hooks, TradingView Display-Only Boundary & Cross-CLI MCP Parity
- Pass all **`30/30` `ast-grep`** structural rules (`sgconfig.yml`, `rules/zero_self_invention.yml`, `AST_GREP_RC=0`).
- Maintain **`0` custom repository runtime hooks** (`zero_self_invented_hooks=true`): no `"hooks"` key in `.claude/settings.json` or `.gemini/settings.json`, no `.codex/hooks.json`, no `.omp/hooks*`, and `[features].hooks` omitted in `.codex/config.toml` so upstream default preserves user-scope Orca status hooks.
- **TradingView Display-Only Boundary:** TradingView is strictly a display and alert surface — order-ineligible and outside autonomous trading routing. Semi-auto staging is isolated exclusively to `stage_semi_auto_order_preset` (`qty=1`, `semi_auto_confirmed=False`) on explicit opt-in profiles only.
- Maintain **`6/6` stdio MCP `(command, args, env)` parity** across `.mcp.json`, `.claude/settings.json`, `.codex/config.toml`, `.gemini/settings.json`, `opencode.json`, and `.pi/mcp.json` — launching `scripts/nautilus_mcp_server.py --read-only` across all six root configs plus all four bound lane profiles (`.claude/mcp-lanes/sim.mcp.json`, `paper.mcp.json`, `.claude/mcp-lanes/tv.mcp.json`, `gate.mcp.json`, retaining all 11 read tools while omitting `stage_semi_auto_order_preset` server-side), backed by **`16/16` blocked write/off-node MCP tools** (`4` on `codebase-memory`, `11` on `xerj`, and the registry-verified non-read-only `stage_semi_auto_order_preset` on `nautilus-engine`) across `.codex/config.toml` (`disabled_tools`, preserving user selection without forcing `approvals_reviewer` or treating default-true `guardian_approval` as a tool deny) and `.gemini/settings.json` (`excludeTools`), plus narrowly scoped native denies in `.claude/settings.json` (`permissions.deny`) and `opencode.json` (`permissions`).
- Keep `.claude/skills/` verbatim SHA-locked in `UPSTREAM_SKILLS_LOCK.json` (`0` execute bits, no root `.claude/skills/__init__.py`, defense-in-depth quarantine in `.claude/settings.json` + `ast-grep` + `scripts/sync_manifest.py`).

### 6. Supply-Chain, 3-Family GitHub Actions CI & Zero-Secret Hygiene
- **`0` unpinned GitHub Actions:** Every external workflow `uses:` MUST be pinned to a full 40-char commit SHA with version comment, `step-security/harden-runner`, and least-privilege `permissions: {}` at workflow root.
- `.github/workflows/multi-model-sota.yml` maintains all **3 frontier CI families** (`claude-omniroute-or-anthropic-banked`, `codex-omniroute-or-openai`, `gemini-omniroute` under `sota-automation` with zero `GEMINI_API_KEY`, plus explicit-only `gemini-google-banked` scoped to `environment: sota-evals` — recognizing an environment label in YAML does not by itself prove GitHub-side protection — using SHA-pinned `google-github-actions/run-gemini-cli` and pinned CLI `0.72.0` with read-only `tools.core`/`tools.exclude` lockdown, `REVIEW.md` in `context.fileName`, post-checkout `.env`/`.gemini/.env`/`gemini-artifacts` guard independent of `ignoreLocalEnv`, and post-run `verify-output` binding the fresh regular `gemini-artifacts/stdout.log` JSON `.response` to `outputs.summary` and a required receipt while keeping this step's own summary metadata-only; note upstream `run-gemini-cli@f77273f4` L370-403 writes its own action job summary), enforcing strict `https://`-only ASCII global-IP `OMNIROUTE_BASE_URL` validation across all three families, failing closed on unavailable explicit provider requests while preserving optional `all-available` skips, and never interpolating `${{ inputs.* }}` directly into shell `run:` scripts.
- Must pass `actionlint` (`RC=0`), `zizmor --strict-collection --offline --persona=pedantic .` (`0` findings), `gitleaks` (`0` leaks), and never read, print, or commit raw secrets (`.env*`, `age.txt`, tokens, `config.json`).

### 7. Owner Rule #4 Dual-Workhorse Routing, Fable-Only `<= 50%` Weekly Cap & Lane-2 `claude --bare`
- Primary dual workhorses: **`Gemini 4 Neon`** (`agy 1.5.30`, accepting canonical direct `Gemini 4 Neon (XHigh)` / `Gemini 4 Neon (High)` alongside `Orchestrator (Neon)`) + **`GPT-6.3-Astra`** (`codex 0.177.3`, `service_tier = "default"`, `fast_mode = false`, `ultrafast_mode = false`, `sandbox_mode = "workspace-write"`).
- **Fable-only weekly cap (no Fable in Sentinel):** The owner's **`<= 50%`** weekly utilization cap applies to **Fable alone** — **no Fable is permitted in Sentinel** — and does **not** impose a blanket 50% cap on other Claude models (such as Opus or Sonnet) unless explicitly ruled by the owner (`Claude Code 2.1.347` keeps `fastMode = false`).
- **Lane-1 Interactive Consumer OAuth** stays first-party native login; **Lane-2 `banked_api`** uses `fnox exec --profile banked_api --no-defaults` with `claude --bare` for isolated headless API-key CLI invocations (skip `--bare` inside `anthropics/claude-code-action` where `CLAUDE.md` discovery and OIDC/settings integration are required).

## Historical Catch Checklist (Real PR Regressions)

Reviewers MUST explicitly probe these empirically caught regression classes whenever touching related subsystems:

1. **Vendored Skill Quarantine & Settings Parity (`#403`):** Check `.claude/skills/` for execute bits (`& 0o111`), `__init__.py` shadow packages, `UPSTREAM_SKILLS_LOCK.json` `dir_sha256` drift, and `Edit`/`Write(src/tier0_sota/risk.py)` + `mcp__alpaca-live__*` `deny` parity.
2. **XNYS Calendar Non-Session Double-Advance (`#408`):** On weekend/holiday dates, verify `next_xnys_trading_day()` advances once (`date_to_session(..., direction="next")`), never twice.
3. **SSR Expiry Precedence, RTH-Only Triggers & Rule 612 Grid (`#408`):** Verify explicit `ssr_active_until_date` beats stale `ssr_active=True`, malformed dates fail closed even without `ssr_active`, earlier-today RTH `-10.0%` drops survive into `AFTER_HOURS` while AH/PM-only or `09:29` bars never trigger Rule 201, exact `Decimal` avoids `-9.999999999999998` drift, and `$0.9999 -> $1.00` is allowed while `$1.011 >= $1.00` is refused off-grid.
4. **Corrupt Ledger, Manifest Truncation & Repeg Freshness (`#408`):** Verify duplicate/case-duplicate/blank JSON keys, trailing date garbage, explicit `"ssr_active_symbols": null`, and missing/stale (`> 5s`) post-fetch NBBO timestamps on active SSR short repegs all fail closed without `[:10]` truncation, and live repeg checks shared `evidence_dir`.
5. **IBKR Session Rollover & Closed-Pause Coverage (`#408`):** Verify synthetic stops armed in `EARLY` roll into `OVERNIGHT` (`SMART` + `outsideRth=True`) when `session=None`, and `03:50–04:00 ET` closed pause marks `synthetic_exit_route_verified=False` (`unprotected_shares_count > 0`).

## Required Verification Gates Before Approval

```bash
shasum -a 256 src/tier0_sota/risk.py
just manifest-check
just adr-check
just z3
just pine-ci
just tv-e2e
uv run --no-sync ruff check . && uv run --no-sync ruff format --check .
uv run --no-sync ty check
ast-grep scan --config sgconfig.yml --threads 4 < /dev/null
actionlint
zizmor --strict-collection --offline --persona=pedantic .
gitleaks detect --no-git --source . --config .gitleaks.toml --no-banner
```

- Expect `risk.py` SHA `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`, `SYNC_MANIFEST_CHECK_OK=1`, `zensical --strict` `0` issues, `Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1`, `pine-ci` & `tv-e2e` `100%` green, `AST_GREP_RC=0`, `actionlint RC=0`, `zizmor 0` findings, `gitleaks 0` leaks, and `0` pytest failures on affected suites.
