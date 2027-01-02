# Code Review Contract (`seathatflowsinourveins/noesis`)

Canonical fail-closed review contract for `seathatflowsinourveins/noesis`. Every finding must cite an exact file path, line range, and reproducible verification command or counterexample. Presence of this file does not by itself prove runtime application, independent approval, or GitHub submission.

## Review State Separation & Hosted Base-Branch Semantics

Never conflate the following four distinct review states; each requires its own explicit evidence:

1. **(a) Guide Presence:** `REVIEW.md` exists on `main` (the repository default/base branch). File presence alone is zero evidence that any PR was reviewed under it.
2. **(b) Proven Per-Runtime Application:** Concrete evidence (run transcript, log, or verified runtime config) that the reviewing runtime actually loaded `REVIEW.md`. Hosted Claude Code (`/code-review`) reads `REVIEW.md` exclusively from the eligible **base/default branch**, never from incoming PR edits to `REVIEW.md` itself (so a PR adding or modifying `REVIEW.md` is reviewed against the prior base-branch copy). Model reviews run through Orca, and `.gemini/settings.json` sets `context.fileName` to `["AGENTS.md", "GEMINI.md"]`. Local Orca, Codex (`codex review` / `codex exec`), Claude Code, and Gemini CLI reviews must explicitly read and cite `REVIEW.md` when applying it.
3. **(c) Independent Final-Commit Verdict:** An explicit verdict of a cold review by a model family that did not write the change, naming the **exact final head SHA**. Never equate passing CI, GitHub branch/environment settings, or a connector/router summary with independent approval.
4. **(d) GitHub Submission:** A recorded GitHub review or comment ID on the PR, or an explicit `"not submitted"` / external-seal disposition — never conflated with verification or merge.

## Severity & Merge Policy

- **P0 / P1 (Block Before Merge):** Any violation of the fail-closed invariants below, mutation of `src/tier0_sota/risk.py`, live-execution or forbidden-port regression, SSR / Rule 612 / IBKR routing defect, causality/PIT leak, unsealed manifest/ADR drift, custom hook introduction, supply-chain regression, secret exposure, missing `upstream-map.toml` provenance or ADR citation, unreferenced custom scripts, `[self_invention_debt_register]` cap breach, firewalled PR review framework introduction, or name-only SOTA compliance (cluttered/unreadable UI, lagging sub-panes, or bespoke shims bypassing verified, actively maintained upstreams).
- **P2 (Fix or Explicitly Track):** Narrow edge-case precision gaps, missing negative-control tests, or stale non-blocking documentation references.
- **Repository Merge Policy vs. GitHub Ruleset:** Repository policy requires merging via **`--squash --delete-branch`** only after an independent final-commit verdict on the exact head SHA; never bypass `prek` (`--no-verify`), branch rulesets (`--admin`), or unresolved review threads. Keep this stricter policy distinct from `.github/rulesets/protect-main.json` (which permits `merge`, `squash`, and `rebase` and sets `required_approving_review_count: 0`, `dismiss_stale_reviews_on_push: false`, and `require_last_push_approval: false` — so passing ruleset checks never substitutes for independent final-commit approval). The commit status `cold-review` is the one required check that stands for this verdict. Post it as `success` only after every cold review that the [landing steps](docs/AGENT_HARNESS_RUNBOOK.md#landing-a-change) ask for has found `P0=0 P1=0` on exactly this commit. Live switches, larger or more live orders and changes on the trading host also need the owner's direct confirmation outside GitHub.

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
- Apply `personal_experimental_quality_first` (2026-12-30 Owner Directive). Record SPDX and separate code, data, rules and model terms for provenance only. Reject archived, stale, low-quality or low-adoption upstreams under `quality_maintenance_firewall`. The five `stale_pin_retirement_watch` entries cover existing pins only. `actions/dependency-review-action` enforces `upstream-map.toml` `[rules].banned_packages` natively via `deny-packages` for runtime changes. The manifest check covers locked packages across all scopes.
- Pass all **`31/31` `ast-grep`** structural rules (`sgconfig.yml`, `rules/zero_self_invention.yml`, `AST_GREP_RC=0`).
- **Zero-Self-Invention Mandatory Provenance Law (Wave 63 Mechanical Gate — P0/P1 Blocking):** Every tracked code file (`.py`, `.pine`, `.sh`, `.mjs`, `.cjs`, excl. `__init__.py`) under `src/`, `evals/`, `scripts/`, and `pine/` plus every tracked runtime `.py` file under `docker/` and `ops/` MUST declare valid `upstream-map.toml` `[files]` provenance (`how` in `install|integrate|build-on`, with `own-logic` strictly restricted to `src/tier0_sota/risk.py`, non-empty `upstream`, and an accepted `docs/adr/ADR-*.md` citation) before merge, enforced mechanically by `tests/test_w63_zero_self_invention_provenance_gate.py`. Unreferenced custom scripts, runners, frameworks, evaluators, indicators, or workflows are strictly forbidden in the repository and scratch; legacy custom runners frozen in `[self_invention_debt_register]` remain under a ratchet-only cap (`ratchet_cap` in `upstream-map.toml`, Delete-to-Add retirement into verified, actively maintained upstreams such as `alibaba/open-code-review`, `inspect-ai`, and `promptfoo`), and all `9` rejected PR review frameworks in `[rules].pr_review_ecosystem_firewall` remain barred from `pyproject.toml` and `uv.lock`.
- Maintain **`0` custom repository runtime hooks** (`zero_self_invented_hooks=true`): no `"hooks"` key in `.claude/settings.json` or `.gemini/settings.json`, no `.codex/hooks.json`, no `.omp/hooks*`, and `[features].hooks` omitted in `.codex/config.toml` so upstream default preserves user-scope Orca status hooks.
- **TradingView Display-Only Boundary:** TradingView is strictly a display and alert surface — order-ineligible and outside autonomous trading routing. The eleven Nautilus MCP tools are read-only. They cannot stage a ticket, even with `qty=1` and `semi_auto_confirmed=False`.
- Maintain **`6/6` stdio MCP `(command, args, env)` parity** across `.mcp.json`, `.claude/settings.json`, `.codex/config.toml`, `.gemini/settings.json`, `opencode.json`, and `.pi/mcp.json` — launching `scripts/nautilus_mcp_server.py --read-only` across all six root configs plus all four bound lane profiles (`.claude/mcp-lanes/sim.mcp.json`, `paper.mcp.json`, `.claude/mcp-lanes/tv.mcp.json`, `gate.mcp.json`). The server exposes 11 read tools. `stage_semi_auto_order_preset` is absent in every mode. Retain the client restrictions for older releases with **`16/16` blocked write/off-node MCP tools** (`4` on `codebase-memory`, `11` on `xerj`, and the legacy `stage_semi_auto_order_preset` on `nautilus-engine`) across `.codex/config.toml` (`disabled_tools`, preserving user selection without forcing `approvals_reviewer` or treating default-true `guardian_approval` as a tool deny) and `.gemini/settings.json` (`excludeTools`), plus narrowly scoped native denies in `.claude/settings.json` (`permissions.deny`) and `opencode.json` (`permissions`).
- Keep `.claude/skills/` verbatim SHA-locked in `UPSTREAM_SKILLS_LOCK.json` (`0` execute bits, no root `.claude/skills/__init__.py`, defense-in-depth quarantine in `.claude/settings.json` + `ast-grep` + `scripts/sync_manifest.py`).

### 6. Supply-Chain, GitHub Actions CI & Zero-Secret Hygiene
- **`0` unpinned GitHub Actions:** Every external workflow `uses:` MUST be pinned to a full 40-char commit SHA with version comment, `step-security/harden-runner`, and least-privilege `permissions: {}` at workflow root.
- Run model reviews through Orca using `REVIEW.md`. Keep GitHub Actions free of paid model dispatch.
- Must pass `actionlint` (`RC=0`), `zizmor --strict-collection --offline --persona=pedantic .` (`0` findings), `gitleaks` (`0` leaks), and never read, print, or commit raw secrets (`.env*`, `age.txt`, tokens, `config.json`).

### 7. Owner Rule #4 Dual-Workhorse Routing, Fable-Only `<= 50%` Weekly Cap & Lane-2 `claude --bare`
- Primary dual workhorses: **`Gemini 4 Neon`** (`agy 1.5.30`, accepting canonical direct `Gemini 4 Neon (XHigh)` / `Gemini 4 Neon (High)` alongside `Orchestrator (Neon)`) + **`GPT-6.3-Astra`** (`codex 0.177.3`, `service_tier = "default"`, `fast_mode = false`, `ultrafast_mode = false`, `sandbox_mode = "workspace-write"`).
- **Fable-only weekly cap (no Fable in Sentinel):** The owner's **`<= 50%`** weekly utilization cap applies to **Fable alone** — **no Fable is permitted in Sentinel** — and does **not** impose a blanket 50% cap on other Claude models (such as Opus or Sonnet) unless explicitly ruled by the owner (`Claude Code 2.1.354` keeps `fastMode = false`).
- **Lane-1 Interactive Consumer OAuth** stays first-party native login; **Lane-2 `banked_api`** uses `fnox exec --profile banked_api --no-defaults` with `claude --bare` for isolated headless API-key CLI invocations (skip `--bare` inside `anthropics/claude-code-action` where `CLAUDE.md` discovery and OIDC/settings integration are required).

### 8. Real SOTA Substance Over Name-Only Compliance (Cross-Peer & Visual/UI Gate — P0/P1 Blocking)
Naming an upstream library, passing `0` compile errors, or showing an upstream indicator on screen is **NEVER** sufficient proof of SOTA convergence. Every peer (`AGY`, Claude Code `/code-review`, Codex `codex review`, `/eval-builder`, Gemini CLI, and Orca workers) MUST enforce genuine architectural, signal, and visual substance:
- **Zero Bespoke Shims Over Verified Upstreams:** Reject hand-rolled indicators, parsers, schedulers, dashboards, or evaluation loops whenever a verified, actively maintained upstream (`upstream-map.toml`, `pyproject.toml`, `TradingView/*`, `PineCoders/*`, `STD;*`) provides the capability natively.
- **Unobstructed Institutional Visual Readability (Full-Window `read_file` Pixel Audit Required):** Any TradingView layout, Marimo cockpit, Grafana/FINOS view, or visual workflow change MUST be inspected pixel-by-pixel via `read_file` by an independent opposite-family verifier before approval. For TradingView early-ignition layouts (`src/tier0_sota/tv/REVIEW.md` §8 & `tests/test_w61_pine_isticks_guard.py`):
  - **Institutional 2-Pane Maximum:** Pane 0 (Candles) **`>= 65%`** chart height (single `STD;VWAP` + compact right-aligned `SVP <= 20%` width + native bottom-overlay `STD;Volume <= 20%` height + thin `<150`-LOC `T0_PURE_UPSTREAM` with `i_show_card=false`, `i_plot_vwap=false`, and clean status line emitting zero trailing `0.0000` shape/hidden-plot clutter); Pane 1 **`<= 35%`** height with strictly **`1`** leading orderflow study (`STD;Volume%1Delta` ONLY).
  - **Zero Lagging/Brick-Wall Execution Sub-Panes:** `STD;Technical%1Ratings` and `STD;Relative%1Volume%1at%1Time` are strictly **Data Window / Pine Screener ONLY** — forbidden on both Pane 0 and Pane 1. Collapse idle Trading Panel drawers and keep live Movers Watchlist on the right sidebar.
- **Honest Empirical Attribution:** Report real-SIP mature outcome counts, sample-size gaps, and exact failure modes candidly — never pass off synthetic/replay fixtures or cluttered UIs as production-ready SOTA.

## Historical Catch Checklist (Real PR Regressions)

Reviewers MUST explicitly probe these empirically caught regression classes whenever touching related subsystems. This applies to all human and opposite-family reviewers.

For each affected item, `/code-review` must trace the decision to its consumer and `/eval-builder` must exercise both a passing case and a failing boundary case. Record the observed result and the fixture or test that proves it.

1. **Vendored Skill Quarantine & Settings Parity (`#403`):** Check `.claude/skills/` for execute bits (`& 0o111`), `__init__.py` shadow packages, `UPSTREAM_SKILLS_LOCK.json` `dir_sha256` drift, and `Edit`/`Write(src/tier0_sota/risk.py)` + `mcp__alpaca-live__*` `deny` parity.
2. **XNYS Calendar Non-Session Double-Advance (`#408`):** On weekend/holiday dates, verify `next_xnys_trading_day()` advances once (`date_to_session(..., direction="next")`), never twice.
3. **SSR Expiry Precedence, RTH-Only Triggers & Rule 612 Grid (`#408`):** Verify explicit `ssr_active_until_date` beats stale `ssr_active=True`, malformed dates fail closed even without `ssr_active`, earlier-today RTH `-10.0%` drops survive into `AFTER_HOURS` while AH/PM-only or `09:29` bars never trigger Rule 201, exact `Decimal` avoids `-9.999999999999998` drift, and `$0.9999 -> $1.00` is allowed while `$1.011 >= $1.00` is refused off-grid.
4. **Corrupt Ledger, Manifest Truncation & Repeg Freshness (`#408`):** Verify duplicate/case-duplicate/blank JSON keys, trailing date garbage, explicit `"ssr_active_symbols": null`, and missing/stale (`> 5s`) post-fetch NBBO timestamps on active SSR short repegs all fail closed without `[:10]` truncation, and live repeg checks shared `evidence_dir`.
5. **IBKR Session Rollover & Closed-Pause Coverage (`#408`):** Verify synthetic stops armed in `EARLY` roll into `OVERNIGHT` (`SMART` + `outsideRth=True`) when `session=None`, and `03:50–04:00 ET` closed pause marks `synthetic_exit_route_verified=False` (`unprotected_shares_count > 0`).
6. **All-market 5-pillar ranker and 11-GICS display (`#421`):** Compare Polars and DuckDB ranks across the full cohort, including ties and unmapped symbols. Apply display limits after ranking. FINOS Tab 6 must retain all 11 sectors, empty sectors and any `UNMAPPED` row, with `order_eligible=False` throughout.
7. **9-state quote integrity and causal AVWAP provenance (`#423`):** Admit only fresh two-sided or locked books. Keep bid-only, ask-only, crossed, absent, stale-quote, stale-trade and LULD/halted cases in signed diagnostics only. Compare Pine, bridge and ticket labels across the 21:00 ET BOATS to SIP 23x5 handoff. A session VWAP proxy or a different scan’s observation must never qualify as true anchored VWAP.
8. **Paper Farm structural disarms and entry lifetime (`#425`):** A high confidence score must never override a structural disarm. Apply the `H130` reverse-entry exemption to the per-symbol, same-session entry cap only when the latest eligible close is on the opposite side and the same NY date. Reject future, prior-date and superseded closes. Preserve the resting entry’s original 4s TTL and collar across every re-peg, including an unchanged final price.
9. **Causal conformal disarm and shrink-only sector sizing (`#427`):** Keep MAPIE training and calibration intervals ordered, disjoint and inside the fit cutoff. Disarm when the lower bound is at or below twice round-trip cost. Require the `skfolio`/`arch` multiplier to stay in `[0,1]` and use `Decimal` with `ROUND_DOWN` so gross exposure never exceeds remaining headroom. Invalid fits must invalidate prior budgets.
10. **Causal decision lineage and shared budgets (Wave 24):** Replay the exact evidence available at decision time. Reject future-clock quotes, and filter `known_at_ns` before ranking so a later observation cannot displace an eligible symbol. Exercise the cross-job pool daily cap with two jobs sharing a ledger, including outstanding reservations, an exact-cap pass and a one-unit overrun refused before any provider call.
11. **Real SOTA substance over name-only compliance (Wave 45–46):** Reject cluttered multi-pane layouts (`tv_15` anti-pattern: `<65%` candle height, overlay card obscuring candles, duplicate VWAP, lagging `STD;Technical%1Ratings` or cumulative `STD;Relative%1Volume%1at%1Time` sub-panes, trailing `0.0000` status-line clutter, open idle drawer) by direct full-window `read_file` pixel inspection. Run `tests/test_w61_pine_isticks_guard.py` for the tick-chart and confirmed-bar guards.

## Adversarial Sentinel Rubric & Decisive->Cautious Cross-Family Ordering

- **Risk, Lossless & Zero-Self-Invention Guardrails:** Verify `src/tier0_sota/risk.py` byte-immutability (`ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`), `LIVE_EXECUTION_ENABLED="false"`, zero banned libraries (`ib_async`, `TA-Lib`, `pandas-ta-classic`, `quantstats`, custom Plotly/Altair/`mo.md`, `vectorbt`, CDP `:9223`), zero self-invented parsers, zero lagging MTF pre-entry gates blocking seconds-0 ignition, and zero active legacy/sunset model defaults (`gemini-3.8-flash`, `gemini-3.5-flash-lite`, `claude-sonnet-4-5-20250929`, `gpt-5-mini`).
- **Big Five Low-Openness / Low-Agreeableness Sentinel Persona:** Reviewers adopt a strictly skeptical, evidence-first posture — zero rubber-stamping, zero "looks good" praise, zero accepting author prose without verifying exact disk bytes, test executions, and edge cases. Every PASS requires verbatim command output; every defect cites exact `file:line` and counterexample.
- **Cross-Family Reviews:** Every reviewer belongs to a model family that did not write the change (`author_family != reviewer_family`). The [landing steps](docs/AGENT_HARNESS_RUNBOOK.md#landing-a-change) say how many families review which change. Two reviews run at the same time and don't see each other.
- **Deterministic `protect-main.json` Merge Checks (`0` Paid LLM Calls):** Required GitHub branch-protection checks stay keyless (`Quality, AST, Formal Risk & Manifest Gate`, `Lockfile No-Downgrade & Compose Config Proof`, `gitleaks`, `Trivy`, `zizmor`, offline Promptfoo) so forks never flake on API billing. The sixth, `cold-review`, runs nothing on GitHub: the landing session posts it after its reviews. After their setup they are also deterministic and offline, except for steps that need current public data, such as the lock check (PyPI), `Trivy` (its vulnerability database) and the CrossHair step (PyPI). The result of such a step can change without a commit.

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

## Native CLI Review & /eval-builder Benchmark Corpus

Use the model families that the [landing steps](docs/AGENT_HARNESS_RUNBOOK.md#landing-a-change) ask for. These two read-only Unix diff reviews default to `origin/main`. For an early look at stacked work, pass the trusted parent branch as the last argument. The review that counts for landing always compares with `origin/main`. Before starting a reviewer, each recipe rejects protected paths and runs Gitleaks on the merge base’s `REVIEW.md` and the committed diff through `HEAD`. Changes to the rubric in the PR are part of the patch.

```bash
just review-claude
just review-codex-diff
```

- Use `just review-claude` for an Opus review with tools and MCP servers disabled. For interactive review, use `/code-review` in Claude Code.
- For Claude-authored PRs, `just review-codex-diff` requires a clean worktree, including untracked files. It runs native `codex exec` in a read-only sandbox with `-m gpt-6.3-astra`, `--effort xhigh`, `--no-read-memories`, and `--ephemeral`, using `review --base <base>`. The `--ignore-user-config` flag drops user MCP servers and user-level project trust. Project MCP servers stay disabled unless system, managed, or CLI config grants trust, and those layers can also define MCP servers of their own. No `-c`/`--config` overrides are passed. The existing file-output commands remain `just codex-review <out> <prompt>` and its alias `just review-codex <out> <prompt>`.

### Interactive benchmark setup

`just review-eval-builder` opens an interactive Claude Code session on Unix with normal tool permissions. It takes no base and performs no diff review or Gitleaks preflight. For benchmark parity, check that `claude --version` reports Claude Code 2.1.354. The canonical launch command is `env -u ANTHROPIC_API_KEY -u DISABLE_TELEMETRY -u CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC claude --model claude-opus-5-6` on `PATH`. Enter `/eval-builder` and pair each regression with its fix and a failing boundary case.

Benchmark PRs are **#403, #406, #408, #415, #418, #421, #423, #425, #427**.
