# Tier-0 SOTA Quantitative Harness (`noesis`)

AAIF SSOT (8 runtimes; `CLAUDE.md`->`@AGENTS.md`; `.agents/rules/project-charter.md`; `docs/AGENT_HARNESS_RUNBOOK.md`).

- **Autonomy & PR:** Owner intent governs; resolve tech/workflow/PR autonomously; ask owner only for login/2FA, live-capital/orders, card liability, destructive restarts, attended window. PR-only `main` serial slot (`protect-main`, worktrees, never `Z:\noesis`); hold only on real failure.
- **Safety & Hygiene (`sim`/`paper`/`live`):** `Sim==Paper==Live` (FIT/holdout `<= 2026-10-15`); `risk.py` `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` immutable; `live_execution_enabled=False`; live E2E stage: scanner entries 1 share, sizing flags off; IBKR unwired; `unprotected_shares_count == 0`; `127.0.0.1`, USD 25 floor, 0 card liability, exclusions, `gitleaks`, pass+reject tests.
- **Scarcity (`1,000 RPM` + Capital Utilization):** `ADR-0041` 24/5 movers + liquid leaders, `1m/5m/15m/1h/1D` MTF, scaled leverage.
- **Auth & Lean Core (One tool/job, Delete-to-Add):** Native auth interactive (AGY primary; normal-speed Codex/Claude/Pi); issuer+direct SDKs banked-API (meter cache/cost; OAuth off gateway). Orca + 1 Pydantic AI/DBOS; off-hot-path Promptfoo/Inspect AI/DSPy+GEPA; OTel/MLflow/Inspect View; Bifrost optional; no new servers/overlaps.
- **SSOT & Verify:** `PHILOSOPHY_COMPOUNDING_MANIFEST.json`, `LLM_HARNESS_MANIFEST.json`, `ARCHITECTURE_MANIFEST.json`, `SOTA_STARRED_AND_BEYOND_MANIFEST.json`, `upstream-map.toml`, `docs/adr/ADR-*.md`; 0 repo hooks; `just check` & `prek run --all-files`.
