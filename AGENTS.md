# Tier-0 SOTA (noesis)

Sole AAIF SSOT (8 runtimes: CLAUDE.md->@AGENTS.md, AGY/Codex/Gemini/OpenCode/Orca/omp/pi; docs/AGENT_HARNESS_RUNBOOK.md); AGY-only non-authoritative companion: .agents/rules/project-charter.md.

- **Autonomy/PR:** Owner intent + Upstream Convergence govern; act autonomously; owner-only: login/2FA, live-capital/orders, card liability, destructive restarts, attended window; PR-only main serial slot (protect-main, worktrees, not Z:\noesis); hold only on real failure.
- **Safety (sim/paper/live):** Sim==Paper==Live <= 2026-10-15; risk.py ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847 immutable; live_execution_enabled=False; live E2E stage: scanner entries 1 share, sizing flags off; live IBKR ports unwired; unprotected_shares_count == 0; 127.0.0.1, USD 25 floor, 0 card liability, exclusions, gitleaks, pass+reject.
- **Scarcity (1,000 RPM, Capital Utilization):** ADR-0041 24/5 movers/leaders, 1m/5m/15m/1h/1D MTF, leverage.
- **Auth/Core (One tool/job, Delete-to-Add):** Native auth (AGY primary; normal-speed Codex/Claude/Pi); issuer+SDKs banked-API (meter cache/cost; OAuth off gateway); Orca+1 staged Pydantic AI/DBOS; off-hot-path Promptfoo/Inspect AI/DSPy+GEPA; OTel/MLflow/Inspect View; Bifrost optional; no new servers/overlaps.
- **SSOT/Verify:** PHILOSOPHY_COMPOUNDING_MANIFEST.json, LLM_HARNESS_MANIFEST.json, ARCHITECTURE_MANIFEST.json (scripts/sync_manifest.py), SOTA_STARRED_AND_BEYOND_MANIFEST.json, upstream-map.toml, docs/adr/ADR-*.md; ruff/ty/deptry/ast-grep/z3/zizmor/trivy; 0 hooks; just check & prek run --all-files.
