# Tier-0 SOTA (noesis)

Sole AAIF SSOT (8 runtimes: CLAUDE.md->@AGENTS.md, AGY/Codex/Gemini/OpenCode/Orca/omp/pi; docs/AGENT_HARNESS_RUNBOOK.md); AGY-only non-authoritative companion: .agents/rules/project-charter.md.

- **Autonomy/PR:** Upstream Convergence governs; owner-only: login/2FA, live orders/switches, host, card, attended; PR-only main (worktrees); land per runbook.
- **Safety (sim/paper/live):** Sim==Paper==Live; fit<=2026-10-01 (2026-10-02..2026-10-15 sealed/unread); risk.py ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847; live_execution_enabled=False; live E2E stage: scanner entries 1 share, sizing flags off; live IBKR ports unwired; unprotected_shares_count == 0; 127.0.0.1, USD 25, gitleaks, pass+reject.
- **Scarcity (1,000 RPM, Capital Utilization):** ADR-0041 24/5 movers, 1m/5m/15m/1h/1D MTF, leverage.
- **Auth/Core (One tool/job, Delete-to-Add):** Native auth (AGY, Codex/Claude/Pi); banked-API SDKs (meter cost; OAuth off gateway); Orca + staged Pydantic AI/DBOS; Promptfoo/Inspect AI/DSPy+GEPA; OTel/MLflow/Inspect View; Bifrost optional; 0 overlaps.
- **Substance>Name & Zero-Self-Invention (REVIEW.md §5/§8):** Upstream substance, 2-pane UI (read_file audit), 0 shims; upstream-map.toml provenance+ADR before merge; 0 unreferenced custom scripts.
- **SSOT/Verify:** PHILOSOPHY_COMPOUNDING_MANIFEST.json, LLM_HARNESS_MANIFEST.json, ARCHITECTURE_MANIFEST.json (scripts/sync_manifest.py), SOTA_STARRED_AND_BEYOND_MANIFEST.json, upstream-map.toml, docs/adr/ADR-*.md; ruff/ty/deptry/ast-grep/z3/zizmor/trivy; 0 hooks; just check & prek run --all-files.
