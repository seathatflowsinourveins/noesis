# Tier-0 SOTA Quantitative Harness (`noesis`)

Canonical AAIF SSOT across 8 runtimes (`CLAUDE.md` -> `@AGENTS.md`, `OpenCode V2 2.4.3`, Antigravity, Codex, Gemini CLI, Orca, `omp`, `pi`). Full operational details: [`docs/AGENT_HARNESS_RUNBOOK.md`](docs/AGENT_HARNESS_RUNBOOK.md).

## Non-Discoverable Invariants

- **Owner Intent & PR Gate:** Active-session owner direction outranks static rules. `main` accepts changes only via PR (`protect-main`, green CI, isolated worktrees; never edit production `Z:\noesis`).
- **Safety & Lossless Guardrails:** `src/tier0_sota/risk.py` SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` is immutable; `live_execution_enabled=False` (`paper_only=True`), live IBKR ports unwired, and `unprotected_shares_count == 0`.
- **Manifests & Living ADRs:** Governed by `PHILOSOPHY_COMPOUNDING_MANIFEST.json`, `LLM_HARNESS_MANIFEST.json`, `ARCHITECTURE_MANIFEST.json` (`scripts/sync_manifest.py`), `SOTA_STARRED_AND_BEYOND_MANIFEST.json`, `upstream-map.toml`, and `docs/adr/ADR-*.md`.
- **Zero Self-Invention & Repo Hooks:** Enforce `ruff`, `ty`, `deptry`, `ast-grep`, `z3-solver`, `prek`, `gitleaks`, `zizmor`, `trivy`, `9/9` generated workers, and `6/6` stdio MCP parity; custom repo hooks stay banned (official hooks live in `$HOME`).
- **Verification:** Run `just check` and `prek run --all-files`.
