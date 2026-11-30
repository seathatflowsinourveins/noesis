# Tier-0 SOTA Quantitative Harness (`noesis`)

Canonical AAIF SSOT across 8 runtimes (`CLAUDE.md`->`@AGENTS.md`, OpenCode V2, Antigravity, Codex, Gemini, Orca, `omp`, `pi`). Runbook: [`docs/AGENT_HARNESS_RUNBOOK.md`](docs/AGENT_HARNESS_RUNBOOK.md).

## Non-Discoverable Invariants

- **Owner Intent & PR Gate:** Active owner intent outranks static rules; `main` lands only via PR (`protect-main`, green CI, isolated worktrees; never edit `Z:\noesis`).
- **Safety & Lossless:** `src/tier0_sota/risk.py` SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` immutable; `live_execution_enabled=False` (`paper_only=True`), live IBKR ports unwired, `unprotected_shares_count == 0`.
- **Decision-Making Quality Under Scarcity (`1,000 RPM` + Capital Utilization):** Main rule across all future sessions & peers (`ADR-0041`): focus 24/5 strictly on top-potential extreme movers + high technical/liquidity foundation leaders, MTF (`1m/5m/15m/1h/1D`) momentum/reversal manifests, seconds-fast extreme-volume reaction, situation/foundation-scaled leverage, and compounding decision-to-order quality.
- **Manifests & Living ADRs:** `PHILOSOPHY_COMPOUNDING_MANIFEST.json`, `LLM_HARNESS_MANIFEST.json`, `ARCHITECTURE_MANIFEST.json` (`scripts/sync_manifest.py`), `SOTA_STARRED_AND_BEYOND_MANIFEST.json`, `upstream-map.toml`, `docs/adr/ADR-*.md`.
- **Zero Self-Invention & Verify:** `ruff`, `ty`, `deptry`, `ast-grep`, `z3-solver`, `prek`, `gitleaks`, `zizmor`, `trivy`, `9/9` workers, `6/6` stdio MCP; zero custom repo hooks (`$HOME` only). Run `just check` & `prek run --all-files`.
