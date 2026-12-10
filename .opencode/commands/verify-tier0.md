---
description: OpenCode verification command running Tier-0 SOTA static, AST, MCP, Paper Farm, and Grand-Reset integrity checks in the noesis repository.
---

Verify this repository for `$ARGUMENTS` without touching `.env*`, `~/Documents/upstream/`, or live broker ports (`4001/7496/8798/8796`):

1. **Zero Self-Invention & Static Checks:** Run `ruff check .`, `ruff format --check src tests scripts evals`, `ty check`, `deptry .`, `ast-grep scan --config sgconfig.yml`, `just adr-check`, `just z3`, `just crosshair`, and confirm `src/tier0_sota/risk.py` SHA-256 is `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847` (zero arbitrary LOC caps).
2. **MCP & Portal Parity:** Confirm `codebase-memory`, `xerj`, `nautilus-engine` (`scripts/nautilus_mcp_server.py --smoke` = `12/12`), and `edgartools` match `6/6` across `.mcp.json`, `.claude/settings.json`, `.codex/config.toml`, `.gemini/settings.json`, `opencode.json`, and `.pi/mcp.json`.
3. **Suite, Docs & Cross-OS Verify:** Run `just check` (or `bash scripts/check.sh` on WSL2 / `pwsh -NoProfile -File scripts/check.ps1` on Windows), `just test-report`, `uv run --no-sync zensical build --clean --strict`, `bash scripts/preflight_resume.sh` (Windows: `pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/grand_reset/verify_grand_reset.ps1`), and `gitleaks detect --no-git --source . --config .gitleaks.toml --no-banner`.
4. **Report Verbatim:** Quote exact pass/fail counts and confirm `live_execution_enabled = False` default (ADR-0029 Tier-3 merit gated; `IBKR_LIVE_3000`/`ALPACA_LIVE_ELITE_SMART_ROUTER` hard-refused; `ALPACA_LIVE_PRO_LINE_1000` Tiers 1–2 standing authorization).
