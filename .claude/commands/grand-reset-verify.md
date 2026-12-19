---
description: Master upstream verification across just check, prek, ast-grep, z3, Zensical --strict, FastMCP, portals & gitleaks.
argument-hint: "[--strict]"
---
Verify this repository (`$ARGUMENTS`) empirically with zero self-hallucination:
1. Run `just check`, `just adr-check`, `just fnox-check`, `just crosshair`, `just test-report`, `just mutate-risk`, `just security`, `just preflight`, `uv run --no-sync zensical build --clean --strict`, `uv run --no-sync ast-grep scan --config sgconfig.yml --no-ignore hidden`, `uv run --no-sync python evals/formal_risk_z3.py` (`z3`), and `prek run --all-files`.
2. Run `uv run --no-sync python scripts/nautilus_mcp_server.py --smoke`, `bash scripts/check.sh` + `bash scripts/preflight_resume.sh` (Windows: `pwsh -NoProfile -ExecutionPolicy Bypass -File scripts\grand_reset\verify_grand_reset.ps1`), and `gitleaks dir --redact --config .gitleaks.toml --no-banner .`.
3. Verify `15/15` baseline portals + extended portals HTTP 200 (incl. DuckDB UI `:4213/`, real `otelcol_*` on `:9464/metrics`, OTel health `:13133/`, `Alertmanager :9093`, and `Caddy` `:8793/` + `Allure 3` `:8793/test-reports/allure/`).
4. Confirm `risk.py` SHA-256 (`ad8071dc...`), `0` live ports (`4001/7496/8798/8796`), `0` `yfinance`/`quantstats` in `uv.lock`, and `0` arbitrary LOC caps.
