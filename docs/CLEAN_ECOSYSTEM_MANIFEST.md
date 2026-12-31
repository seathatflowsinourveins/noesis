# Tier-0 Clean Ecosystem Manifest (`noesis`)

- **Last Verified:** 2026-12-14 (programmatic SSOT: `ARCHITECTURE_MANIFEST.json` & `LLM_HARNESS_MANIFEST.json`)
- **Target Standalone Repository:** canonical native WSL2 `ext4` `~/noesis` (`$TIER0_REPO_ROOT`, branch `main`, Python 3.13 via `uv` + `mise` + `just`; `Z:\noesis` is kept only as a Disk-Z cold archive)
- **Immutable Risk Kernel SHA-256 (`src/tier0_sota/risk.py`):** `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`
- **Live Execution Guard:** `live_execution_enabled = False`, `paper_only = True`, zero live broker ports (`:4001`, `:7496`, `:8798`, `:8796`)
- **Zero Self-Invention Policy:** Enforced strictly through official upstream gates (`ast-grep`, `uv.lock`, `deptry`, `ruff`, `ty`, `prek`, `gitleaks`, `zizmor`, `trivy`, `syft`, GitHub `CodeQL`/`Dependabot`, `z3-solver`, `just adr-check`, `zero_paper_winners_audit`, immutable `risk.py` SHA-256, and `live_execution_enabled = False`) with zero arbitrary LOC caps.

---

## 1. Clean Ecosystem Entrypoints

| Script / Config | Role | Notes |
|---|---|---|
| `justfile` | Cross-platform declarative task runner | Official upstream `just` wrapping `uv`, `adr-check`, `fnox-check`, `scan`, `paper-farm`, `ruff`, `ty`, `deptry`, `ast-grep`, `sync_manifest.py`, `pytest`, `zensical`, `prek`, `gitleaks`, `zizmor`, `trivy`, `preflight`, `resume`, `reflect`, `account-status`, `open-agy`, `open-agy-wsl`, and `docker compose` |
| `mise.toml` | Declarative upstream CLI registry | Pins 16 official upstream CLIs (`python`, `node`, `uv`, `just`, `duckdb`, `ruff`, `gitleaks`, `trivy`, `zizmor`, `syft`, `prek`, `ast-grep`, `fnox`, `age`, `git-spice`, `reviewdog`) |
| `fnox.toml` | Encrypted secret profiles (`jdx/fnox` + `age`) | Zero-plaintext `age` ciphertexts (`default`/`data`, `paper`, isolated dormant `live` per [ADR-0023](adr/ADR-0023.md)) with out-of-repo private key (`~/.config/fnox/age.txt`) |
| `scripts/sync_manifest.py` | Programmatic SSOT manifest & ADR validator | Derives `ARCHITECTURE_MANIFEST.json` (`adr_graph`, `clean_sota_harness`) & `LLM_HARNESS_MANIFEST.json` deterministically from `upstream-map.toml`, living MADR 4.0 ADRs ([`CATALOG.md`](adr/CATALOG.md)), real repo files, and `risk.py` SHA-256 (`--write` / `--check`) |
| `.pre-commit-config.yaml` | Upstream pre-commit hooks (`prek`) | Installed locally via `prek install` (`check-merge-conflict`, `check-toml`, `check-json`, `ruff-check`, `ruff-format`, `gitleaks`, `shellcheck`, `zizmor`, `ty`, `ast-grep`) |
| `.github/workflows/*.yml` | Hardened upstream GitHub Actions suite (`13` workflows) | `_pytest-shard`, `ci`, `compounding-sota-audit`, `dependabot-auto-merge`, `dependency-review`, `docs`, `policy-gate`, `pr-auto-update`, `release`, `security`, `sota-eval-builder-and-lane-convergence`, `t4-promptfoo`, `windows-hardening-ps-ci` — full 40-char commit SHA pins (`13/13` workflows, `0` unpinned actions), least-privilege `permissions`, `persist-credentials: false`, `zizmor --offline --persona=pedantic` (`0` findings), CycloneDX SBOM via `syft` on release, `trivy`, `gitleaks`, native `CodeQL`/`Dependabot` |
| `.github/{dependabot.yml,CODEOWNERS,pull_request_template.md}` | Repo governance & dependency updates | Weekly `uv`, `github-actions`, and `docker` updates with 7-day cooldown; `@seathatflowsinourveins` code ownership on critical safety files |
| `scripts/setup_clean_ecosystem.ps1` | Idempotent setup & health check | Verifies `.venv`, `risk.py` SHA-256, `6/6` stdio MCP parity, `15/15` hosted portals, Paper Farm readiness, and `0` live broker ports |
| `scripts/check.ps1` | One-command Windows CI gate | Runs `risk.py` SHA-256, PS1 AST parse, `UV_LOCK_YFINANCE_MATCHES=0`, `LEGACY_MATCHES=0`, `ruff`, `ty`, `deptry`, `ast-grep`, `formal_risk_z3.py`, `nautilus_mcp_server.py --smoke`, `pytest -q`, and `gitleaks` |
| `scripts/check.sh` | One-command POSIX/WSL2 CI gate | Runs `risk.py` SHA-256, `bash -n`, `shellcheck`, `UV_LOCK_YFINANCE_MATCHES=0`, `LEGACY_MATCHES=0`, `ruff`, `ty`, `deptry`, `ast-grep`, `formal_risk_z3.py`, `nautilus_mcp_server.py --smoke`, `pytest -q`, and `gitleaks` |
| `scripts/launch_clean_lanes.ps1` | Non-overlapping lane launcher | Supports `-DryRun`; orchestrates Pre-Wall Sim Lab (`<= 2026-10-15`), 3-Lane Paper Farm (`ALPACA_PA1..PA3` + `IBKR_DU_4002`), TV Half-Auto Cockpit, and Verifier Gate |
| `scripts/run_live_paper_farm.ps1` | Paper Farm controller | Supports `preflight`, `scan`, `paper-farm` (requires `-ConfirmPaper`), and `performance` |
| `scripts/tv_console.ps1` | TradingView Half-Auto console | Display-only Pine v6 + Pydantic v2 (`TvAlertV1`) staging (`qty=1`, `semi_auto_confirmed=false`, zero CDP `:9223`) |
| `scripts/grand_reset/verify_grand_reset.ps1` | Grand-Reset Master Verifier | Enforces `12/12` gates (`ARCHITECTURE_MANIFEST.json`, `SOTA_STARRED_AND_BEYOND_MANIFEST.json`, `hooks_zero=True`, `.claude/mcp-lanes/`, dynamic executable MADR 4.0 ADRs `ADR-0001+`, `zensical`, `risk.py`, MCP smoke, portals, TV, Paper Farm, `gitleaks`, `0` `yfinance` / standalone skills, Z3 + Inspect AI 7/7 evals, `0` live ports) |
| [`docs/GRAND_RESET_DISK_Z_WSL_RUNBOOK.md`](GRAND_RESET_DISK_Z_WSL_RUNBOOK.md) | Grand-Reset Operator Runbook | Step-by-step zero-hook Disk-Z + WSL2 + fresh AGY + TV + Multi-Runtime + Orca reset guide |
| [`docs/ARCHITECTURE_LAYER_MANIFEST.md`](ARCHITECTURE_LAYER_MANIFEST.md) | Architecture Layer Manifest | Layers `L0`–`L10`, data flows, runtime limits and local endpoints. See `SOTA_STARRED_AND_BEYOND_MANIFEST.json` for license exclusions and candidates for `L11`–`L15`. |

### Upstream Infrastructure, Packaging & Multi-Runtime MCP Parity

- **PEP 735 Dependency Groups (`pyproject.toml` + `uv.lock`):** Core runtime dependencies (including `pydantic>=2.10.0`, `skfolio`, `clarabel` `Clarabel.rs`) separated cleanly from `[dependency-groups]` (`dev`, `research`, `evals` incl. `dspy`/`gepa`/`inspect-ai`, `portals`, `observability` incl. `prometheus-client`/`opentelemetry-exporter-otlp`, plus optional `test-reports` for `allure-pytest` excluded from `default-groups`); `0` `yfinance`, `0` `quantstats`, `0` `pre-commit` in `uv.lock`; 7-repo SPDX OSI firewall; `deptry .` reports `0` issues (`0` `DEP003`, `0` `DEP002` ignores).
- **Official Upstream Telemetry & Static Serving (Docker/WSL2):** Inline Python shims eliminated — `src/tier0_sota/live/performance.py` emits real `prometheus_client` and `opentelemetry-exporter-otlp` metrics to `otel/opentelemetry-collector-contrib:0.166.0` (`docker/otel-collector-config.yaml`, `:9464/metrics` & `:13133`), `prom/prometheus:v3.17.0`, `grafana/grafana:13.3.3`, and official upstream `caddy:2.11.9-alpine` serves tearsheets on `:8793` (zero `python -m http.server`).
- **6/6 Stdio MCP Parity across 8 Runtimes (`hooks_zero = True`, [ADR-0025](adr/ADR-0025.md), [ADR-0033](adr/ADR-0033.md)):** All 6 repo configs (`.mcp.json`, `.claude/settings.json`, `.codex/config.toml`, `.gemini/settings.json`, V2 `opencode.json`, `.pi/mcp.json`) wire the exact 4 vetted stdio MCP servers (`codebase-memory` and `xerj` direct binaries; `nautilus-engine` and `edgartools` via `uv run --no-sync`) with scoped `.claude/mcp-lanes/{sim,paper,tv,gate}.mcp.json` (`--strict-mcp-config`) and `46/46` SHA-locked standalone skills in `.claude/skills/` (zero-copy AGY discovery via `.agents/skills.json` and `~/.gemini/config/skills.json` per [ADR-0022](adr/ADR-0022.md)).

---

## 2. Hosted SOTA Portals & Paper Farm Readiness

- **Hosted Local Portals (`15/15` Baseline + `3` Extended = `18` Total, incl. OmniRoute `:20128`):** The single canonical portal table and health-check matrix lives in [`POST_RESTART_RESUME_PLAYBOOK.md`](POST_RESTART_RESUME_PLAYBOOK.md) (mirrored programmatically in `LLM_HARNESS_MANIFEST.json`, gated by `local_portals_15` and, in WSL2 only, `omniroute_local_router` via `just preflight` / `just resume`).

### 4-Account Clean-Slate Practice Plane (`Z:\sota-data\manifests`)

- `ALPACA_PA1` (`L1_ORB_BURST`), `ALPACA_PA2` (`L2_STRUCTURAL_TREND`), `ALPACA_PA3` (`L3_AVWAP_TIGHT_LOCK`): Clean lane statuses (`paper_only = true`, `live_execution_enabled = false`, `https://paper-api.alpaca.markets`, `COLLARED_STOP_LIMIT_SUPERVISED` outside RTH, submit-vs-fill separation) and isolated DuckDB ledgers `paper_lane_pa{1,2,3}.duckdb` with `paper_tca_fills` ([ADR-0019](adr/ADR-0019.md)).
- `IBKR_DU_4002` (Paper Gateway `:4002`, `3,000 rpm` rate budget): Adapter status (`paper_only = true`, `live_execution_enabled = false`), combined performance & TCA export in `paper_farm_live_performance_manifest.json` and `finos_paper_farm_performance.json`.
- **Whole-Market Scanner & TV Half-Auto Pack (`tv_sota_pack\`):** `live_whole_market_movers_manifest.json`, `live_half_auto_tickets.json` (Pydantic v2 `TvAlertV1` validated, `qty = 1`, `semi_auto_confirmed = false`), `LIVE_HALF_AUTO_ORDER_TICKETS.md`, `tier0_sota_tv_watchlists_live.txt`, and `tier0_pure_upstream_sota_24x5.pine`.

---

## 3. Protected Shared Data & Active Roots

| Directory | Role | Handling |
|---|---|---|
| `~/noesis` (`$TIER0_REPO_ROOT`, native WSL2 `ext4`) | Standalone Tier-0 SOTA clean repository (`L0..L10`, `46/46` skills, living MADR 4.0 ADRs in [`CATALOG.md`](adr/CATALOG.md), `0` legacy refs, `0` `yfinance`) | **ACTIVE CANONICAL REPO** |
| `Z:\noesis` | Legacy Disk-Z checkout of the repository | **COLD ARCHIVE** (never the active or production tree) |
| WSL2 `Noesis-SOTA` (`~/noesis/.venv`) | Isolated Linux `.venv` synced via `UV_PROJECT_ENVIRONMENT=~/noesis/.venv uv sync --frozen` | **ACTIVE WSL2 PARITY VENV** (`fnox` + `age` key at `~/.config/fnox/age.txt` with `chmod 600`; zero-copy `~/.gemini/config/skills.json`) |
| `Z:\workspaces` (`orca project setup-update --worktree-base-path /mnt/z/workspaces`) | Clean Orca worktree root | **ACTIVE WORKSPACE ROOT** |
| `Z:\sota-data\manifests` (`$env:TIER0_DATA_ROOT\manifests`) | Active Paper Farm & TV manifests/DuckDB ledgers | **PRESERVED SHARED DATA ROOT** (never delete) |
| `Z:\sota-data\prewall-lake` (`$env:TIER0_DATA_ROOT\prewall-lake`) | Pre-wall (`<= 2026-10-15`) immutable market data lake | **PRESERVED SHARED DATA ROOT** (never delete) |
| `Z:\sota-cache` | Shared `uv` wheel & Python cache | **PRESERVED SHARED CACHE** (never delete) |
