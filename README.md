# `noesis` — Clean-Room Tier-0 SOTA Quantitative Stack (`seathatflowsinourveins/noesis`)

Clean-room Python 3.13 (`uv`) repository operating strictly under **SOTA Upstream Convergence directed by Core Trading Philosophy** and the **5 consolidated foundation pillars** ([`AGENTS.md`](AGENTS.md), [`docs/adr/ADR-0041.md`](docs/adr/ADR-0041.md), [`PHILOSOPHY_COMPOUNDING_MANIFEST.json`](PHILOSOPHY_COMPOUNDING_MANIFEST.json), [`upstream-map.toml`](upstream-map.toml)). Zero Self-Invention is enforced mechanically via upstream gates (`ast-grep` `30` `severity: error` structural rules in `rules/zero_self_invention.yml`, single-winner OSI `uv.lock`, `deptry`, `ruff`, `ty`, `prek`, `gitleaks`, `trivy`, `zizmor`, `Z3` SMT proofs, immutable `risk.py` SHA-256, and `live_execution_enabled = False`) with zero arbitrary LOC caps.

## Architecture & Upstream Modules

- **`src/tier0_sota/risk.py` (immutable SHA-256 `ad8071dc...`):** Exact `Decimal` Rule-612 stop quantization (`<= 2.00%`), session-latched `-1.50%` daily drawdown fuse, and `>= 10%` protective exit reserve.
- **`src/tier0_sota/engine.py`:** Declarative `NautilusTrader v2` 24/5 session protection (`RTH` `STOP_MARKET` vs collared `outside_rth` `STOP_LIMIT`), 4-tier progressive profit-lock trailing, rapid re-entry, flatten-first auto-reverse, and venue rate pacing (`IBKR_PAPER_4002` / `ALPACA_PAPER_200`, `live_execution_enabled = False`).
- **`src/tier0_sota/discovery.py`:** Causal PIT (fit, tuning, and discovery `<= 2026-10-01` inclusive; `2026-10-02` through `2026-10-15` sealed and unread, including discovery and enumeration; `t_ns + 60s`, `XNYS`), multi-feed market regime, and `ml4t-engineer`/`river`/`ruptures`/`stumpy` signal adapters.
- **`src/tier0_sota/research.py`:** 6-gate statistical falsification (`hftbacktest` markout, `1x`/`2x` costs, `skfolio` `8/3` CPCV `21` OOS paths `>= 16`, `cpcv_min_samples = 48`, `ml4t-diagnostic` DSR/PBO, `arch` Hansen SPA, `statsmodels` HAC, `MLflow` logging).
- **`src/tier0_sota/definitions.py`:** Upstream `Dagster` asset graph (`prewall_pit_audit`, `risk_kernel_sha256_attestation`, `paper_farm_performance_snapshot`, `inspect_safety_and_philosophy_eval`, `compounding_self_reflection_snapshot`) + weekday compounding schedule.
- **`src/tier0_sota/live/` & `src/tier0_sota/tv/`:** Whole-market extreme-mover scanner (`Alpaca SIP` + `FINRA TRF`), 3-lane Alpaca Paper + `IBKR :4002` Paper Farm (`paper_only = True`), and display-only TradingView Pine v6 + Pydantic v2 (`TvAlertV1`) half-auto bridge.

## Clean Bootstrap & Seamlessly Automated Tasks (`just`)

```powershell
pwsh -NoProfile -File scripts/bootstrap_env.ps1   # Windows
bash scripts/bootstrap_env.sh                      # Linux / WSL2 Noesis-SOTA
```

```bash
just check           # ruff, ty, deptry, import-linter, ast-grep, sync_manifest, Z3, MCP smoke, pytest, gitleaks
just docs-build      # uv run --no-sync zensical build --clean --strict
just preflight       # 13-gate workstation/portal/OmniRoute/Orca preflight -> manifest
just resume          # Reconcile WSL2 systemd + Docker + OmniRoute + preflight post-restart
just reflect         # Dual-Flywheel self-reflection (Nautilus+Optuna+MLflow+Inspect+DSPy+XERJ)
just account-status  # Read-only Orca native Claude/Codex OAuth headroom check
```

One-command CI gates ([`scripts/check.ps1`](scripts/check.ps1), [`scripts/check.sh`](scripts/check.sh)) mirror [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Offline trading rehearsal

On macOS or WSL/Linux, use the locked project tools, Bash, curl, jq, tar and shasum.
On a clean Mac, install the PowerShell parser with `mise install --locked powershell`.

```bash
just sync                # Frozen Python environment
just skill-replay-setup  # Online once per pin, caches TraderMonty and the Pine reference
just e2e-offline         # Repeat without credentials or broker access
```

`just skill-replay` runs only the skill checks. It verifies the upstream archive
and the project skill lock, then uses temporary copies of the project's drawdown,
position sizing and discipline scripts. It compares both replay variants against
upstream examples byte for byte. The rest of the steps use fictional inputs.
When updating the TraderMonty commit, verify and refresh the archive SHA-256 in
`justfile` alongside `UPSTREAM_SKILLS_LOCK.json`.

The full rehearsal adds Pine and TV checks, a simulated order lifecycle, a staged
ticket handoff to fake paper clients, and live-lane refusal and recovery tests.
It keeps replay decisions separate from execution and removes temporary outputs
on exit. `OFFLINE_E2E_OK=1` confirms this rehearsal only. It grants no trading
permission. The separate `e2e-paper` recipe places orders with a paper broker.

## Documentation & Living Evolvable ADRs

- [`docs/AGENT_HARNESS_RUNBOOK.md`](docs/AGENT_HARNESS_RUNBOOK.md) — Canonical detailed operational reference across all 8 supported runtimes, 5 foundation pillars, 4 compounding lanes, and upstream verification commands.
- [`docs/ARCHITECTURE_LAYER_MANIFEST.md`](docs/ARCHITECTURE_LAYER_MANIFEST.md) maps layers `L0`–`L10`, data flows, runtime limits and local endpoints. The [source register](SOTA_STARRED_AND_BEYOND_MANIFEST.json) lists license exclusions and candidates for `L11`–`L15`.
- [`docs/COMPOUNDING_SELF_REFLECTION_LOOP.md`](docs/COMPOUNDING_SELF_REFLECTION_LOOP.md) — Upstream Dual-Flywheel strategy & harness self-reflection loop (`NautilusTrader v2` + `Optuna` + `MLflow 3` + `Inspect AI` + `DSPy` + `Dagster` + `XERJ`).
- [`docs/EXTREME_MOVER_EARLY_ENTRY_ARCHITECTURE.md`](docs/EXTREME_MOVER_EARLY_ENTRY_ARCHITECTURE.md) — Multi-timeframe extreme-mover early-second entry (`1s..1D`), Algo Trader Plus `10k` RPM sync, PIT quality/confidence auto-leverage, lossless trailing, and TV watchlist ranking ([`ADR-0042`](docs/adr/ADR-0042.md)).
- [`docs/POST_RESTART_RESUME_PLAYBOOK.md`](docs/POST_RESTART_RESUME_PLAYBOOK.md) — Logon auto-resume, OmniRoute + Orca multi-account OAuth routing, canonical `15/15` + `3` extended portals table, and one-command workstation recovery.
- [`docs/adr/CATALOG.md`](docs/adr/CATALOG.md) & [`zensical.toml`](zensical.toml) — Living, evolvable MADR 4.0 ADRs (`ADR-0001+`) rendered via Zensical (`:8010`).
- [`docs/CLEAN_ECOSYSTEM_MANIFEST.md`](docs/CLEAN_ECOSYSTEM_MANIFEST.md), [`docs/GRAND_RESET_DISK_Z_WSL_RUNBOOK.md`](docs/GRAND_RESET_DISK_Z_WSL_RUNBOOK.md), & [`docs/TV_AUTOMATION_PLAYBOOK.md`](docs/TV_AUTOMATION_PLAYBOOK.md).

## Zero-Hook Multi-Runtime MCP, Curated Skills & Scoped Lanes

All 6 repo configs (`.mcp.json`, `.claude/settings.json`, `.codex/config.toml`, `.gemini/settings.json`, `opencode.json`, `.pi/mcp.json`) wire 4 stdio MCPs (`codebase-memory` and `xerj` direct binaries; `nautilus-engine` and `edgartools` via `uv run --no-sync`) with **zero self-invented runtime hooks**, scoped lanes in `.claude/mcp-lanes/` (enforced via `--strict-mcp-config`), `46/46` SHA-locked skills in `.claude/skills/` curated across all 4 compounding lanes in [`LLM_HARNESS_MANIFEST.json`](LLM_HARNESS_MANIFEST.json), and Orca native orchestration in [`orca.yaml`](orca.yaml).
