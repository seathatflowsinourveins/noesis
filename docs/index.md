# `noesis` — Tier-0 SOTA Ecosystem

100% standalone, clean-room Python 3.13 (`uv` + `mise` + `just`) quantitative trading, formal SMT verification, statistical falsification, and 4-lane compounding engineering workspace (`$TIER0_REPO_ROOT`, default `~/noesis` on native WSL2 `ext4`).

## Core Charter Pillars (5 Consolidated Foundation Pillars, [ADR-0041](adr/ADR-0041.md))

1. **SOTA Upstream Convergence First (`L0..L10`) & Zero Self-Invention:** Live directly inside OSI-vetted upstream winners (`NautilusTrader v2`, Rust `hftbacktest`, `Polars`, `DuckDB`, `Pandera`, `Pydantic` v2, `skfolio`, `ml4t-diagnostic`, `arch`, `statsmodels`, `alpaca-py`, `z3-solver`, `inspect_ai`, `otel-collector-contrib`, `Caddy`, `finos-workspace`, `OpenBB`), enforced strictly via real upstream gates (`ast-grep` `29` structural rules in `rules/zero_self_invention.yml`: `28` `severity: error` plus `1` `severity: warning`, `deptry`, `ruff`, `ty`, `prek`, `zizmor`, `trivy`, `gitleaks`, `scripts/sync_manifest.py`, `uv.lock` `0` `yfinance`/`quantstats`) with zero arbitrary LOC caps.
2. **Evidenced Compounding & Living ADRs ([ADR-0024](adr/ADR-0024.md), [ADR-0041](adr/ADR-0041.md)):** `src/tier0_sota/risk.py` (SHA-256 `ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847`) + `evals/formal_risk_z3.py` formally prove exact `Decimal` Rule-612 inward stops (`<= 2.00%`), latched `-1.50%` daily drawdown fuse, and `>= 10%` protective exit reserve (`UNSAT` counterexample checks), paired with pre-wall PIT (`<= 2026-10-15`), 6-gate falsification, and dual-flywheel reflection (`MLflow`, `DuckDB`, `Z:\sota-data\manifests`, `XERJ`).
3. **Lossless Trailing & Gain Protection across 4 Lanes (`Sim==Paper==Live`):** Capture extreme movers early, align direction with causal market regime (short crashes and verified reversal peaks), and protect every order 24/5 (`BE+fee` + 4-tier progressive profit-lock trailing, early adverse cut, flatten-first auto-reverse, `60s` re-entry) across `sim-backtest`, `paper`, `half-auto-tv`, and `live`.
4. **Decision-Making Quality Under Scarcity (`1,000 RPM` + Capital Utilization, [ADR-0041](adr/ADR-0041.md)):** Focus 24/5 strictly on whole-market extreme movers plus high technical/liquidity foundation leaders, causal `1m/5m/15m/1h/1D` MTF momentum/reversal manifests (`< 65` false-alarm disarming), seconds-fast event-driven reaction, and situation/foundation-scaled leverage.
5. **LLM-Native Cross-Runtime Automation & Zero-Hook Harness:** Canonical `AGENTS.md` (`CLAUDE.md` -> `@AGENTS.md`) across 8 runtimes, `9/9` generated typed workers, `6/6` exact stdio MCP parity, `46` SHA-locked standalone skills in `.claude/skills/`, `0` custom repo hooks, and `evals/tier0_inspect_eval.py` (`7/7`, `live_execution_enabled = False`, `paper_only = True`).

```mermaid
flowchart LR
    PIT["L1: Causal PIT Data (<= 2026-10-15, XNYS)"] --> SIG["L2: Signals (ml4t/river/ruptures/stumpy)"]
    SIG --> ENG["L3: NautilusTrader v2 + hftbacktest"]
    ENG --> RSK["L7: Immutable Risk Kernel + Z3 SMT (risk.py)"]
    ENG --> VAL["L5: 6-Gate Falsification (CPCV>=16, DSR, SPA, HAC)"]
    ENG --> PF["L4: 4-Account Paper Farm (PA1..PA3 + IBKR :4002)"]
    ENG --> TV["L4/L10: TradingView Pine v6 + Pydantic v2 Bridge"]
    VAL --> COMP["Compounding Layer: MLflow + DuckDB + XERJ + Inspect AI + DSPy"]
    PF --> UI["L6/L10: OTel + Caddy + FINOS/OpenBB + Grafana"]
    COMP --> SIG
```

## Navigation Guide

- [Agent Harness Runbook](AGENT_HARNESS_RUNBOOK.md)
- [Architecture Layer Manifest (`L0..L10`)](ARCHITECTURE_LAYER_MANIFEST.md)
- [Clean Ecosystem Manifest](CLEAN_ECOSYSTEM_MANIFEST.md)
- [Compounding Self-Reflection Loop](COMPOUNDING_SELF_REFLECTION_LOOP.md)
- [Extreme-Mover Early-Entry Architecture](EXTREME_MOVER_EARLY_ENTRY_ARCHITECTURE.md)
- [Grand-Reset Disk-Z & WSL2 Runbook](GRAND_RESET_DISK_Z_WSL_RUNBOOK.md)
- [Post-Restart Seamless Resume Playbook](POST_RESTART_RESUME_PLAYBOOK.md)
- [TradingView Automation Playbook](TV_AUTOMATION_PLAYBOOK.md)
- [Living MADR 4.0 ADR Catalog (`ADR-0001+`)](adr/CATALOG.md)
