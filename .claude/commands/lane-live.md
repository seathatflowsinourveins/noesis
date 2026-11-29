---
description: Active live promotion-readiness lane (Sim==Paper==Live LiveNode parity, Z3, 6-gate dossier) via gate.mcp.json.
argument-hint: "[strategy family or promotion dossier]"
---
Execute ADR-0029 `live` lane supervision & promotion audit for `$ARGUMENTS` via read-only `paper-gatekeeper` (launch via `claude --mcp-config .claude/mcp-lanes/gate.mcp.json --strict-mcp-config`; zero IBKR live ports `:4001/:7496/:8798/:8796`, zero `.env*` or `~/.config/fnox/**`):
1. Verify `ALPACA_LIVE_PRO_LINE_1000` (`fnox --profile live`, `scripts/live_release.sh`) ADR-0029 Tiers 1–3 (`live_execution_enabled = False` default), hard refusal of `IBKR_LIVE_3000`/`ALPACA_LIVE_ELITE_SMART_ROUTER`, `Sim == Paper == Live` `LiveNode` parity, and `risk.py` SHA-256 (`ad8071dc...`).
2. Inspect read-only Tier-1/3 manifests via `get_live_tier_status_manifest` (`nautilus-engine`), `just live-telemetry` (`unprotected_shares_count == 0`), `just live-self-check`, and `just live-tier3` (`src/tier0_sota/live/merit.py`), plus formal `Z3` (`evals/formal_risk_z3.py`), `Inspect AI`, and `ast-grep` firewalls.
3. Compile cross-leg 6-gate promotion dossier (`1x`/`2x` costs, `hftbacktest` markout, `skfolio` CPCV `>= 16` OOS paths / `8/3 = 21` paths / `cpcv_min_samples=48`, `ml4t-diagnostic` DSR/PBO, `arch` SPA, `statsmodels` HAC) into compounding readiness manifests.
4. Keep Tier-3 autonomous entries held in `paper` (`just live-tier3`) until per-leg Key A merit and owner opt-in Key B both hold (Tier 1 `just live-up` protection/owner-lineage & Tier 2 `just tv-confirm-live` standing via ADR-0029).
5. Curated skills (11): `drawdown-circuit-breaker`, `exposure-coach`, `position-sizer`, `pre-trade-discipline-gate`, `tier0-quant-falsification`, `tier0-code-intel-and-gates`, `tier0-upstream-convergence`, `security-audit`, `skillevaluator`, `verification-before-completion`, `orca-cli` (agents: `paper-gatekeeper`, `code-intel-redteam`).
