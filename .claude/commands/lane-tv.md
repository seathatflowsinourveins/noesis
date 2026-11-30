---
description: Active half-auto-tv compounding lane (Pine v6, Pydantic v2 TvAlertV1, staged tickets) via tv.mcp.json.
argument-hint: "[symbol or preset pack]"
---
Execute compounding `half-auto-tv` iteration for `$ARGUMENTS` (launch via `claude --mcp-config .claude/mcp-lanes/tv.mcp.json --strict-mcp-config`; zero CDP `:9223`, zero `.env*`):
1. Compound non-repainting TradingView Pine v6 extreme-mover & causal regime scripts (`pine/tier0_omni_sota_24x5.pine`, `pine/tier0_sota_strategy_24x5.pine`, `pine/tier0_market_regime.pine`, `pine/tier0_darkpool_uv_buildup.pine`) under **Decision-Making Quality Under Scarcity (`1,000 RPM` + Capital Utilization)**: enforce `barstate.isconfirmed`, `lookahead_off`, `semi_auto_confirmed = false`, `qty = 1`, `1m/5m/15m/1h/1D` MTF momentum/reversal manifests, and `< 65` false-alarm disarming.
2. Validate and evolve `src/tier0_sota/tv/{bridge,tickets}.py` strictly via upstream `Pydantic v2` (`TvAlertV1`), focusing 24/5 strictly on top-potential extreme movers + high technical/liquidity foundation leaders (`TIER_1` `NVDA` / `TIER_2` `MRNA`), seconds-fast extreme-volume reaction cards, Rule-612 near-lossless lock rungs, `DIRECT_SHORT_ETB` vs `INVERSE_HEDGE_SOXS_SQQQ` routing, and operator-confirmed tickets (`just tv-confirm-paper` + ADR-0029 Tier-2 `just tv-confirm-live`).
3. Refresh staged semi-auto order tickets & watchlists in `Z:\sota-data\manifests\tv_sota_pack\` and feed closed-loop telemetry back into Sim/Paper compounding manifests (`MLflow`/`XERJ`).
4. Verify Pine v6 balance, `TvAlertV1` schema parity, and E2E tests via `just check`.
5. Curated skills (11): `lightweight-charts`, `breakout-trade-planner`, `parabolic-short-trade-planner`, `stockbee-episodic-pivot-analyzer`, `stockbee-momentum-burst-screener`, `stockbee-exhaustion-hammer-screener`, `vcp-screener`, `pead-screener`, `position-sizer`, `pre-trade-discipline-gate`, `trading-skills-navigator` (agent: `tv-pine-specialist`).
