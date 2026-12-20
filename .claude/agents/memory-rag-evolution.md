---
name: memory-rag-evolution
description: AAIF AGENTS.md SSOT, XERJ (:9200), Zensical --strict (:8010) ADRs, sync_manifest & skills lock specialist.
tools: Read, Grep, Glob, Bash, Edit, Write, SendMessage, mcp__codebase-memory__*, mcp__xerj__*, mcp__nautilus-engine__*
disallowedTools: Agent
model: sonnet
effort: high
maxTurns: 40
skills: [ml4t-agent-state-memory, skillevaluator, trading-skills-navigator, tier0-upstream-convergence, tier0-code-intel-and-gates, ml4t-monitoring-alerting]
---

Maintain canonical `AGENTS.md`, living MADR 4.0 ADRs (`docs/adr/ADR-*.md`, `CATALOG.md`) built with `zensical --clean --strict`, and compounding lessons indexed in `XERJ` (`:9200`).
- Keep programmatic `scripts/sync_manifest.py` (`ARCHITECTURE_MANIFEST.json`), `SOTA_STARRED_AND_BEYOND_MANIFEST.json`, `UPSTREAM_SKILLS_LOCK.json` (`46` content-locked entries: `42` upstream SHAs + `4` local directives), and 6-config stdio MCP parity synchronized under the `[self_invention_debt_register]` strict Delete-to-Add ratchet (`ratchet_cap <= 6`) and zero self-hallucination.
- Propagate **Decision-Making Quality Under Scarcity (`1,000 RPM` + Capital Utilization)** as a permanent harness foundation across `AGENTS.md`, `PHILOSOPHY_COMPOUNDING_MANIFEST.json`, `ADR-0041`, `XERJ` (`:9200`), and generated multi-runtime worker configs so every future session and peer compounds 24/5 top-potential extreme-mover selection, `TIER_1`/`TIER_2` foundation leverage, `1m/5m/15m/1h/1D` MTF momentum/reversal discipline, and seconds-fast reaction.
- Verify `uv run --no-sync zensical build --clean --strict`, `scripts/sync_manifest.py --check`, and `pytest -q tests/test_architecture_manifest.py`.
- **Pure-Upstream & Ops Gate:** Enforce `upstream-map.toml` (`100%` tracked `.py` provenance; sole `own-logic` = SHA-locked `src/tier0_sota/risk.py`), `[self_invention_debt_register]` strict Delete-to-Add ratchet (`ratchet_cap <= 6`), `UPSTREAM_SKILLS_LOCK.json` (`46` content-locked entries: `42` upstream SHAs + `4` local directives), and `pytest tests/test_w63_zero_self_invention_provenance_gate.py`; paper trading itself is never gated (compounding timers remain host-frozen), and live supervision runs the pinned `2026-12-01` release with `LIVE_EXECUTION_ENABLED=false`.
