---
name: tier0-upstream-dashboards-and-observability
description: Review FINOS, OpenBB, TradingView, Alpaca, Grafana, Prometheus, OpenTelemetry, DuckDB, marimo and report surfaces against their upstream capabilities and local loopback configuration.
---

# Tier-0 Upstream Dashboards, Tearsheets & Observability Directive

1. **Dashboard sources.** Use native portal configuration, feed rows, and unmodified upstream report artifacts. This applies to first-party sources in the repository, hosted notebooks and external OpenBB backends. Reject custom Plotly specifications and fallbacks, ReactFlow and Mermaid diagrams, Altair charts, and Markdown prose widgets. Operator instructions, ADRs and ticket exports are documents. Keep these out of dashboard widget feeds. Run `just ast` in the repository and `just dashboard-audit <path>` over the owned source when reviewing an external dashboard. Review artifact provenance and widget semantics alongside static findings.
2. **Personal chart review.** Use TradingView Supercharts for layout and replay. Enforce the [official MCP terms](https://www.tradingview.com/mcp/docs/) and apply only the visual checks in sections 5 and 8 of `src/tier0_sota/tv/REVIEW.md`. Leave paper and live accounts disconnected. Keep MCP use personal and interactive. Never connect it to shared bots, data collection, trading decisions, broker actions or webhooks. Exclude account checks from this task.
3. **Host endpoints.** Read `live_hosted_portals` and `extended_portals` in `LLM_HARNESS_MANIFEST.json`. Verify host bindings against `docker/compose.sota.yml`, `docker/Caddyfile` and the relevant unit. Container ports and proxy aliases can differ. A configured URL alone does not prove readiness. Keep local services on `127.0.0.1`. Read existing display artifacts only. `src/tier0_sota/openbb_backend/main.py` also exposes paper-order preview and submit routes. Do not call either. Loopback access does not make the backend read-only.
   - **OpenTelemetry Collector (`otel/opentelemetry-collector-contrib`):** Prometheus metrics `:9464/metrics` (`otelcol_*`) and health `:13133` via declarative `docker/otel-collector-config.yaml`.
   - Use the registered FINOS widget types and checksum-pinned plugins. Distinguish the OpenBB feed adapter from the ODP platform API. Review Prometheus, optional Alertmanager and Grafana provisioning in `docker/`.
4. **Report artifacts.** Use the upstream rendering APIs and keep test reports under `/test-reports/allure/` on the configured Caddy host.
   - **NautilusTrader:** official `create_tearsheet` with `TearsheetConfig(theme="nautilus_dark")`.
   - **`ml4t-diagnostic` + `shap`:** official statistical/PBO tearsheets and `TreeExplainer` SHAP attribution.
   - Generate the Allure 3 report with `just test-report`.
   - Check the DuckDB UI origin restrictions in `docker/Caddyfile` before accepting proxy changes.
5. **Research.** Use MLflow for run artifacts, Dagster for asset lineage, Optuna Dashboard for trials, Inspect View for evaluations and Zensical for documentation.

The tracked `docker/systemd/tier0-marimo-workbench.service` selects the read-only `docker/marimo/scratchpad.py` on `127.0.0.1:12718` (ADR-0056). Verify the running service independently when permitted. Leave service changes and restarts to the owner.
