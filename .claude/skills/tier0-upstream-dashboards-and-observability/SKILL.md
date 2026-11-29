---
name: tier0-upstream-dashboards-and-observability
description: Enact all dashboards, Prometheus (:9090), Grafana (:3001), OpenTelemetry (:9464), FINOS/OpenBB Workspace (:1420/:6900), DuckDB SQL UI (:4213), OmniRoute (:20128), and unmodified Nautilus/ml4t-diagnostic/SHAP tearsheets (:8793) strictly via official upstream platforms with zero hand-written HTML/JS.
---

# Tier-0 Upstream Dashboards, Tearsheets & Observability Directive

1. **Dashboard sources.** Use native portal configuration, feed rows, and unmodified upstream report artifacts. This applies to first-party sources in the repository, hosted notebooks and external OpenBB backends. Reject custom Plotly specifications and fallbacks, ReactFlow and Mermaid diagrams, Altair charts, and Markdown prose widgets. Operator instructions, ADRs and ticket exports are documents. Keep these out of dashboard widget feeds. Run `just ast` in the repository and `just dashboard-audit <path>` over the owned source when reviewing an external dashboard. Review artifact provenance and widget semantics alongside static findings.
2. **Native portals.** Use QuantConnect Cloud Terminal and LEAN Report for cloud research when enabled, TradingView Supercharts and its Official MCP for charting and replay, and the Alpaca Official Dashboard for the broker ledger. Hosted access follows each lane's existing account and cost controls. Use FINOS Workspace on `:1420` with checksum-pinned plugins, native data grids and unmodified artifact embeds. FINOS requires registered widget types. The local feed adapter on `:6900` and the Apache-2.0 OpenBB ODP platform API on `:6901` have distinct roles. Use MLflow 3 for runs and artifacts, Optuna Dashboard for trials, Dagster Asset Lineage for dependencies, Grafana 13 for metrics and logs, DuckDB SQL UI for ledgers and Zensical for documentation.
3. **Official 24/5 Observability (Docker Compose SOTA Stack):**
   - **OpenTelemetry Collector (`otel/opentelemetry-collector-contrib`):** Prometheus metrics `:9464/metrics` (`otelcol_*`) and health `:13133` via declarative `docker/otel-collector-config.yaml`.
   - **Prometheus (`:9090`), Alertmanager (`:9093`, profile `alerting`) & Grafana (`:3001`):** provisioned declaratively via `docker/prometheus.yml`, `docker/prometheus_rules.yml`, `docker/alertmanager.yml`, and `docker/grafana/`.
4. **Unmodified Official OSI Tearsheets & Allure 3 (Caddy `:8793`) & SHAP:**
   - **NautilusTrader:** official `create_tearsheet` with `TearsheetConfig(theme="nautilus_dark")`.
   - **`ml4t-diagnostic` + `shap`:** official statistical/PBO tearsheets and `TreeExplainer` SHAP attribution.
   - **Allure Report 3 (`:8793/test-reports/allure/`):** static upstream test dashboard generated via `just test-report`.
   - Served strictly via upstream `caddy:2.11.9-alpine` (`docker/Caddyfile`, `network_mode: host`, loopback `bind 127.0.0.1`) on `:8793` and `:4213 -> 127.0.0.1:4214` Origin-normalising DuckDB UI CSRF reverse proxy (zero Python HTTP server shims).
5. **Research, Eval & Router Control Planes:** `MLflow 3` (`:5000`), `Dagster` (`:3000`), `Optuna Dashboard` (`:8080`), `Inspect View` (`:7575`), `Zensical` (`:8010`), `XERJ` (`:9200`), `DuckDB SQL UI` (`:4213`), and `OmniRoute` (`:20128`).

The tracked marimo unit for `127.0.0.1:2718` selects the read-only DuckDB SQL scratchpad. After the production checkout receives the release, install the updated user unit, reload the user manager and restart the unit. Verify its running command and run a read-only query. Keep charting, prose dashboards, experiment tracking and replay in their designated portals.
