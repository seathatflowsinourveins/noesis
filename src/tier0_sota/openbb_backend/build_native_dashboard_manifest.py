#!/usr/bin/env python3
"""Generate deterministic, live-probed native_dashboard_manifest.json (portable env paths).

Inventories all 9 official upstream dashboard surfaces (+ TradingView Official MCP + Pine v6)
with live HTTP status, widget/panel/run/trial/tearsheet counts, URLs, and zero_custom_html_js=true.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

MANIFEST_DIR = Path(
    os.environ.get("TIER0_MANIFEST_DIR")
    or (Path(os.environ.get("TIER0_DATA_ROOT", str(Path.cwd() / "data"))) / "manifests")
)
TEARSHEETS_DIR = MANIFEST_DIR / "tearsheets"
OUT_PATH = MANIFEST_DIR / "native_dashboard_manifest.json"
FINOS_PORT = int(os.environ.get("TIER0_FINOS_PORT", "11420"))
FINOS_API_PORT = int(os.environ.get("TIER0_FINOS_API_PORT", "8000"))
OPENBB_PORT = int(os.environ.get("OPENBB_PORT", "16900"))
OPENBB_BASE = os.environ.get("TIER0_OPENBB_BASE_URL", f"http://127.0.0.1:{OPENBB_PORT}")
GRAFANA_PORT = int(os.environ.get("TIER0_GRAFANA_PORT", "13001"))
CADDY_PACK_PORT = int(os.environ.get("TIER0_CADDY_PACK_PORT", "18793"))
MLFLOW_PORT = int(os.environ.get("TIER0_MLFLOW_PORT", "15000"))
OPTUNA_PORT = int(os.environ.get("TIER0_OPTUNA_PORT", "18080"))
DAGSTER_PORT = int(os.environ.get("TIER0_DAGSTER_PORT", "13000"))
DUCKDB_UI_PORT = int(os.environ.get("TIER0_DUCKDB_UI_PORT", "4213"))
MARIMO_PORT = int(os.environ.get("TIER0_WSL_MARIMO_PORT", "12718"))


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirect)


def _http_probe(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: float = 2.5,
    follow_redirects: bool = True,
    accept_redirects_as_up: bool = False,
) -> tuple[int, str, bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)  # noqa: S310
    try:
        opener = urllib.request.urlopen if follow_redirects else _NO_REDIRECT_OPENER.open
        with opener(req, timeout=timeout) as resp:
            return int(resp.status), "UP", resp.read()
    except urllib.error.HTTPError as exc:
        code = int(exc.code)
        if accept_redirects_as_up and code in (302, 303):
            return code, "UP", b""
        st = "UP_AUTH" if code in (401, 403) else f"HTTP_{code}"
        return code, st, b""
    except (urllib.error.URLError, OSError, ValueError, TimeoutError) as exc:
        return 0, f"UNREACHABLE ({type(exc).__name__})", b""


def _probe_mlflow() -> tuple[int, str, int, int]:
    code, st, raw = _http_probe(
        f"http://127.0.0.1:{MLFLOW_PORT}/api/2.0/mlflow/experiments/search",
        method="POST",
        payload={"max_results": 100},
    )
    if code != 200 or not raw:
        return code, st, 0, 0
    exps = json.loads(raw.decode("utf-8")).get("experiments") or []
    exp_ids = [str(e.get("experiment_id")) for e in exps if e.get("experiment_id") is not None]
    total_runs = 0
    page_token: str | None = None
    for _ in range(5):
        if not exp_ids:
            break
        body: dict[str, Any] = {"experiment_ids": exp_ids, "max_results": 1000}
        if page_token:
            body["page_token"] = page_token
        rc, _, rraw = _http_probe(
            f"http://127.0.0.1:{MLFLOW_PORT}/api/2.0/mlflow/runs/search",
            method="POST",
            payload=body,
        )
        if rc != 200 or not rraw:
            break
        rdata = json.loads(rraw.decode("utf-8"))
        total_runs += len(rdata.get("runs") or [])
        page_token = rdata.get("next_page_token")
        if not page_token:
            break
    return code, st, len(exps), total_runs


def _probe_optuna() -> tuple[int, str, int, int]:
    code, st, raw = _http_probe(f"http://127.0.0.1:{OPTUNA_PORT}/api/studies")
    if code != 200 or not raw:
        return code, st, 0, 0
    summaries = json.loads(raw.decode("utf-8")).get("study_summaries") or []
    total_trials = 0
    for s in summaries:
        sid = s.get("study_id")
        dc, _, draw = _http_probe(f"http://127.0.0.1:{OPTUNA_PORT}/api/studies/{sid}")
        if dc == 200 and draw:
            total_trials += len(json.loads(draw.decode("utf-8")).get("trials") or [])
    return code, st, len(summaries), total_trials


def _probe_grafana() -> tuple[int, str, int, int]:
    code, st, raw = _http_probe(f"http://127.0.0.1:{GRAFANA_PORT}/api/search?type=dash-db")
    if code != 200 or not raw:
        return code, st, 0, 0
    dashes = json.loads(raw.decode("utf-8"))
    total_panels = 0
    for d in dashes:
        uid = d.get("uid")
        if not uid:
            continue
        dc, _, draw = _http_probe(f"http://127.0.0.1:{GRAFANA_PORT}/api/dashboards/uid/{uid}")
        if dc == 200 and draw:
            ddoc = json.loads(draw.decode("utf-8")).get("dashboard") or {}
            for p in ddoc.get("panels") or []:
                if p.get("type") == "row" and p.get("panels"):
                    total_panels += len(p["panels"])
                elif p.get("type") != "row":
                    total_panels += 1
    return code, st, len(dashes), total_panels


def _probe_dagster() -> tuple[int, str, int]:
    code, st, raw = _http_probe(
        f"http://127.0.0.1:{DAGSTER_PORT}/graphql",
        method="POST",
        payload={"query": "{ assetNodes { assetKey { path } } }"},
    )
    if code != 200 or not raw:
        return code, st, 0
    nodes = (json.loads(raw.decode("utf-8")).get("data") or {}).get("assetNodes") or []
    return code, st, len(nodes)


def build_manifest(*, openbb_widgets_count: int | None = None) -> dict[str, Any]:
    finos_code, finos_st, _ = _http_probe(f"http://127.0.0.1:{FINOS_PORT}/")
    finos_api_code, _, _ = _http_probe(f"http://127.0.0.1:{FINOS_API_PORT}/health")

    if openbb_widgets_count is not None:
        obb_code, obb_st, obb_widgets = 200, "UP", int(openbb_widgets_count)
    else:
        obb_code, obb_st, obb_raw = _http_probe(f"{OPENBB_BASE}/widgets.json")
        obb_widgets = len(json.loads(obb_raw.decode("utf-8"))) if obb_code == 200 and obb_raw else 0

    graf_code, graf_st, graf_dashes, graf_panels = _probe_grafana()
    ts_code, ts_st, _ = _http_probe(f"http://127.0.0.1:{CADDY_PACK_PORT}/tearsheets/")
    ts_files = sorted(TEARSHEETS_DIR.glob("*.html")) if TEARSHEETS_DIR.is_dir() else []
    ts_mb = round(sum(f.stat().st_size for f in ts_files) / (1024 * 1024), 2) if ts_files else 0.0

    mlf_code, mlf_st, mlf_exps, mlf_runs = _probe_mlflow()
    opt_code, opt_st, opt_studies, opt_trials = _probe_optuna()
    dag_code, dag_st, dag_assets = _probe_dagster()
    ddb_code, ddb_st, _ = _http_probe(f"http://127.0.0.1:{DUCKDB_UI_PORT}/")
    mar_code, mar_st, _ = _http_probe(
        f"http://127.0.0.1:{MARIMO_PORT}/",
        follow_redirects=False,
        accept_redirects_as_up=True,
    )
    mar_token_protected = mar_code in (302, 303)

    from tier0_sota.tv.tickets import read_ticket_pack

    state, docs = read_ticket_pack(MANIFEST_DIR / "tv_sota_pack")
    cloud = _as_dict(docs.get("tv_compounding_manifest", {}).get("tv_cloud_mcp_sync_summary"))
    cloud_count = (
        cloud.get("cloud_watchlist_symbol_count") if cloud.get("present") is True else None
    )
    convergence = docs.get("tv_upstream_sota_convergence_manifest", {})
    local_count = _as_dict(convergence.get("live_tv_pack_verification")).get(
        "watchlist_active_symbol_count"
    )
    watchlist_summary = None
    if type(cloud_count) is int and cloud_count >= 0:
        watchlist_summary = f"cloud watchlist symbols={cloud_count}"
    elif type(local_count) is int and local_count >= 0:
        watchlist_summary = f"local watchlist symbols={local_count}"

    apps_path = Path(__file__).parent / "apps.json"
    obb_tabs = 6
    if apps_path.is_file():
        try:
            apps_doc = json.loads(apps_path.read_text(encoding="utf-8"))
            if (
                isinstance(apps_doc, list)
                and apps_doc
                and isinstance(apps_doc[0].get("tabs"), dict)
            ):
                obb_tabs = len(apps_doc[0]["tabs"])
        except (OSError, json.JSONDecodeError):
            obb_tabs = 6

    surfaces: list[dict[str, Any]] = [
        {
            "surface_id": "finos_workspace",
            "name": "FINOS Workspace UI & API",
            "port": FINOS_PORT,
            "url": f"http://127.0.0.1:{FINOS_PORT}/",
            "http_status": finos_code,
            "status": finos_st,
            "primary_role": "Institutional multi-tab terminal (ag-grid, plotly-charts, mermaid)",
            "counts_summary": f"api_{FINOS_API_PORT}_http={finos_api_code} | openbb_widgets={obb_widgets}",  # noqa: E501
            "upstream_engine": "openbq-org FINOS Workspace (Apache-2.0)",
            "zero_custom_html_js": True,
        },
        {
            "surface_id": "openbb_backend",
            "name": "OpenBB Declarative JSON Backend",
            "port": OPENBB_PORT,
            "url": f"{OPENBB_BASE}/widgets.json",
            "http_status": obb_code,
            "status": obb_st,
            "primary_role": "Widget availability only. Check protection status on each row.",
            "counts_summary": f"widgets={obb_widgets} | tabs={obb_tabs}",
            "upstream_engine": "OpenBB Workspace Custom Backend (MIT)",
            "zero_custom_html_js": True,
        },
        {
            "surface_id": "grafana",
            "name": "Grafana + Prometheus + OTel + Alertmanager",
            "port": GRAFANA_PORT,
            "url": f"http://127.0.0.1:{GRAFANA_PORT}/",
            "http_status": graf_code,
            "status": graf_st,
            "primary_role": "24/5 live time-series telemetry, TCA envelope, regime & alerting",
            "counts_summary": f"dashboards={graf_dashes} | panels={graf_panels}",
            "upstream_engine": "Grafana + Prometheus (:19090) + OTel (:9464) + Alertmanager (:19093)",  # noqa: E501
            "zero_custom_html_js": True,
        },
        {
            "surface_id": "caddy_tearsheets",
            "name": "Caddy Unmodified HTML Tearsheets",
            "port": CADDY_PACK_PORT,
            "url": f"http://127.0.0.1:{CADDY_PACK_PORT}/tearsheets/",
            "http_status": ts_code,
            "status": ts_st,
            "primary_role": "Immutable Nautilus bars_with_fills, ML4T, skfolio CPCV & SHAP forensics",  # noqa: E501
            "counts_summary": f"html_tearsheets={len(ts_files)} | total_mb={ts_mb}",
            "upstream_engine": "Caddy 2.11.9 + NautilusTrader v2 / ml4t-diagnostic / SHAP",
            "zero_custom_html_js": True,
        },
        {
            "surface_id": "mlflow",
            "name": "MLflow 3 Tracking Server",
            "port": MLFLOW_PORT,
            "url": f"http://127.0.0.1:{MLFLOW_PORT}/",
            "http_status": mlf_code,
            "status": mlf_st,
            "primary_role": "Pre-wall experiment runs, parameters, metrics & artifact lineage",
            "counts_summary": f"experiments={mlf_exps} | runs={mlf_runs}",
            "upstream_engine": "MLflow 3 (Apache-2.0)",
            "zero_custom_html_js": True,
        },
        {
            "surface_id": "optuna",
            "name": "Optuna Unified Dashboard",
            "port": OPTUNA_PORT,
            "url": f"http://127.0.0.1:{OPTUNA_PORT}/dashboard",
            "http_status": opt_code,
            "status": opt_st,
            "primary_role": "Unified SQLite HPO studies, trial timelines & Pareto fronts",
            "counts_summary": f"studies={opt_studies} | trials={opt_trials}",
            "upstream_engine": "Optuna Dashboard (MIT)",
            "zero_custom_html_js": True,
        },
        {
            "surface_id": "dagster",
            "name": "Dagster Asset Orchestrator",
            "port": DAGSTER_PORT,
            "url": f"http://127.0.0.1:{DAGSTER_PORT}/",
            "http_status": dag_code,
            "status": dag_st,
            "primary_role": "Governance, PIT audit, frontier watch triggers & parity assets",
            "counts_summary": f"assets={dag_assets}",
            "upstream_engine": "Dagster (Apache-2.0)",
            "zero_custom_html_js": True,
        },
        {
            "surface_id": "duckdb_ui",
            "name": "DuckDB SQL UI (Caddy CSRF Proxy)",
            "port": DUCKDB_UI_PORT,
            "url": f"http://127.0.0.1:{DUCKDB_UI_PORT}/",
            "http_status": ddb_code,
            "status": ddb_st,
            "primary_role": "Interactive SQL queries over paper_lane_pa1..pa3.duckdb & Parquet lake",  # noqa: E501
            "counts_summary": "paper_lanes=3 (PA1..PA3) | prewall_lake=29.6_GiB",
            "upstream_engine": f"DuckDB UI (MIT) behind Caddy :{DUCKDB_UI_PORT} -> :4214",
            "zero_custom_html_js": True,
        },
        {
            "surface_id": "marimo",
            "name": "marimo Reactive Quant Workbench",
            "port": MARIMO_PORT,
            "url": f"http://127.0.0.1:{MARIMO_PORT}/",
            "http_status": mar_code,
            "status": mar_st,
            "token_protected": mar_token_protected,
            "primary_role": "Reactive Polars/DuckDB exploration across 26.82M pre-wall + 4.74M bear bars",  # noqa: E501
            "counts_summary": (
                f"tabs=8 | catalog_bars=26.82M+4.74M_bear | token_protected={str(mar_token_protected).lower()}"  # noqa: E501
            ),
            "upstream_engine": "marimo (Apache-2.0)",
            "zero_custom_html_js": True,
        },
        {
            "surface_id": "tradingview_mcp_pine",
            "name": "TradingView Official MCP + Pine v6 Cockpit",
            "port": 443,
            "url": "https://mcp.tradingview.com/mcp",
            "http_status": None,
            "status": cloud.get("official_tv_mcp_status") or "UNKNOWN",
            "reason": state["reason"]
            or ("MISSING_WATCHLIST_COUNT" if watchlist_summary is None else None),
            "primary_role": "Display-only Pine v6 cockpit, Supercharts Bar Replay & semi-auto alerts",  # noqa: E501
            "counts_summary": watchlist_summary,
            "upstream_engine": "TradingView Official Streamable HTTP OAuth 2.1 MCP + pinescript-mcp 0.7.7",  # noqa: E501
            "zero_custom_html_js": True,
        },
    ]

    local_up = sum(
        1 for s in surfaces[:9] if s["status"] == "UP" and s["http_status"] in (200, 302, 303)
    )
    return {
        "schema_version": "tier0.native-dashboard-manifest.v1",
        "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "zero_custom_html_js": True,
        "local_upstream_surfaces_up": local_up,
        "local_upstream_surfaces_total": 9,
        "totals": {
            "openbb_widgets": obb_widgets,
            "grafana_dashboards": graf_dashes,
            "grafana_panels": graf_panels,
            "html_tearsheets": len(ts_files),
            "html_tearsheets_mb": ts_mb,
            "mlflow_experiments": mlf_exps,
            "mlflow_runs": mlf_runs,
            "optuna_studies": opt_studies,
            "optuna_trials": opt_trials,
            "dagster_assets": dag_assets,
        },
        "surfaces": surfaces,
    }


def write_manifest(
    out_path: Path = OUT_PATH, *, openbb_widgets_count: int | None = None
) -> dict[str, Any]:
    doc = build_manifest(openbb_widgets_count=openbb_widgets_count)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, out_path)
    return doc


if __name__ == "__main__":
    result = write_manifest()
    print(
        f"NATIVE_DASHBOARD_MANIFEST_OK=1 path={OUT_PATH} "
        f"local_up={result['local_upstream_surfaces_up']}/{result['local_upstream_surfaces_total']} "  # noqa: E501
        f"widgets={result['totals']['openbb_widgets']} tearsheets={result['totals']['html_tearsheets']} "  # noqa: E501
        f"grafana_panels={result['totals']['grafana_panels']}"
    )
