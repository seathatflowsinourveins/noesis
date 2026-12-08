"""Unit tests for Item 665: 60s Live Pure-Stock Per-Symbol DuckDB SQL Join Panel."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import types
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCHPAD_PATH = REPO_ROOT / "docker" / "marimo" / "scratchpad.py"
QUARANTINED_MANIFESTS = (
    "early_mover_tuning_manifest.json",
    "historical_early_mover_audit_manifest.json",
    "starred_frontier_landscape_manifest.json",
)


class _FakeControl:
    def __init__(self, value: Any = None, **kwargs: Any) -> None:
        self.value = value
        self.kwargs = kwargs

    def form(self, **kwargs: Any) -> _FakeControl:
        self.kwargs["form"] = kwargs
        return self


class _FakeHarness:
    """Minimal marimo stub capturing controls, callouts, plain_text outputs, and tables."""

    def __init__(self) -> None:
        self.cells: list[Callable[..., Any]] = []
        self.tables: list[Any] = []
        self.callouts: list[tuple[Any, str]] = []
        self.plain_texts: list[str] = []
        self.refresh_calls: list[dict[str, Any]] = []
        self.replaced_outputs: list[Any] = []

        harness = self

        class _FakeUI:
            @staticmethod
            def dropdown(**kwargs: Any) -> _FakeControl:
                val = kwargs.pop("value", None)
                return _FakeControl(val, **kwargs)

            @staticmethod
            def number(**kwargs: Any) -> _FakeControl:
                val = kwargs.pop("value", 0)
                return _FakeControl(val, **kwargs)

            @staticmethod
            def refresh(**kwargs: Any) -> _FakeControl:
                harness.refresh_calls.append(dict(kwargs))
                return _FakeControl(1, **kwargs)

            @staticmethod
            def code_editor(**kwargs: Any) -> _FakeControl:
                val = kwargs.pop("value", "")
                return _FakeControl(val, **kwargs)

            @staticmethod
            def table(data: Any) -> Any:
                harness.tables.append(data)
                return ("table", data)

        class _FakeOutput:
            @staticmethod
            def replace(obj: Any) -> Any:
                harness.replaced_outputs.append(obj)
                return obj

        class _FakeApp:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            def cell(self, fn: Callable[..., Any]) -> Callable[..., Any]:
                harness.cells.append(fn)
                return fn

        class _FakeMarimo(types.ModuleType):
            App = _FakeApp
            ui = _FakeUI()
            output = _FakeOutput()

            @staticmethod
            def plain_text(text: str) -> str:
                harness.plain_texts.append(text)
                return text

            @staticmethod
            def callout(body: Any, kind: str = "neutral") -> tuple[str, str, Any]:
                harness.callouts.append((body, kind))
                return ("callout", kind, body)

            @staticmethod
            def vstack(items: Any) -> tuple[str, list[Any]]:
                return ("vstack", list(items))

            @staticmethod
            def hstack(items: Any) -> tuple[str, list[Any]]:
                return ("hstack", list(items))

            @staticmethod
            def stop(predicate: bool, output: object = None) -> None:
                if predicate:
                    raise RuntimeError(f"mo.stop: {output}")

        self.module = _FakeMarimo("marimo")


def _load_scratchpad(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[_FakeHarness, dict[str, Any]]:
    harness = _FakeHarness()
    monkeypatch.setitem(sys.modules, "marimo", harness.module)
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(tmp_path / "duckdb-tmp"))

    spec = importlib.util.spec_from_file_location("tier0_marimo_live_panel_test", SCRATCHPAD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert len(harness.cells) == 6
    build_duckdb_config, catalog_picker, mod_duckdb, mod_mo, mod_ui_dir = harness.cells[0]()
    live_min_dollar_vol, live_refresh, live_side_filter = harness.cells[3](mod_mo)
    (
        build_live_pure_stock_panel_snapshot,
        format_macro_regime_banner,
        format_provenance_banner,
        is_pure_single_stock,
    ) = harness.cells[4](build_duckdb_config, mod_duckdb)

    ctx = {
        "build_duckdb_config": build_duckdb_config,
        "catalog_picker": catalog_picker,
        "duckdb": mod_duckdb,
        "mo": mod_mo,
        "ui_dir": mod_ui_dir,
        "live_min_dollar_vol": live_min_dollar_vol,
        "live_refresh": live_refresh,
        "live_side_filter": live_side_filter,
        "build_snapshot": build_live_pure_stock_panel_snapshot,
        "format_macro": format_macro_regime_banner,
        "format_provenance": format_provenance_banner,
        "is_pure_single_stock": is_pure_single_stock,
        "display_cell": harness.cells[5],
    }
    return harness, ctx


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _write_sample_fixture(
    data_root: Path,
    *,
    include_sec_symbols: bool = True,
    now_utc: datetime | None = None,
) -> None:
    now = datetime.now(UTC) if now_utc is None else now_utc.astimezone(UTC)
    manifests = data_root / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)

    movers_doc = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": _iso_utc(now - timedelta(seconds=30)),
        "macro_regime": {
            "regime": 1,
            "regime_label": "BULL",
            "regime_substate": "RISK_ON_EXPANSION",
            "spy_intraday_pct": 0.85,
            "qqq_intraday_pct": 1.24,
            "soxx_intraday_pct": 2.15,
            "rsp_intraday_pct": 0.62,
            "vix_proxy_daily_pct": -3.40,
        },
        "full_market_top_movers": [
            {
                "symbol": "NVDA",
                "tod_rvol": 4.25,
                "intraday_from_open_pct": 5.4,
                "dollar_vol": 850_000_000.0,
                "spread_bps": 1.8,
                "side": "LONG",
                "stage": "EARLY_RUNNER_SCOUT",
                "vwap_dist_pct": 1.9,
                "early_ignition_detected": True,
            },
            {
                "symbol": "SMCI",
                "tod_rvol": 3.8,
                "intraday_from_open_pct": -6.2,
                "dollar_vol": 210_000_000.0,
                "spread_bps": 4.1,
                "side": "SELL",
                "stage": "DISTRIBUTION_BREAK",
                "vwap_dist_pct": -2.7,
                "early_ignition_detected": False,
            },
            # ETFs/ETPs that MUST be excluded from candidate rows
            {
                "symbol": "SPY",
                "tod_rvol": 2.1,
                "intraday_from_open_pct": 0.85,
                "dollar_vol": 9_000_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "QQQ",
                "tod_rvol": 2.4,
                "intraday_from_open_pct": 1.24,
                "dollar_vol": 7_000_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "SOXX",
                "tod_rvol": 2.8,
                "intraday_from_open_pct": 2.15,
                "dollar_vol": 1_500_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "TQQQ",
                "tod_rvol": 3.9,
                "intraday_from_open_pct": 3.7,
                "dollar_vol": 2_200_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "SQQQ",
                "tod_rvol": 3.5,
                "intraday_from_open_pct": -3.6,
                "dollar_vol": 1_800_000_000.0,
                "side": "SHORT",
            },
            {
                "symbol": "TLT",
                "tod_rvol": 2.0,
                "intraday_from_open_pct": -0.9,
                "dollar_vol": 900_000_000.0,
                "side": "SHORT",
            },
            {
                "symbol": "IBIT",
                "tod_rvol": 3.1,
                "intraday_from_open_pct": 4.2,
                "dollar_vol": 1_100_000_000.0,
                "side": "LONG",
            },
            # Non-denylist tickers caught via SEC SIC 6722/6726/6221 and name regex
            {
                "symbol": "XABC",
                "tod_rvol": 5.0,
                "intraday_from_open_pct": 4.5,
                "dollar_vol": 120_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "XDEF",
                "tod_rvol": 4.8,
                "intraday_from_open_pct": 3.9,
                "dollar_vol": 110_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "XGHI",
                "tod_rvol": 4.7,
                "intraday_from_open_pct": 3.5,
                "dollar_vol": 100_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "ZFUN",
                "name": "Example Daily 2x Bull Fund",
                "tod_rvol": 6.0,
                "intraday_from_open_pct": 7.0,
                "dollar_vol": 150_000_000.0,
                "side": "LONG",
            },
        ],
        "early_stage_ignition_movers": [
            {
                "symbol": "NVDA",
                "tod_rvol": 4.25,
                "early_ignition_detected": True,
            },
            {
                "symbol": "MRNA",
                "tod_rvol": 3.1,
                "intraday_from_open_pct": 4.1,
                "dollar_vol": 95_000_000.0,
                "spread_bps": 3.2,
                "side": "BUY",
                "stage": "EARLY_STAGE_IGNITION",
                "vwap_dist_pct": 1.1,
            },
        ],
        "first_hint_unusual_volume_movers": [
            {
                "symbol": "NVDA",
                "hidden_volume_ratio": 2.35,
                "vol_buildup_ratio": 2.85,
                "darkpool_trf_ratio": 0.44,
                "mtf_sync_state": "STRONG_LONG",
                "mtf_alignment_score": 0.91,
            },
            {
                "symbol": "SMCI",
                "hidden_volume_ratio": 1.95,
                "vol_buildup_ratio": 2.20,
                "darkpool_trf_ratio": 0.37,
                "mtf_sync_state": "STRONG_SHORT",
                "mtf_alignment_score": -0.84,
            },
        ],
        "entries": [
            {
                "symbol": "NVDA",
                "dollar_vol": 850_000_000.0,
            },
            {
                "symbol": "RSP",
                "tod_rvol": 1.6,
                "intraday_from_open_pct": 0.62,
                "dollar_vol": 600_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "VIXY",
                "tod_rvol": 2.9,
                "intraday_from_open_pct": -3.40,
                "dollar_vol": 400_000_000.0,
                "side": "SHORT",
            },
        ],
    }
    (manifests / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(movers_doc), encoding="utf-8"
    )

    e2e_rows = pa.Table.from_pylist(
        [
            # NVDA LONG (2 prewall rows -> aggregated)
            {
                "symbol": "NVDA",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "LONG",
                "trades_count": 20,
                "win_rate": 0.60,
                "profit_factor": 2.10,
                "payoff_ratio": 1.75,
                "expectancy_usd": 120.0,
                "exit_cause_dist_json": json.dumps(
                    {"NN_TRAIL": 10, "KERNEL_STOP": 5, "FLIP_FLATTEN": 3, "EOD_FLATTEN": 2}
                ),
                "tearsheet_html_url": "http://127.0.0.1:8793/nvda_long.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/nvda-long-1",
            },
            {
                "symbol": "NVDA",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "LONG",
                "trades_count": 30,
                "win_rate": 0.70,
                "profit_factor": 2.60,
                "payoff_ratio": 2.00,
                "expectancy_usd": 170.0,
                "exit_cause_dist_json": json.dumps(
                    {"NN_TRAIL": 18, "KERNEL_STOP": 6, "FLIP_FLATTEN": 4, "EOD_FLATTEN": 2}
                ),
                "tearsheet_html_url": "http://127.0.0.1:8793/nvda_long.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/nvda-long-2",
            },
            # NVDA SHORT (opposite leg for auto-reverse context)
            {
                "symbol": "NVDA",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "SHORT",
                "trades_count": 15,
                "win_rate": 0.48,
                "profit_factor": 1.35,
                "payoff_ratio": 1.40,
                "expectancy_usd": 42.5,
                "exit_cause_dist_json": json.dumps(
                    {"NN_TRAIL": 6, "KERNEL_STOP": 5, "FLIP_FLATTEN": 2, "EOD_FLATTEN": 2}
                ),
                "tearsheet_html_url": "http://127.0.0.1:8793/nvda_short.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/nvda-short-1",
            },
            # POISON row: prewall_only=False MUST be strictly excluded!
            {
                "symbol": "NVDA",
                "prewall_only": False,
                "postwall_observational": False,
                "leg": "LONG",
                "trades_count": 9999,
                "win_rate": 0.99,
                "profit_factor": 99.0,
                "payoff_ratio": 50.0,
                "expectancy_usd": 99999.0,
                "exit_cause_dist_json": json.dumps(
                    {"NN_TRAIL": 9000, "KERNEL_STOP": 0, "FLIP_FLATTEN": 0, "EOD_FLATTEN": 999}
                ),
                "tearsheet_html_url": "http://127.0.0.1:8793/postwall_leak.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/postwall-leak",
            },
            # POISON row: postwall_observational=True MUST be excluded!
            {
                "symbol": "NVDA",
                "prewall_only": True,
                "postwall_observational": True,
                "leg": "SHORT",
                "trades_count": 8888,
                "win_rate": 0.98,
                "profit_factor": 88.0,
                "payoff_ratio": 44.0,
                "expectancy_usd": 88888.0,
                "exit_cause_dist_json": json.dumps({"NN_TRAIL": 8888}),
                "tearsheet_html_url": "http://127.0.0.1:8793/postwall_obs.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/postwall-obs",
            },
            # POISON row: leg="BOTH" MUST be excluded!
            {
                "symbol": "NVDA",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "BOTH",
                "trades_count": 777,
                "win_rate": 0.11,
                "profit_factor": 0.11,
                "payoff_ratio": 0.11,
                "expectancy_usd": -777.0,
                "exit_cause_dist_json": "{}",
                "tearsheet_html_url": "",
                "mlflow_run_url": "",
            },
            # SMCI SHORT (matched) and LONG (opposite)
            {
                "symbol": "SMCI",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "SHORT",
                "trades_count": 24,
                "win_rate": 0.58,
                "profit_factor": 1.95,
                "payoff_ratio": 1.65,
                "expectancy_usd": 88.0,
                "exit_cause_dist_json": json.dumps(
                    {"NN_TRAIL": 11, "KERNEL_STOP": 7, "FLIP_FLATTEN": 4, "EOD_FLATTEN": 2}
                ),
                "tearsheet_html_url": "http://127.0.0.1:8793/smci_short.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/smci-short-1",
            },
            {
                "symbol": "SMCI",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "LONG",
                "trades_count": 18,
                "win_rate": 0.52,
                "profit_factor": 1.45,
                "payoff_ratio": 1.38,
                "expectancy_usd": 35.0,
                "exit_cause_dist_json": json.dumps(
                    {"NN_TRAIL": 8, "KERNEL_STOP": 6, "FLIP_FLATTEN": 3, "EOD_FLATTEN": 1}
                ),
                "tearsheet_html_url": "http://127.0.0.1:8793/smci_long.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/smci-long-1",
            },
        ]
    )
    pq.write_table(e2e_rows, manifests / "persymbol_e2e_2020_2026_rows.parquet")

    playback_doc = {
        "schema_version": "tier0.persymbol-mtf-playback-quality.v1",
        "generated_at_utc": _iso_utc(now - timedelta(hours=1)),
        "prewall_cutoff_iso": "2026-10-15",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "per_symbol_profiles": {
            "NVDA": {
                "history_tier": "DEEP_CORE",
                "symbol_quality_score": 0.9125,
                "opportunity_confidence": 0.885,
                "early_extreme_volume_events": 46,
                "early_extreme_volume_win_1r": 0.674,
                "ignition_stop_survival_rate": 0.782,
                "climax_reverse_win_1r": 0.615,
                "scarcity_penalized": False,
                "recommended_auto_leverage_tier": "STAGE2_MARGIN_2X",
            },
            "SMCI": {
                "history_tier": "MODERATE",
                "symbol_quality_score": 0.741,
                "opportunity_confidence": 0.71,
                "early_extreme_volume_events": 19,
                "early_extreme_volume_win_1r": 0.579,
                "ignition_stop_survival_rate": 0.684,
                "climax_reverse_win_1r": 0.642,
                "scarcity_penalized": True,
                "recommended_auto_leverage_tier": "BASE_1X",
            },
        },
    }
    (manifests / "persymbol_mtf_volume_playback_quality_manifest.json").write_text(
        json.dumps(playback_doc), encoding="utf-8"
    )

    if include_sec_symbols:
        pub_dir = data_root / "prewall-lake" / "public-tables"
        pub_dir.mkdir(parents=True, exist_ok=True)
        sec_tbl = pa.Table.from_pylist(
            [
                {
                    "symbol": "NVDA",
                    "sic": "3674",
                    "name": "NVIDIA Corp",
                    "entity_type": "operating",
                },
                {
                    "symbol": "SMCI",
                    "sic": "3571",
                    "name": "Super Micro Computer, Inc.",
                    "entity_type": "operating",
                },
                {
                    "symbol": "MRNA",
                    "sic": "2836",
                    "name": "Moderna, Inc.",
                    "entity_type": "operating",
                },
                {
                    "symbol": "XABC",
                    "sic": "6722",
                    "name": "Alpha Management Investment Corp",
                    "entity_type": "investment",
                },
                {
                    "symbol": "XDEF",
                    "sic": "6726",
                    "name": "Beta Unit Investment Vehicle",
                    "entity_type": "investment",
                },
                {
                    "symbol": "XGHI",
                    "sic": "6221",
                    "name": "Gamma Commodity Pool LP",
                    "entity_type": "commodity",
                },
            ]
        )
        pq.write_table(sec_tbl, pub_dir / "sec_symbols.parquet")


def test_pure_single_stock_zero_etf_filter_and_macro_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0 ETFs/ETPs/trusts/SIC-6722/6726/6221 in candidates; benchmarks stay strictly in banner."""
    _write_sample_fixture(tmp_path, include_sec_symbols=True)
    harness, ctx = _load_scratchpad(tmp_path, monkeypatch)

    # Verify 60s refresh control configuration
    assert len(harness.refresh_calls) == 1
    assert harness.refresh_calls[0]["options"] == ["60s", "5m"]
    assert harness.refresh_calls[0]["default_interval"] == "60s"

    snap = ctx["build_snapshot"](data_root=tmp_path)
    assert snap["status"] == "OK"
    rows = snap["table"].to_pylist()
    symbols = [r["symbol"] for r in rows]

    # Only pure single stocks survive; all ETFs/ETPs/trusts & SIC 6722/6726/6221 are excluded.
    assert set(symbols) == {"NVDA", "SMCI", "MRNA"}
    for forbidden in (
        "SPY",
        "QQQ",
        "SOXX",
        "RSP",
        "VIXY",
        "TQQQ",
        "SQQQ",
        "TLT",
        "IBIT",
        "XABC",
        "XDEF",
        "XGHI",
        "ZFUN",
    ):
        assert forbidden not in symbols, f"{forbidden} leaked into pure-stock candidates"

    assert snap["provenance"]["sec_symbols_loaded"] is True
    assert snap["provenance"]["excluded_etf_count"] == 13
    assert snap["provenance"]["pure_stock_count"] == 3

    # Macro banner surfaces SPY/QQQ/SOXX/RSP/VIXY cleanly without leaking into candidate table.
    macro_banner = ctx["format_macro"](snap["macro_regime"])
    assert macro_banner is not None
    assert "BULL" in macro_banner
    for bm in ("SPY", "QQQ", "SOXX", "RSP", "VIXY"):
        assert bm in macro_banner

    # Missing sec_symbols.parquet fails closed: DEGRADED, 0 pure-stock leaks, non-CS unverified.
    no_sec_root = tmp_path / "no_sec"
    _write_sample_fixture(no_sec_root, include_sec_symbols=False)
    snap_no_sec = ctx["build_snapshot"](data_root=no_sec_root)
    assert snap_no_sec["status"] == "DEGRADED"
    assert snap_no_sec["provenance"]["sec_symbols_loaded"] is False
    assert snap_no_sec["provenance"]["sec_symbols_status"] == "degraded"
    no_sec_syms = {r["symbol"] for r in snap_no_sec["table"].to_pylist()}
    assert no_sec_syms == set()
    for etf in ("SPY", "QQQ", "SOXX", "RSP", "VIXY", "TQQQ", "SQQQ", "TLT", "IBIT", "ZFUN"):
        assert etf not in no_sec_syms
    assert {"NVDA", "SMCI", "MRNA"}.issubset(set(snap_no_sec["provenance"]["unverified_symbols"]))


def test_prewall_only_enforcement_side_by_side_join_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforces prewall_only=TRUE, LONG/SHORT join, exit causes, MTF playback, and cutoff."""
    _write_sample_fixture(tmp_path, include_sec_symbols=True)
    harness, ctx = _load_scratchpad(tmp_path, monkeypatch)

    (live_snap,) = ctx["display_cell"](
        ctx["build_snapshot"],
        ctx["format_macro"],
        ctx["format_provenance"],
        ctx["live_min_dollar_vol"],
        ctx["live_refresh"],
        ctx["live_side_filter"],
        ctx["mo"],
    )
    assert live_snap["status"] == "OK"
    assert len(harness.tables) == 1

    # Explicit prewall_cutoff_iso provenance banner is rendered via native plain_text callouts.
    assert any("prewall_cutoff_iso" in txt and "2026-10-15" in txt for txt in harness.plain_texts)
    assert any("BULL" in txt and "SPY" in txt and "VIXY" in txt for txt in harness.plain_texts)

    by_sym = {r["symbol"]: r for r in live_snap["table"].to_pylist()}
    nvda = by_sym["NVDA"]
    # Union & deduplication across all 4 mover buckets
    assert nvda["source_buckets"] == "full_market,early_ignition,first_hint,entries"
    assert nvda["tod_rvol"] == pytest.approx(4.25)
    assert nvda["intraday_from_open_pct"] == pytest.approx(5.4)
    assert nvda["dollar_vol"] == pytest.approx(850_000_000.0)
    assert nvda["spread_bps"] == pytest.approx(1.8)
    assert nvda["vwap_dist_pct"] == pytest.approx(1.9)
    assert nvda["early_ignition_detected"] is True
    assert nvda["hidden_volume_ratio"] == pytest.approx(2.35)
    assert nvda["vol_buildup_ratio"] == pytest.approx(2.85)
    assert nvda["darkpool_trf_ratio"] == pytest.approx(0.44)
    assert nvda["mtf_sync_state"] == "STRONG_LONG"
    assert nvda["mtf_alignment_score"] == pytest.approx(0.91)

    # Pre-wall LONG aggregation (20+30=50 trades; poison prewall_only=False 9999 row excluded!)
    assert nvda["matched_leg"] == "LONG"
    assert nvda["matched_trades_count"] == 50
    assert nvda["matched_win_rate"] == pytest.approx(0.66, abs=1e-4)
    assert nvda["matched_profit_factor"] == pytest.approx(2.40, abs=1e-4)
    assert nvda["matched_payoff_ratio"] == pytest.approx(1.90, abs=1e-4)
    assert nvda["matched_expectancy_usd"] == pytest.approx(150.0, abs=1e-4)
    assert nvda["matched_exit_nn_trail"] == 28
    assert nvda["matched_exit_kernel_stop"] == 11
    assert nvda["matched_exit_flip_flatten"] == 7
    assert nvda["matched_exit_eod_flatten"] == 4
    assert nvda["matched_tearsheet_html_url"] == "http://127.0.0.1:8793/nvda_long.html"
    assert nvda["matched_mlflow_run_url"] == "http://127.0.0.1:5000/#/runs/nvda-long-2"

    # Opposite leg (SHORT) side-by-side for auto-reverse context (postwall_observational excluded!)
    assert nvda["opposite_leg"] == "SHORT"
    assert nvda["opposite_trades_count"] == 15
    assert nvda["opposite_win_rate"] == pytest.approx(0.48, abs=1e-4)
    assert nvda["opposite_profit_factor"] == pytest.approx(1.35, abs=1e-4)
    assert nvda["opposite_payoff_ratio"] == pytest.approx(1.40, abs=1e-4)
    assert nvda["opposite_expectancy_usd"] == pytest.approx(42.5, abs=1e-4)
    assert nvda["opposite_exit_nn_trail"] == 6
    assert nvda["opposite_exit_kernel_stop"] == 5
    assert nvda["opposite_exit_flip_flatten"] == 2
    assert nvda["opposite_exit_eod_flatten"] == 2
    assert nvda["opposite_tearsheet_html_url"] == "http://127.0.0.1:8793/nvda_short.html"

    # MTF playback quality profile join
    assert nvda["history_tier"] == "DEEP_CORE"
    assert nvda["symbol_quality_score"] == pytest.approx(0.9125)
    assert nvda["opportunity_confidence"] == pytest.approx(0.885)
    assert nvda["early_extreme_volume_events"] == 46
    assert nvda["early_extreme_volume_win_1r"] == pytest.approx(0.674)
    assert nvda["ignition_stop_survival_rate"] == pytest.approx(0.782)
    assert nvda["climax_reverse_win_1r"] == pytest.approx(0.615)
    assert nvda["scarcity_penalized"] is False
    assert nvda["recommended_auto_leverage_tier"] == "STAGE2_MARGIN_2X"

    # SHORT live mover flips matched_leg=SHORT and opposite_leg=LONG
    smci = by_sym["SMCI"]
    assert smci["side"] == "SHORT"
    assert smci["matched_leg"] == "SHORT"
    assert smci["matched_trades_count"] == 24
    assert smci["opposite_leg"] == "LONG"
    assert smci["opposite_trades_count"] == 18
    assert smci["scarcity_penalized"] is True

    # Side & min_dollar_vol UI filters
    short_only = ctx["build_snapshot"](data_root=tmp_path, side_filter="SHORT")
    assert [r["symbol"] for r in short_only["table"].to_pylist()] == ["SMCI"]

    high_dvol = ctx["build_snapshot"](data_root=tmp_path, min_dollar_vol=500_000_000.0)
    assert [r["symbol"] for r in high_dvol["table"].to_pylist()] == ["NVDA"]


def test_bounded_duckdb_guards_graceful_degradation_and_zero_quarantine_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforces DuckDB lock guards, survives missing/malformed inputs, zero quarantined reads."""
    # 1. Static source boundary checks: zero quarantined manifest refs, zero tier0_sota imports,
    #    zero banned mo.md()/marimo.md() calls, and zero duplicate non-underscore cell definitions.
    src = SCRATCHPAD_PATH.read_text(encoding="utf-8")
    for q_name in QUARANTINED_MANIFESTS:
        assert q_name not in src, f"Quarantined manifest referenced in scratchpad.py: {q_name}"
    assert "tier0_sota" not in src
    assert "mo.md(" not in src
    assert "marimo.md(" not in src

    tree = ast.parse(src)
    cell_defs: dict[str, list[int]] = {}
    cell_idx = 0
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(
            isinstance(d, ast.Attribute) and d.attr == "cell" for d in node.decorator_list
        ):
            for stmt in node.body:
                names: list[str] = []
                if isinstance(stmt, ast.Import):
                    names = [a.asname or a.name.split(".")[0] for a in stmt.names]
                elif isinstance(stmt, ast.ImportFrom):
                    names = [a.asname or a.name for a in stmt.names]
                elif isinstance(stmt, ast.FunctionDef):
                    names = [stmt.name]
                elif isinstance(stmt, ast.Assign):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name):
                            names.append(tgt.id)
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    names = [stmt.target.id]
                for nm in names:
                    if not nm.startswith("_"):
                        cell_defs.setdefault(nm, []).append(cell_idx)
            cell_idx += 1
    dups = {k: v for k, v in cell_defs.items() if len(v) > 1}
    assert not dups, f"Duplicate non-private marimo cell definitions: {dups}"

    # 2. Plant all 3 quarantined manifests and spy on Path.read_text to prove they are NEVER read.
    _write_sample_fixture(tmp_path, include_sec_symbols=True)
    manifests = tmp_path / "manifests"
    for q_name in QUARANTINED_MANIFESTS:
        (manifests / q_name).write_text('{"quarantined": true}\n', encoding="utf-8")

    read_paths: list[str] = []
    orig_read_text = Path.read_text

    def _spy_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        read_paths.append(self.name)
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", _spy_read_text)
    harness, ctx = _load_scratchpad(tmp_path, monkeypatch)

    snap = ctx["build_snapshot"](data_root=tmp_path)
    assert snap["status"] == "OK"
    for q_name in QUARANTINED_MANIFESTS:
        assert q_name not in read_paths, f"Quarantined manifest was read: {q_name}"

    # 3. Verify bounded DuckDB 2.0.1 sandbox guards on the actual join connection.
    guards = snap["provenance"]["duckdb_settings"]
    assert guards["enable_external_access"] is False
    assert guards["python_enable_replacements"] is False
    assert guards["lock_configuration"] is True

    # 4. Graceful degradation: missing directory -> DEGRADED, 0 rows, no crash.
    empty_root = tmp_path / "missing_all"
    empty_root.mkdir()
    snap_missing = ctx["build_snapshot"](data_root=empty_root)
    assert snap_missing["status"] == "DEGRADED"
    assert snap_missing["table"].num_rows == 0
    assert len(snap_missing["warnings"]) == 4
    assert "UNAVAILABLE" in ctx["format_provenance"](snap_missing["provenance"])

    # 5. Graceful degradation: mid-rotation truncated JSON + empty JSON + corrupt parquet.
    rot_root = tmp_path / "mid_rotation"
    rot_manifests = rot_root / "manifests"
    rot_manifests.mkdir(parents=True)
    (rot_manifests / "live_whole_market_movers_manifest.json").write_text(
        '{"full_market_top_movers": [{"symbol": "NVDA"', encoding="utf-8"
    )
    (rot_manifests / "persymbol_mtf_volume_playback_quality_manifest.json").write_text(
        "", encoding="utf-8"
    )
    (rot_manifests / "persymbol_e2e_2020_2026_rows.parquet").write_bytes(b"NOT_A_PARQUET")
    snap_rot = ctx["build_snapshot"](data_root=rot_root)
    assert snap_rot["status"] == "DEGRADED"
    assert snap_rot["table"].num_rows == 0
    assert len(snap_rot["warnings"]) == 4

    # Verify display cell renders graceful warning & empty callout without crashing.
    monkeypatch.setenv("TIER0_DATA_ROOT", str(rot_root))
    (rot_live_snap,) = ctx["display_cell"](
        ctx["build_snapshot"],
        ctx["format_macro"],
        ctx["format_provenance"],
        ctx["live_min_dollar_vol"],
        ctx["live_refresh"],
        ctx["live_side_filter"],
        ctx["mo"],
    )
    assert rot_live_snap["status"] == "DEGRADED"
    assert any(kind == "warn" for _, kind in harness.callouts)


def test_finding_3a_playback_prewall_pit_and_quarantine_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 3a: playback receipt violations fail closed with DEGRADED + 0 playback rows."""
    now = datetime(2026, 12, 7, 16, 0, 0, tzinfo=UTC)
    _write_sample_fixture(tmp_path, include_sec_symbols=True, now_utc=now)
    _, ctx = _load_scratchpad(tmp_path, monkeypatch)

    # Genuine passing control 1: exact boundary prewall_cutoff_iso == 2026-10-15
    ok_snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert ok_snap["status"] == "OK"
    assert ok_snap["warnings"] == []
    assert ok_snap["provenance"]["playback_symbol_count"] == 2
    nvda_ok = {r["symbol"]: r for r in ok_snap["table"].to_pylist()}["NVDA"]
    assert nvda_ok["history_tier"] == "DEEP_CORE"
    assert nvda_ok["symbol_quality_score"] == pytest.approx(0.9125)

    pb_path = tmp_path / "manifests" / "persymbol_mtf_volume_playback_quality_manifest.json"
    base_pb = json.loads(pb_path.read_text(encoding="utf-8"))

    # Genuine passing control 2: earlier pre-wall date <= 2026-10-15 + explicit quarantined=False
    earlier_pb = {**base_pb, "prewall_cutoff_iso": "2026-10-14", "quarantined": False}
    pb_path.write_text(json.dumps(earlier_pb), encoding="utf-8")
    ok_earlier = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert ok_earlier["status"] == "OK"
    assert ok_earlier["warnings"] == []
    assert ok_earlier["provenance"]["playback_symbol_count"] == 2

    # Negative fixtures: every violation MUST fail closed (DEGRADED, warning, 0 playback rows)
    violations: list[tuple[str, dict[str, Any], str]] = [
        (
            "missing_cutoff",
            {k: v for k, v in base_pb.items() if k != "prewall_cutoff_iso"},
            "prewall_cutoff_iso",
        ),
        (
            "blank_cutoff",
            {**base_pb, "prewall_cutoff_iso": "   "},
            "prewall_cutoff_iso",
        ),
        (
            "postwall_cutoff",
            {**base_pb, "prewall_cutoff_iso": "2026-10-16"},
            "2026-10-15",
        ),
        (
            "invalid_cutoff",
            {**base_pb, "prewall_cutoff_iso": "not-a-date"},
            "prewall_cutoff_iso",
        ),
        (
            "strict_causal_pit_false",
            {**base_pb, "strict_causal_pit": False},
            "strict_causal_pit",
        ),
        (
            "strict_causal_pit_missing",
            {k: v for k, v in base_pb.items() if k != "strict_causal_pit"},
            "strict_causal_pit",
        ),
        (
            "strict_causal_pit_non_bool",
            {**base_pb, "strict_causal_pit": "true"},
            "strict_causal_pit",
        ),
        (
            "zero_postwall_data_false",
            {**base_pb, "zero_postwall_data": False},
            "zero_postwall_data",
        ),
        (
            "zero_postwall_data_missing",
            {k: v for k, v in base_pb.items() if k != "zero_postwall_data"},
            "zero_postwall_data",
        ),
        (
            "zero_postwall_data_non_bool",
            {**base_pb, "zero_postwall_data": 1},
            "zero_postwall_data",
        ),
        (
            "quarantined_status_marker",
            {**base_pb, "status": "QUARANTINED_POSTWALL_LEAK"},
            "quarantine marker",
        ),
        (
            "quarantined_bool_flag",
            {**base_pb, "quarantined": True},
            "quarantine marker",
        ),
        (
            "quarantined_nested_profile_marker",
            {
                **base_pb,
                "per_symbol_profiles": {
                    **base_pb["per_symbol_profiles"],
                    "NVDA": {
                        **base_pb["per_symbol_profiles"]["NVDA"],
                        "history_tier": "QUARANTINED_THIN",
                    },
                },
            },
            "quarantine marker",
        ),
    ]
    for case_name, bad_doc, expected_substr in violations:
        pb_path.write_text(json.dumps(bad_doc), encoding="utf-8")
        snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
        assert snap["status"] == "DEGRADED", f"{case_name}: expected DEGRADED"
        assert snap["provenance"]["playback_symbol_count"] == 0, (
            f"{case_name}: expected empty playback rows"
        )
        assert any(expected_substr in w for w in snap["warnings"]), (
            f"{case_name}: missing warning containing {expected_substr!r}: {snap['warnings']}"
        )
        by_sym = {r["symbol"]: r for r in snap["table"].to_pylist()}
        assert by_sym["NVDA"]["history_tier"] is None, f"{case_name}: leaked playback history_tier"
        assert by_sym["NVDA"]["symbol_quality_score"] is None, (
            f"{case_name}: leaked playback quality score"
        )


def test_finding_3b_timestamp_freshness_monotonicity_and_movers_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 3b: timestamp freshness/monotonicity + schema-absent {} vs passing EMPTY/OK."""
    now = datetime(2026, 12, 7, 16, 0, 0, tzinfo=UTC)
    _write_sample_fixture(tmp_path, include_sec_symbols=True, now_utc=now)
    _, ctx = _load_scratchpad(tmp_path, monkeypatch)

    movers_path = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    pb_path = tmp_path / "manifests" / "persymbol_mtf_volume_playback_quality_manifest.json"
    base_movers = json.loads(movers_path.read_text(encoding="utf-8"))
    base_pb = json.loads(pb_path.read_text(encoding="utf-8"))

    # Passing OK control
    ok_snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert ok_snap["status"] == "OK"
    assert ok_snap["warnings"] == []
    assert ok_snap["table"].num_rows == 3

    # Passing EMPTY control: valid receipt metadata + all required bucket keys as empty lists
    empty_valid_movers = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": _iso_utc(now - timedelta(seconds=15)),
        "macro_regime": {"regime_label": "NEUTRAL"},
        "full_market_top_movers": [],
        "early_stage_ignition_movers": [],
        "first_hint_unusual_volume_movers": [],
        "entries": [],
    }
    movers_path.write_text(json.dumps(empty_valid_movers), encoding="utf-8")
    empty_snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert empty_snap["status"] == "EMPTY"
    assert empty_snap["warnings"] == []
    assert empty_snap["table"].num_rows == 0

    # Negative: schema-absent {} movers JSON -> DEGRADED with explicit warnings
    movers_path.write_text("{}", encoding="utf-8")
    absent_snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert absent_snap["status"] == "DEGRADED"
    assert absent_snap["table"].num_rows == 0
    assert any("generated_at_utc" in w for w in absent_snap["warnings"])
    assert any("required mover bucket keys" in w for w in absent_snap["warnings"])

    # Negative: valid timestamp but missing required mover bucket keys -> DEGRADED
    movers_path.write_text(
        json.dumps({"generated_at_utc": _iso_utc(now - timedelta(seconds=10))}),
        encoding="utf-8",
    )
    missing_buckets_snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert missing_buckets_snap["status"] == "DEGRADED"
    assert missing_buckets_snap["table"].num_rows == 0
    assert any("required mover bucket keys" in w for w in missing_buckets_snap["warnings"])

    # Negative: movers generated_at_utc violations (missing, blank, unparseable, stale, future)
    movers_ts_cases: list[tuple[str, dict[str, Any], str]] = [
        (
            "movers_missing_ts",
            {k: v for k, v in base_movers.items() if k != "generated_at_utc"},
            "missing/blank generated_at_utc",
        ),
        (
            "movers_blank_ts",
            {**base_movers, "generated_at_utc": "   "},
            "missing/blank generated_at_utc",
        ),
        (
            "movers_unparseable_ts",
            {**base_movers, "generated_at_utc": "not-a-timestamp"},
            "unparseable generated_at_utc",
        ),
        (
            "movers_naive_ts",
            {**base_movers, "generated_at_utc": "2026-12-07T15:59:30"},
            "unparseable generated_at_utc",
        ),
        (
            "movers_stale_ts",
            {**base_movers, "generated_at_utc": _iso_utc(now - timedelta(seconds=600))},
            "stale generated_at_utc",
        ),
        (
            "movers_future_ts",
            {**base_movers, "generated_at_utc": _iso_utc(now + timedelta(seconds=5))},
            "future-dated generated_at_utc",
        ),
    ]
    for case_name, bad_doc, expected_substr in movers_ts_cases:
        movers_path.write_text(json.dumps(bad_doc), encoding="utf-8")
        snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
        assert snap["status"] == "DEGRADED", f"{case_name}: expected DEGRADED"
        assert snap["table"].num_rows == 0, f"{case_name}: expected fail-closed 0 rows"
        assert any(expected_substr in w for w in snap["warnings"]), (
            f"{case_name}: expected {expected_substr!r} in {snap['warnings']}"
        )

    # Negative: non-monotonic movers timestamp regression vs previous watermark
    movers_path.write_text(json.dumps(base_movers), encoding="utf-8")
    reg_snap = ctx["build_snapshot"](
        data_root=tmp_path,
        now_utc=now,
        min_movers_generated_at_utc=_iso_utc(now - timedelta(seconds=10)),
    )
    assert reg_snap["status"] == "DEGRADED"
    assert reg_snap["table"].num_rows == 0
    assert any("non-monotonic generated_at_utc" in w for w in reg_snap["warnings"])

    # Negative: playback generated_at_utc violations (missing, blank, unparseable, stale, future)
    pb_ts_cases: list[tuple[str, dict[str, Any], str]] = [
        (
            "pb_missing_ts",
            {k: v for k, v in base_pb.items() if k != "generated_at_utc"},
            "missing/blank generated_at_utc",
        ),
        (
            "pb_blank_ts",
            {**base_pb, "generated_at_utc": ""},
            "missing/blank generated_at_utc",
        ),
        (
            "pb_unparseable_ts",
            {**base_pb, "generated_at_utc": "2026-10-15"},
            "unparseable generated_at_utc",
        ),
        (
            "pb_stale_ts",
            {**base_pb, "generated_at_utc": _iso_utc(now - timedelta(days=8))},
            "stale generated_at_utc",
        ),
        (
            "pb_future_ts",
            {**base_pb, "generated_at_utc": _iso_utc(now + timedelta(seconds=10))},
            "future-dated generated_at_utc",
        ),
    ]
    for case_name, bad_pb, expected_substr in pb_ts_cases:
        pb_path.write_text(json.dumps(bad_pb), encoding="utf-8")
        snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
        assert snap["status"] == "DEGRADED", f"{case_name}: expected DEGRADED"
        assert snap["provenance"]["playback_symbol_count"] == 0
        assert any(expected_substr in w for w in snap["warnings"]), (
            f"{case_name}: expected {expected_substr!r} in {snap['warnings']}"
        )

    # Negative: non-monotonic playback timestamp regression vs previous watermark
    pb_path.write_text(json.dumps(base_pb), encoding="utf-8")
    pb_reg_snap = ctx["build_snapshot"](
        data_root=tmp_path,
        now_utc=now,
        min_playback_generated_at_utc=_iso_utc(now - timedelta(minutes=10)),
    )
    assert pb_reg_snap["status"] == "DEGRADED"
    assert pb_reg_snap["provenance"]["playback_symbol_count"] == 0
    assert any("non-monotonic generated_at_utc" in w for w in pb_reg_snap["warnings"])


def test_finding_3c_sec_symbols_optional_absent_vs_present_corrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finding 3c: absent sec_symbols.parquet is optional-clean; corrupt/bad schema degrades."""
    now = datetime(2026, 12, 7, 16, 0, 0, tzinfo=UTC)
    valid_root = tmp_path / "valid"
    _write_sample_fixture(valid_root, include_sec_symbols=True, now_utc=now)
    _, ctx = _load_scratchpad(valid_root, monkeypatch)

    # Passing control 1: valid sec_symbols.parquet -> OK, 0 warnings, loaded
    snap_valid = ctx["build_snapshot"](data_root=valid_root, now_utc=now)
    assert snap_valid["status"] == "OK"
    assert snap_valid["warnings"] == []
    assert snap_valid["provenance"]["sec_symbols_loaded"] is True
    assert snap_valid["provenance"]["sec_symbols_status"] == "loaded"

    # Fail-closed control 2: absent sec_symbols.parquet -> DEGRADED, warning, degraded status
    absent_root = tmp_path / "absent"
    _write_sample_fixture(absent_root, include_sec_symbols=False, now_utc=now)
    snap_absent = ctx["build_snapshot"](data_root=absent_root, now_utc=now)
    assert snap_absent["status"] == "DEGRADED"
    assert snap_absent["provenance"]["sec_symbols_loaded"] is False
    assert snap_absent["provenance"]["sec_symbols_status"] == "degraded"
    assert any("sec_symbols.parquet missing" in w for w in snap_absent["warnings"])
    assert snap_absent["table"].num_rows == 0

    # Negative fixture 1: present but corrupt/unreadable sec_symbols.parquet -> DEGRADED
    corrupt_root = tmp_path / "corrupt"
    _write_sample_fixture(corrupt_root, include_sec_symbols=False, now_utc=now)
    corrupt_sec = corrupt_root / "prewall-lake" / "public-tables" / "sec_symbols.parquet"
    corrupt_sec.parent.mkdir(parents=True, exist_ok=True)
    corrupt_sec.write_bytes(b"NOT_A_VALID_PARQUET_FILE")
    snap_corrupt = ctx["build_snapshot"](data_root=corrupt_root, now_utc=now)
    assert snap_corrupt["status"] == "DEGRADED"
    assert snap_corrupt["provenance"]["sec_symbols_loaded"] is False
    assert snap_corrupt["provenance"]["sec_symbols_status"] == "degraded"
    assert any("sec_symbols.parquet unreadable" in w for w in snap_corrupt["warnings"])

    # Negative fixture 2: present valid parquet lacking required 'symbol' column -> DEGRADED
    missing_col_root = tmp_path / "missing_col"
    _write_sample_fixture(missing_col_root, include_sec_symbols=False, now_utc=now)
    bad_sec = missing_col_root / "prewall-lake" / "public-tables" / "sec_symbols.parquet"
    bad_sec.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist([{"ticker": "NVDA", "sic": "3674", "name": "NVIDIA Corp"}]),
        bad_sec,
    )
    snap_missing_col = ctx["build_snapshot"](data_root=missing_col_root, now_utc=now)
    assert snap_missing_col["status"] == "DEGRADED"
    assert snap_missing_col["provenance"]["sec_symbols_loaded"] is False
    assert snap_missing_col["provenance"]["sec_symbols_status"] == "degraded"
    assert any("missing required 'symbol' column" in w for w in snap_missing_col["warnings"])


def test_p1_1_fail_closed_unverified_sec_absent_leveraged_etfs_and_explicit_asset_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-1: Bare non-denylisted 2X ETFs absent from sec_symbols fail closed and surface."""
    now = datetime.now(UTC)
    _write_sample_fixture(tmp_path, include_sec_symbols=True, now_utc=now)

    movers_path = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    movers_doc = json.loads(movers_path.read_text(encoding="utf-8"))
    movers_doc["full_market_top_movers"].extend(
        [
            # Bare non-denylisted BATS 2X leveraged ETFs absent from sec_symbols & lacking metadata
            {
                "symbol": "CWVX",
                "tod_rvol": 7.5,
                "intraday_from_open_pct": 12.4,
                "dollar_vol": 180_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "SNXX",
                "tod_rvol": 6.8,
                "intraday_from_open_pct": 9.1,
                "dollar_vol": 140_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "CRDU",
                "tod_rvol": 6.2,
                "intraday_from_open_pct": 8.7,
                "dollar_vol": 130_000_000.0,
                "side": "LONG",
            },
            # Explicit upstream asset_type="CS" allowed even when SEC-absent (e.g. brand-new IPO)
            {
                "symbol": "NEWIPO",
                "asset_type": "CS",
                "tod_rvol": 5.2,
                "intraday_from_open_pct": 6.0,
                "dollar_vol": 160_000_000.0,
                "side": "LONG",
            },
            # Explicit upstream asset_type="ETF" excluded as ETF (not unverified)
            {
                "symbol": "EXET",
                "asset_type": "ETF",
                "tod_rvol": 5.5,
                "intraday_from_open_pct": 5.0,
                "dollar_vol": 150_000_000.0,
                "side": "LONG",
            },
        ]
    )
    movers_path.write_text(json.dumps(movers_doc), encoding="utf-8")

    harness, ctx = _load_scratchpad(tmp_path, monkeypatch)
    is_pure = ctx["is_pure_single_stock"]
    sec_index = {"NVDA": ("3674", "NVIDIA Corp", "operating")}

    for bare_etf in ("CWVX", "SNXX", "CRDU"):
        assert is_pure(bare_etf, {"tod_rvol": 7.0}, sec_index) is False
    assert is_pure("NEWIPO", {"asset_type": "CS"}, sec_index) is True
    assert is_pure("EXET", {"asset_type": "ETF"}, sec_index) is False

    snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert snap["status"] == "OK"
    table_syms = {r["symbol"] for r in snap["table"].to_pylist()}
    assert table_syms == {"NVDA", "SMCI", "MRNA", "NEWIPO"}
    for bare_etf in ("CWVX", "SNXX", "CRDU", "EXET"):
        assert bare_etf not in table_syms

    prov = snap["provenance"]
    assert prov["unverified_symbol_count"] == 3
    assert prov["unverified_symbols"] == ["CRDU", "CWVX", "SNXX"]
    assert prov["excluded_etf_count"] == 14  # 13 baseline ETFs + EXET

    banner = ctx["format_provenance"](prov)
    assert "Unverified SEC-absent: 3 [CRDU, CWVX, SNXX]" in banner

    # Display cell surfaces unverified symbols separately in native plain_text callout
    ctx["display_cell"](
        ctx["build_snapshot"],
        ctx["format_macro"],
        ctx["format_provenance"],
        ctx["live_min_dollar_vol"],
        ctx["live_refresh"],
        ctx["live_side_filter"],
        ctx["mo"],
    )
    assert any(
        "Unverified SEC-absent" in txt and "CRDU" in txt and "CWVX" in txt and "SNXX" in txt
        for txt in harness.plain_texts
    )


def test_p2_1_sec_verified_operating_companies_not_falsely_excluded_as_etfs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-1: NTRS, IVZ, WT, VNO, FRT pass pure-stock filter while real ETFs stay excluded."""
    now = datetime(2026, 12, 7, 16, 0, 0, tzinfo=UTC)
    _write_sample_fixture(tmp_path, include_sec_symbols=True, now_utc=now)

    sec_path = tmp_path / "prewall-lake" / "public-tables" / "sec_symbols.parquet"
    sec_rows = pq.read_table(sec_path).to_pylist()
    operating_fixtures = [
        {
            "symbol": "NTRS",
            "sic": "6022",
            "name": "Northern Trust Corp",
            "entity_type": "operating",
        },
        {"symbol": "IVZ", "sic": "6282", "name": "Invesco Ltd.", "entity_type": "operating"},
        {"symbol": "WT", "sic": "6282", "name": "WisdomTree, Inc.", "entity_type": "operating"},
        {
            "symbol": "VNO",
            "sic": "6798",
            "name": "Vornado Realty Trust",
            "entity_type": "operating",
        },
        {
            "symbol": "FRT",
            "sic": "6798",
            "name": "Federal Realty Investment Trust",
            "entity_type": "operating",
        },
    ]
    pq.write_table(pa.Table.from_pylist([*sec_rows, *operating_fixtures]), sec_path)

    movers_path = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    movers_doc = json.loads(movers_path.read_text(encoding="utf-8"))
    movers_doc["full_market_top_movers"].extend(
        [
            {
                "symbol": item["symbol"],
                "name": item["name"],
                "tod_rvol": 3.5,
                "intraday_from_open_pct": 2.4,
                "dollar_vol": 120_000_000.0,
                "side": "LONG",
            }
            for item in operating_fixtures
        ]
        + [
            # Genuine issuer-named ETF/Trust products MUST still be excluded
            {
                "symbol": "IVET",
                "name": "Invesco Solar ETF",
                "tod_rvol": 4.0,
                "intraday_from_open_pct": 3.0,
                "dollar_vol": 90_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "WCLD",
                "name": "WisdomTree Cloud Computing Fund",
                "tod_rvol": 4.1,
                "intraday_from_open_pct": 3.1,
                "dollar_vol": 85_000_000.0,
                "side": "LONG",
            },
            {
                "symbol": "PHYS",
                "name": "Sprott Physical Gold Trust",
                "tod_rvol": 3.2,
                "intraday_from_open_pct": 1.2,
                "dollar_vol": 110_000_000.0,
                "side": "LONG",
            },
        ]
    )
    movers_path.write_text(json.dumps(movers_doc), encoding="utf-8")

    _, ctx = _load_scratchpad(tmp_path, monkeypatch)
    is_pure = ctx["is_pure_single_stock"]
    sec_index = {
        item["symbol"]: (item["sic"], item["name"], item["entity_type"])
        for item in operating_fixtures
    }

    for item in operating_fixtures:
        assert is_pure(item["symbol"], {"name": item["name"]}, sec_index) is True
        assert is_pure(item["symbol"], {"name": item["name"], "asset_type": "CS"}, None) is True
        assert is_pure(item["symbol"], {"name": item["name"]}, None) is False

    assert is_pure("IVET", {"name": "Invesco Solar ETF"}, sec_index) is False
    assert is_pure("WCLD", {"name": "WisdomTree Cloud Computing Fund"}, sec_index) is False
    assert is_pure("PHYS", {"name": "Sprott Physical Gold Trust"}, sec_index) is False

    snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert snap["status"] == "OK"
    table_syms = {r["symbol"] for r in snap["table"].to_pylist()}
    for sym in ("NTRS", "IVZ", "WT", "VNO", "FRT"):
        assert sym in table_syms, f"Operating company {sym} was falsely excluded as ETF"
    for etf_sym in ("IVET", "WCLD", "PHYS"):
        assert etf_sym not in table_syms


def test_p2_2_e2e_agg_zero_cross_arm_trade_summing_and_pf_mixing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-2: e2e_agg selects one canonical S5 arm without summing across overlapping arms."""
    now = datetime(2026, 12, 7, 16, 0, 0, tzinfo=UTC)
    _write_sample_fixture(tmp_path, include_sec_symbols=True, now_utc=now)

    e2e_rows = pa.Table.from_pylist(
        [
            # NVDA LONG: overlapping S5 arms (B1 as-traded 2024+2025, B2 leak-free, B1 full-pop)
            {
                "symbol": "NVDA",
                "strategy_id": "S5_PAPER_RULE_REPLAY_V1",
                "arm_id": "B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "LONG",
                "trades_count": 15,
                "win_rate": 0.60,
                "profit_factor": 2.00,
                "payoff_ratio": 1.80,
                "expectancy_usd": 100.0,
                "exit_cause_dist_json": json.dumps({"NN_TRAIL": 9, "KERNEL_STOP": 6}),
                "tearsheet_html_url": "http://127.0.0.1:8793/nvda_b1.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/nvda-b1-2024",
            },
            {
                "symbol": "NVDA",
                "strategy_id": "S5_PAPER_RULE_REPLAY_V1",
                "arm_id": "B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "LONG",
                "trades_count": 25,
                "win_rate": 0.68,
                "profit_factor": 2.40,
                "payoff_ratio": 2.00,
                "expectancy_usd": 140.0,
                "exit_cause_dist_json": json.dumps({"NN_TRAIL": 17, "KERNEL_STOP": 8}),
                "tearsheet_html_url": "http://127.0.0.1:8793/nvda_b1.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/nvda-b1-2025",
            },
            {
                "symbol": "NVDA",
                "strategy_id": "S5_PAPER_RULE_REPLAY_V1",
                "arm_id": "B2_PL_FIXED_OHLC_CENTRAL_ETB_ALL",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "LONG",
                "trades_count": 40,
                "win_rate": 0.80,
                "profit_factor": 4.50,
                "payoff_ratio": 3.00,
                "expectancy_usd": 350.0,
                "exit_cause_dist_json": json.dumps({"NN_TRAIL": 32, "KERNEL_STOP": 8}),
                "tearsheet_html_url": "http://127.0.0.1:8793/nvda_b2.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/nvda-b2",
            },
            {
                "symbol": "NVDA",
                "strategy_id": "S5_PAPER_RULE_REPLAY_V1",
                "arm_id": "B1_FULL_FIXED_OHLC_LOW_ETB_ALL",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "LONG",
                "trades_count": 60,
                "win_rate": 0.50,
                "profit_factor": 1.20,
                "payoff_ratio": 1.10,
                "expectancy_usd": 20.0,
                "exit_cause_dist_json": json.dumps({"NN_TRAIL": 30, "KERNEL_STOP": 30}),
                "tearsheet_html_url": "http://127.0.0.1:8793/nvda_full.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/nvda-full",
            },
            # SMCI SHORT: canonical long-form B2 vs B1 full-pop (B2 paperlike wins over B1 full)
            {
                "symbol": "SMCI",
                "strategy_id": "S5_PAPER_RULE_REPLAY_V1",
                "arm_id": "B2_LEAK_FREE_VARIANT|POP_PAPERLIKE|FIXED|CENTRAL|ETB_ALL",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "SHORT",
                "trades_count": 18,
                "win_rate": 0.61,
                "profit_factor": 2.15,
                "payoff_ratio": 1.70,
                "expectancy_usd": 95.0,
                "exit_cause_dist_json": json.dumps({"NN_TRAIL": 11, "KERNEL_STOP": 7}),
                "tearsheet_html_url": "http://127.0.0.1:8793/smci_b2.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/smci-b2",
            },
            {
                "symbol": "SMCI",
                "strategy_id": "S5_PAPER_RULE_REPLAY_V1",
                "arm_id": "B1_AS_TRADED_REPLAYABLE|POP_FULL|FIXED|LOW|ETB_ALL",
                "prewall_only": True,
                "postwall_observational": False,
                "leg": "SHORT",
                "trades_count": 55,
                "win_rate": 0.45,
                "profit_factor": 1.10,
                "payoff_ratio": 1.05,
                "expectancy_usd": 12.0,
                "exit_cause_dist_json": json.dumps({"NN_TRAIL": 20, "KERNEL_STOP": 35}),
                "tearsheet_html_url": "http://127.0.0.1:8793/smci_full.html",
                "mlflow_run_url": "http://127.0.0.1:5000/#/runs/smci-full",
            },
        ]
    )
    pq.write_table(e2e_rows, tmp_path / "manifests" / "persymbol_e2e_2020_2026_rows.parquet")

    _, ctx = _load_scratchpad(tmp_path, monkeypatch)
    snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert snap["status"] == "OK"
    by_sym = {r["symbol"]: r for r in snap["table"].to_pylist()}

    # NVDA selects ONLY B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL (15+25=40 trades, NOT 140!)
    nvda = by_sym["NVDA"]
    assert nvda["matched_arm_id"] == "B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL"
    assert nvda["matched_trades_count"] == 40
    assert nvda["matched_win_rate"] == pytest.approx(0.65, abs=1e-4)
    assert nvda["matched_profit_factor"] == pytest.approx(2.25, abs=1e-4)
    assert nvda["matched_expectancy_usd"] == pytest.approx(125.0, abs=1e-4)
    assert nvda["matched_exit_nn_trail"] == 26
    assert nvda["matched_exit_kernel_stop"] == 14

    # SMCI selects ONLY B2 paperlike arm (18 trades, NOT 18+55=73!)
    smci = by_sym["SMCI"]
    assert smci["matched_arm_id"] == "B2_LEAK_FREE_VARIANT|POP_PAPERLIKE|FIXED|CENTRAL|ETB_ALL"
    assert smci["matched_trades_count"] == 18
    assert smci["matched_profit_factor"] == pytest.approx(2.15, abs=1e-4)
    assert smci["matched_exit_nn_trail"] == 11
    assert smci["matched_exit_kernel_stop"] == 7


def test_r3_p1_1_bank_etn_exclusion_empty_sec_fail_closed_and_p2_a_foreign_issuers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 P1-1 & P2-A: exclude bank-issued ETNs, fail closed on empty/absent SEC, label foreign."""
    now = datetime(2026, 12, 7, 16, 0, 0, tzinfo=UTC)
    _write_sample_fixture(tmp_path, include_sec_symbols=True, now_utc=now)

    # 1. Counterexample A: BMO bank-issued leveraged ETNs share operating CIK 927971 / SIC 6029
    sec_path = tmp_path / "prewall-lake" / "public-tables" / "sec_symbols.parquet"
    base_sec = pq.read_table(sec_path).to_pylist()
    for row in base_sec:
        row.setdefault("cik", "")
    r3_sec = [
        {
            "symbol": "BMO",
            "sic": "6029",
            "name": "BANK OF MONTREAL /CAN/",
            "entity_type": "operating",
            "cik": "927971",
        },
        {
            "symbol": "GDXU",
            "sic": "6029",
            "name": "BANK OF MONTREAL /CAN/",
            "entity_type": "operating",
            "cik": "927971",
        },
        {
            "symbol": "BNKU",
            "sic": "6029",
            "name": "BANK OF MONTREAL /CAN/",
            "entity_type": "operating",
            "cik": "927971",
        },
        {
            "symbol": "NRGU",
            "sic": "6029",
            "name": "BANK OF MONTREAL /CAN/",
            "entity_type": "operating",
            "cik": "927971",
        },
        # P2-A: Foreign operating issuer with entity_type="other" + valid operating SIC (3674)
        {
            "symbol": "TSM",
            "sic": "3674",
            "name": "TAIWAN SEMICONDUCTOR MANUFACTURING CO LTD",
            "entity_type": "other",
            "cik": "1046179",
        },
        # P2-A: Foreign issuer with entity_type="other" and no SIC -> unverified, NOT SEC-absent
        {
            "symbol": "FOTH",
            "sic": "",
            "name": "FOREIGN OTHER HOLDINGS PLC",
            "entity_type": "other",
            "cik": "1999999",
        },
    ]
    pq.write_table(pa.Table.from_pylist([*base_sec, *r3_sec]), sec_path)

    movers_path = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    movers_doc = json.loads(movers_path.read_text(encoding="utf-8"))
    movers_doc["full_market_top_movers"].extend(
        [
            {
                "symbol": sym,
                "tod_rvol": 5.0,
                "intraday_from_open_pct": 4.2,
                "dollar_vol": 150_000_000.0,
                "side": "LONG",
            }
            for sym in ("BMO", "GDXU", "BNKU", "NRGU", "TSM", "FOTH")
        ]
    )
    movers_path.write_text(json.dumps(movers_doc), encoding="utf-8")

    _, ctx = _load_scratchpad(tmp_path, monkeypatch)
    is_pure = ctx["is_pure_single_stock"]

    bmo_sec_index = {
        "BMO": ("6029", "BANK OF MONTREAL /CAN/", "operating", "927971"),
        "GDXU": ("6029", "BANK OF MONTREAL /CAN/", "operating", "927971"),
        "BNKU": ("6029", "BANK OF MONTREAL /CAN/", "operating", "927971"),
        "NRGU": ("6029", "BANK OF MONTREAL /CAN/", "operating", "927971"),
        "TSM": ("3674", "TAIWAN SEMICONDUCTOR MANUFACTURING CO LTD", "other", "1046179"),
        "FOTH": ("", "FOREIGN OTHER HOLDINGS PLC", "other", "1999999"),
    }
    assert is_pure("GDXU", {}, bmo_sec_index) is False
    assert is_pure("BNKU", {}, bmo_sec_index) is False
    assert is_pure("NRGU", {}, bmo_sec_index) is False
    assert is_pure("BMO", {}, bmo_sec_index) is True
    assert is_pure("TSM", {}, bmo_sec_index) is True
    assert is_pure("FOTH", {}, bmo_sec_index) is False

    # Bare CWVX with SEC absent (None) and SEC empty ({}) MUST fail closed
    assert is_pure("CWVX", {"tod_rvol": 7.5}, None) is False
    assert is_pure("CWVX", {"tod_rvol": 7.5}, {}) is False

    snap = ctx["build_snapshot"](data_root=tmp_path, now_utc=now)
    assert snap["status"] == "OK"
    table_syms = {r["symbol"] for r in snap["table"].to_pylist()}
    assert "TSM" in table_syms
    assert "BMO" in table_syms
    for bank_etn in ("GDXU", "BNKU", "NRGU", "FOTH"):
        assert bank_etn not in table_syms

    # P2-A: FOTH is SEC-present foreign/other, NEVER mislabelled "SEC-absent"
    prov = snap["provenance"]
    assert prov["unverified_symbols"] == ["FOTH"]
    assert prov["unverified_symbol_reasons"] == {"FOTH": "sec_present_other"}
    banner = ctx["format_provenance"](prov)
    assert "SEC-present foreign/other" in banner
    assert "SEC-absent" not in banner

    # 2. Counterexample B: empty (0-row) sec_symbols.parquet MUST fail closed -> DEGRADED
    empty_sec_root = tmp_path / "empty_sec"
    _write_sample_fixture(empty_sec_root, include_sec_symbols=False, now_utc=now)
    empty_movers = empty_sec_root / "manifests" / "live_whole_market_movers_manifest.json"
    em_doc = json.loads(empty_movers.read_text(encoding="utf-8"))
    em_doc["full_market_top_movers"].append(
        {
            "symbol": "CWVX",
            "tod_rvol": 7.5,
            "intraday_from_open_pct": 12.4,
            "dollar_vol": 180_000_000.0,
            "side": "LONG",
        }
    )
    empty_movers.write_text(json.dumps(em_doc), encoding="utf-8")
    empty_sec_path = empty_sec_root / "prewall-lake" / "public-tables" / "sec_symbols.parquet"
    empty_sec_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "symbol": pa.array([], type=pa.string()),
                "sic": pa.array([], type=pa.string()),
                "name": pa.array([], type=pa.string()),
                "entity_type": pa.array([], type=pa.string()),
            }
        ),
        empty_sec_path,
    )
    snap_empty_sec = ctx["build_snapshot"](data_root=empty_sec_root, now_utc=now)
    assert snap_empty_sec["status"] == "DEGRADED"
    assert snap_empty_sec["provenance"]["sec_symbols_loaded"] is False
    assert snap_empty_sec["provenance"]["sec_symbols_status"] == "degraded"
    assert snap_empty_sec["table"].num_rows == 0
    assert "CWVX" in snap_empty_sec["provenance"]["unverified_symbols"]
    assert any("sec_symbols.parquet is empty" in w for w in snap_empty_sec["warnings"])
    assert "SEC-absent" not in ctx["format_provenance"](snap_empty_sec["provenance"])
