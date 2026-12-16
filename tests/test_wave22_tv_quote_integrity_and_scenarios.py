"""Wave 22 offline admission, display and provenance contracts."""

from __future__ import annotations

import hashlib
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from alpaca.data.enums import DataFeed

from tier0_sota.live import all_market_sector_ranker as ranker
from tier0_sota.live import paper_farm
from tier0_sota.live.scanner import ExtremeMoverScanner
from tier0_sota.tv import bridge, tickets

ROOT = Path(__file__).resolve().parents[1]
NY = ZoneInfo("America/New_York")


def test_quote_integrity_preserves_signed_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 10, 14, 14, 0, tzinfo=UTC)
    quote = {"timestamp": now, "bid_price": 54.99, "ask_price": 55.01}
    trade = {"timestamp": now, "price": 55.0}
    clean = {
        "latest_trade": trade,
        "latest_quote": quote,
        "daily_bar": {"open": 50, "volume": 2_000_000, "vwap": 54},
        "previous_daily_bar": {"close": 50, "volume": 300_000},
    }
    variants: dict[str, tuple[str, dict[str, Any]]] = {
        "GOOD": ("TWO_SIDED_VALID", {"trading_status": "active"}),
        "LOCK": ("LOCKED", {"latest_quote": quote | {"bid_price": 55, "ask_price": 55}}),
        "EDGE": (
            "TWO_SIDED_VALID",
            {
                "latest_quote": quote | {"timestamp": now - timedelta(seconds=10)},
                "latest_trade": trade | {"timestamp": now - timedelta(seconds=60)},
            },
        ),
        "ASK": ("ASK_ONLY", {"latest_quote": quote | {"bid_price": 0}}),
        "BID": ("BID_ONLY", {"latest_quote": quote | {"ask_price": -1}}),
        "CROS": ("CROSSED", {"latest_quote": quote | {"ask_price": 54}}),
        "NONE": ("ABSENT_QUOTE", {"latest_quote": None, "latest_trade": {"price": 45}}),
        "ZERO": ("ABSENT_QUOTE", {"latest_quote": {"bid_price": 0, "ask_price": 0}}),
        "OLDQ": (
            "STALE_QUOTE",
            {
                "latest_quote": quote
                | {"timestamp": (now - timedelta(seconds=10, microseconds=1)).isoformat()}
            },
        ),
        "OLDT": (
            "STALE_TRADE",
            {"latest_trade": trade | {"timestamp": now - timedelta(seconds=60, microseconds=1)}},
        ),
        "FLAGQ": ("STALE_QUOTE", {"quote_stale": True}),
        "FLAGT": ("STALE_TRADE", {"latest_trade": trade | {"stale": True}}),
        "HALT": ("LULD_HALTED", {"halted": True}),
        "LULD": ("LULD_HALTED", {"trading_status": "LULD"}),
    }
    snaps = {sym: clean | delta for sym, (_, delta) in variants.items()}
    client = SimpleNamespace(get_stock_snapshot=lambda _req: snaps)
    scanner = ExtremeMoverScanner(data_client=client)
    monkeypatch.setattr(
        ExtremeMoverScanner, "_load_nms_universe", lambda *_: dict.fromkeys(snaps, "NASDAQ")
    )
    monkeypatch.setattr(ExtremeMoverScanner, "_load_recent_split_factors", lambda *_: {})
    monkeypatch.setattr(ExtremeMoverScanner, "_load_or_fetch_adv20", lambda *_: {})
    qualifying: list[dict[str, Any]] = []
    full, early, summary, meta = scanner._sweep_full_market_movers(
        now, "RTH", DataFeed.SIP, qualifying_out=qualifying, persist_all_market_parquets=False
    )
    admitted = {"GOOD", "LOCK", "EDGE"}
    for pool in (full, early, qualifying):
        assert {r["symbol"] for r in pool} == admitted
        assert all(r["quote_reject_reason"] is None and r["order_eligible"] is False for r in pool)
    for sym, (state, _) in variants.items():
        assert meta[sym]["quote_book_state"] == state
        assert meta[sym]["quote_reject_reason"] == (None if sym in admitted else state)
    assert summary["quote_exception_counts"] == {
        "ASK_ONLY": 1,
        "BID_ONLY": 1,
        "CROSSED": 1,
        "ABSENT_QUOTE": 2,
        "STALE_QUOTE": 2,
        "STALE_TRADE": 2,
        "LULD_HALTED": 2,
    }
    assert summary["quote_rejected_count"] == 11
    signed = summary["pure_signed_pct_movers"]
    assert signed["universe_with_price_count"] == len(snaps)
    assert signed["total_gainers_count"] == 13 and signed["total_losers_count"] == 1
    assert signed["top_losers"][0]["symbol"] == "NONE"
    assert signed["top_losers"][0]["quote_reject_reason"] == "ABSENT_QUOTE"
    assert all(r["order_eligible"] is False for r in signed["top_gainers"] + signed["top_losers"])


@pytest.mark.parametrize(
    ("day", "hour", "minute", "label", "mechanism"),
    [
        (3, 21, 0, "20:00-04:00 BOATS", "SYNTHETIC_BOATS_COLLARED_LIMIT"),
        (6, 20, 59, "20:00-21:00 BOATS-ONLY", "SYNTHETIC_BOATS_COLLARED_LIMIT"),
        (6, 21, 0, "21:00-04:00 SIP 23x5", "SYNTHETIC_SIP_23X5_COLLARED_LIMIT"),
        (7, 3, 59, "21:00-04:00 SIP 23x5", "SYNTHETIC_SIP_23X5_COLLARED_LIMIT"),
    ],
    ids=["legacy", "boats", "sip", "post-midnight"],
)
def test_overnight_display_matches_bridge(
    day: int, hour: int, minute: int, label: str, mechanism: str
) -> None:
    at = datetime(2026, 12, day, hour, minute, tzinfo=NY)
    expected = bridge.build_session_broker_metadata(
        "OVERNIGHT", ts_utc_ms=int(at.timestamp() * 1000)
    )
    assert expected["execution_mechanism"] == mechanism
    doc = tickets.build_half_auto_tickets(
        {"entries": [{"symbol": "AMD", "last_price": 100, "daily_change_pct": 6, "side": "BUY"}]},
        now_utc=at.astimezone(UTC),
        venue="ALPACA",
    )
    assert doc["active_session"] == "OVERNIGHT"
    pack = tickets.build_tv_order_presets(doc)
    assert pack["live_execution_enabled"] is False and pack["semi_auto_confirmed"] is False
    assert pack["lossless_24x5_mechanisms"]["OVERNIGHT"]["execution_mechanism"] == mechanism
    card = pack["symbol_order_cards"][0]
    for preset in (
        *(sched["OVERNIGHT"] for sched in pack["session_matrix"].values()),
        doc["tickets"][0],
        card,
        card["session_order_presets"]["OVERNIGHT"],
    ):
        assert preset["execution_mechanism"] == mechanism
        assert label in preset["execution_mechanism_label"]


def test_pine_bar_close_overnight_badge_and_alert_share_mechanism() -> None:
    pine = (ROOT / "pine/tier0_sota_strategy_24x5.pine").read_text()
    assert 'ny_hour      = hour(time_close, "America/New_York")' in pine
    assert "ny_yyyymmdd >= 20261206" in pine
    assert re.search(
        r"is_overnight_sip_23x5\s*= is_overnight and is_post_sip_23x5 "
        r"and not \(ny_mins >= 1200 and ny_mins < 1260\)",
        pine,
    )
    assert (
        'is_overnight_sip_23x5 ? "SYNTHETIC_SIP_23X5_COLLARED_LIMIT" '
        ': "SYNTHETIC_BOATS_COLLARED_LIMIT"' in pine
    )
    assert "20:00-21:00 BOATS-ONLY" in pine and "21:00-04:00 SIP 23x5" in pine
    assert "string exec_mech_str = sess_exec_mech" in pine
    omni = (ROOT / "pine/tier0_omni_sota_24x5.pine").read_text()
    for prefix in (
        "ny_year ",
        "ny_month ",
        "ny_dom ",
        "ny_hour ",
        "ny_min ",
        "ny_dow ",
        "ny_mins ",
        "is_24x5_open ",
        "is_overnight ",
        "ny_yyyymmdd ",
        "is_post_sip_23x5 ",
        "is_overnight_sip_23x5 ",
        "overnight_badge ",
        "sess_order_badge ",
        "sess_exec_mech ",
    ):
        assert (
            next(line for line in pine.splitlines() if line.startswith(prefix)) in omni.splitlines()
        )
    assert "string exec_mech_str = sess_exec_mech" in omni and "strategy.entry(" not in omni
    assert "calc_on_order_fills=true" in pine and "not fill_recalc" in pine
    scripts = ("omni_sota_24x5", "sota_strategy_24x5", "market_regime", "darkpool_uv_buildup")
    counts = [
        len(
            re.findall(
                r"^\s*alertcondition\(", (ROOT / f"pine/tier0_{name}.pine").read_text(), re.M
            )
        )
        for name in scripts
    ]
    assert counts == [26, 0, 4, 18] and sum(counts) == 48


def test_paper_farm_rpm_resolution_and_tv_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TIER0_VENUE_PROFILE", raising=False)
    monkeypatch.delenv("TIER0_ALPACA_RPM", raising=False)
    assert tickets.resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_200", "ALPACA")
    for raw in ("1", "200", "201", "1000", "alpaca_paper_1000", "ALPACA_PAPER_200"):
        monkeypatch.setenv("TIER0_ALPACA_RPM", raw)
        profile, _ = paper_farm.resolve_alpaca_paper_venue_profile()
        assert tickets.resolve_venue_profile("ALPACA") == (profile, "ALPACA")
    # A change to Paper Farm's standard-tier boundary must reach tickets too.
    monkeypatch.setattr(paper_farm, "ALPACA_PAPER_STANDARD_MAX_RPM", 250)
    monkeypatch.setenv("TIER0_ALPACA_RPM", "225")
    assert tickets.resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_200", "ALPACA")
    for raw in ("0", "-1", "bad", "1001"):
        monkeypatch.setenv("TIER0_ALPACA_RPM", raw)
        assert tickets.resolve_venue_profile("ALPACA") == ("ALPACA_PAPER_200", "ALPACA")
    assert tickets.resolve_venue_profile("IBKR") == ("IBKR_PAPER_4002", "IBKR")
    assert (
        tickets.resolve_venue_profile("ALPACA", venue_profile="ALPACA_PAPER_1000")[0]
        == "ALPACA_PAPER_1000"
    )


def test_causal_scenario_cohorts_and_avwap_parity() -> None:
    times = {
        "09:29": "EXTENDED_24X5",
        "09:30": "MORNING_SURGE_0930_1030",
        "10:29": "MORNING_SURGE_0930_1030",
        "10:30": "STANDARD_RTH",
        "14:59": "STANDARD_RTH",
        "15:00": "EOD_SURGE_1500_1600",
        "15:49": "EOD_SURGE_1500_1600",
        "15:50": "COMPULSORY_TRIM_1550_GUARD",
        "15:59": "COMPULSORY_TRIM_1550_GUARD",
        "16:00": "EXTENDED_24X5",
    }
    rows: list[dict[str, Any]] = [
        {
            "symbol": hm,
            "as_of_utc": datetime.fromisoformat(f"2026-10-14T{hm}:00-04:00")
            .astimezone(UTC)
            .isoformat(),
        }
        for hm in times
    ]
    trend = {
        "as_of_utc": "2026-09-30T15:00:00Z",
        "daily_change_pct": 4.0,
        "natr_pct": 0.02,
        "mtf_aligned_intervals": 5,
    }
    observed = trend | {"avwap_dist_pct": 0.0, "is_true_anchored_vwap": True}
    rows.extend(
        [
            observed | {"symbol": "META"},
            observed | {"symbol": "WEAK", "daily_change_pct": 3.99},
            observed | {"symbol": "FOUR", "mtf_aligned_intervals": 4},
            observed | {"symbol": "TRIM", "as_of_utc": "2026-10-14T19:50:00Z"},
            trend | {"symbol": "PROXY", "vwap_dist_pct": 0.0},
            trend
            | {
                "symbol": "IMPUTED",
                "avwap_dist_pct": 1.5,
                "is_true_anchored_vwap": False,
                "vwap_dist_pct": 1.5,
            },
            trend | {"symbol": "EMPTY"},
            trend | {"symbol": "NATR", "reversal_convergence": {"vwap_dist_natr": 2.0}},
            {"symbol": "NIGHT", "session": "OVERNIGHT"},
        ]
    )
    polars = ranker.compute_all_market_5pillar_polars(rows)
    duck = ranker.compute_all_market_5pillar_duckdb(rows)
    assert ranker.compute_polars_duckdb_max_abs_diff(polars, duck) < 1e-9
    by_sym = {r["symbol"]: r for r in polars.to_dicts()}
    for hm, cohort in times.items():
        assert by_sym[hm]["scenario_cohort"] == cohort
    assert by_sym["TRIM"]["scenario_cohort"] == "COMPULSORY_TRIM_1550_GUARD"
    assert by_sym["NIGHT"]["scenario_cohort"] == "EXTENDED_24X5"
    assert by_sym["META"]["avwap_provenance"] == "OBSERVED_ANCHORED_VWAP"
    assert by_sym["META"]["scenario_cohort"] == "HIGH_TECH_META_TREND"
    for sym in ("WEAK", "FOUR", "PROXY", "EMPTY", "IMPUTED", "NATR"):
        assert by_sym[sym]["scenario_cohort"] == "STANDARD_RTH"
    assert by_sym["EMPTY"]["avwap_provenance"] == "ABSENT"
    for sym in ("PROXY", "IMPUTED", "NATR"):
        assert by_sym[sym]["avwap_provenance"] == "SESSION_VWAP_PROXY"
    assert all(
        ranker.AllMarket5PillarRow.model_validate(r).order_eligible is False
        for r in by_sym.values()
    )
    replay = ranker.compute_all_market_5pillar_polars(polars)
    assert replay["avwap_provenance"].to_list() == polars["avwap_provenance"].to_list()
    assert replay["scenario_cohort"].to_list() == polars["scenario_cohort"].to_list()
    for field in ("scenario_cohort", "avwap_provenance"):
        changed = duck.with_columns(pl.lit("INVALID").alias(field))
        assert ranker.compute_polars_duckdb_max_abs_diff(polars, changed) == float("inf")
    summary = ranker.summarize_scenario_cohorts(polars)
    assert summary.height == 6 and summary["symbol_count"].sum() == len(rows)
    assert summary["order_eligible"].to_list() == [False] * 6
    assert summary.equals(ranker.summarize_scenario_cohorts(duck))
    assert ranker.summarize_scenario_cohorts(polars.clear()).is_empty()


def test_scenario_evidence_cannot_cross_observation_times() -> None:
    earlier = {
        "symbol": "XYZ",
        "as_of_utc": "2026-10-14T13:30:00Z",
        "mtf_aligned_intervals": 5,
        "daily_change_pct": 6.0,
        "natr_pct": 0.02,
        "last_price": 105.0,
        "session_vwap": 100.0,
    }
    later = {
        "symbol": "XYZ",
        "as_of_utc": "2026-10-14T14:30:00Z",
        "last_price": 110.0,
        "avwap_price": 100.0,
        "is_true_anchored_vwap": True,
    }
    for compute in (
        ranker.compute_all_market_5pillar_polars,
        ranker.compute_all_market_5pillar_duckdb,
    ):
        morning = compute([earlier]).row(0, named=True)
        assert morning["avwap_provenance"] == "SESSION_VWAP_PROXY"
        assert morning["avwap_dist_pct"] == pytest.approx(5.0)
        for rows in ([earlier, later], [later, earlier]):
            latest = compute(rows).row(0, named=True)
            assert latest["as_of_utc"] == "2026-10-14T14:30:00+00:00"
            assert latest["avwap_provenance"] == "OBSERVED_ANCHORED_VWAP"
            assert latest["avwap_dist_pct"] == pytest.approx(10.0)
            assert latest["scenario_cohort"] == "STANDARD_RTH"
        same_clock = compute([earlier, later | {"as_of_utc": earlier["as_of_utc"]}])
        assert same_clock["scenario_cohort"].item() == "HIGH_TECH_META_TREND"
        invalid = compute([earlier | {"mtf_aligned_intervals": 6, "avwap_dist_pct": 1.0}])
        assert invalid["scenario_cohort"].item() == "MORNING_SURGE_0930_1030"


def test_wave22_accepted_adrs_pins_and_risk_digest() -> None:
    from scripts.sync_manifest import (
        validate_adr_catalog_and_zensical_sync,
        validate_adr_frontmatter_and_sections,
    )
    from tests.test_architecture_manifest import (
        _audit_adr_pin_table_lines,
        _load_pyproject_and_lock_pins,
    )

    adrs = validate_adr_frontmatter_and_sections(ROOT)
    assert {"ADR-0046", "ADR-0053", "ADR-0052"} <= adrs.keys()
    validate_adr_catalog_and_zensical_sync(ROOT, adrs)
    specs, locks = _load_pyproject_and_lock_pins()
    for key in ("ADR-0053", "ADR-0052"):
        fm = adrs[key][0]
        assert fm.schema_version == "tier0.adr.v1" and fm.status == "accepted"
        path = ROOT / "docs/adr" / f"{key}.md"
        ns, nv, _, errors = _audit_adr_pin_table_lines(
            path.name, path.read_text().splitlines(), specs, locks
        )
        assert ns >= 2 and nv >= 2 and not errors
    assert (
        hashlib.sha256((ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest()
        == "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )


def test_enriched_session_vwap_fallback_preserves_proxy_provenance() -> None:
    from decimal import Decimal
    from types import SimpleNamespace

    from tier0_sota.live import all_market_sector_ranker as ranker
    from tier0_sota.live.scanner import _compute_symbol_technicals

    bars = [
        SimpleNamespace(
            timestamp=datetime(2026, 10, 14, 14, 29, tzinfo=UTC),
            open=100.0,
            high=102.0,
            low=99.5,
            close=101.0,
            volume=50_000,
            vwap=100.5,
        ),
        SimpleNamespace(
            timestamp=datetime(2026, 10, 14, 14, 30, tzinfo=UTC),
            open=101.0,
            high=104.0,
            low=100.5,
            close=103.0,
            volume=80_000,
            vwap=102.0,
        ),
    ]
    tech_proxy = _compute_symbol_technicals(
        bars, "RTH", 103.0, 1.5, Decimal("1.5"), avwap=None, avwap_dist_pct=None
    )
    assert tech_proxy["vwap"] is not None
    assert tech_proxy["avwap"] == tech_proxy["vwap"]
    assert tech_proxy["is_true_anchored_vwap"] is False

    tech_true = _compute_symbol_technicals(
        bars, "RTH", 103.0, 1.5, Decimal("1.5"), avwap=100.0, avwap_dist_pct=3.0
    )
    assert tech_true["is_true_anchored_vwap"] is True

    proxy_row = {
        "symbol": "PRXY",
        "session": "RTH",
        "last_price": 103.0,
        "daily_change_pct": 6.0,
        "natr_pct": 1.5,
        "mtf_aligned_intervals": 5,
        "vwap_dist_pct": tech_proxy["vwap_dist_pct"],
        "avwap_dist_pct": tech_proxy["avwap_dist_pct"],
        "is_true_anchored_vwap": tech_proxy["is_true_anchored_vwap"],
        "vwap_anchor_kind": "SESSION_VWAP_DAILY_BAR",
        "as_of_utc": "2026-10-14T14:30:00+00:00",
    }
    for compute in (
        ranker.compute_all_market_5pillar_polars,
        ranker.compute_all_market_5pillar_duckdb,
    ):
        res = compute([proxy_row]).row(0, named=True)
        assert res["avwap_provenance"] == "SESSION_VWAP_PROXY"
        assert res["scenario_cohort"] != "HIGH_TECH_META_TREND"


def test_same_scan_clock_skew_merges_enrichment_while_cross_scan_replaces() -> None:
    from tier0_sota.live import all_market_sector_ranker as ranker

    sweep_row = {
        "symbol": "NVDA",
        "scan_id": "scan-20261014-1430",
        "session": "RTH",
        "last_price": 150.0,
        "daily_change_pct": 7.5,
        "vwap_dist_pct": 2.0,
        "is_true_anchored_vwap": False,
        "vwap_anchor_kind": "SESSION_VWAP_DAILY_BAR",
        "as_of_utc": "2026-10-14T14:30:08+00:00",
    }
    enriched_same_scan = {
        "symbol": "NVDA",
        "scan_id": "scan-20261014-1430",
        "session": "RTH",
        "last_price": 150.0,
        "daily_change_pct": 7.5,
        "natr_pct": 2.5,
        "mtf_aligned_intervals": 5,
        "avwap_dist_pct": 4.2,
        "is_true_anchored_vwap": True,
        "vwap_anchor_kind": "ANCHORED_VWAP_1M_BARS",
        "bar_close_utc": "2026-10-14T14:30:00+00:00",
    }
    for compute in (
        ranker.compute_all_market_5pillar_polars,
        ranker.compute_all_market_5pillar_duckdb,
    ):
        for rows in ([sweep_row, enriched_same_scan], [enriched_same_scan, sweep_row]):
            merged = compute(rows).row(0, named=True)
            assert merged["avwap_provenance"] == "OBSERVED_ANCHORED_VWAP"
            assert merged["avwap_dist_pct"] == pytest.approx(4.2)
            assert merged["natr_pct"] == pytest.approx(2.5)
            assert merged["as_of_utc"] == "2026-10-14T14:30:00+00:00"
            assert merged["scenario_cohort"] == "HIGH_TECH_META_TREND"

        # Different scan_id must NOT merge older morning alignment into afternoon snapshot.
        later_other_scan = {
            "symbol": "NVDA",
            "scan_id": "scan-20261014-1800",
            "session": "RTH",
            "last_price": 151.0,
            "daily_change_pct": 1.0,
            "natr_pct": 2.5,
            "mtf_aligned_intervals": 1,
            "vwap_dist_pct": 0.5,
            "is_true_anchored_vwap": False,
            "as_of_utc": "2026-10-14T18:00:00+00:00",
        }
        replaced = compute([enriched_same_scan, later_other_scan]).row(0, named=True)
        assert replaced["as_of_utc"] == "2026-10-14T18:00:00+00:00"
        assert replaced["avwap_provenance"] == "SESSION_VWAP_PROXY"
        assert replaced["mtf_aligned_intervals"] == 1
        assert replaced["scenario_cohort"] == "STANDARD_RTH"
