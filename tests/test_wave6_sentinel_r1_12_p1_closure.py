"""Wave 6 Sentinel R1 adversarial regression suite closing all 12 GPT-6.3 Astra P1 findings."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
from scripts import sota_upstream_convergence_gate as gate

from tier0_sota import catalyst_feeds as feeds
from tier0_sota import catalyst_research as cat_res
from tier0_sota.tv import midpoint_passive_shadow as mps
from tier0_sota.tv import post_alert_performance_monitor as monitor
from tier0_sota.tv import turning_point_meta_trend_manifest as tpm

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_w6_p1_01_catalyst_exact_ns_pit_rejects_plus_1ns_lookahead() -> None:
    """P1 #1: Future 8-K Item 2.02 at trigger_ns + 1 MUST fail PIT on every timestamp key."""
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    trigger_ns = feeds._dt_to_ns(trigger_dt)

    for key in ("filing_ts_utc", "accepted_at", "accepted", "known_at_ns"):
        res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="NVDA",
            trigger_ts_utc=trigger_ns,
            filings=[
                {
                    "symbol": "NVDA",
                    "form": "8-K",
                    "items": "2.02",
                    key: trigger_ns + 1,
                }
            ],
            prewall_enforced=True,
        )
        assert res["evaluated_filings_count"] == 0, f"key={key} leaked +1ns lookahead"
        assert res["excluded_lookahead_count"] == 1, f"key={key} failed lookahead count"
        assert res["catalyst_confirmed"] is False

    # Also reject +1ns ISO-8601 nanosecond string
    iso_res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="NVDA",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "NVDA",
                "form": "8-K",
                "items": "2.02",
                "filing_ts_utc": "2026-10-01T14:00:00.000000001Z",
            }
        ],
        prewall_enforced=True,
    )
    assert iso_res["evaluated_filings_count"] == 0
    assert iso_res["excluded_lookahead_count"] == 1


def test_w6_p1_02_catalyst_sealed_holdout_excluded_before_materialization(tmp_path: Path) -> None:
    """P1 #2: Oct 1 replay never materializes Oct 6 sealed filings; Oct 6 trigger fails closed."""
    sym_path = tmp_path / "sec_symbols.parquet"
    fil_path = tmp_path / "sec_filings.parquet"
    pl.DataFrame(
        [(9100004, "DILU", "7372", "NASDAQ")],
        schema={"cik": pl.Int64, "symbol": pl.String, "sic": pl.String, "exchange": pl.String},
        orient="row",
    ).write_parquet(sym_path)
    pl.DataFrame(
        [
            (9100004, "2026-10-01", "2026-10-01T12:00:00Z", "S-3", ""),
            (9100004, "2026-10-06", "2026-10-06T13:00:00Z", "424B5", ""),
        ],
        schema={
            "cik": pl.Int64,
            "filed": pl.String,
            "accepted": pl.String,
            "form": pl.String,
            "items": pl.String,
        },
        orient="row",
    ).write_parquet(fil_path)

    rows_oct1 = feeds._load_offline_sec_guard_rows(
        symbol="DILU",
        trigger_dt=datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC),
        lookback_days=30,
        sec_filings_path=fil_path,
        sec_symbols_path=sym_path,
        prewall_enforced=True,
    )
    assert len(rows_oct1) == 1
    assert rows_oct1[0]["form"] == "S-3"

    with pytest.raises(ValueError, match="sealed holdout"):
        feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="DILU",
            trigger_ts_utc="2026-10-06T15:00:00Z",
            sec_filings_path=fil_path,
            sec_symbols_path=sym_path,
            prewall_enforced=True,
        )


def test_w6_p1_03_rw_withdrawal_requires_exact_matching_file_number() -> None:
    """P1 #3: RW for 333-22222 (or missing file_number) MUST NOT clear active S-3 for 333-11111."""
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    mismatch = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="SHLF",
        trigger_ts_utc=trigger_dt,
        filings=[
            {"form": "S-3", "filing_ts_utc": "2026-09-20T12:00:00Z", "file_number": "333-11111"},
            {"form": "RW", "filing_ts_utc": "2026-09-25T12:00:00Z", "file_number": "333-22222"},
        ],
        prewall_enforced=True,
    )
    assert mismatch["risk_tier"] == "SHELF_DILUTION_BLOCK"
    assert mismatch["block_chase"] is True
    assert mismatch["shelf_withdrawn_after_filing"] is False

    missing_fn = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="SHLF",
        trigger_ts_utc=trigger_dt,
        filings=[
            {"form": "S-3", "filing_ts_utc": "2026-09-20T12:00:00Z", "file_number": "333-11111"},
            {"form": "RW", "filing_ts_utc": "2026-09-25T12:00:00Z"},
        ],
        prewall_enforced=True,
    )
    assert missing_fn["risk_tier"] == "SHELF_DILUTION_BLOCK"
    assert missing_fn["block_chase"] is True


def test_w6_p1_04_sec_schedule_preserves_same_day_item_302_and_item_202(tmp_path: Path) -> None:
    """P1 #4: Same-day 12:00 Item 3.02 followed by 13:00 Item 2.02 must preserve BOTH filings."""
    sym_path = tmp_path / "sec_symbols.parquet"
    fil_path = tmp_path / "sec_filings.parquet"
    pl.DataFrame(
        [(9100009, "SAME", "7372", "NASDAQ")],
        schema={"cik": pl.Int64, "symbol": pl.String, "sic": pl.String, "exchange": pl.String},
        orient="row",
    ).write_parquet(sym_path)
    pl.DataFrame(
        [
            (9100009, "2026-10-01", "2026-10-01T12:00:00Z", "8-K", "3.02"),
            (9100009, "2026-10-01", "2026-10-01T13:00:00Z", "8-K", "2.02"),
        ],
        schema={
            "cik": pl.Int64,
            "filed": pl.String,
            "accepted": pl.String,
            "form": pl.String,
            "items": pl.String,
        },
        orient="row",
    ).write_parquet(fil_path)

    evs = feeds.load_sec_catalyst_schedule(
        sec_filings_path=fil_path,
        sec_symbols_path=sym_path,
        as_of_ns=feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)),
        allow_network=False,
    )
    assert len(evs) == 2
    items_seen = {ev.metadata["items"] for ev in evs}
    assert items_seen == {"3.02", "2.02"}


def test_w6_p1_05_allow_network_false_never_touches_eightk_items_or_html() -> None:
    """P1 #5: allow_network=False enforces PIT timestamp first and never invokes EightK.items."""

    class _ExplodingEightK:
        __module__ = "edgar.company_reports.current_report"

        def __init__(self, ts_iso: str) -> None:
            self.form = "8-K"
            self.symbol = "JBL"
            self._filing = SimpleNamespace(
                form="8-K",
                reported_acceptance_datetime=ts_iso,
                accession_no="0001628280-26-079456",
            )

        @property
        def items(self) -> list[str]:
            raise AssertionError("EightK.items -> filing.html() must not be called offline")

    # Future filing rejected BEFORE items access
    res_future = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="JBL",
        trigger_ts_utc="2026-10-01T14:00:00Z",
        filings=[_ExplodingEightK("2026-10-01T14:00:01Z")],
        prewall_enforced=True,
        allow_network=False,
    )
    assert res_future["evaluated_filings_count"] == 0
    assert res_future["excluded_lookahead_count"] == 1

    # Even PIT-valid live edgartools EightK with empty backing.items skips EightK.items offline
    res_pit = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="JBL",
        trigger_ts_utc="2026-10-01T14:00:00Z",
        filings=[_ExplodingEightK("2026-10-01T13:00:00Z")],
        prewall_enforced=True,
        allow_network=False,
    )
    assert res_pit["evaluated_filings_count"] == 1


def test_w6_p1_06_and_07_catalyst_budget_and_injected_lm_guards() -> None:
    """P1 #6 & #7: Daily budget enforced for ALL paid models and injected reflection_lm."""
    env = {
        "BANKED_API_TRANSPORT": "omniroute-direct",
        "OMNIROUTE_EMERGENCY_FALLBACK": "false",
        "OMNIROUTE_API_KEY": "unit-test-token",
    }

    # P1 #6: Carbon with $2 prior spend vs $1 daily cap MUST fail closed before DSPy execution
    with pytest.raises(cat_res.OmniRouteDirectPolicyError, match="Daily budget exceeded"):
        cat_res.resolve_omniroute_direct_config(
            model="gemini/gemini-4-carbon",
            daily_budget_usd=Decimal("1.00"),
            prior_daily_spend_usd=Decimal("2.00"),
            env=env,
        )

    with pytest.raises(cat_res.OmniRouteDirectPolicyError, match="Daily budget exceeded"):
        cat_res.run_catalyst_dspy_reflection(
            "Verify NVDA earnings catalyst",
            offline=False,
            model="gemini/gemini-4-carbon",
            daily_budget_usd=Decimal("1.00"),
            prior_daily_spend_usd=Decimal("2.00"),
            env=env,
        )

    # P1 #7: Valid injected reflection_lm STILL enforces daily_budget_usd=0 & enforce_pool_balance
    valid_lm = cat_res.build_omniroute_direct_dspy_lm(
        model="gemini/gemini-4-carbon",
        daily_budget_usd=Decimal("2.50"),
        env=env,
    )
    with pytest.raises(cat_res.OmniRouteDirectPolicyError):
        cat_res.build_catalyst_gepa_optimizer(
            reflection_lm=valid_lm,
            daily_budget_usd=Decimal("0"),
            env=env,
        )
    with pytest.raises(cat_res.OmniRouteDirectPolicyError, match="enforce_pool_balance"):
        cat_res.build_catalyst_gepa_optimizer(
            reflection_lm=valid_lm,
            daily_budget_usd=Decimal("2.50"),
            enforce_pool_balance=True,
            env=env,
        )


def test_w6_p1_08_convergence_gate_rejects_executable_banlist_call(tmp_path: Path) -> None:
    """P1 #8: MANDATORY_LEGACY_MODELS = [client.responses.create(model='gpt-5', ...)] MUST fail."""
    snippet = 'MANDATORY_LEGACY_MODELS = [client.responses.create(model="gpt-5", input="ping")]\n'
    assert gate._python_banlist_spans(snippet) == []

    # Pure literal banlists remain allowed
    clean = 'MANDATORY_LEGACY_MODEL_PREFIXES = frozenset({"gemini-3", "gpt-5"})\n'
    assert len(gate._python_banlist_spans(clean)) == 1

    # Verify real repo stays 0 findings and < 1,150 LOC
    gate_path = REPO_ROOT / "scripts" / "sota_upstream_convergence_gate.py"
    assert len(gate_path.read_text(encoding="utf-8").splitlines()) < 1150
    findings, _meta = gate._check_banned_legacy_model_ids(REPO_ROOT)
    assert findings == []


def test_w6_p1_09_monitor_strips_sealed_holdout_market_fields() -> None:
    """P1 #9: Quarantined sealed holdout rows MUST omit entry/stop/daily_change values."""
    bad_ts = datetime(2026, 10, 6, 14, 30, 0, tzinfo=UTC)
    alert = monitor.AlertEventRecord(
        alert_id="ho-strip-1",
        symbol="NVDA",
        tv_symbol="NASDAQ:NVDA",
        side="LONG",
        alert_ts_utc=bad_ts,
        entry_price=Decimal("123.45"),
        stop_price=Decimal("121.00"),
        daily_change_pct=Decimal("6.75"),
        source="TV_WEBHOOK",
        session="RTH",
        alert_type="EARLY_IGNITION",
        setup_archetype="EP_BREAKOUT",
        opportunity_track="TRACK_1_TECHNICAL_SECTOR_MID_LARGE",
        stage="IGNITION",
        early_ignition_detected=True,
        peak_confirmed=True,
        confirm_delay_sec=3,
        mover_context_status="MATCHED",
    )
    snap = monitor.ForwardPriceSnapshot(
        symbol="NVDA",
        eval_ts_utc=bad_ts + timedelta(minutes=5),
        price=Decimal("128.00"),
    )
    manifest = monitor.build_post_alert_performance_manifest(
        alerts=[alert],
        forward_snapshots=[snap],
        grading_mode="LIVE_RECORD_SHADOW",
        generated_at_utc=datetime(2026, 12, 16, 20, 0, 0, tzinfo=UTC),
    )
    assert manifest["holdout_rows_opened"] == 0
    assert monitor.verify_manifest_sha256(manifest) is True
    rec = manifest["records"][0]
    assert rec["pending_reason"] == "SEALED_HOLDOUT_WINDOW_REJECTED"
    assert rec["entry_price"] is None
    assert rec["stop_price"] is None
    assert rec["rejected_stop_price"] is None
    assert rec["daily_change_pct"] is None
    assert rec["mover_context_status"] == "SEALED_HOLDOUT_REDACTED"
    payload = json.dumps(manifest)
    assert "123.45" not in payload
    assert "121.00" not in payload
    assert "6.75" not in payload


def test_w6_p1_10_and_11_turning_point_clock_and_cross_symbol_isolation() -> None:
    """P1 #10 & #11: Reject future observations > generated_at_utc and foreign symbol frames."""
    as_of_dt = datetime(2026, 10, 1, 15, 30, 0, tzinfo=UTC)
    as_of_ns = feeds._dt_to_ns(as_of_dt)
    trades_nvda = pl.DataFrame(
        {
            "symbol": ["NVDA", "NVDA"],
            "ts_ns": [as_of_ns - 2_000_000_000, as_of_ns - 1_000_000_000],
            "price": [100.10, 100.20],
            "size": [200.0, 300.0],
        }
    )
    quotes_nvda = pl.DataFrame(
        {
            "symbol": ["NVDA", "NVDA"],
            "ts_ns": [as_of_ns - 3_000_000_000, as_of_ns - 1_500_000_000],
            "bid": [100.05, 100.15],
            "bid_size": [500.0, 600.0],
            "ask": [100.10, 100.20],
            "ask_size": [400.0, 300.0],
        }
    )

    # P1 #10: generated_at_utc 13:45 UTC MUST reject 15:30 UTC observation
    with pytest.raises(ValueError, match="Causal clock violation"):
        tpm.build_turning_point_meta_trend_manifest(
            [
                tpm.TurningPointSymbolInput(
                    symbol="NVDA",
                    trades=trades_nvda,
                    quotes=quotes_nvda,
                    as_of_ns=as_of_ns,
                    baseline_5s_volume=100.0,
                    daily_change_pct=3.5,
                )
            ],
            generated_at_utc=datetime(2026, 10, 1, 13, 45, 0, tzinfo=UTC),
        )

    # P1 #11: NVDA trades/quotes MUST NOT build an AMD advisory
    with pytest.raises(ValueError, match="Cross-symbol contamination"):
        tpm.build_turning_point_meta_trend_manifest(
            [
                tpm.TurningPointSymbolInput(
                    symbol="AMD",
                    trades=trades_nvda,
                    quotes=quotes_nvda,
                    as_of_ns=as_of_ns,
                    baseline_5s_volume=100.0,
                    daily_change_pct=3.5,
                )
            ],
            generated_at_utc=as_of_dt,
        )


def test_w6_p1_11_midpoint_shadow_rejects_foreign_symbol_prints() -> None:
    """P1 #11: OTHER symbol trade print MUST NEVER fill an SMCP midpoint shadow plan."""
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))
    alert_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    plan = adapter.build_shadow_plan(
        mps.TrackAlertInput(
            event_id="evt-smcp-1",
            symbol="SMCP",
            track="TRACK_2_SMALL_CAP_EARLY_EXTREME",
            alert_ts_ns=alert_ns,
            nbbo=mps.CausalNbboQuote(
                symbol="SMCP",
                ts_ns=alert_ns - 1_000_000,
                bid=Decimal("5.00"),
                ask=Decimal("5.04"),
            ),
        )
    )

    foreign_df = pl.DataFrame(
        {
            "symbol": ["OTHER"],
            "ts_ns": [alert_ns + 1_000_000_000],
            "price": [5.00],
            "size": [100.0],
        }
    )
    with pytest.raises(ValueError, match="Cross-symbol contamination"):
        adapter.evaluate_sip_trades_polars(plan, foreign_df)

    with pytest.raises(ValueError, match="Cross-symbol contamination"):
        adapter.evaluate_sip_trades_hftbacktest(plan, foreign_df)

    with pytest.raises(ValueError, match="Cross-symbol contamination"):
        adapter.evaluate_sip_trades(
            plan,
            [
                mps.SipTradeEvent(
                    ts_ns=alert_ns + 1_000_000_000,
                    price=Decimal("5.00"),
                    size=Decimal("100"),
                    symbol="OTHER",
                )
            ],
        )


def test_w6_p1_12_tv_console_rejects_all_banned_broker_and_cdp_ports() -> None:
    """P1 #12: scripts/tv_console.sh MUST reject 4001/4002/7496/7497/8796/8798/9222/9223/9229."""
    script_path = REPO_ROOT / "scripts" / "tv_console.sh"
    banned_ports = (4001, 4002, 7496, 7497, 8796, 8798, 9222, 9223, 9229)
    bash_bin = shutil.which("bash") or "/bin/bash"
    for port in banned_ports:
        cmd = (
            f'source "{script_path}" >/dev/null 2>&1; '
            f"TIER0_OPENBB_PORT={port} _tier0_validate_portal_endpoints"
        )
        proc = subprocess.run([bash_bin, "-c", cmd], capture_output=True, text=True, check=False)
        assert proc.returncode == 2, f"Port {port} was not rejected (rc={proc.returncode})"
        assert "Forbidden" in proc.stderr
