"""Wave 6 Sentinel R1 adversarial regression suite closing all 12 GPT-6.3 Astra P1 findings."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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


# ---------------------------------------------------------------------------
# Wave 6 Sentinel R2 Residual P1 Closure (6 edge cases across 3 files)
# ---------------------------------------------------------------------------


def test_w6_r2_p1_01_schedule_and_space_iso_preserve_exact_ns(tmp_path: Path) -> None:
    """R2 P1 #1: Space-separated ISO + Polars schedule loader MUST preserve +1ns PIT cutoff."""
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    trigger_ns = feeds._dt_to_ns(trigger_dt)

    # Direct classification with space-separated +1ns ISO timestamp
    space_res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="NANO",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "NANO",
                "form": "8-K",
                "items": "2.02",
                "accepted": "2026-10-01 14:00:00.000000001Z",
            }
        ],
        prewall_enforced=True,
    )
    assert space_res["evaluated_filings_count"] == 0
    assert space_res["excluded_lookahead_count"] == 1
    assert space_res["catalyst_confirmed"] is False

    # Offline Polars schedule loader with +1ns ISO timestamp (both T and space forms)
    sec_symbols = tmp_path / "sec_symbols.parquet"
    sec_filings = tmp_path / "sec_filings.parquet"
    pl.DataFrame(
        {"cik": [101], "symbol": ["NANO"], "sic": ["3571"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [101, 101],
            "filed": ["2026-10-01", "2026-10-01"],
            "accepted": [
                "2026-10-01T14:00:00.000000001Z",
                "2026-10-01 14:00:00.000000001Z",
            ],
            "form": ["8-K", "8-K"],
            "items": ["2.02", "2.02"],
        }
    ).write_parquet(sec_filings)

    # At exact 14:00:00.000000000Z: +1ns filings MUST NOT appear
    sched_before = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=trigger_ns,
        allow_network=False,
        prewall_enforced=True,
        symbols=["NANO"],
    )
    assert sched_before == []

    # At 14:00:00.000000001Z: exact ns preserved
    sched_exact = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=trigger_ns + 1,
        allow_network=False,
        prewall_enforced=True,
        symbols=["NANO"],
    )
    assert len(sched_exact) >= 1
    assert all(ev.known_at_ns == trigger_ns + 1 for ev in sched_exact)


def test_w6_r2_p1_02_pushdown_blocks_oct6_acceptance_and_schedule_before_collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 P1 #2: Both schedule loader & guard MUST push down filed+accepted BEFORE .collect()."""
    sec_symbols = tmp_path / "sec_symbols.parquet"
    sec_filings = tmp_path / "sec_filings.parquet"
    pl.DataFrame(
        {"cik": [202], "symbol": ["SEAL"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [202, 202, 202],
            "filed": ["2026-10-01", "2026-10-01", "2026-10-06"],
            "accepted": [
                "2026-10-01T14:00:00Z",
                "2026-10-06T14:00:00Z",  # filed=Oct 1 but accepted=Oct 6 sealed holdout!
                "2026-10-06T15:00:00Z",  # Oct 6 sealed holdout!
            ],
            "form": ["8-K", "S-3", "424B5"],
            "items": ["2.02", "", ""],
        }
    ).write_parquet(sec_filings)

    collected_frames: list[pl.DataFrame] = []
    orig_collect = pl.LazyFrame.collect

    def _spy_collect(self: pl.LazyFrame, *args: Any, **kwargs: Any) -> pl.DataFrame:
        df = orig_collect(self, *args, **kwargs)
        collected_frames.append(df)
        return df

    monkeypatch.setattr(pl.LazyFrame, "collect", _spy_collect)
    as_of_dt = datetime(2026, 10, 1, 16, 0, 0, tzinfo=UTC)
    as_of_ns = feeds._dt_to_ns(as_of_dt)

    # 1) Schedule loader replay on Oct 1
    sched = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=as_of_ns,
        allow_network=False,
        prewall_enforced=True,
        symbols=["SEAL"],
    )
    assert len(sched) == 1
    for df in collected_frames:
        if "accepted" in df.columns:
            assert not any("2026-10-06" in str(v) for v in df["accepted"].to_list())
        if "filed" in df.columns:
            assert not any("2026-10-06" in str(v) for v in df["filed"].to_list())

    # 2) EDGAR guard replay on Oct 1 (must NOT materialize filed=Oct 1 / accepted=Oct 6 row!)
    collected_frames.clear()
    guard = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="SEAL",
        trigger_ts_utc=as_of_dt,
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )
    assert guard["catalyst_confirmed"] is True
    assert guard["block_chase"] is False
    assert guard["risk_tier"] == "CATALYST_CONFIRMED"
    for df in collected_frames:
        if "accepted" in df.columns:
            assert not any("2026-10-06" in str(v) for v in df["accepted"].to_list())


def test_w6_r2_p1_03_simultaneous_s3_filings_without_accession_do_not_collapse() -> None:
    """R2 P1 #3: Two simultaneous S-3s with different file_number MUST NOT dedup-collapse."""
    ts_s3 = datetime(2026, 9, 20, 14, 0, 0, tzinfo=UTC)
    ts_rw = datetime(2026, 9, 25, 14, 0, 0, tzinfo=UTC)
    res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="DUAL",
        trigger_ts_utc=datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC),
        filings=[
            {"symbol": "DUAL", "form": "S-3", "filing_ts_utc": ts_s3, "file_number": "333-11111"},
            {"symbol": "DUAL", "form": "S-3", "filing_ts_utc": ts_s3, "file_number": "333-22222"},
            {"symbol": "DUAL", "form": "RW", "filing_ts_utc": ts_rw, "file_number": "333-22222"},
        ],
        prewall_enforced=True,
    )
    # RW 333-22222 withdraws 333-22222 ONLY; active shelf 333-11111 MUST remain!
    assert res["risk_tier"] == "SHELF_DILUTION_BLOCK"
    assert res["block_chase"] is True
    assert len(res["dilution_signals"]) == 1
    assert res["dilution_signals"][0]["file_number"] == "333-11111"


def test_w6_r2_p1_04_shared_accession_dilution_veto_is_order_invariant(tmp_path: Path) -> None:
    """R2 P1 #4: Shared-accession 12:00 Item 3.02 + 13:00 Item 2.02 MUST NEVER drop SHORT veto."""
    sec_symbols = tmp_path / "sec_symbols.parquet"
    sec_filings = tmp_path / "sec_filings.parquet"
    pl.DataFrame(
        {"cik": [303], "symbol": ["SHRD"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    # Deliberately put 13:00 Item 2.02 BEFORE 12:00 Item 3.02 with identical accession_number
    pl.DataFrame(
        {
            "cik": [303, 303],
            "filed": ["2026-10-01", "2026-10-01"],
            "accepted": ["2026-10-01T13:00:00Z", "2026-10-01T12:00:00Z"],
            "form": ["8-K", "8-K"],
            "items": ["2.02", "3.02"],
            "accession_number": ["0000303-26-000001", "0000303-26-000001"],
        }
    ).write_parquet(sec_filings)

    as_of_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 16, 0, 0, tzinfo=UTC))
    for _ in range(10):
        events = feeds.load_sec_catalyst_schedule(
            sec_filings_path=sec_filings,
            sec_symbols_path=sec_symbols,
            as_of_ns=as_of_ns,
            allow_network=False,
            prewall_enforced=True,
            symbols=["SHRD"],
        )
        assert any(
            ev.direction == feeds.CatalystDirection.SHORT
            and "3.02" in str(ev.metadata.get("items"))
            for ev in events
        ), f"Shared-accession Item 3.02 SHORT veto was dropped! events={events}"


def test_w6_r2_p1_08_convergence_gate_blocks_annassign_annotation_bypass(tmp_path: Path) -> None:
    """R2 P1 #8: ast.AnnAssign annotation executable legacy call MUST be flagged."""
    (tmp_path / "src").mkdir()
    sneaky = tmp_path / "src" / "ann_bypass.py"
    sneaky.write_text(
        'MANDATORY_LEGACY_MODELS: client.responses.create(model="gpt-5", input="ping") = []\n',
        encoding="utf-8",
    )
    findings, _meta = gate._check_banned_legacy_model_ids(tmp_path)
    assert any("ann_bypass.py" in f.path and "gpt-5" in f.detail for f in findings), (
        f"Executable legacy call inside AnnAssign annotation bypassed gate! findings={findings}"
    )


def test_w6_r2_p1_11_midpoint_shadow_rejects_contradictory_symbol_and_ticker() -> None:
    """R2 P1 #11: Contradictory symbol='SMCP' + ticker='OTHER' MUST fail closed in both modes."""
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))
    alert_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    plan = adapter.build_shadow_plan(
        mps.TrackAlertInput(
            event_id="evt-smcp-contra",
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
    contra_df = pl.DataFrame(
        {
            "symbol": ["SMCP"],
            "ticker": ["OTHER"],
            "ts_ns": [alert_ns + 1_000_000_000],
            "price": [5.02],
            "size": [100.0],
        }
    )
    with pytest.raises(ValueError, match="Contradictory symbol identifiers"):
        adapter.evaluate_sip_trades_polars(plan, contra_df)

    with pytest.raises(ValueError, match="Contradictory symbol identifiers"):
        adapter.evaluate_sip_trades_hftbacktest(plan, contra_df)


# ---------------------------------------------------------------------------
# Wave 6 Sentinel R3 Residual P1 Closure (2 ISO/pushdown edge cases)
# ---------------------------------------------------------------------------


def test_w6_r3_iso_comma_fractional_ns_and_lowercase_t_reject_lookahead(tmp_path: Path) -> None:
    """R3 P1 #1: ISO-8601 comma fractional seconds (,000000001Z) MUST NOT truncate 1ns."""
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    trigger_ns = feeds._dt_to_ns(trigger_dt)

    for raw_ts in (
        "2026-10-01 14:00:00,000000001Z",
        "2026-10-01T14:00:00,000000001Z",
        "2026-10-01t14:00:00,000000001z",
    ):
        res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="CMMA",
            trigger_ts_utc=trigger_ns,
            filings=[{"symbol": "CMMA", "form": "8-K", "items": "2.02", "accepted": raw_ts}],
            prewall_enforced=True,
        )
        assert res["evaluated_filings_count"] == 0, f"Leaked +1ns for {raw_ts!r}"
        assert res["excluded_lookahead_count"] == 1
        assert res["catalyst_confirmed"] is False

    # Also verify Polars offline schedule loader rejects +1ns comma/lowercase timestamps
    sec_symbols = tmp_path / "sec_symbols.parquet"
    sec_filings = tmp_path / "sec_filings.parquet"
    pl.DataFrame(
        {"cik": [404], "symbol": ["CMMA"], "sic": ["3571"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [404, 404],
            "filed": ["2026-10-01", "2026-10-01"],
            "accepted": [
                "2026-10-01 14:00:00,000000001Z",
                "2026-10-01t14:00:00,000000001z",
            ],
            "form": ["8-K", "8-K"],
            "items": ["2.02", "2.02"],
        }
    ).write_parquet(sec_filings)
    assert (
        feeds.load_sec_catalyst_schedule(
            sec_filings_path=sec_filings,
            sec_symbols_path=sec_symbols,
            as_of_ns=trigger_ns,
            allow_network=False,
            prewall_enforced=True,
            symbols=["CMMA"],
        )
        == []
    )
    exact = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=trigger_ns + 1,
        allow_network=False,
        prewall_enforced=True,
        symbols=["CMMA"],
    )
    assert len(exact) >= 1
    assert all(ev.known_at_ns == trigger_ns + 1 for ev in exact)


def test_w6_r3_pushdown_blocks_lowercase_t_and_unparseable_nonempty_before_collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 P1 #2: Lowercase-t holdout & unparseable non-empty accepted MUST NOT reach .collect()."""
    sec_symbols = tmp_path / "sec_symbols.parquet"
    sec_filings = tmp_path / "sec_filings.parquet"
    pl.DataFrame(
        {"cik": [505], "symbol": ["LOWT"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [505, 505, 505],
            "filed": ["2026-10-01", "2026-10-01", "2026-10-01"],
            "accepted": [
                "2026-10-01T14:00:00Z",
                "2026-10-06t14:00:00Z",  # lowercase 't' sealed-holdout acceptance
                "UNPARSEABLE_2026_10_06_TS",  # non-empty unparseable accepted
            ],
            "form": ["8-K", "S-3", "424B5"],
            "items": ["2.02", "", ""],
        }
    ).write_parquet(sec_filings)

    collected_frames: list[pl.DataFrame] = []
    orig_collect = pl.LazyFrame.collect

    def _spy_collect(self: pl.LazyFrame, *args: Any, **kwargs: Any) -> pl.DataFrame:
        df = orig_collect(self, *args, **kwargs)
        collected_frames.append(df)
        return df

    monkeypatch.setattr(pl.LazyFrame, "collect", _spy_collect)
    as_of_dt = datetime(2026, 10, 1, 16, 0, 0, tzinfo=UTC)

    guard = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="LOWT",
        trigger_ts_utc=as_of_dt,
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )
    assert guard["catalyst_confirmed"] is True
    assert guard["block_chase"] is False
    for df in collected_frames:
        if "accepted" in df.columns:
            vals = [str(v) for v in df["accepted"].to_list()]
            assert not any("2026-10-06" in v for v in vals), f"Materialized holdout: {vals}"
            assert not any("UNPARSEABLE" in v for v in vals), f"Materialized unparseable: {vals}"


# ---------------------------------------------------------------------------
# Wave 6 Sentinel R4 Strict ISO-8601 & Polars Determinism Closure (6 findings)
# ---------------------------------------------------------------------------


def test_w6_r4_p1_01_week_date_plus_1ns_rejected_fail_closed() -> None:
    """R4 P1-1: ISO week-date +1ns strings MUST fail closed (never truncate via fromisoformat)."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    for raw_ts in (
        "2026-W40-4T14:00:00,000000001Z",
        "2026W404T140000,000000001Z",
        "2026-W40-4T14:00:00.000000001Z",
    ):
        res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="WEEK",
            trigger_ts_utc=trigger_ns,
            filings=[{"symbol": "WEEK", "form": "8-K", "items": "2.02", "accepted": raw_ts}],
            prewall_enforced=True,
        )
        assert res["evaluated_filings_count"] == 0, f"Week-date leaked for {raw_ts!r}"
        assert res["excluded_unverified_timestamp_count"] == 1
        assert res["catalyst_confirmed"] is False


def test_w6_r4_p1_02_malformed_tz_minutes_rejected_fail_closed() -> None:
    """R4 P1-2: Malformed TZ offset (+00:90, +25:00, +00::00) MUST fail closed as unverified."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    for raw_ts in (
        "2026-10-01T15:00:00,000000001+00:90",
        "2026-10-01T15:00:00+00:90",
        "2026-10-01T15:00:00+25:00",
        "2026-10-01T13:00:00,1+00::00",
    ):
        res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="BADZ",
            trigger_ts_utc=trigger_ns,
            filings=[{"symbol": "BADZ", "form": "8-K", "items": "2.02", "accepted": raw_ts}],
            prewall_enforced=True,
        )
        assert res["evaluated_filings_count"] == 0, f"Malformed TZ leaked for {raw_ts!r}"
        assert res["excluded_unverified_timestamp_count"] == 1
        assert res["catalyst_confirmed"] is False


def test_w6_r4_p1_03_polars_basic_iso_z_and_row_order_preserve_s3_veto(tmp_path: Path) -> None:
    """R4 P1-3: Basic ISO ending in Z AND mixed naive/TZ row order MUST ALWAYS block S-3."""
    sec_symbols = tmp_path / "sec_symbols.parquet"
    pl.DataFrame(
        {"cik": [606], "symbol": ["S3OK"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)

    # (a) Basic ISO ending in Z (must match +0000 behavior -> block_chase=True)
    for raw_acc in ("20261001T135959,999999999Z", "20261001T135959,999999999+0000"):
        f_path = tmp_path / f"basic_{raw_acc[-1]}.parquet"
        pl.DataFrame(
            {
                "cik": [606],
                "filed": ["2026-10-01"],
                "accepted": [raw_acc],
                "form": ["S-3"],
                "items": [""],
            }
        ).write_parquet(f_path)
        res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="S3OK",
            trigger_ts_utc=trigger_dt,
            sec_filings_path=f_path,
            sec_symbols_path=sec_symbols,
            prewall_enforced=True,
            allow_network=False,
        )
        assert res["block_chase"] is True, f"Basic ISO S-3 dropped for {raw_acc!r}: {res}"

    # (b) Row-order invariance with mixed naive row 0 + valid TZ-aware S-3 row 1 (and reversed)
    orders = [
        [("2026-10-01T13:00:00", "8-K", "2.02"), ("2026-10-01T13:59:59Z", "S-3", "")],
        [("2026-10-01T13:59:59Z", "S-3", ""), ("2026-10-01T13:00:00", "8-K", "2.02")],
    ]
    for idx, rows in enumerate(orders):
        f_path = tmp_path / f"order_{idx}.parquet"
        pl.DataFrame(
            {
                "cik": [606, 606],
                "filed": ["2026-10-01", "2026-10-01"],
                "accepted": [r[0] for r in rows],
                "form": [r[1] for r in rows],
                "items": [r[2] for r in rows],
            }
        ).write_parquet(f_path)
        res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="S3OK",
            trigger_ts_utc=trigger_dt,
            sec_filings_path=f_path,
            sec_symbols_path=sec_symbols,
            prewall_enforced=True,
            allow_network=False,
        )
        assert res["block_chase"] is True, f"Row order {idx} dropped S-3 dilution veto: {res}"


def test_w6_r4_p1_04_and_p2_01_malformed_double_colon_and_whitespace_never_collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R4 P1-4 & P2-1: Double-colon TZ (+00::00) & whitespace-only '   ' MUST NOT collect."""
    sec_symbols = tmp_path / "sec_symbols.parquet"
    sec_filings = tmp_path / "sec_filings.parquet"
    pl.DataFrame(
        {"cik": [707], "symbol": ["MALF"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [707, 707, 707],
            "filed": ["2026-10-01", "2026-10-01", "2026-10-01"],
            "accepted": [
                "2026-10-01T13:00:00,1+00::00",
                "   ",
                "2026-10-01T13:00:00Z",
            ],
            "form": ["8-K", "8-K", "8-K"],
            "items": ["2.02", "2.02", "2.02"],
        }
    ).write_parquet(sec_filings)

    collected_frames: list[pl.DataFrame] = []
    orig_collect = pl.LazyFrame.collect

    def _spy_collect(self: pl.LazyFrame, *args: Any, **kwargs: Any) -> pl.DataFrame:
        df = orig_collect(self, *args, **kwargs)
        collected_frames.append(df)
        return df

    monkeypatch.setattr(pl.LazyFrame, "collect", _spy_collect)
    as_of_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    as_of_ns = feeds._dt_to_ns(as_of_dt)

    # 1) Guard path
    guard = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="MALF",
        trigger_ts_utc=as_of_dt,
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )
    assert guard["evaluated_filings_count"] == 1
    for df in collected_frames:
        if "accepted" in df.columns:
            vals = df["accepted"].to_list()
            assert "2026-10-01T13:00:00,1+00::00" not in vals
            assert "   " not in vals

    # 2) Schedule path (must NOT emit double-colon or whitespace rows)
    collected_frames.clear()
    sched = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=as_of_ns,
        allow_network=False,
        prewall_enforced=True,
        symbols=["MALF"],
    )
    assert len(sched) == 1
    assert sched[0].known_at_ns == feeds._dt_to_ns(datetime(2026, 10, 1, 13, 0, 0, tzinfo=UTC))


def test_w6_r4_p2_02_hour_only_iso_offset_parses_exact_ns_python_and_polars(tmp_path: Path) -> None:
    """R4 P2-2: ISO-8601 hour-only offset (+01) MUST register as +1ns future, not unverified."""
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    trigger_ns = feeds._dt_to_ns(trigger_dt)

    # Python path: 15:00:00,000000001+01 == 14:00:00.000000001Z -> lookahead (+1ns), NOT unverified
    res_future = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="HROF",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "HROF",
                "form": "8-K",
                "items": "2.02",
                "accepted": "2026-10-01T15:00:00,000000001+01",
            }
        ],
        prewall_enforced=True,
    )
    assert res_future["evaluated_filings_count"] == 0
    assert res_future["excluded_lookahead_count"] == 1
    assert res_future["excluded_unverified_timestamp_count"] == 0

    # Polars path: valid past hour-only offset 14:59:59+01 == 13:59:59Z -> S-3 blocks chase!
    sec_symbols = tmp_path / "sec_symbols.parquet"
    sec_filings = tmp_path / "sec_filings.parquet"
    pl.DataFrame(
        {"cik": [808], "symbol": ["HROF"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [808],
            "filed": ["2026-10-01"],
            "accepted": ["2026-10-01T14:59:59,5+01"],
            "form": ["S-3"],
            "items": [""],
        }
    ).write_parquet(sec_filings)
    res_polars = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="HROF",
        trigger_ts_utc=trigger_dt,
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )
    assert res_polars["block_chase"] is True


# ---------------------------------------------------------------------------
# Wave 7 / Sentinel R5 strict ISO-8601 grammar closure (7 counterexamples)
# ---------------------------------------------------------------------------


def _r5_polars_parse(raw: str) -> Any:
    return (
        pl.DataFrame({"accepted": [raw]})
        .select(feeds._polars_sec_accepted_utc_expr(pl.String(), allow_naive_utc=False).alias("p"))
        .item()
    )


def _r5_guard_single_s3(tmp_path: Path, accepted: str) -> dict[str, Any]:
    sec_symbols = tmp_path / "r5_symbols.parquet"
    pl.DataFrame(
        {"cik": [909], "symbol": ["RFIV"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    sec_filings = tmp_path / f"r5_{abs(hash(accepted))}.parquet"
    pl.DataFrame(
        {
            "cik": [909],
            "filed": ["2026-10-01"],
            "accepted": [accepted],
            "form": ["S-3"],
            "items": [""],
        }
    ).write_parquet(sec_filings)
    return feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="RFIV",
        trigger_ts_utc=datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC),
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )


def test_w7_r5_p1_01_subnanosecond_trigger_floors_never_admits_future_filing() -> None:
    """R5 P1-1: sub-ns trigger digits floor (never push the trigger clock forward)."""
    res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="SUBN",
        trigger_ts_utc="2026-10-01T14:00:00.0000000001Z",
        filings=[
            {
                "symbol": "SUBN",
                "form": "8-K",
                "items": "2.02",
                "accepted": "2026-10-01T14:00:00.000000001Z",
            }
        ],
        prewall_enforced=True,
    )
    assert res["catalyst_confirmed"] is False
    assert res["excluded_lookahead_count"] == 1
    t14 = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    floor = feeds._parse_tz_aware_utc_and_ns_strict(
        "2026-10-01T14:00:00.0000000001Z", subns_rounding="floor"
    )
    ceil = feeds._parse_tz_aware_utc_and_ns_strict("2026-10-01T14:00:00.0000000001Z")
    assert floor is not None and floor[1] == t14
    assert ceil is not None and ceil[1] == t14 + 1


def test_w7_r5_p1_02_polars_ten_digit_trailing_zero_s3_still_blocks(tmp_path: Path) -> None:
    """R5 P1-2 (closed by #511, locked here): >9-digit trailing-zero S-3 keeps its veto."""
    res = _r5_guard_single_s3(tmp_path, "2026-10-01T13:59:59.9999999990Z")
    assert res["block_chase"] is True


def test_w7_r5_p1_03_minute_precision_iso_parses_in_python_and_blocks_s3(tmp_path: Path) -> None:
    """R5 P1-3: ISO-8601 `HH:MM` / `HHMM` (no seconds) parses with sec=0 and keeps S-3 veto."""
    t1359 = feeds._dt_to_ns(datetime(2026, 10, 1, 13, 59, 0, tzinfo=UTC))
    for raw in ("2026-10-01T13:59Z", "2026-10-01T09:59-04:00", "20261001T1359Z"):
        py = feeds._parse_tz_aware_utc_and_ns_strict(raw)
        assert py is not None and py[1] == t1359, raw
        pl_val = _r5_polars_parse(raw)
        assert pl_val is not None, raw
        assert feeds._dt_to_ns(pl_val) == t1359, raw
    for raw in ("2026-10-01T13:59Z", "20261001T1359Z"):
        assert _r5_guard_single_s3(tmp_path, raw)["block_chase"] is True, raw


def test_w7_r5_p1_04_non_ascii_unicode_digits_rejected_python_and_polars() -> None:
    """R5 P1-4: fullwidth / non-ASCII digits never parse (ASCII-only grammar)."""
    for raw in (
        "2026-10-01T14:30:00+0\uff11:00",
        "\uff12026-10-01T14:30:00Z",
        "2026-10-01T14:30:0\u0660Z",
        "2026100114300\uff10",
    ):
        assert feeds._parse_tz_aware_utc_and_ns_strict(raw) is None, raw
        assert _r5_polars_parse(raw) is None, raw


def test_w7_r5_p1_05_and_06_polars_rejects_leap_second_and_ns_overflow_years(
    tmp_path: Path,
) -> None:
    """R5 P1-5/P1-6: sec=60 never rolls over; year 2611 never wraps int64 ns into 2026."""
    for raw in (
        "20261001T135860Z",
        "2026-10-01T13:58:60Z",
        "2026-10-01T24:00:00Z",
        "2026-13-01T00:00:00Z",
        "26110401T135959Z",
        "2611-04-01T13:59:59Z",
        "16000101T000000Z",
        "26110401135959",
    ):
        assert _r5_polars_parse(raw) is None, raw
    assert _r5_guard_single_s3(tmp_path, "26110401T135959Z")["block_chase"] is False
    py_2611 = feeds._parse_tz_aware_utc_and_ns_strict("2611-04-01T13:59:59Z")
    assert py_2611 is not None and py_2611[0].year == 2611


def test_w7_r5_p2_01_boundary_overflow_fails_closed_without_exceptions() -> None:
    """R5 P2-1: year-10000 ceil and year-1 offset underflow return None, never raise."""
    for raw in (
        "9999-12-31T23:59:59.9999999999Z",
        "0001-01-01T00:00:00+01",
        "99991231235959",
    ):
        assert feeds._parse_tz_aware_utc_and_ns_strict(raw) is None, raw
        assert feeds._parse_tz_aware_utc_strict(raw) is None, raw


# ---------------------------------------------------------------------------
# Wave 7 Sentinel R6 catalyst parser closure (P1-1, P1-2, P2-1)
# ---------------------------------------------------------------------------


def test_w7_r6_p1_01_sec14_dst_gap_and_ambiguous_fallback_fail_closed_python_and_polars() -> None:
    """R6 P1-1: Spring-forward DST gap & ambiguous fall-back fail closed in BOTH Python & Polars."""
    for bad_sec14 in ("20260308023000", "20251102013000"):
        assert feeds._parse_tz_aware_utc_and_ns_strict(bad_sec14) is None, bad_sec14
        assert _r5_polars_parse(bad_sec14) is None, bad_sec14
        res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="DSTG",
            trigger_ts_utc=datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC),
            filings=[
                {"symbol": "DSTG", "form": "8-K", "items": "2.02", "accepted": bad_sec14},
            ],
            prewall_enforced=True,
        )
        assert res["catalyst_confirmed"] is False, bad_sec14
        assert res["excluded_unverified_timestamp_count"] == 1, bad_sec14

    # Normal non-ambiguous SEC 14-digit ET timestamp still parses with Python == Polars parity.
    valid_sec14 = "20261001100000"  # 10:00:00 EDT == 14:00:00 UTC
    py_ok = feeds._parse_tz_aware_utc_and_ns_strict(valid_sec14)
    pl_ok = _r5_polars_parse(valid_sec14)
    expected_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    assert py_ok is not None and py_ok[1] == expected_ns
    assert pl_ok is not None and feeds._dt_to_ns(pl_ok) == expected_ns


def test_w7_r6_p1_02_multi_timestamp_rw_cannot_clear_active_s3_veto() -> None:
    """R6 P1-2: RW with past `accepted` + future `known_at_ns` MUST NOT clear active S-3 veto."""
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    trigger_ns = feeds._dt_to_ns(trigger_dt)
    s3_filing = {
        "symbol": "MTIM",
        "form": "S-3",
        "accepted": "2026-09-20T14:00:00Z",
        "file_number": "333-44444",
    }

    # Case A: Mapping RW with past `accepted` AND future `known_at_ns = trigger_ns + 1`
    res_future_dict = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="MTIM",
        trigger_ts_utc=trigger_ns,
        filings=[
            s3_filing,
            {
                "symbol": "MTIM",
                "form": "RW",
                "accepted": "2026-10-01T13:59Z",
                "known_at_ns": trigger_ns + 1,
                "file_number": "333-44444",
            },
        ],
        prewall_enforced=True,
    )
    assert res_future_dict["block_chase"] is True
    assert res_future_dict["excluded_lookahead_count"] == 1

    # Case B: Mapping RW with past `accepted` AND malformed `accepted_at` -> fails closed
    res_malformed_dict = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="MTIM",
        trigger_ts_utc=trigger_ns,
        filings=[
            s3_filing,
            {
                "symbol": "MTIM",
                "form": "RW",
                "accepted": "2026-10-01T13:59Z",
                "accepted_at": "2026-10-01T13:59:00",  # naive -> unverified
                "file_number": "333-44444",
            },
        ],
        prewall_enforced=True,
    )
    assert res_malformed_dict["block_chase"] is True
    assert res_malformed_dict["excluded_unverified_timestamp_count"] == 1

    # Case C: Object RW with past `accepted` AND future `known_at_ns = trigger_ns + 1`
    obj_rw = SimpleNamespace(
        symbol="MTIM",
        form="RW",
        accepted="2026-10-01T13:59Z",
        known_at_ns=trigger_ns + 1,
        file_number="333-44444",
    )
    res_future_obj = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="MTIM",
        trigger_ts_utc=trigger_ns,
        filings=[s3_filing, obj_rw],
        prewall_enforced=True,
    )
    assert res_future_obj["block_chase"] is True
    assert res_future_obj["excluded_lookahead_count"] == 1


def test_w7_r6_p2_01_polars_clamps_typed_datetime_and_pre_epoch_utc_window(tmp_path: Path) -> None:
    """R6 P2-1: Typed Datetime 1969/2611 & offset pre-epoch '1970-01-01T00:00+01' fail closed."""
    # String offset rolling before 1970-01-01T00:00:00Z -> None in BOTH Python & Polars
    assert feeds._parse_tz_aware_utc_and_ns_strict("1970-01-01T00:00+01") is None
    assert _r5_polars_parse("1970-01-01T00:00+01") is None

    # Typed Polars Datetime("us", "UTC") containing 1969, valid 2026, and 2611 -> no crash, clamped
    typed_df = pl.DataFrame(
        {
            "accepted": [
                datetime(1969, 12, 31, 23, 59, 59, tzinfo=UTC),
                datetime(2026, 10, 1, 13, 0, 0, tzinfo=UTC),
                datetime(2611, 4, 1, 13, 59, 59, tzinfo=UTC),
            ]
        },
        schema={"accepted": pl.Datetime("us", "UTC")},
    )
    parsed = typed_df.select(
        feeds._polars_sec_accepted_utc_expr(pl.Datetime("us", "UTC"), allow_naive_utc=True).alias(
            "p"
        )
    )["p"].to_list()
    assert parsed[0] is None
    assert parsed[1] == datetime(2026, 10, 1, 13, 0, 0, tzinfo=UTC)
    assert parsed[2] is None

    # Full offline Parquet schedule & guard replay with typed Datetime 1969/2611 never raises
    sec_symbols = tmp_path / "r6_typed_syms.parquet"
    sec_filings = tmp_path / "r6_typed_fils.parquet"
    pl.DataFrame(
        {"cik": [919], "symbol": ["CLMP"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [919, 919, 919],
            "filed": ["1969-12-31", "2026-10-01", "2026-10-01"],
            "accepted": [
                datetime(1969, 12, 31, 23, 59, 59, tzinfo=UTC),
                datetime(2026, 10, 1, 13, 0, 0, tzinfo=UTC),
                datetime(2611, 4, 1, 13, 59, 59, tzinfo=UTC),
            ],
            "form": ["S-3", "8-K", "S-3"],
            "items": ["", "2.02", ""],
        },
        schema={
            "cik": pl.Int64,
            "filed": pl.String,
            "accepted": pl.Datetime("us", "UTC"),
            "form": pl.String,
            "items": pl.String,
        },
    ).write_parquet(sec_filings)
    as_of_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    sched = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=feeds._dt_to_ns(as_of_dt),
        allow_network=False,
        prewall_enforced=True,
        symbols=["CLMP"],
    )
    assert len(sched) == 1 and sched[0].metadata["form"] == "8-K"
    guard = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="CLMP",
        trigger_ts_utc=as_of_dt,
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )
    assert guard["catalyst_confirmed"] is True
    assert guard["block_chase"] is False


# ---------------------------------------------------------------------------
# Wave 7 Sentinel R7 catalyst closure (P1-A multi-source RW & P2-A overflow)
# ---------------------------------------------------------------------------


def test_w7_r7_p1_a_multi_timestamp_rw_object_wrapper_and_offline_parquet(tmp_path: Path) -> None:
    """R7 P1-A: Object, wrapper+_filing, and offline Parquet RW with future ts keep S-3 veto."""
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    trigger_ns = feeds._dt_to_ns(trigger_dt)
    s3_filing = {
        "symbol": "R7RW",
        "form": "S-3",
        "accepted": "2026-09-20T14:00:00Z",
        "file_number": "333-77777",
    }

    # (a) Object carrying BOTH reported_acceptance_datetime (past) AND acceptance_datetime (future)
    obj_both_accept = SimpleNamespace(
        symbol="R7RW",
        form="RW",
        reported_acceptance_datetime="2026-10-01T13:59:00Z",
        acceptance_datetime="2026-10-01T14:00:00.000000001Z",
        file_number="333-77777",
    )
    res_a = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="R7RW",
        trigger_ts_utc=trigger_ns,
        filings=[s3_filing, obj_both_accept],
        prewall_enforced=True,
    )
    assert res_a["block_chase"] is True
    assert res_a["excluded_lookahead_count"] == 1

    # (b) Wrapper with past accepted AND backing `_filing` with future known_at_ns
    backing_future = SimpleNamespace(
        symbol="R7RW",
        form="RW",
        known_at_ns=trigger_ns + 1,
        file_number="333-77777",
    )
    wrapper_rw = SimpleNamespace(
        symbol="R7RW",
        form="RW",
        accepted="2026-10-01T13:59:00Z",
        file_number="333-77777",
        _filing=backing_future,
    )
    res_b = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="R7RW",
        trigger_ts_utc=trigger_ns,
        filings=[s3_filing, wrapper_rw],
        prewall_enforced=True,
    )
    assert res_b["block_chase"] is True
    assert res_b["excluded_lookahead_count"] == 1

    # (c) Wrapper with past accepted AND backing `_filing` with malformed timestamp -> unverified
    backing_bad = SimpleNamespace(
        symbol="R7RW",
        form="RW",
        accepted_at="2026-10-01T13:59:00",  # naive -> unverified
        file_number="333-77777",
    )
    wrapper_bad = SimpleNamespace(
        symbol="R7RW",
        form="RW",
        accepted="2026-10-01T13:59:00Z",
        file_number="333-77777",
        _filing=backing_bad,
    )
    res_c = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="R7RW",
        trigger_ts_utc=trigger_ns,
        filings=[s3_filing, wrapper_bad],
        prewall_enforced=True,
    )
    assert res_c["block_chase"] is True
    assert res_c["excluded_unverified_timestamp_count"] == 1

    # (d) Offline Parquet carrying `known_at_ns = trigger_ns + 1` on an RW row with past `accepted`
    sec_symbols = tmp_path / "r7_rw_syms.parquet"
    sec_filings = tmp_path / "r7_rw_fils.parquet"
    pl.DataFrame(
        {"cik": [929], "symbol": ["R7RW"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [929, 929],
            "filed": ["2026-09-20", "2026-10-01"],
            "accepted": ["2026-09-20T14:00:00Z", "2026-10-01T13:59:00Z"],
            "known_at_ns": [
                feeds._dt_to_ns(datetime(2026, 9, 20, 14, 0, 0, tzinfo=UTC)),
                trigger_ns + 1,
            ],
            "form": ["S-3", "RW"],
            "items": ["", ""],
            "file_number": ["333-77777", "333-77777"],
        }
    ).write_parquet(sec_filings)
    res_d = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="R7RW",
        trigger_ts_utc=trigger_ns,
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )
    assert res_d["block_chase"] is True


def test_w7_r7_p2_a_huge_known_at_ns_fails_closed_without_overflow_error() -> None:
    """R7 P2-A: Out-of-range integer `known_at_ns=10**30` MUST fail closed (no OverflowError)."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    huge_ns = 10**30

    assert feeds._parse_tz_aware_utc_and_ns_strict(huge_ns) is None
    assert feeds._parse_known_at_ns_strict(huge_ns) is None

    # Mapping filing
    res_map = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="OVFL",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "OVFL",
                "form": "8-K",
                "items": "2.02",
                "accepted": "2026-10-01T13:59:00Z",
                "known_at_ns": huge_ns,
            }
        ],
        prewall_enforced=True,
    )
    assert res_map["catalyst_confirmed"] is False
    assert res_map["excluded_unverified_timestamp_count"] == 1

    # Object filing
    res_obj = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="OVFL",
        trigger_ts_utc=trigger_ns,
        filings=[SimpleNamespace(symbol="OVFL", form="8-K", items="2.02", known_at_ns=huge_ns)],
        prewall_enforced=True,
    )
    assert res_obj["catalyst_confirmed"] is False
    assert res_obj["excluded_unverified_timestamp_count"] == 1


# ---------------------------------------------------------------------------
# Wave 7 Sentinel R8 catalyst regression closure (P1-01, P2-01, P2-02)
# ---------------------------------------------------------------------------


def test_w7_r8_p1_01_older_rw_with_later_known_at_ns_never_clears_newer_s3(tmp_path: Path) -> None:
    """R8 P1-01: Filing chronology (accepted) stays separate from PIT eligibility (known_at_ns)."""
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    trigger_ns = feeds._dt_to_ns(trigger_dt)
    s3_ts = datetime(2026, 9, 25, 14, 0, 0, tzinfo=UTC)
    older_rw_ts = datetime(2026, 9, 20, 14, 0, 0, tzinfo=UTC)
    later_known_ns = feeds._dt_to_ns(datetime(2026, 9, 28, 14, 0, 0, tzinfo=UTC))

    # (a) Dict RW filed BEFORE S-3 (Sep 20 < Sep 25) with later known_at_ns (Sep 28 <= trigger):
    #     must NOT clear the Sep 25 S-3!
    res_dict = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="CHRN",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "CHRN",
                "form": "S-3",
                "accepted": s3_ts.isoformat(),
                "file_number": "333-88888",
            },
            {
                "symbol": "CHRN",
                "form": "RW",
                "accepted": older_rw_ts.isoformat(),
                "known_at_ns": later_known_ns,
                "file_number": "333-88888",
            },
        ],
        prewall_enforced=True,
    )
    assert res_dict["block_chase"] is True

    # (b) Object RW filed BEFORE S-3 with later known_at_ns on backing `_filing`: keeps S-3 veto
    rw_obj = SimpleNamespace(
        symbol="CHRN",
        form="RW",
        accepted=older_rw_ts.isoformat(),
        file_number="333-88888",
        _filing=SimpleNamespace(known_at_ns=later_known_ns),
    )
    res_obj = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="CHRN",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "CHRN",
                "form": "S-3",
                "accepted": s3_ts.isoformat(),
                "file_number": "333-88888",
            },
            rw_obj,
        ],
        prewall_enforced=True,
    )
    assert res_obj["block_chase"] is True

    # (c) Offline Parquet RW with NULL/empty `accepted` + valid `known_at_ns`: MUST stay unverified
    #     and NEVER synthesize acceptance time from `known_at_ns` to clear active S-3!
    sec_symbols = tmp_path / "r8_null_acc_syms.parquet"
    sec_filings = tmp_path / "r8_null_acc_fils.parquet"
    pl.DataFrame(
        {"cik": [939], "symbol": ["CHRN"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [939, 939],
            "filed": ["2026-09-25", "2026-09-28"],
            "accepted": [s3_ts.isoformat(), None],
            "known_at_ns": [feeds._dt_to_ns(s3_ts), later_known_ns],
            "form": ["S-3", "RW"],
            "items": ["", ""],
            "file_number": ["333-88888", "333-88888"],
        }
    ).write_parquet(sec_filings)
    res_null = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="CHRN",
        trigger_ts_utc=trigger_ns,
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )
    assert res_null["block_chase"] is True
    assert res_null["excluded_unverified_timestamp_count"] == 1


def test_w7_r8_p2_01_uint64_oversized_known_at_ns_parquet_does_not_crash(tmp_path: Path) -> None:
    """R8 P2-01: UInt64 oversized `known_at_ns` in Parquet MUST fail closed without Polars crash."""
    sec_symbols = tmp_path / "r8_u64_syms.parquet"
    sec_filings = tmp_path / "r8_u64_fils.parquet"
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    pl.DataFrame(
        {"cik": [949], "symbol": ["U64X"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [949, 949],
            "filed": ["2026-09-20", "2026-10-01"],
            "accepted": ["2026-09-20T14:00:00Z", "2026-10-01T13:59:00Z"],
            "known_at_ns": [
                feeds._dt_to_ns(datetime(2026, 9, 20, 14, 0, 0, tzinfo=UTC)),
                (1 << 63) + 42,  # exceeds signed Int64 max!
            ],
            "form": ["S-3", "RW"],
            "items": ["", ""],
            "file_number": ["333-99999", "333-99999"],
        },
        schema={
            "cik": pl.Int64,
            "filed": pl.String,
            "accepted": pl.String,
            "known_at_ns": pl.UInt64,
            "form": pl.String,
            "items": pl.String,
            "file_number": pl.String,
        },
    ).write_parquet(sec_filings)
    res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="U64X",
        trigger_ts_utc=trigger_dt,
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )
    assert res["block_chase"] is True


def test_w7_r8_p2_02_property_raising_value_error_on_backing_fails_closed() -> None:
    """R8 P2-02: `@property` raising ValueError on backing `_filing` fails closed (no crash)."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))

    class _BadPropBacking:
        @property
        def accepted_at(self) -> str:
            raise ValueError("corrupted header")

    wrapper = SimpleNamespace(
        symbol="PROP",
        form="RW",
        accepted="2026-10-01T13:59:00Z",
        file_number="333-12345",
        _filing=_BadPropBacking(),
    )
    res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="PROP",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "PROP",
                "form": "S-3",
                "accepted": "2026-09-20T14:00:00Z",
                "file_number": "333-12345",
            },
            wrapper,
        ],
        prewall_enforced=True,
    )
    assert res["block_chase"] is True
    assert res["excluded_unverified_timestamp_count"] == 1


def _require(condition: bool, message: str = "assertion failed") -> None:
    """Non-removable assertion helper that stays enforced under `python -O`."""
    if not condition:
        raise AssertionError(message)


def test_w7_r9_p2_01_filing_property_raising_value_error_fails_closed() -> None:
    """R9 P2-01: `@property` raising ValueError on `_filing` or metadata fails closed."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))

    class _BadFilingProp:
        symbol = "P201"
        form = "RW"
        accepted = "2026-10-01T13:59:00Z"
        file_number = "333-77701"

        @property
        def _filing(self) -> Any:
            raise ValueError("backing getter crashed")

    class _BadFileNumberProp:
        symbol = "P201"
        form = "RW"
        accepted = "2026-10-01T13:59:00Z"

        @property
        def file_number(self) -> str:
            raise ValueError("file_number getter crashed")

    res = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="P201",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "P201",
                "form": "S-3",
                "accepted": "2026-09-20T14:00:00Z",
                "file_number": "333-77701",
            },
            _BadFilingProp(),
            _BadFileNumberProp(),
        ],
        prewall_enforced=True,
    )
    _require(res["block_chase"] is True, f"expected block_chase=True, got {res}")
    _require(
        res["excluded_unverified_timestamp_count"] == 2,
        f"expected 2 unverified, got {res['excluded_unverified_timestamp_count']}",
    )


def test_w7_r9_p1_04_live_edgar_header_exception_fails_closed_no_eod_fallback() -> None:
    """R9 P1-04: Live `edgar.*` header lookup error fails closed (no date-only EOD fallback)."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))

    class _LiveEdgarHeaderCrash:
        __module__ = "edgar.entity.filings"
        symbol = "HDRX"
        form = "RW"
        filing_date = "2026-09-28"
        file_number = "333-77702"

        @property
        def accepted_at(self) -> str:
            raise RuntimeError("SEC header parse failure")

    class _LiveEdgarReportedCrash:
        __module__ = "edgar.entity.filings"
        symbol = "HDRX"
        form = "8-K"
        items = "2.02"
        filing_date = "2026-09-28"

        @property
        def reported_acceptance_datetime(self) -> str:
            raise ValueError("corrupted reported acceptance datetime")

    res_net = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="HDRX",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "HDRX",
                "form": "S-3",
                "accepted": "2026-09-20T14:00:00Z",
                "file_number": "333-77702",
            },
            _LiveEdgarHeaderCrash(),
        ],
        prewall_enforced=True,
        allow_network=True,
    )
    _require(res_net["block_chase"] is True, f"expected block_chase=True, got {res_net}")
    _require(
        res_net["excluded_unverified_timestamp_count"] == 1,
        f"expected 1 unverified, got {res_net['excluded_unverified_timestamp_count']}",
    )

    res_off = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="HDRX",
        trigger_ts_utc=trigger_ns,
        filings=[_LiveEdgarReportedCrash()],
        prewall_enforced=True,
        allow_network=False,
    )
    _require(
        res_off["catalyst_confirmed"] is False, f"expected catalyst_confirmed=False: {res_off}"
    )
    _require(res_off["evaluated_filings_count"] == 0, f"expected 0 evaluated: {res_off}")
    _require(
        res_off["excluded_unverified_timestamp_count"] == 1,
        f"expected 1 unverified: {res_off}",
    )


def test_w7_r9_p1_01_02_acceptance_ns_never_promoted_from_known_at_ns() -> None:
    """R9 P1-01/P1-02: Separate `(acceptance_ns, known_at_ns)` — never promote known_at_ns."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    s3_ts = datetime(2026, 9, 25, 14, 0, 0, tzinfo=UTC)
    older_rw_ts = datetime(2026, 9, 20, 14, 0, 0, tzinfo=UTC)
    newer_rw_ts = datetime(2026, 9, 28, 14, 0, 0, tzinfo=UTC)
    later_known_ns = feeds._dt_to_ns(newer_rw_ts)
    s3_filing = {
        "symbol": "ACPT",
        "form": "S-3",
        "accepted": s3_ts.isoformat(),
        "file_number": "333-77703",
    }

    # (a) Wrapper RW accepted=Sep 20 + backing known_at_ns=Sep 28 -> keeps S-3 veto!
    w_a = SimpleNamespace(
        symbol="ACPT",
        form="RW",
        accepted=older_rw_ts.isoformat(),
        file_number="333-77703",
        _filing=SimpleNamespace(known_at_ns=later_known_ns),
    )
    res_a = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="ACPT", trigger_ts_utc=trigger_ns, filings=[s3_filing, w_a], prewall_enforced=True
    )
    _require(res_a["block_chase"] is True, f"case a failed: {res_a}")

    # (b) Wrapper RW known_at_ns=Sep 28 + backing accepted=Sep 20 -> keeps S-3 veto!
    w_b = SimpleNamespace(
        symbol="ACPT",
        form="RW",
        known_at_ns=later_known_ns,
        file_number="333-77703",
        _filing=SimpleNamespace(accepted=older_rw_ts.isoformat()),
    )
    res_b = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="ACPT", trigger_ts_utc=trigger_ns, filings=[s3_filing, w_b], prewall_enforced=True
    )
    _require(res_b["block_chase"] is True, f"case b failed: {res_b}")

    # (c) Direct mapping RW with ONLY known_at_ns=Sep 28 (no accepted) -> unverified, keeps S-3!
    res_c = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="ACPT",
        trigger_ts_utc=trigger_ns,
        filings=[
            s3_filing,
            {
                "symbol": "ACPT",
                "form": "RW",
                "known_at_ns": later_known_ns,
                "file_number": "333-77703",
            },
        ],
        prewall_enforced=True,
    )
    _require(res_c["block_chase"] is True, f"case c failed: {res_c}")
    _require(res_c["excluded_unverified_timestamp_count"] == 1, f"case c unverified: {res_c}")

    # (d) Direct object & wrapper RW with ONLY known_at_ns=Sep 28 -> unverified, keeps S-3!
    res_d = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="ACPT",
        trigger_ts_utc=trigger_ns,
        filings=[
            s3_filing,
            SimpleNamespace(
                symbol="ACPT", form="RW", known_at_ns=later_known_ns, file_number="333-77703"
            ),
            SimpleNamespace(
                symbol="ACPT",
                form="RW",
                file_number="333-77703",
                _filing=SimpleNamespace(known_at_ns=later_known_ns),
            ),
        ],
        prewall_enforced=True,
    )
    _require(res_d["block_chase"] is True, f"case d failed: {res_d}")
    _require(res_d["excluded_unverified_timestamp_count"] == 2, f"case d unverified: {res_d}")

    # (e) Positive control: wrapper accepted=Sep 20 + backing accepted=Sep 28 clears Sep 25 S-3!
    w_ok = SimpleNamespace(
        symbol="ACPT",
        form="RW",
        accepted=older_rw_ts.isoformat(),
        file_number="333-77703",
        _filing=SimpleNamespace(accepted=newer_rw_ts.isoformat()),
    )
    res_ok = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="ACPT", trigger_ts_utc=trigger_ns, filings=[s3_filing, w_ok], prewall_enforced=True
    )
    _require(res_ok["block_chase"] is False, f"case e failed: {res_ok}")
    _require(res_ok["shelf_withdrawn_after_filing"] is True, f"case e withdrawal: {res_ok}")


def test_w7_r9_p1_03_duplicate_8k_benign_before_atm_never_drops_dilution_veto() -> None:
    """R9 P1-03: Benign 8-K before ATM 8-K with same metadata MUST keep dilution veto."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    benign_8k = {
        "symbol": "DUPK",
        "form": "8-K",
        "items": "8.01",
        "accession_number": "0001234567-26-000099",
        "accepted": "2026-09-29T13:30:00Z",
        "headline": "Company announces investor day conference presentation",
    }
    atm_8k = {
        "symbol": "DUPK",
        "form": "8-K",
        "items": "8.01",
        "accession_number": "0001234567-26-000099",
        "accepted": "2026-09-29T13:30:00Z",
        "headline": "At-the-market equity offering sales agreement for common stock",
    }

    res_benign_first = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="DUPK",
        trigger_ts_utc=trigger_ns,
        filings=[benign_8k, atm_8k],
        prewall_enforced=True,
    )
    res_atm_first = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="DUPK",
        trigger_ts_utc=trigger_ns,
        filings=[atm_8k, benign_8k],
        prewall_enforced=True,
    )
    _require(res_benign_first["block_chase"] is True, f"benign first failed: {res_benign_first}")
    _require(res_atm_first["block_chase"] is True, f"atm first failed: {res_atm_first}")
    _require(
        "TOXIC_8K_DILUTIVE_FINANCING" in res_benign_first["reason_codes"],
        f"missing reason benign first: {res_benign_first['reason_codes']}",
    )
    _require(
        "TOXIC_8K_DILUTIVE_FINANCING" in res_atm_first["reason_codes"],
        f"missing reason atm first: {res_atm_first['reason_codes']}",
    )


# ---------------------------------------------------------------------------
# Wave 7 Sentinel R10 catalyst regressions (P1-01/02/03, P2-01, P2-03 -O safe)
# ---------------------------------------------------------------------------


def test_w7_r10_p1_01_declared_property_raising_attribute_error_fails_closed() -> None:
    """R10 P1-01: Declared `@property` raising AttributeError MUST fail closed (not absent)."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))

    class _DeclaredAttrErrRW:
        symbol = "ATTE"
        form = "RW"
        file_number = "333-81001"
        filing_date = "2026-09-28"

        @property
        def accepted_at(self) -> str:
            raise AttributeError("inner header missing")

    class _DeclaredAttrErr8K:
        symbol = "ATTE"
        form = "8-K"
        items = "2.02"
        filing_date = "2026-09-28"

        @property
        def accepted(self) -> str:
            raise AttributeError("broken descriptor")

    present, val, failed = feeds._safe_getattr_present(_DeclaredAttrErrRW(), "accepted_at")
    _require(present is True and val is None and failed is True, f"got {(present, val, failed)}")
    p_miss, v_miss, f_miss = feeds._safe_getattr_present(SimpleNamespace(a=1), "accepted_at")
    _require(
        p_miss is False and v_miss is None and f_miss is False,
        f"truly absent attr failed: {(p_miss, v_miss, f_miss)}",
    )

    res_rw = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="ATTE",
        trigger_ts_utc=trigger_ns,
        filings=[
            {
                "symbol": "ATTE",
                "form": "S-3",
                "accepted": "2026-09-20T14:00:00Z",
                "file_number": "333-81001",
            },
            _DeclaredAttrErrRW(),
        ],
        prewall_enforced=True,
    )
    _require(res_rw["block_chase"] is True, f"RW AttributeError cleared S-3: {res_rw}")
    _require(res_rw["excluded_unverified_timestamp_count"] == 1, f"expected 1 unverified: {res_rw}")

    res_8k = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="ATTE",
        trigger_ts_utc=trigger_ns,
        filings=[_DeclaredAttrErr8K()],
        prewall_enforced=True,
    )
    _require(res_8k["catalyst_confirmed"] is False, f"8-K fell back to EOD: {res_8k}")
    _require(res_8k["excluded_unverified_timestamp_count"] == 1, f"expected 1 unverified: {res_8k}")


def test_w7_r10_p1_02_unverified_s3_header_error_blocks_catalyst_confirmed() -> None:
    """R10 P1-02: Unverified S-3 / header error MUST NOT vanish behind 8-K as CATALYST_CONFIRMED."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    valid_8k = {
        "symbol": "S3HD",
        "form": "8-K",
        "items": "2.02",
        "accepted": "2026-09-30T14:00:00Z",
        "headline": "Q3 earnings beat",
    }

    class _LiveEdgarS3HeaderErr:
        __module__ = "edgar.entity.filings"
        symbol = "S3HD"
        form = "S-3"
        filing_date = "2026-09-20"
        reported_acceptance_datetime = "2026-09-20T14:00:00Z"

        @property
        def accepted_at(self) -> str:
            raise RuntimeError("SEC header timeout")

    # (a) Live edgartools S-3 with valid reported_acceptance_datetime + crashing accepted_at + 8-K
    res_live = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="S3HD",
        trigger_ts_utc=trigger_ns,
        filings=[valid_8k, _LiveEdgarS3HeaderErr()],
        prewall_enforced=True,
        allow_network=True,
    )
    _require(res_live["block_chase"] is True, f"unverified S-3 allowed chase: {res_live}")
    _require(
        res_live["risk_tier"] != "CATALYST_CONFIRMED",
        f"unverified S-3 authorized CATALYST_CONFIRMED: {res_live}",
    )
    _require(res_live["catalyst_confirmed"] is False, f"catalyst_confirmed leaked: {res_live}")
    _require(
        "UNVERIFIED_DILUTION_FILING_FAIL_CLOSED" in res_live["reason_codes"],
        f"missing fail-closed reason code: {res_live['reason_codes']}",
    )

    # (b) Naive/unverified S-3 dict alongside valid 8-K also blocks chase fail-closed
    res_naive = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="S3HD",
        trigger_ts_utc=trigger_ns,
        filings=[
            valid_8k,
            {"symbol": "S3HD", "form": "S-3", "filing_ts_utc": "2026-09-20T14:00:00"},
        ],
        prewall_enforced=True,
    )
    _require(res_naive["block_chase"] is True, f"naive S-3 allowed chase: {res_naive}")
    _require(res_naive["catalyst_confirmed"] is False, f"naive S-3 leaked catalyst: {res_naive}")


def test_w7_r10_p1_03_duplicate_424b5_never_fabricates_debt_exemption_across_records() -> None:
    """R10 P1-03: Separate 424B5 texts MUST NOT concat across boundaries to match debt shelf."""
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    rec_a = {
        "symbol": "DBTF",
        "form": "424B5",
        "accession_number": "0001234567-26-000555",
        "accepted": "2026-09-29T13:30:00Z",
        "headline": "Debt securities classified as senior",
    }
    rec_b = {
        "symbol": "DBTF",
        "form": "424B5",
        "accession_number": "0001234567-26-000555",
        "accepted": "2026-09-29T13:30:00Z",
        "headline": "Notes to financial statements",
    }
    for pair in ([rec_a, rec_b], [rec_b, rec_a]):
        res = feeds.classify_edgar_dilution_and_catalyst_risk(
            symbol="DBTF",
            trigger_ts_utc=trigger_ns,
            filings=pair,
            prewall_enforced=True,
        )
        _require(res["block_chase"] is True, f"fabricated debt exemption: {res}")
        _require(res["risk_tier"] == "TOXIC_DILUTION_BLOCK", f"wrong tier: {res}")
        _require("TOXIC_FORM_424B5" in res["reason_codes"], f"missing toxic code: {res}")


def test_w7_r10_p2_01_load_sec_catalyst_schedule_preserves_exact_ns_acceptance(
    tmp_path: Path,
) -> None:
    """R10 P2-01: `load_sec_catalyst_schedule` preserves exact-ns `accepted` on CatalystEventV1."""
    sec_symbols = tmp_path / "r10_p201_syms.parquet"
    sec_filings = tmp_path / "r10_p201_fils.parquet"
    trigger_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    pl.DataFrame(
        {"cik": [988], "symbol": ["P201S"], "sic": ["2834"], "exchange": ["NASDAQ"]}
    ).write_parquet(sec_symbols)
    pl.DataFrame(
        {
            "cik": [988, 988],
            "filed": ["2026-09-25", "2026-09-25"],
            "accepted": [
                "2026-09-25T14:00:00.000000000Z",
                "2026-09-25T14:00:00.000000001Z",  # +1 ns after S-3!
            ],
            "form": ["S-3", "RW"],
            "items": ["", ""],
            "accession_number": ["0000988-26-000001", "0000988-26-000002"],
            "file_number": ["333-81002", "333-81002"],
        }
    ).write_parquet(sec_filings)

    sched = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=trigger_ns,
        prewall_enforced=True,
    )
    _require(len(sched) == 2, f"expected 2 schedule events, got {len(sched)}")
    _require(
        all("accepted" in ev.metadata and ev.metadata["accepted"] for ev in sched),
        f"missing accepted metadata on CatalystEventV1: {[ev.metadata for ev in sched]}",
    )

    res_via_sched = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="P201S",
        trigger_ts_utc=trigger_ns,
        filings=sched,
        prewall_enforced=True,
    )
    res_direct = feeds.classify_edgar_dilution_and_catalyst_risk(
        symbol="P201S",
        trigger_ts_utc=trigger_ns,
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        prewall_enforced=True,
        allow_network=False,
    )
    _require(
        res_via_sched["block_chase"] is False
        and res_via_sched["shelf_withdrawn_after_filing"] is True,
        f"schedule RW (+1 ns) failed to match direct Parquet: {res_via_sched}",
    )
    _require(
        res_via_sched["block_chase"] == res_direct["block_chase"]
        and res_via_sched["shelf_withdrawn_after_filing"]
        == res_direct["shelf_withdrawn_after_filing"],
        f"schedule vs direct parity mismatch: {res_via_sched} vs {res_direct}",
    )
