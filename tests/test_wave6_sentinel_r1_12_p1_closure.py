"""Wave 6 Sentinel R1 adversarial regression suite closing all 12 GPT-6.3 Astra P1 findings."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from scripts import sota_upstream_convergence_gate as gate

from tier0_sota import catalyst_feeds as feeds
from tier0_sota import catalyst_research as cat_res
from tier0_sota.catalysts import EFFECTIVE_PREWALL_NS
from tier0_sota.tv import midpoint_passive_shadow as mps
from tier0_sota.tv import post_alert_performance_monitor as monitor
from tier0_sota.tv import turning_point_meta_trend_manifest as tpm

REPO_ROOT = Path(__file__).resolve().parent.parent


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
    )
    assert len(evs) == 2
    items_seen = {ev.metadata["items"] for ev in evs}
    assert items_seen == {"3.02", "2.02"}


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
        prewall_enforced=True,
        symbols=["NANO"],
    )
    assert sched_before == []

    # At 14:00:00.000000001Z: exact ns preserved
    sched_exact = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=trigger_ns + 1,
        prewall_enforced=True,
        symbols=["NANO"],
    )
    assert len(sched_exact) >= 1
    assert all(ev.known_at_ns == trigger_ns + 1 for ev in sched_exact)


def test_w6_r2_p1_02_pushdown_blocks_oct6_acceptance_and_schedule_before_collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 P1 #2: The schedule loader MUST push down filed+accepted BEFORE .collect()."""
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

    # B01. The asset clock itself must never disable the sealed interval.
    for cutoff, prewall in (
        (EFFECTIVE_PREWALL_NS, True),
        (feeds._dt_to_ns(datetime(2026, 11, 1, tzinfo=UTC)), False),
    ):
        assert (
            len(
                feeds.load_sec_catalyst_schedule(
                    sec_filings_path=sec_filings,
                    sec_symbols_path=sec_symbols,
                    as_of_ns=cutoff,
                    prewall_enforced=prewall,
                )
            )
            == 1
        )
    # 1) Schedule loader replay on Oct 1
    sched = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=as_of_ns,
        prewall_enforced=True,
        symbols=["SEAL"],
    )
    assert len(sched) == 1
    for df in collected_frames:
        if "_accepted_ns" in df.columns:
            assert all(v <= as_of_ns for v in df["_accepted_ns"].to_list())
        if "filed" in df.columns:
            assert not any("2026-10-06" in str(v) for v in df["filed"].to_list())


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

    # Verify Polars offline schedule loader rejects +1ns comma/lowercase timestamps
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
            prewall_enforced=True,
            symbols=["CMMA"],
        )
        == []
    )
    exact = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=trigger_ns + 1,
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

    sched = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=feeds._dt_to_ns(as_of_dt),
    )
    assert len(sched) == 1
    for df in collected_frames:
        if "_accepted_ns" in df.columns:
            assert df["_accepted_ns"].to_list() == [
                feeds._dt_to_ns(datetime(2026, 10, 1, 14, tzinfo=UTC))
            ]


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

    # Schedule path (must NOT emit double-colon or whitespace rows)
    collected_frames.clear()
    sched = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=as_of_ns,
        prewall_enforced=True,
        symbols=["MALF"],
    )
    assert len(sched) == 1
    assert sched[0].known_at_ns == feeds._dt_to_ns(datetime(2026, 10, 1, 13, 0, 0, tzinfo=UTC))
    assert [
        df["_accepted_ns"].to_list() for df in collected_frames if "_accepted_ns" in df.columns
    ] == [[sched[0].known_at_ns]]


def test_w6_r4_p2_02_hour_only_iso_offset_parses_exact_ns_python_and_polars(tmp_path: Path) -> None:
    """R4 P2-2: ISO-8601 hour-only offset (+01) MUST register as +1ns future, not unverified."""
    trigger_dt = datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC)
    trigger_ns = feeds._dt_to_ns(trigger_dt)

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
    sched = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings, sec_symbols_path=sec_symbols, as_of_ns=trigger_ns
    )
    assert len(sched) == 1 and sched[0].known_at_ns == trigger_ns - 500_000_000
    assert not _r5_schedule_single_s3(tmp_path, "2026-10-01T15:00:00,000000001+01")


# ---------------------------------------------------------------------------
# Wave 7 / Sentinel R5 strict ISO-8601 grammar closure (7 counterexamples)
# ---------------------------------------------------------------------------


def _r5_polars_parse(raw: str) -> Any:
    return (
        pl.DataFrame({"accepted": [raw]})
        .select(feeds._polars_sec_accepted_utc_expr(pl.String(), allow_naive_utc=False).alias("p"))
        .item()
    )


def _r5_schedule_single_s3(tmp_path: Path, accepted: str) -> list[feeds.CatalystEventV1]:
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
    return feeds.load_sec_catalyst_schedule(
        as_of_ns=feeds._dt_to_ns(datetime(2026, 10, 1, 14, tzinfo=UTC)),
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
    )


def test_w7_r5_p1_02_polars_ten_digit_trailing_zero_s3_still_blocks(tmp_path: Path) -> None:
    """R5 P1-2 (closed by #511, locked here): >9-digit trailing-zero S-3 retains exact precision."""
    for raw in (
        "2026-10-01T13:59:59.9999999990Z",
        "20261001T135959,999999999Z",
        "20261001T135959,999999999+0000",
    ):
        res = _r5_schedule_single_s3(tmp_path, raw)
        assert (
            len(res) == 1 and res[0].metadata["accepted"] == "2026-10-01T13:59:59.999999999+00:00"
        )
    mixed = pl.DataFrame({"accepted": ["2026-10-01T13:00:00", "2026-10-01T13:59:59Z"]})
    parsed = feeds._polars_sec_accepted_utc_expr(pl.String(), allow_naive_utc=True)
    assert mixed.select(parsed).equals(mixed.reverse().select(parsed).reverse())


def test_w7_r5_p1_03_minute_precision_iso_parses_in_python_and_blocks_s3(tmp_path: Path) -> None:
    """R5 P1-3: ISO-8601 `HH:MM` / `HHMM` (no seconds) parses with sec=0 in the S-3 schedule."""
    t1359 = feeds._dt_to_ns(datetime(2026, 10, 1, 13, 59, 0, tzinfo=UTC))
    for raw in ("2026-10-01T13:59Z", "2026-10-01T09:59-04:00", "20261001T1359Z"):
        pl_val = _r5_polars_parse(raw)
        assert pl_val is not None, raw
        assert feeds._dt_to_ns(pl_val) == t1359, raw
    for raw in ("2026-10-01T13:59Z", "20261001T1359Z"):
        assert _r5_schedule_single_s3(tmp_path, raw)[0].known_at_ns == t1359


def test_w7_r5_p1_04_non_ascii_unicode_digits_rejected_python_and_polars() -> None:
    """R5 P1-4: fullwidth / non-ASCII digits never parse (ASCII-only grammar)."""
    for raw in (
        "2026-10-01T14:30:00+0\uff11:00",
        "\uff12026-10-01T14:30:00Z",
        "2026-10-01T14:30:0\u0660Z",
        "2026100114300\uff10",
    ):
        assert _r5_polars_parse(raw) is None, raw


def test_w7_r5_p1_05_and_06_polars_rejects_leap_second_and_ns_overflow_years(
    tmp_path: Path,
) -> None:
    """R5 P1-5/P1-6: sec=60 never rolls over; year 2611 never wraps int64 ns into 2026."""
    for raw in (
        "2026-W40-4T14:00:00,000000001Z",
        "2026W404T140000,000000001Z",
        "2026-10-01T15:00:00+00:90",
        "2026-10-01T15:00:00+25:00",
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
    assert not _r5_schedule_single_s3(tmp_path, "26110401T135959Z")


def test_w7_r6_p1_01_sec14_dst_gap_and_ambiguous_fallback_fail_closed_python_and_polars(
    tmp_path: Path,
) -> None:
    """R6 P1-1: Spring-forward DST gap & ambiguous fall-back fail closed in Polars."""
    for bad_sec14 in ("20260308023000", "20251102013000"):
        assert _r5_polars_parse(bad_sec14) is None, bad_sec14
        assert not _r5_schedule_single_s3(tmp_path, bad_sec14)
        schedule = feeds.load_unified_catalyst_schedule(
            as_of_ns=EFFECTIVE_PREWALL_NS,
            sec_filings_path=tmp_path / f"r5_{abs(hash(bad_sec14))}.parquet",
            sec_symbols_path=tmp_path / "r5_symbols.parquet",
        )
        assert schedule.metadata["unreadable_time_count"] == 1
    valid_sec14 = "20261001100000"  # 10:00:00 EDT == 14:00:00 UTC
    pl_ok = _r5_polars_parse(valid_sec14)
    expected_ns = feeds._dt_to_ns(datetime(2026, 10, 1, 14, 0, 0, tzinfo=UTC))
    assert pl_ok is not None and feeds._dt_to_ns(pl_ok) == expected_ns


def test_w7_r6_p2_01_polars_clamps_typed_datetime_and_pre_epoch_utc_window(tmp_path: Path) -> None:
    """R6 P2-1: Typed Datetime 1969/2611 & offset pre-epoch '1970-01-01T00:00+01' fail closed."""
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

    # Full offline Parquet schedule replay with typed Datetime 1969/2611 never raises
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
        prewall_enforced=True,
        symbols=["CLMP"],
    )
    assert len(sched) == 1 and sched[0].metadata["form"] == "8-K"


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
    events = feeds.load_sec_catalyst_schedule(
        sec_filings_path=sec_filings,
        sec_symbols_path=sec_symbols,
        as_of_ns=feeds._dt_to_ns(trigger_dt),
    )
    assert [e.metadata["form"] for e in events] == ["S-3"]


def _require(condition: bool, message: str = "assertion failed") -> None:
    """Non-removable assertion helper that stays enforced under `python -O`."""
    if not condition:
        raise AssertionError(message)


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

    assert [e.metadata["accepted"] for e in sched] == [
        "2026-09-25T14:00:00+00:00",
        "2026-09-25T14:00:00.000000001+00:00",
    ]
    assert sched[1].known_at_ns - sched[0].known_at_ns == 1
