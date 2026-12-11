"""Deterministic offline tests for Trading Performance Enactment Wave 1 surgical fixes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tier0_sota.live import merit, runner, scanner

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _load_nonstop_loop_module() -> Any:
    script_path = REPO_ROOT / "scripts" / "run_nonstop_compounding_loop.py"
    spec = importlib.util.spec_from_file_location("run_nonstop_compounding_loop_w1", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_grand_market_ranking_caps_disarmed_bloat_and_preserves_counts_and_explicit_disarms(
    tmp_path: Path,
) -> None:
    """Fast-pathing illiquid snap_meta & capping disarmed_candidates eliminates 35MB bloat."""
    now_iso = "2026-10-15T14:35:00+00:00"
    candidates = [
        {
            "symbol": "NVDA",
            "price": 143.5,
            "daily_change_pct": 4.8,
            "tod_rvol": 6.2,
            "dollar_vol": 950_000_000.0,
            "spread_bps": 2.0,
            "side": "BUY",
            "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
            "decisive_confidence_score": 88.0,
            "mtf_summary": {"aligned_count": 5, "total_intervals": 5},
        },
        {
            "symbol": "SLGL",
            "price": 1.45,
            "daily_change_pct": 12.0,
            "tod_rvol": 14.0,
            "dollar_vol": 500_000.0,
            "spread_bps": 65.0,
            "side": "BUY",
        },
        {
            "symbol": "MU",
            "price": 105.0,
            "daily_change_pct": 2.1,
            "tod_rvol": 2.0,
            "dollar_vol": 120_000_000.0,
            "spread_bps": 3.0,
            "side": "BUY",
            "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        },
    ]
    # Simulate 300 illiquid penny sweep rows + 40 liquid-but-low-score sweep rows.
    snap_meta: dict[str, dict[str, Any]] = {}
    for idx in range(300):
        snap_meta[f"PNY{idx:03d}"] = {
            "symbol": f"PNY{idx:03d}",
            "price": 0.75,
            "daily_change_pct": 0.2,
            "tod_rvol": 0.5,
            "dollar_vol": 15_000.0,
            "spread_bps": 120.0,
        }
    for idx in range(40):
        snap_meta[f"LOW{idx:03d}"] = {
            "symbol": f"LOW{idx:03d}",
            "price": 25.0,
            "daily_change_pct": 0.1,
            "tod_rvol": 0.4,
            "dollar_vol": 8_000_000.0,
            "spread_bps": 4.0,
        }

    out_path = tmp_path / "grand_market_ranking_manifest.json"
    doc = scanner.build_grand_market_ranking(
        candidates,
        snap_meta=snap_meta,
        macro_regime=1,
        active_session="RTH",
        universe_scanned=len(snap_meta) + len(candidates),
        generated_at_utc=now_iso,
        output_path=out_path,
        top_n=15,
        max_disarmed_candidates=10,
    )

    unbounded = scanner.build_grand_market_ranking(
        candidates,
        snap_meta=snap_meta,
        macro_regime=1,
        active_session="RTH",
        universe_scanned=len(snap_meta) + len(candidates),
        generated_at_utc=now_iso,
        top_n=15,
        max_disarmed_candidates=len(snap_meta) + len(candidates),
    )

    assert out_path.is_file()
    assert json.loads(out_path.read_text(encoding="utf-8")) == doc
    # Explicit disarmed candidates SLGL & MU MUST always be retained for downstream audit.
    disarmed_syms = {r["symbol"] for r in doc["disarmed_candidates"]}
    assert {"SLGL", "MU"} <= disarmed_syms
    # Serialized disarmed list is bounded: 2 explicit + <= 10 non-explicit = <= 12.
    assert len(doc["disarmed_candidates"]) <= 12
    # Exact independently derived disarmed membership & count from fixture inputs (NB-1):
    # 2 explicit disarmed candidates (SLGL, MU) + 300 PNY + 40 LOW = 342 (343 total - 1 NVDA).
    expected_disarmed_syms = (
        {"SLGL", "MU"}
        | {f"PNY{idx:03d}" for idx in range(300)}
        | {f"LOW{idx:03d}" for idx in range(40)}
    )
    assert set(doc["disarmed_symbols"]) == expected_disarmed_syms
    assert doc["summary"]["disarmed_count"] == 342
    # Exact equality against unbounded reference for counts, compact membership, and TV consumers.
    assert doc["summary"]["disarmed_count"] == unbounded["summary"]["disarmed_count"]
    assert (
        doc["summary"]["disarmed_quarantine_count"]
        == unbounded["summary"]["disarmed_quarantine_count"]
    )
    assert doc["disarmed_symbols"] == unbounded["disarmed_symbols"]
    assert len(doc["disarmed_symbols"]) == doc["summary"]["disarmed_count"]
    assert doc["summary"]["total_candidates"] == 343
    assert doc["summary"]["primary_focus_symbol"] == "NVDA"

    from tier0_sota.tv import tickets as tv_tickets

    assert tv_tickets._extract_grand_disarmed_symbols(
        grand_ranking=doc
    ) == tv_tickets._extract_grand_disarmed_symbols(grand_ranking=unbounded)
    dummy_bp = {
        "generated_at_et": "2026-10-15T10:35:00-04:00",
        "generated_at_utc": now_iso,
        "active_session": "RTH",
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_1000",
        "primary_focus_symbol": "NVDA",
        "grand_rank_alerts": [],
        "grand_rank_alerts_by_type": {},
    }
    bounded_alerts = tv_tickets.build_tv_grand_rank_alerts_document(dummy_bp, grand_ranking=doc)
    unbounded_alerts = tv_tickets.build_tv_grand_rank_alerts_document(
        dummy_bp, grand_ranking=unbounded
    )
    assert (
        bounded_alerts["disarmed_quarantined_count"]
        == unbounded_alerts["disarmed_quarantined_count"]
        == unbounded["summary"]["disarmed_count"]
    )


def test_volume_breakpoint_derives_causal_bar_vol_ratio_and_zscore_from_live_bars() -> None:
    """When scanner rows omit bar_vol_ratio/vol_zscore, derive strictly causal stats from bars."""
    start = datetime(2026, 10, 15, 14, 0, tzinfo=UTC)
    bars: list[SimpleNamespace] = []
    # 12 baseline bars with mild variance + final surge bar (5x baseline mean).
    base_vols = [
        1000.0,
        1050.0,
        950.0,
        1020.0,
        980.0,
        1010.0,
        990.0,
        1040.0,
        960.0,
        1030.0,
        970.0,
        1000.0,
    ]
    for i, v in enumerate(base_vols):
        bars.append(
            SimpleNamespace(
                timestamp=start + timedelta(minutes=i),
                open=100.0 + i * 0.05,
                high=100.2 + i * 0.05,
                low=99.9 + i * 0.05,
                close=100.1 + i * 0.05,
                volume=v,
            )
        )
    bars.append(
        SimpleNamespace(
            timestamp=start + timedelta(minutes=len(base_vols)),
            open=100.7,
            high=102.0,
            low=100.6,
            close=101.9,
            volume=5200.0,
        )
    )

    row_missing_bvr = {
        "symbol": "SOXX",
        "price": 235.0,
        "daily_change_pct": 3.4,
        "tod_rvol": 110.0,
        "dollar_vol": 450_000_000.0,
        "spread_bps": 2.0,
        "side": "BUY",
        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
        "decisive_confidence_score": 86.0,
    }
    doc = scanner.build_grand_market_ranking(
        [row_missing_bvr],
        bars_map={"SOXX": bars},
        historical_edge_by_symbol={
            "SOXX": {
                "historical_edge_tier": "UNMAPPED",
                "n_ignition_events": 40,
                "n_reconcile_events": 15,
                "mtf_intervals_available": 5,
                "mtf_coverage_ratio": 1.0,
                "ignition_1r_hit_rate": 0.55,
                "ignition_stop_survival_rate": 0.72,
                "reconcile_reversal_hit_rate": 0.50,
            }
        },
        macro_regime=1,
        active_session="RTH",
        top_n=5,
    )
    assert doc["top_candidates"]
    soxx = doc["top_candidates"][0]
    vb = soxx["volume_breakpoint"]
    assert vb["bar_vol_ratio"] >= 5.0
    assert vb["vol_zscore"] > 10.0
    assert vb["extreme_early_vol_breakpoint"] is True
    # Previously stuck at 81.0 (< 82.0) when extreme_early_vol_breakpoint was hardcoded False.
    assert soxx["opportunity_quality_score"] >= 82.0

    # Explicit row values must NEVER be overwritten by bar derivation.
    vb_explicit = scanner._build_volume_breakpoint_payload(
        {"tod_rvol": 5.0, "bar_vol_ratio": 1.25, "vol_zscore": 0.5},
        active_session="RTH",
        chg=2.0,
        bars_seq=bars,
    )
    assert vb_explicit["bar_vol_ratio"] == 1.25
    assert vb_explicit["vol_zscore"] == 0.5


def test_run_cycle_releases_runner_duckdb_lock_before_scanner_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """paper_farm_runner.duckdb lock must be released BEFORE scanner.scan() runs."""
    events: list[str] = []

    @contextmanager
    def _fake_open_duckdb(path: Path, **_kw: Any):
        events.append(f"duckdb_enter:{path.name}")
        try:
            yield None
        finally:
            events.append(f"duckdb_exit:{path.name}")

    class _FakeScanner:
        data_client = object()

        def scan(self, *, top_k: int, output_path: Path) -> dict[str, Any]:
            del top_k
            events.append("scanner_scan")
            doc = {"ranked_count": 1, "entries": [], "macro_regime": {}}
            output_path.write_text(json.dumps(doc), encoding="utf-8")
            return doc

    class _FakeFarm:
        lanes: dict[str, Any] = {}
        ibkr = SimpleNamespace(status_path=tmp_path / "ibkr_status.json", rate_budget_max_rpm=3000)

        def __init__(self, _manifest_dir: Path) -> None:
            pass

    monkeypatch.setattr(runner, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(runner, "open_bounded_duckdb", _fake_open_duckdb)
    monkeypatch.setattr(runner, "PaperFarmCoordinator", _FakeFarm)
    monkeypatch.setattr(runner, "ibkr_health", lambda _ibkr: False)
    monkeypatch.setattr(
        runner.ExtremeMoverScanner, "from_env", classmethod(lambda cls, **_kw: _FakeScanner())
    )
    monkeypatch.setattr(
        runner,
        "refresh_accounts",
        lambda *_a, **_kw: events.append("refresh_accounts"),
    )
    monkeypatch.setattr(
        "tier0_sota.live.execution.cost_calibration_allows_entry",
        lambda _mdir: True,
    )
    monkeypatch.setattr(runner, "build_live_lane_preset_bundle", lambda *_a, **_kw: {})
    monkeypatch.setattr(
        runner,
        "reconcile_staged_tv_presets_for_engine",
        lambda *_a, **_kw: {
            "schema_version": "tier0.tv-engine-coordination.v1",
            "staged_alerts_evaluated": 0,
            "ready_for_operator_confirm_count": 0,
            "blocked_count": 0,
            "active_positions_count": 0,
            "adopted_external_positions_count": 0,
            "synthetic_offhours_trailed_count": 0,
            "peak_reverse_armed_count": 0,
            "rapid_reentry_ready_count": 0,
            "any_breaker_tripped": False,
            "venue_order_handles": {"combined_max_rpm": 3000},
        },
    )
    monkeypatch.setattr(
        runner,
        "refresh_tickets_from_paths",
        lambda **_kw: {"staged_count": 0, "standby_presets": []},
    )
    monkeypatch.setattr(
        runner,
        "aggregate_paper_farm_performance",
        lambda *_a, **_kw: {
            "generated_at_utc": "2026-12-01T20:30:00+00:00",
            "summary": {"tca_fills_count": 10},
            "paper_live_deployed": False,
            "per_lane": {},
            "tv_half_auto": {},
        },
    )

    runner.run_cycle(tmp_path, top_k=15, pins=("SOXL",))

    assert events == [
        "duckdb_enter:paper_farm_runner.duckdb",
        "refresh_accounts",
        "duckdb_exit:paper_farm_runner.duckdb",
        "scanner_scan",
    ]


def test_live_tier3_status_refresh_state_persists_fail_closed_merit_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--refresh-merit-state replaces NO_MERIT_RECORD_YET without promoting sans live evidence."""
    monkeypatch.delenv("LIVE_EXECUTION_ENABLED", raising=False)
    shared_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    shared_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)

    # 1. Missing state without init_state must NOT fabricate a PRIOR_STATE_MISSING demotion.
    t0 = datetime(2026, 12, 1, 20, 30, tzinfo=UTC)
    res_missing = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, init_state=False, refresh_state=True, now_utc=t0
    )
    assert res_missing["state_refreshed_now"] is False
    assert res_missing["mode"] == "READ_ONLY"
    assert not (live_dir / "live_promotion_state.json").exists()

    # 2. Seed initial NO_MERIT_RECORD_YET state, then refresh fail-closed.
    state_path = live_dir / "live_promotion_state.json"
    init_doc = merit.initial_promotion_state(now_utc=t0 - timedelta(days=2))
    state_path.write_text(json.dumps(init_doc, indent=2), encoding="utf-8")
    assert init_doc["legs"]["LONG"]["hold_reasons"] == ["NO_MERIT_RECORD_YET"]

    res_refreshed = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, init_state=False, refresh_state=True, now_utc=t0
    )
    assert res_refreshed["state_refreshed_now"] is True
    assert res_refreshed["mode"] == "MERIT_REFRESH"

    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted["updated_at"] == t0.isoformat()
    assert persisted["record_inputs_hash"] is not None
    assert persisted["record_sha256"] is not None
    # P2-10: returned hashes MUST match the persisted transition byte-for-byte.
    assert res_refreshed["record_inputs_hash"] == persisted["record_inputs_hash"]
    assert res_refreshed["record_sha256"] == persisted["record_sha256"]
    for leg in ("LONG", "SHORT"):
        assert persisted["legs"][leg]["status"] == "PAPER"
        assert persisted["legs"][leg]["live_entry_eligible"] is False
        assert persisted["legs"][leg]["latched"] is False
        assert "NO_MERIT_RECORD_YET" not in persisted["legs"][leg]["hold_reasons"]
        assert "LIVE_EVIDENCE_MISSING" in persisted["legs"][leg]["hold_reasons"]


def test_compounding_loop_feedback_summary_and_optuna_accumulation(tmp_path: Path) -> None:
    """Fix promoted_symbols / symbol_rules lane_overrides counting and Optuna trial progression."""
    mod = _load_nonstop_loop_module()

    # Real compounding_feedback_policy_manifest.json schema uses promoted_symbols + symbol_rules.
    fb_doc = {
        "schema_version": "tier0.compounding-feedback-policy.v1",
        "generated_at_utc": "2026-12-01T19:21:32+00:00",
        "observational_postwall_only": True,
        "prewall_training_isolated": True,
        "paper_only": True,
        "live_execution_enabled": False,
        "quarantined_symbols": ["ANDD", "CRWV"],
        "stepped_down_symbols": ["AMD"],
        "promoted_symbols": ["KWEB", "SNDK", "SOXX", "TQQQ", "TSLA", "XP"],
        "quarantined_lane_pairs": ["ALPACA_PA1:ANDD", "ALPACA_PA1:CRWV"],
        "symbol_rules": {
            "AMD": {"lane_overrides": {"ALPACA_PA3": "PROMOTED_WINNER"}},
            "ANT": {
                "lane_overrides": {
                    "ALPACA_PA1": "QUARANTINED",
                    "ALPACA_PA2": "PROMOTED_WINNER",
                    "ALPACA_PA3": "PROMOTED_WINNER",
                }
            },
        },
        "paper_counterfactual": {"avoided_bleed_usd": 136360.13},
        "live_counterfactual": {"avoided_bleed_usd": 2602.06},
    }
    (tmp_path / mod.COMPOUNDING_FEEDBACK_FILENAME).write_text(json.dumps(fb_doc), encoding="utf-8")

    summary = mod._summarize_compounding_feedback(tmp_path)
    assert summary["present"] is True
    assert summary["promoted_winners"] == ["KWEB", "SNDK", "SOXX", "TQQQ", "TSLA", "XP"]
    assert summary["lane_overrides_count"] == 4

    # Optuna progression: prev=153, Stage 1 ran 24 trials, Stage 2 study advanced 36 -> 39 verified.
    (tmp_path / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
                    "complete_trials": 39,
                    "trials_total": 39,
                    "profiles": {"p1": {}, "p2": {}, "p3": {}},
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / mod.HISTORICAL_CALIBRATION_FILENAME).write_text(
        json.dumps({"optuna": {"n_trials": 24}}), encoding="utf-8"
    )
    (tmp_path / "early_mover_tuning_manifest.json").write_text(
        json.dumps(
            {
                "trials_total": 4380,
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 3794,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    totals = mod._compute_compounding_totals(
        manifest_dir=tmp_path,
        prev_status={
            "compounding_totals": {
                "cycles_completed": 67,
                "optuna_trials_total": 153,
                "stage_2_study_trials_total": 36,
            }
        },
        stage_1={"status": "ok", "trials_completed": 24},
        stage_2={"status": "ok", "mlflow_logged": True, "xerj_pushed": True},
        stage_3={"manifests": {"tca_calibration": {"duckdb_tca_rows": 1563}}},
    )
    assert totals["optuna_trials_total"] == 180
    assert totals["stage_2_study_trials_total"] == 39
    assert totals["early_mover_optuna_trials_total"] == 4380
    assert totals["prewall_ledger_cumulative_k"] == 3794


def test_observe_systemd_unit_and_timer_bounds_and_risk_sha256() -> None:
    """Verify updated observe systemd resource/cadence bounds and immutable risk.py digest."""
    svc = (REPO_ROOT / "docker" / "systemd" / "tier0-paper-farm-observe.service").read_bytes()
    tmr = (REPO_ROOT / "docker" / "systemd" / "tier0-paper-farm-observe.timer").read_bytes()
    assert b"\r\n" not in svc and b"\r\n" not in tmr
    svc_text = svc.decode("utf-8")
    tmr_text = tmr.decode("utf-8")
    assert "MemoryHigh=1G" in svc_text
    assert "MemoryMax=1536M" in svc_text
    assert "TimeoutStartSec=120" in svc_text
    assert "45s Observation Timer" in tmr_text
    assert "OnUnitActiveSec=45s" in tmr_text

    risk_digest = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_digest == EXPECTED_RISK_SHA256


def test_cbrs_playback_profile_not_dropped_and_mtf_short_side_not_flipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CBRS (960 pre-wall events, 5/5 MTF SHORT) must stay RICH and SELL with SHORT stop."""
    now_utc = datetime(2026, 12, 1, 14, 35, tzinfo=UTC)
    bars_start = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=25)

    # 25 steadily declining 1m bars -> aligned SHORT MTF trend even if daily_change_pct > 0.
    cbrs_bars = [
        SimpleNamespace(
            timestamp=bars_start + timedelta(minutes=i),
            open=122.0 - i * 0.20,
            high=122.1 - i * 0.20,
            low=121.7 - i * 0.20,
            close=121.8 - i * 0.20,
            volume=20_000.0 * (4.0 if i == 24 else 1.0),
        )
        for i in range(25)
    ]
    cbrs_profile = {
        "symbol": "CBRS",
        "history_tier": "mid",
        "session_count": 107,
        "intervals_available_count": 5,
        "scarcity_flag": False,
        "scarcity_penalized": False,
        "early_extreme_volume_win_1r": 0.4924,
        "early_extreme_volume_events": 595,
        "ignition_stop_survival_rate": 0.2672,
        "climax_reverse_win_1r": 0.3671,
        "climax_reverse_events": 365,
        "max_bar_close_utc": "2026-10-15T23:58:00Z",
    }

    # 1. Direct build_grand_market_ranking check with raw per_symbol_profiles keys & 5/5 SHORT.
    cbrs_row = {
        "symbol": "CBRS",
        "price": 117.0,
        "daily_change_pct": 1.2,  # Positive gap vs prior close while intraday MTF is 5/5 SHORT!
        "tod_rvol": 4.2,
        "dollar_vol": 250_000_000.0,
        "spread_bps": 3.0,
        "symbol_quality_tier": "TIER_2_MID_INSTITUTIONAL_LIQUID",
        "mtf_mega_trend": {
            "aligned": True,
            "aligned_intervals_count": 5,
            "total_intervals": 5,
            "direction": "SHORT",
        },
    }
    doc = scanner.build_grand_market_ranking(
        [cbrs_row],
        bars_map={"CBRS": cbrs_bars},
        playback_by_symbol={"CBRS": cbrs_profile},
        macro_regime=0,
        active_session="RTH",
        top_n=10,
    )
    assert doc["top_candidates"], "CBRS must not be buried or disarmed"
    cbrs_out = doc["top_candidates"][0]
    assert cbrs_out["symbol"] == "CBRS"
    assert cbrs_out["side"] == "SELL"
    assert cbrs_out["mtf_mega_trend"]["direction"] == "SHORT"
    # SHORT Rule-612 stop MUST be ABOVE entry price!
    prot = cbrs_out["lossless_protection"]
    assert prot["initial_stop_px"] > prot["entry_px"]
    # Playback scarcity must reflect 960 pre-wall events across 5/5 intervals (NEVER 0/0/0.0795).
    pb = cbrs_out["playback_scarcity"]
    assert pb["playback_events_n"] == 960
    assert pb["mtf_intervals_available"] == 5
    assert pb["scarcity_tier"] == "RICH"
    assert pb["playback_confidence"] > 0.30
    assert cbrs_out["auto_leverage_plan"]["blocked_reason"] != "SCARCE_PLAYBACK_HISTORY"

    # 2. Verify ExtremeMoverScanner.scan() actually forwards playback_by_symbol to ranking!
    captured_pb: dict[str, Any] = {}
    orig_build = scanner.build_grand_market_ranking

    def _spy_build(*args: Any, **kwargs: Any) -> dict[str, Any]:
        captured_pb["playback_by_symbol"] = kwargs.get("playback_by_symbol")
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(scanner, "build_grand_market_ranking", _spy_build)
    monkeypatch.setattr(
        scanner,
        "_load_persymbol_mtf_playback_gated",
        lambda _mdir=None, **_kw: (
            {"CBRS": {**cbrs_profile, "playback_event_count": 960}},
            scanner._playback_gate_not_evaluated("test_supplied_lookup"),
        ),
    )
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **_kw: ({}, {}))

    def _snap(px: float, prev: float, dvol: float) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(price=px),
            latest_quote=SimpleNamespace(bid_price=px - 0.02, ask_price=px + 0.02),
            daily_bar=SimpleNamespace(
                open=prev, high=px + 0.2, low=px - 0.2, close=px, volume=dvol, vwap=px
            ),
            previous_daily_bar=SimpleNamespace(
                close=prev, volume=dvol * 0.4, timestamp=now_utc - timedelta(days=1)
            ),
        )

    snaps = {
        "SPY": _snap(580.0, 579.0, 12_000_000.0),
        "QQQ": _snap(500.0, 499.0, 10_000_000.0),
        "SOXX": _snap(230.0, 229.0, 2_000_000.0),
        "RSP": _snap(175.0, 174.8, 1_500_000.0),
        "CBRS": _snap(117.0, 115.6, 4_000_000.0),
    }

    class _Screener:
        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                gainers=[SimpleNamespace(symbol="CBRS", price=117.0, percent_change=1.21)],
                losers=[],
            )

        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(
                most_actives=[SimpleNamespace(symbol="CBRS", volume=4_000_000.0, trade_count=5000)]
            )

    class _Data:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            return {s: snaps[s] for s in req.symbol_or_symbols if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={s: cbrs_bars for s in req.symbol_or_symbols if s in snaps})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _Trading:
        def _asset(self, s: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=s,
                status="active",
                tradable=True,
                asset_class="us_equity",
                exchange=SimpleNamespace(value="NASDAQ"),
                shortable=True,
                easy_to_borrow=True,
            )

        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [self._asset(s) for s in snaps]

        def get_asset(self, sym: str) -> SimpleNamespace:
            return self._asset(str(sym).upper())

    sc = scanner.ExtremeMoverScanner(
        screener_client=_Screener(),
        data_client=_Data(),
        trading_client=_Trading(),
        pin_symbols=("CBRS",),
        enable_sec_pit_catalysts=False,
        universe_cache_path=tmp_path / "u.json",
        split_cache_path=tmp_path / "s.json",
        adv20_cache_path=tmp_path / "a.json",
        multi_interval_manifest_path=tmp_path / "m.json",
    )
    sc.scan(
        top_k=10, output_path=tmp_path / "live_whole_market_movers_manifest.json", now_utc=now_utc
    )
    assert isinstance(captured_pb.get("playback_by_symbol"), dict)
    assert "CBRS" in captured_pb["playback_by_symbol"]


def test_compounding_feedback_cbrs_markout_sample_size_side_scoping_and_probation_decay(
    tmp_path: Path,
) -> None:
    """Fix CBRS 42-fills/8-markouts bug, -$6.25 live churn step-down, side-scoping & 7d decay."""
    from tier0_sota.live import compounding_feedback as cf
    from tier0_sota.live.paper_farm import ensure_tca_table, open_bounded_duckdb

    manifests_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    manifests_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)

    def _seed(db_path: Path, rows: list[tuple[Any, ...]]) -> None:
        with open_bounded_duckdb(db_path) as con:
            ensure_tca_table(con)
            con.executemany(
                "INSERT INTO paper_tca_fills ("
                "ts_utc, account, lane_id, broker_order_id, symbol, side, "
                "order_qty, filled_qty, decision_price, arrival_price, fill_price, "
                "delay_bps, execution_bps, implementation_shortfall_bps, "
                "commission_usd, borrow_fee_usd, total_net_cost_bps, "
                "session, protective_stop_mode, markout_60s_bps, execution_id"
                ") VALUES ("
                "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    # 1. Exact CBRS reproduction: 21 1-share live LONG roundtrips totaling -$6.25 (42 fills),
    # ONLY 2 entry fills + 6 SELL exit fills carry markout_60s_bps = -26.39 bps!
    cbrs_live_rows: list[tuple[Any, ...]] = []
    for i in range(21):
        entry_mk = -26.39 if i < 2 else None
        exit_mk = -26.39 if i < 6 else None
        exit_px = 117.10 if i < 8 else 116.45  # 8 wins (+0.80) + 13 losses (-7.15) = -$6.35
        cbrs_live_rows.append(
            (
                f"2026-12-01T10:{i:02d}:00+00:00",
                "ALPACA_LIVE1",
                "LV1_LOSSLESS_TRAIL",
                f"cbrs-b-{i}",
                "CBRS",
                "BUY",
                1.0,
                1.0,
                117.0,
                117.0,
                117.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                "PRE_MARKET",
                "COLLARED_STOP_LIMIT_SUPERVISED",
                entry_mk,
                f"exec-cbrs-b-{i}",
            )
        )
        cbrs_live_rows.append(
            (
                f"2026-12-01T10:{i:02d}:30+00:00",
                "ALPACA_LIVE1",
                "LV1_LOSSLESS_TRAIL",
                f"cbrs-s-{i}",
                "CBRS",
                "SELL",
                1.0,
                1.0,
                exit_px,
                exit_px,
                exit_px,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                "PRE_MARKET",
                "COLLARED_STOP_LIMIT_SUPERVISED",
                exit_mk,
                f"exec-cbrs-s-{i}",
            )
        )
    _seed(live_dir / "paper_lane_live1.duckdb", cbrs_live_rows)

    # 2. Genuine directional paper bleeder (LONG-only losses -$1,500 on PA1).
    bleed_paper_rows: list[tuple[Any, ...]] = []
    for i in range(5):
        bleed_paper_rows.append(
            (
                f"2026-12-01T14:{i:02d}:00+00:00",
                "ALPACA_PA1",
                "L1_ORB_BURST",
                f"bld-b-{i}",
                "BLEED",
                "BUY",
                100.0,
                100.0,
                50.0,
                50.0,
                50.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "NATIVE_OTO_STOP",
                -5.0,
                f"exec-bld-b-{i}",
            )
        )
        bleed_paper_rows.append(
            (
                f"2026-12-01T14:{i:02d}:30+00:00",
                "ALPACA_PA1",
                "L1_ORB_BURST",
                f"bld-s-{i}",
                "BLEED",
                "SELL",
                100.0,
                100.0,
                47.0,
                47.0,
                47.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "NATIVE_STOP_EXIT",
                -5.0,
                f"exec-bld-s-{i}",
            )
        )
    _seed(manifests_dir / "paper_lane_pa1.duckdb", bleed_paper_rows)

    policy = cf.build_compounding_feedback_policy(
        manifests_dir,
        write_manifest=True,
        now_utc=datetime(2026, 12, 1, 16, 0, tzinfo=UTC),
    )
    validated = cf.CompoundingFeedbackPolicyV1.model_validate(policy)

    # CBRS: NOT quarantined globally, NOT ADVERSE_MARKOUT_60S (only 2 entry markouts < 10!).
    cbrs_rule = validated.symbol_rules["CBRS"]
    assert cbrs_rule.markout_60s_entry_fills_count == 2
    assert not any("ADVERSE_MARKOUT_60S" in r for r in cbrs_rule.reasons)
    assert cbrs_rule.status == "STEPPED_DOWN"
    assert any("MICRO_LIVE_CHURN_STEP_DOWN" in r for r in cbrs_rule.reasons)
    # Opposite side (SHORT) on CBRS is completely unblocked (NEUTRAL 1.0x)!
    cbrs_short_gate = cf.evaluate_symbol_feedback_gate(manifests_dir, "CBRS", side="SELL")
    assert cbrs_short_gate["allowed"] is True
    assert cbrs_short_gate["status"] == "NEUTRAL"
    assert cbrs_short_gate["notional_multiplier"] == Decimal("1")

    # BLEED: LONG is quarantined, SHORT is side-scoped NEUTRAL (allowed on non-quarantined lane!).
    bleed_long = cf.evaluate_symbol_feedback_gate(manifests_dir, "BLEED", side="LONG")
    assert bleed_long["allowed"] is False
    assert bleed_long["status"] == "QUARANTINED"
    bleed_short = cf.evaluate_symbol_feedback_gate(manifests_dir, "BLEED", side="SHORT")
    assert bleed_short["allowed"] is True
    assert bleed_short["status"] == "NEUTRAL"
    # On quarantined lane PA1 itself, lane override still blocks fail-closed!
    bleed_pa1_short = cf.evaluate_symbol_feedback_gate(
        manifests_dir, "BLEED", lane_account="ALPACA_PA1", side="SHORT"
    )
    assert bleed_pa1_short["allowed"] is False
    assert bleed_pa1_short["status"] == "QUARANTINED"

    # 3. Rolling 7-day decay / probation recovery: after 8 days with no fresh bleed, BLEED decays
    # from hard QUARANTINED (0.0x) to STEPPED_DOWN probation (0.35x).
    decayed = cf.build_compounding_feedback_policy(
        manifests_dir,
        write_manifest=False,
        now_utc=datetime(2026, 12, 9, 15, 0, tzinfo=UTC),
        quarantine_decay_days=7,
    )
    decayed_bleed = decayed["symbol_rules"]["BLEED"]
    assert decayed_bleed["status"] == "STEPPED_DOWN"
    assert decayed_bleed["probation_active"] is True
    assert decayed_bleed["notional_multiplier"] == 0.35
    assert decayed_bleed["lane_overrides"]["ALPACA_PA1"] == "STEPPED_DOWN"
    assert any("QUARANTINE_DECAY_PROBATION" in r for r in decayed_bleed["reasons"])


# ==============================================================================
# Round 2 Codex Sign-Off Regression & Contract Tests (ALL 7 P1 + 10 P2 Fixes)
# ==============================================================================


def test_p1_1_global_zero_budget_hard_denies_all_sides_and_revalidates_cache_and_shape(
    tmp_path: Path,
) -> None:
    """[P1-1] Directional overrides never bypass global <=0 budget, global ban, or corrupt rules."""
    import os

    from tier0_sota.live import compounding_feedback as cf

    policy = {
        "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
        "symbol_rules": {
            "ZERO_BUDGET": {
                "symbol": "ZERO_BUDGET",
                "status": "NEUTRAL",
                "notional_multiplier": 0.0,
                "auto_leverage_allowed": True,
                "side_overrides": {"SHORT": "NEUTRAL", "LONG": "STEPPED_DOWN"},
                "reasons": ["EXPLICIT_GLOBAL_ZERO"],
            },
            "NEG_BUDGET": {
                "symbol": "NEG_BUDGET",
                "status": "STEPPED_DOWN",
                "notional_multiplier": -0.5,
                "auto_leverage_allowed": False,
                "side_overrides": {"SHORT": "PROMOTED_WINNER"},
                "reasons": [],
            },
            "GLOBAL_Q": {
                "symbol": "GLOBAL_Q",
                "status": "QUARANTINED",
                "quarantine_scope": "GLOBAL",
                "notional_multiplier": 1.0,
                "auto_leverage_allowed": False,
                "side_overrides": {"SHORT": "NEUTRAL"},
                "reasons": ["GLOBAL_BAN"],
            },
            "DIR_Q": {
                "symbol": "DIR_Q",
                "status": "QUARANTINED",
                "quarantine_scope": "DIRECTIONAL",
                "notional_multiplier": 1.0,
                "auto_leverage_allowed": False,
                "side_overrides": {"LONG": "QUARANTINED", "SHORT": "NEUTRAL"},
                "reasons": ["LONG_ONLY_BLEED"],
            },
            "BAD_RULE": "not-a-dict",
            "BAD_MULT": {
                "symbol": "BAD_MULT",
                "status": "NEUTRAL",
                "notional_multiplier": "NaN",
                "side_overrides": {"SHORT": "NEUTRAL"},
            },
        },
    }
    policy_path = tmp_path / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
    policy_path.write_text(json.dumps(policy), encoding="utf-8")

    # 1. Explicit global <= 0 budget hard-denies BOTH sides despite permissive side_overrides.
    for sym in ("ZERO_BUDGET", "NEG_BUDGET"):
        for side in ("LONG", "SHORT", None):
            gate = cf.evaluate_symbol_feedback_gate(tmp_path, sym, side=side)
            assert gate["allowed"] is False, (sym, side, gate)
            assert gate["notional_multiplier"] == Decimal("0")
            assert gate["auto_leverage_allowed"] is False
            assert gate["disarm_reason"] == f"FEEDBACK_NOTIONAL_ZERO:{sym}"

    # 2. Hard global quarantine denies BOTH sides even if side_overrides contains SHORT=NEUTRAL.
    for side in ("LONG", "SHORT", None):
        gate = cf.evaluate_symbol_feedback_gate(tmp_path, "GLOBAL_Q", side=side)
        assert gate["allowed"] is False
        assert gate["status"] == "QUARANTINED"
        assert gate["notional_multiplier"] == Decimal("0")

    # 3. Intentional directional quarantine blocks LONG and unknown side=None, allows SHORT.
    assert cf.evaluate_symbol_feedback_gate(tmp_path, "DIR_Q", side="LONG")["allowed"] is False
    assert cf.evaluate_symbol_feedback_gate(tmp_path, "DIR_Q", side=None)["allowed"] is False
    dir_short = cf.evaluate_symbol_feedback_gate(tmp_path, "DIR_Q", side="SHORT")
    assert dir_short["allowed"] is True and dir_short["status"] == "NEUTRAL"

    # 4. Malformed rule object and invalid notional_multiplier fail closed across all sides.
    for sym, expected_reason in (
        ("BAD_RULE", "FEEDBACK_POLICY_RULE_MALFORMED:BAD_RULE"),
        ("BAD_MULT", "FEEDBACK_INVALID_NOTIONAL_MULTIPLIER:BAD_MULT"),
    ):
        for side in ("LONG", "SHORT", None):
            gate = cf.evaluate_symbol_feedback_gate(tmp_path, sym, side=side)
            assert gate["allowed"] is False
            assert gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
            assert gate["disarm_reason"] == expected_reason

    # 5. Revoking read access AFTER caching MUST fail closed (never serve stale cached allow).
    assert cf.evaluate_symbol_feedback_gate(tmp_path, "DIR_Q", side="SHORT")["allowed"] is True
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        try:
            os.chmod(policy_path, 0o000)
            revoked = cf.evaluate_symbol_feedback_gate(tmp_path, "DIR_Q", side="SHORT")
            assert revoked["allowed"] is False
            assert revoked["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
            assert revoked["disarm_reason"] == "FEEDBACK_POLICY_CORRUPT_OR_SCHEMA_MISMATCH"
        finally:
            os.chmod(policy_path, 0o644)


def test_p1_2_p1_3_p1_4_merit_refresh_cas_freshness_and_latch_preservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P1-2..4, P2-10] Merit refresh CAS preserves DEMOTED, checks freshness, keeps latches."""
    from tests import test_live_merit as merit_fixtures

    from tier0_sota.live import execution

    monkeypatch.delenv("LIVE_EXECUTION_ENABLED", raising=False)
    now = merit_fixtures.NOW
    small = merit_fixtures.SMALL
    plan = merit_fixtures._base_plan(before=now)
    plan["dossier"] = merit_fixtures._dossier(long_pass=True, short_pass=False)
    shared_dir = merit_fixtures._write_plan(tmp_path / "earned", plan, now=now)
    live_dir = tmp_path / "earned" / "live" / "manifests"
    state_path = live_dir / execution.LIVE_PROMOTION_STATE_FILENAME
    ev_path = live_dir / execution.LIVE_PROMOTION_EVIDENCE_FILENAME

    # --- [P1-3] Refuse absent, stale (1y old), unparseable, naive, and future timestamps ---
    for label, ev_payload, expected_hold in (
        ("missing_ts", merit_fixtures.QUIET, "LIVE_EVIDENCE_TIMESTAMP_MISSING"),
        (
            "stale_1y",
            {**merit_fixtures.QUIET, "observed_at_utc": (now - timedelta(days=365)).isoformat()},
            "LIVE_EVIDENCE_STALE",
        ),
        (
            "bad_ts",
            {**merit_fixtures.QUIET, "observed_at_utc": "not-a-timestamp"},
            "LIVE_EVIDENCE_TIMESTAMP_INVALID",
        ),
        (
            "naive_ts",
            {**merit_fixtures.QUIET, "observed_at_utc": "2026-12-01T15:00:00"},
            "LIVE_EVIDENCE_TIMESTAMP_INVALID",
        ),
        (
            "future_ts",
            {**merit_fixtures.QUIET, "observed_at_utc": (now + timedelta(minutes=20)).isoformat()},
            "LIVE_EVIDENCE_TIMESTAMP_FUTURE",
        ),
    ):
        init_doc = merit.initial_promotion_state(now_utc=now - timedelta(days=30))
        state_path.write_text(json.dumps(init_doc), encoding="utf-8")
        ev_path.write_text(json.dumps(ev_payload), encoding="utf-8")
        res = runner.run_live_tier3_status(
            live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
        )
        persisted = json.loads(state_path.read_text(encoding="utf-8"))
        assert persisted["legs"]["LONG"]["status"] == "PAPER", label
        assert persisted["legs"]["LONG"]["live_entry_eligible"] is False, label
        assert expected_hold in persisted["legs"]["LONG"]["hold_reasons"], (label, persisted)
        assert res["record_sha256"] == persisted["record_sha256"]

    # Fresh live evidence DOES promote PAPER -> PROMOTED and matches persisted hash byte-for-byte.
    fresh_ev = {
        **merit_fixtures.QUIET,
        "observed_at_utc": (now - timedelta(minutes=15)).isoformat(),
    }
    ev_path.write_text(json.dumps(fresh_ev), encoding="utf-8")
    state_path.write_text(
        json.dumps(merit.initial_promotion_state(now_utc=now - timedelta(days=30))),
        encoding="utf-8",
    )
    res_ok = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
    )
    persisted_ok = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted_ok["legs"]["LONG"]["status"] == "PROMOTED"
    assert res_ok["legs"]["LONG"]["status"] == "PROMOTED"
    assert res_ok["record_sha256"] == persisted_ok["record_sha256"]

    # --- [P1-4] Maintenance refresh NEVER releases a DEMOTED latch or PAPER/latched=True ---
    old_demoted = merit.initial_promotion_state(now_utc=now - timedelta(days=30))
    old_demoted["legs"]["LONG"]["status"] = "DEMOTED"
    old_demoted["legs"]["LONG"]["latched"] = True
    old_demoted["legs"]["LONG"]["demoted_at"] = (now - timedelta(days=20)).isoformat()
    old_demoted["legs"]["LONG"]["demotion_reasons"] = ["MERIT_LOST"]
    state_path.write_text(json.dumps(old_demoted), encoding="utf-8")
    res_dem = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
    )
    persisted_dem = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted_dem["legs"]["LONG"]["status"] == "DEMOTED"
    assert persisted_dem["legs"]["LONG"]["latched"] is True
    assert persisted_dem["legs"]["LONG"]["live_entry_eligible"] is False
    assert res_dem["legs"]["LONG"]["status"] == "DEMOTED"

    contradictory = merit.initial_promotion_state(now_utc=now - timedelta(days=30))
    contradictory["legs"]["LONG"]["status"] = "PAPER"
    contradictory["legs"]["LONG"]["latched"] = True
    state_path.write_text(json.dumps(contradictory), encoding="utf-8")
    res_contra = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
    )
    persisted_contra = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted_contra["legs"]["LONG"]["status"] == "DEMOTED"
    assert persisted_contra["legs"]["LONG"]["latched"] is True
    assert res_contra["legs"]["LONG"]["status"] == "DEMOTED"

    # --- [P1-2] Deterministic interleaving: concurrent DEMOTED write during merit compute ---
    state_path.write_text(
        json.dumps(merit.initial_promotion_state(now_utc=now - timedelta(days=30))),
        encoding="utf-8",
    )
    orig_compute = merit.compute_live_promotion_merit
    injected = {"done": False}

    def _interleaving_compute(*args: Any, **kwargs: Any) -> dict[str, Any]:
        rec = orig_compute(*args, **kwargs)
        if not injected["done"]:
            injected["done"] = True
            # Simulate concurrent execution writer persisting a DEMOTED protection fault!
            dem_state = merit.initial_promotion_state(now_utc=now)
            dem_state["legs"]["LONG"]["status"] = "DEMOTED"
            dem_state["legs"]["LONG"]["latched"] = True
            dem_state["legs"]["LONG"]["demoted_at"] = now.isoformat()
            dem_state["legs"]["LONG"]["demotion_reasons"] = ["LIVE_PROTECTION_FAULT"]
            state_path.write_text(json.dumps(dem_state), encoding="utf-8")
        return rec

    monkeypatch.setattr(merit, "compute_live_promotion_merit", _interleaving_compute)
    res_race = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
    )
    persisted_race = json.loads(state_path.read_text(encoding="utf-8"))
    assert injected["done"] is True
    assert persisted_race["legs"]["LONG"]["status"] == "DEMOTED"
    assert persisted_race["legs"]["LONG"]["latched"] is True
    assert "LIVE_PROTECTION_FAULT" in persisted_race["legs"]["LONG"]["demotion_reasons"]
    assert res_race["legs"]["LONG"]["status"] == "DEMOTED"
    assert res_race["record_sha256"] == persisted_race["record_sha256"]


def test_p1_5_same_day_intraday_playback_lookahead_rejected_and_live_december_preserved(
    tmp_path: Path,
) -> None:
    """[P1-5] Replay at 10-01T14:35Z rejects 10-01T23:58Z profile; Dec live accepts it."""
    pb_manifest = {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": "2026-10-01T23:58:00Z",
        "generated_at_utc": "2026-10-02T00:05:00Z",
        "per_symbol_profiles": {
            "CBRS": {
                "symbol": "CBRS",
                "intervals_available_count": 5,
                "early_extreme_volume_events": 595,
                "climax_reverse_events": 365,
                "early_extreme_volume_win_1r": 0.4924,
                "climax_reverse_win_1r": 0.3671,
                "max_bar_close_utc": "2026-10-01T23:58:00Z",
            }
        },
    }
    (tmp_path / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(pb_manifest), encoding="utf-8"
    )

    # 1. Historical same-day replay at 14:35Z MUST reject the 23:58Z profile (zero lookahead!).
    replay_ts = datetime(2026, 10, 1, 14, 35, tzinfo=UTC)
    assert scanner._load_persymbol_mtf_playback_lookup(tmp_path, as_of_utc=replay_ts) == {}

    # Also test direct build_grand_market_ranking causal guard even when dict is passed directly.
    cbrs_row = {
        "symbol": "CBRS",
        "price": 117.0,
        "daily_change_pct": -2.0,
        "tod_rvol": 4.2,
        "dollar_vol": 250_000_000.0,
        "spread_bps": 3.0,
        "side": "SELL",
    }
    replay_doc = scanner.build_grand_market_ranking(
        [cbrs_row],
        playback_by_symbol={"CBRS": pb_manifest["per_symbol_profiles"]["CBRS"]},
        macro_regime=0,
        active_session="RTH",
        generated_at_utc=replay_ts.isoformat(),
        top_n=5,
    )
    replay_entry = (replay_doc["top_candidates"] + replay_doc["disarmed_candidates"])[0]
    assert replay_entry["playback_scarcity"]["playback_events_n"] == 0

    # 2. Valid December live session MUST still consume the October pre-wall profile (960 events).
    live_dec_ts = datetime(2026, 12, 1, 14, 35, tzinfo=UTC)
    loaded_live = scanner._load_persymbol_mtf_playback_lookup(tmp_path, as_of_utc=live_dec_ts)
    assert loaded_live["CBRS"]["playback_event_count"] == 960
    live_doc = scanner.build_grand_market_ranking(
        [cbrs_row],
        playback_by_symbol=loaded_live,
        macro_regime=0,
        active_session="RTH",
        generated_at_utc=live_dec_ts.isoformat(),
        top_n=5,
    )
    live_entry = (live_doc["top_candidates"] + live_doc["disarmed_candidates"])[0]
    assert live_entry["playback_scarcity"]["playback_events_n"] == 960


def test_p1_6_p2_2_p2_3_quarantine_clock_canonical_fifo_and_side_scoped_counterfactual(
    tmp_path: Path,
) -> None:
    """[P1-6, P2-2, P2-3] Clock isolation, flat bleed aging, SELL_TO_CLOSE/COVER, mixed cohort."""
    from tier0_sota.live import compounding_feedback as cf
    from tier0_sota.live.paper_farm import ensure_tca_table, open_bounded_duckdb

    manifests_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    manifests_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)

    def _row(
        ts: str, acct: str, sym: str, side: str, qty: float, px: float, mk60: float | None, oid: str
    ) -> tuple[Any, ...]:
        return (
            ts,
            acct,
            "L1_ORB_BURST",
            oid,
            sym,
            side,
            qty,
            qty,
            px,
            px,
            px,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            "RTH",
            "NATIVE_OTO_STOP",
            mk60,
            f"exec-{oid}",
        )

    def _seed(db_path: Path, rows: list[tuple[Any, ...]]) -> None:
        with open_bounded_duckdb(db_path) as con:
            ensure_tca_table(con)
            con.executemany(
                "INSERT INTO paper_tca_fills ("
                "ts_utc, account, lane_id, broker_order_id, symbol, side, "
                "order_qty, filled_qty, decision_price, arrival_price, fill_price, "
                "delay_bps, execution_bps, implementation_shortfall_bps, "
                "commission_usd, borrow_fee_usd, total_net_cost_bps, "
                "session, protective_stop_mode, markout_60s_bps, execution_id"
                ") VALUES ("
                "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    # 1. BLEED loses -$1,500 on Nov 20, has a FLAT $0 trade on Nov 26 (no bleed reset),
    #    and ANOTHER symbol (FUTR) has a future-dated fill on Dec 20 (must NOT advance clock!).
    pa1_rows: list[tuple[Any, ...]] = []
    for i in range(5):
        pa1_rows.append(
            _row(
                f"2026-11-20T14:{i:02d}:00+00:00",
                "ALPACA_PA1",
                "BLEED",
                "BUY",
                100.0,
                50.0,
                None,
                f"b-o-{i}",
            )
        )
        pa1_rows.append(
            _row(
                f"2026-11-20T14:{i:02d}:30+00:00",
                "ALPACA_PA1",
                "BLEED",
                "SELL_TO_CLOSE",
                100.0,
                47.0,
                -25.0,
                f"b-c-{i}",
            )
        )
    # Flat $0 roundtrip on Nov 26 (6 days after bleed) must NOT refresh last_bleed_ts_utc.
    pa1_rows.append(
        _row(
            "2026-11-26T14:00:00+00:00", "ALPACA_PA1", "BLEED", "BUY", 10.0, 50.0, None, "b-flat-o"
        )
    )
    pa1_rows.append(
        _row(
            "2026-11-26T14:05:00+00:00",
            "ALPACA_PA1",
            "BLEED",
            "SELL_TO_CLOSE",
            10.0,
            50.0,
            None,
            "b-flat-c",
        )
    )
    # Future-dated fill on ANOTHER symbol (Dec 20) — must be ignored when as_of = Nov 25!
    pa1_rows.append(
        _row("2026-12-20T14:00:00+00:00", "ALPACA_PA1", "FUTR", "BUY", 10.0, 100.0, None, "f-o")
    )
    pa1_rows.append(
        _row("2026-12-20T14:05:00+00:00", "ALPACA_PA1", "FUTR", "SELL", 10.0, 110.0, None, "f-c")
    )
    # [P2-2] Canonical COVER alias: 10 SHORT entries with -15 bps entry markout + COVER closes.
    for i in range(10):
        pa1_rows.append(
            _row(
                f"2026-11-24T15:{i:02d}:00+00:00",
                "ALPACA_PA1",
                "COVSYM",
                "SELL_SHORT",
                10.0,
                100.0,
                -15.0,
                f"c-o-{i}",
            )
        )
        pa1_rows.append(
            _row(
                f"2026-11-24T15:{i:02d}:30+00:00",
                "ALPACA_PA1",
                "COVSYM",
                "COVER",
                10.0,
                102.0,
                -20.0,
                f"c-c-{i}",
            )
        )
    _seed(manifests_dir / "paper_lane_pa1.duckdb", pa1_rows)

    # [P2-3] Live mixed cohort: LONG -$500 (5 RTs, quarantined), SHORT +$200 (2 RTs, allowed).
    live_rows: list[tuple[Any, ...]] = []
    for i in range(5):
        live_rows.append(
            _row(
                f"2026-11-24T16:{i:02d}:00+00:00",
                "ALPACA_LIVE1",
                "MIXED",
                "BUY",
                10.0,
                50.0,
                None,
                f"ml-o-{i}",
            )
        )
        live_rows.append(
            _row(
                f"2026-11-24T16:{i:02d}:30+00:00",
                "ALPACA_LIVE1",
                "MIXED",
                "SELL_TO_CLOSE",
                10.0,
                40.0,
                None,
                f"ml-c-{i}",
            )
        )
    for i in range(2):
        live_rows.append(
            _row(
                f"2026-11-24T17:{i:02d}:00+00:00",
                "ALPACA_LIVE1",
                "MIXED",
                "SELL_SHORT",
                10.0,
                50.0,
                None,
                f"ms-o-{i}",
            )
        )
        live_rows.append(
            _row(
                f"2026-11-24T17:{i:02d}:30+00:00",
                "ALPACA_LIVE1",
                "MIXED",
                "COVER",
                10.0,
                40.0,
                None,
                f"ms-c-{i}",
            )
        )
    _seed(live_dir / "paper_lane_live1.duckdb", live_rows)

    # Evaluate as of Nov 25 (5 days after BLEED loss): FUTR's Dec 20 fill MUST NOT advance clock!
    p_nov25 = cf.build_compounding_feedback_policy(
        manifests_dir, write_manifest=False, now_utc=datetime(2026, 11, 25, 16, 0, tzinfo=UTC)
    )
    assert "FUTR" not in p_nov25["symbol_rules"]
    assert p_nov25["symbol_rules"]["BLEED"]["status"] == "QUARANTINED"
    assert p_nov25["symbol_rules"]["BLEED"]["probation_active"] is False
    assert p_nov25["symbol_rules"]["BLEED"]["lane_overrides"]["ALPACA_PA1"] == "QUARANTINED"
    assert p_nov25["symbol_rules"]["BLEED"]["last_bleed_ts_utc"] == "2026-11-20T14:04:30+00:00"
    # [P2-2] COVSYM must have exact 10 entry markouts (not 20!) and SHORT attribution via COVER.
    cov_rule = p_nov25["symbol_rules"]["COVSYM"]
    assert cov_rule["markout_60s_entry_fills_count"] == 10
    assert cov_rule["side_stats"]["SHORT"]["roundtrips"] == 10
    assert cov_rule["side_overrides"]["SHORT"] == "QUARANTINED"
    # [P2-3] Live counterfactual for MIXED (-$500 LONG quarantined + $200 SHORT allowed) == +$200!
    assert p_nov25["live_counterfactual"]["baseline_pnl_usd"] == -300.0
    assert p_nov25["live_counterfactual"]["filtered_pnl_usd"] == 200.0
    assert p_nov25["live_counterfactual"]["avoided_bleed_usd"] == 500.0

    # Evaluate as of Nov 28 (8 days after Nov 20 bleed, only 2 days after Nov 26 FLAT $0 trade!):
    # Flat $0 trade MUST NOT reset last_bleed_ts_utc -> BOTH symbol and lane decay into probation!
    p_nov28 = cf.build_compounding_feedback_policy(
        manifests_dir, write_manifest=False, now_utc=datetime(2026, 11, 28, 16, 0, tzinfo=UTC)
    )
    bleed_28 = p_nov28["symbol_rules"]["BLEED"]
    assert bleed_28["last_bleed_ts_utc"] == "2026-11-20T14:04:30+00:00"
    assert bleed_28["status"] == "STEPPED_DOWN"
    assert bleed_28["probation_active"] is True
    assert bleed_28["lane_overrides"]["ALPACA_PA1"] == "STEPPED_DOWN"


def test_p2_1_scanner_quality_and_decisive_gates_both_forward_side() -> None:
    """[P2-1] Quality and decisive scanner gates both forward side consistently."""
    from tier0_sota.live import compounding_feedback as cf

    policy = {
        "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
        "symbol_rules": {
            "CBRS": {
                "symbol": "CBRS",
                "status": "QUARANTINED",
                "quarantine_scope": "DIRECTIONAL",
                "notional_multiplier": 1.0,
                "auto_leverage_allowed": False,
                "side_overrides": {"LONG": "QUARANTINED", "SHORT": "NEUTRAL"},
                "reasons": ["LONG_ONLY_BLEED"],
            }
        },
    }
    meta = {
        "symbol": "CBRS",
        "price": 117.0,
        "daily_change_pct": -2.5,
        "tod_rvol": 4.2,
        "dollar_vol": 250_000_000.0,
        "spread_bps": 3.0,
        "compounding_feedback_policy": policy,
    }
    # Allowed SHORT keeps TIER_1 quality; quarantined LONG downgrades to TIER_3.
    tier_short, _, _ = scanner.classify_symbol_liquidity_quality(meta, side="SELL")
    tier_long, _, _ = scanner.classify_symbol_liquidity_quality(meta, side="BUY")
    assert tier_short == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert tier_long == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"

    dec_short = scanner.evaluate_decisive_moment_and_quality(meta, side="SELL")
    dec_long = scanner.evaluate_decisive_moment_and_quality(meta, side="BUY")
    assert dec_short["symbol_quality_tier"] == "TIER_1_MEGA_FLAGSHIP_LIQUID"
    assert "COMPOUNDING_BLEED_QUARANTINE" not in dec_short["disarm_reasons"]
    assert dec_long["symbol_quality_tier"] == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
    assert "COMPOUNDING_BLEED_QUARANTINE" in dec_long["disarm_reasons"]


def test_p2_5_causal_bar_vol_stats_validates_latest_first_sorts_and_dedups() -> None:
    """[P2-5] Latest bad volume fails closed; out-of-order & duplicate timestamps handled."""
    t0 = datetime(2026, 12, 1, 14, 0, tzinfo=UTC)
    # 1. Latest bar missing/NaN/negative volume MUST fail closed (NOT promote prior 5000 spike!).
    for bad_vol in (None, float("nan"), float("inf"), -10.0):
        bars = [
            {"timestamp": t0 + timedelta(minutes=0), "volume": 100.0},
            {"timestamp": t0 + timedelta(minutes=1), "volume": 100.0},
            {"timestamp": t0 + timedelta(minutes=2), "volume": 100.0},
            {"timestamp": t0 + timedelta(minutes=3), "volume": 5000.0},
            {"timestamp": t0 + timedelta(minutes=4), "volume": bad_vol},
        ]
        assert scanner._derive_causal_bar_vol_stats(bars) == (None, None)

    # 2. Out-of-order + duplicate current_ts MUST sort chronologically & exclude current_ts.
    unordered_with_dup = [
        {"timestamp": t0 + timedelta(minutes=3), "volume": 400.0},
        {"timestamp": t0 + timedelta(minutes=1), "volume": 100.0},
        {"timestamp": t0 + timedelta(minutes=0), "volume": 100.0},
        {"timestamp": t0 + timedelta(minutes=2), "volume": 100.0},
        {"timestamp": t0 + timedelta(minutes=3), "volume": 400.0},  # duplicate current_ts
    ]
    bvr, _vz = scanner._derive_causal_bar_vol_stats(unordered_with_dup)
    assert bvr == pytest.approx(4.0)


def test_p2_6_p2_7_p2_8_nonstop_loop_sqlite_dedup_ledger_and_typed_validation(
    tmp_path: Path,
) -> None:
    """[P2-6..8] Two SQLite studies with FAIL/PRUNED + rotation, nested ledger, typed fields."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    mod = _load_nonstop_loop_module()

    # --- [P2-8] Typed field validation, explicit empty [], and symbol_rules precedence ---
    malformed_fb = {
        "quarantined_symbols": "NVDA",  # str must NOT become ['N', 'V', 'D', 'A']!
        "stepped_down_symbols": 12345,  # int must NOT raise TypeError!
        "promoted_symbols": [],  # explicit empty [] must NOT revive legacy promoted_winners!
        "promoted_winners": ["STALE_LEGACY"],
        "symbol_rules": {"NVDA": {"lane_overrides": {"ALPACA_PA1": "QUARANTINED"}}},
        "lane_overrides": {"LEGACY_1": "Q", "LEGACY_2": "Q", "LEGACY_3": "Q"},
    }
    fb_sum = mod._summarize_compounding_feedback_doc(malformed_fb)
    assert fb_sum["quarantined_symbols"] == []
    assert fb_sum["stepped_down_symbols"] == []
    assert fb_sum["promoted_winners"] == []
    assert fb_sum["lane_overrides_count"] == 1  # prefers symbol_rules over legacy lane_overrides!

    # --- [P2-6] Two distinct SQLite study identities with COMPLETE, FAIL, and PRUNED trials ---
    db1 = tmp_path / "study_a.sqlite3"
    db2 = tmp_path / "study_b.sqlite3"
    s_a = optuna.create_study(study_name="refl_a", storage=f"sqlite:///{db1}")
    for val in (1.0, 2.0, 3.0):
        t = s_a.ask()
        s_a.tell(t, val)  # 3 COMPLETE
    for state in (
        optuna.trial.TrialState.FAIL,
        optuna.trial.TrialState.FAIL,
        optuna.trial.TrialState.PRUNED,
    ):
        t = s_a.ask()
        s_a.tell(t, state=state)  # 2 FAIL + 1 PRUNED (must NEVER be counted!)

    s_b = optuna.create_study(study_name="refl_b", storage=f"sqlite:///{db2}")
    for val in (4.0, 5.0, 6.0, 7.0):
        t = s_b.ask()
        s_b.tell(t, val)  # 4 COMPLETE
    t_fail = s_b.ask()
    s_b.tell(t_fail, state=optuna.trial.TrialState.FAIL)

    # Seed stale calibration (24 trials) + reflection on study_a + nested trial_ledger.
    (tmp_path / mod.HISTORICAL_CALIBRATION_FILENAME).write_text(
        json.dumps({"optuna": {"n_trials": 24}}), encoding="utf-8"
    )
    (tmp_path / "early_mover_tuning_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T10:00:00+00:00",
                "trials_total": 4380,
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 3794,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T11:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 3797,
                    "ledger_appended": True,
                },
                "optuna": {
                    "study_name": "refl_a",
                    "storage_path": str(db1),
                    "trials_total": 6,  # includes FAIL/PRUNED in manifest; SQLite has 3 COMPLETE!
                    "profiles": {"p1": {}, "p2": {}, "p3": {}},
                },
            }
        ),
        encoding="utf-8",
    )

    # Cycle 1: explicit stage_1 trials_completed=0 MUST stay 0 (never fall back to stale 24);
    # stage_2 counts strictly 3 COMPLETE trials from study_a; [P2-7] picks latest ledger 3797.
    t1 = mod._compute_compounding_totals(
        manifest_dir=tmp_path,
        prev_status=None,
        stage_1={"status": "ok", "trials_completed": 0},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
    )
    assert t1["optuna_trials_total"] == 3
    assert t1["stage_2_study_trials_total"] == 3
    assert t1["prewall_ledger_cumulative_k"] == 3797

    # Cycle 2: Replay exact same study_a with no new COMPLETE trials -> +0 (zero phantom trials!).
    t2 = mod._compute_compounding_totals(
        manifest_dir=tmp_path,
        prev_status={"compounding_totals": t1},
        stage_1={"status": "ok", "trials_completed": 0},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
    )
    assert t2["optuna_trials_total"] == 3

    # Cycle 3: Rotate to freshly created SQLite study_b (4 COMPLETE + 1 FAIL) with empty pre-run
    # baseline -> +4 (total 7); committed ledger_appended=True advances K to 3801.
    (tmp_path / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T12:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 3801,
                    "ledger_appended": True,
                },
                "optuna": {
                    "study_name": "refl_b",
                    "storage_path": str(db2),
                    "trials_total": 5,
                    "profiles": {"p1": {}, "p2": {}, "p3": {}},
                },
            }
        ),
        encoding="utf-8",
    )
    t3 = mod._compute_compounding_totals(
        manifest_dir=tmp_path,
        prev_status={"compounding_totals": t2},
        stage_1={"status": "ok", "trials_completed": 0},
        stage_2={
            "status": "ok",
            "pre_run_complete_trials_by_study": {f"{db2.resolve()}::refl_b": []},
        },
        stage_3={"manifests": {}},
    )
    assert t3["optuna_trials_total"] == 7
    assert t3["stage_2_study_trials_total"] == 4
    assert t3["prewall_ledger_cumulative_k"] == 3801

    # Cycle 4: Rotate back to study_a -> +0 (deduplicated by (storage, study_name, trial_id)).
    (tmp_path / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T13:00:00+00:00",
                "optuna": {"study_name": "refl_a", "storage_path": str(db1), "trials_total": 6},
            }
        ),
        encoding="utf-8",
    )
    t4 = mod._compute_compounding_totals(
        manifest_dir=tmp_path,
        prev_status={"compounding_totals": t3},
        stage_1={"status": "ok", "trials_completed": 0},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
    )
    assert t4["optuna_trials_total"] == 7


def test_p2_9_non_posix_lock_enforces_real_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P2-9, NB-4] Windows msvcrt enforces exclusion & retains lockfile; missing fails closed."""
    import types

    lock_path = tmp_path / ".test_observe.lock"
    monkeypatch.setattr(merit.sys, "platform", "win32")

    # 1. Missing msvcrt on win32 MUST fail closed explicitly (no O_EXCL unlink race fallback).
    monkeypatch.setitem(sys.modules, "msvcrt", None)  # type: ignore[arg-type]
    with (
        pytest.raises(RuntimeError, match="msvcrt"),
        runner._observe_cycle_lock(lock_path, attempts=1, retry_base_sec=0.01),
    ):
        pass

    # 2. With msvcrt present, enforces BlockingIOError exclusion AND retains lockfile on disk.
    held: set[int] = set()

    def _fake_locking(fd: int, mode: int, _nbytes: int) -> None:
        ino = os.fstat(fd).st_ino
        if mode == 2:  # LK_NBLCK
            if ino in held:
                raise OSError("locked")
            held.add(ino)
        elif mode == 0:  # LK_UNLCK
            held.discard(ino)

    fake_msvcrt = types.SimpleNamespace(LK_NBLCK=2, LK_UNLCK=0, locking=_fake_locking)
    monkeypatch.setitem(sys.modules, "msvcrt", fake_msvcrt)
    with runner._observe_cycle_lock(lock_path, attempts=1, retry_base_sec=0.01):
        assert lock_path.exists()
        with (
            pytest.raises(BlockingIOError),
            runner._observe_cycle_lock(lock_path, attempts=1, retry_base_sec=0.01),
        ):
            pass
    # Both POSIX flock and Windows msvcrt retain the lockfile so lockers synchronize on one inode.
    assert lock_path.exists()


# ==============================================================================
# Round 3 Codex Sign-Off Regression & Contract Tests (5 P1 + 8 P2 + 3 NB Fixes)
# ==============================================================================


def test_r3_p1_1_strict_rule_field_validation_and_zero_budget_denial_status(
    tmp_path: Path,
) -> None:
    """[P1-1] Malformed fields inside rules fail closed; zero budget never returns NEUTRAL."""
    from tier0_sota.live import compounding_feedback as cf

    policy = {
        "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
        "symbol_rules": {
            "NULL_BUDGET": {
                "symbol": "NULL_BUDGET",
                "status": "NEUTRAL",
                "notional_multiplier": None,
                "auto_leverage_allowed": True,
                "reasons": [],
            },
            "LIST_SHORT_OV": {
                "symbol": "LIST_SHORT_OV",
                "status": "QUARANTINED",
                "quarantine_scope": "DIRECTIONAL",
                "notional_multiplier": 1.0,
                "auto_leverage_allowed": False,
                "side_overrides": {"LONG": "QUARANTINED", "SHORT": ["QUARANTINED"]},
                "reasons": [],
            },
            "LIST_LANE_OV": {
                "symbol": "LIST_LANE_OV",
                "status": "NEUTRAL",
                "notional_multiplier": 1.0,
                "auto_leverage_allowed": True,
                "lane_overrides": {"ALPACA_PA1": ["QUARANTINED"]},
                "reasons": [],
            },
            "STR_FALSE_LEV": {
                "symbol": "STR_FALSE_LEV",
                "status": "NEUTRAL",
                "notional_multiplier": 1.0,
                "auto_leverage_allowed": "false",
                "reasons": [],
            },
            "STR_FALSE_ENABLED": {
                "symbol": "STR_FALSE_ENABLED",
                "status": "NEUTRAL",
                "notional_multiplier": 1.0,
                "auto_leverage_allowed": True,
                "auto_leverage_enabled": "false",
                "reasons": [],
            },
            "OVER_CAP_MULT": {
                "symbol": "OVER_CAP_MULT",
                "status": "PROMOTED_WINNER",
                "notional_multiplier": 8,
                "auto_leverage_allowed": True,
                "reasons": [],
            },
            "PLAIN_ZERO": {
                "symbol": "PLAIN_ZERO",
                "status": "NEUTRAL",
                "notional_multiplier": 0.0,
                "auto_leverage_allowed": True,
                "reasons": [],
            },
            "PLAIN_NEG": {
                "symbol": "PLAIN_NEG",
                "status": "NEUTRAL",
                "notional_multiplier": -0.25,
                "auto_leverage_allowed": True,
                "reasons": [],
            },
        },
    }
    (tmp_path / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
        json.dumps(policy), encoding="utf-8"
    )

    for sym in (
        "NULL_BUDGET",
        "LIST_SHORT_OV",
        "LIST_LANE_OV",
        "STR_FALSE_LEV",
        "STR_FALSE_ENABLED",
        "OVER_CAP_MULT",
    ):
        for side in ("LONG", "SHORT", None):
            gate = cf.evaluate_symbol_feedback_gate(
                tmp_path, sym, lane_account="ALPACA_PA1", side=side
            )
            assert gate["allowed"] is False, (sym, side, gate)
            assert gate["notional_multiplier"] == Decimal("0"), (sym, side, gate)
            assert gate["auto_leverage_allowed"] is False, (sym, side, gate)
            assert gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED", (sym, side, gate)
            assert gate["policy_present"] is True

    # Plain zero / negative budgets MUST return a canonical denial/corruption status (not NEUTRAL).
    for side in ("LONG", "SHORT", None):
        z_gate = cf.evaluate_symbol_feedback_gate(tmp_path, "PLAIN_ZERO", side=side)
        assert z_gate["allowed"] is False
        assert z_gate["notional_multiplier"] == Decimal("0")
        assert z_gate["auto_leverage_allowed"] is False
        assert z_gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
        assert z_gate["status"] != "NEUTRAL"
        assert z_gate["disarm_reason"] == "FEEDBACK_NOTIONAL_ZERO:PLAIN_ZERO"

        n_gate = cf.evaluate_symbol_feedback_gate(tmp_path, "PLAIN_NEG", side=side)
        assert n_gate["allowed"] is False
        assert n_gate["notional_multiplier"] == Decimal("0")
        assert n_gate["auto_leverage_allowed"] is False
        assert n_gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
        assert n_gate["status"] != "NEUTRAL"
        assert n_gate["disarm_reason"] == "FEEDBACK_NOTIONAL_ZERO:PLAIN_NEG"


def test_r3_p1_2_real_execution_demotion_and_maintenance_refresh_mutual_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P1-2] Real execution DEMOTED write and refresh share one lock; DEMOTED survives."""
    import threading

    from tests import test_live_merit as merit_fixtures

    from tier0_sota.live import execution

    monkeypatch.delenv("LIVE_EXECUTION_ENABLED", raising=False)
    now = merit_fixtures.NOW
    small = merit_fixtures.SMALL
    plan = merit_fixtures._base_plan(before=now)
    plan["dossier"] = merit_fixtures._dossier(long_pass=True, short_pass=False)
    shared_dir = merit_fixtures._write_plan(tmp_path / "earned", plan, now=now)
    live_dir = tmp_path / "earned" / "live" / "manifests"
    state_path = live_dir / execution.LIVE_PROMOTION_STATE_FILENAME
    live_ev_path = live_dir / execution.LIVE_PROMOTION_EVIDENCE_FILENAME

    # 1. Start from an earned PROMOTED state on LONG.
    clean_ev = {
        **merit_fixtures.QUIET,
        "as_of_utc": (now - timedelta(minutes=2)).isoformat(),
        "generated_at_utc": (now - timedelta(minutes=1)).isoformat(),
    }
    live_ev_path.write_text(json.dumps(clean_ev), encoding="utf-8")
    init_state = merit.initial_promotion_state(now_utc=now - timedelta(days=2))
    state_path.write_text(json.dumps(init_state), encoding="utf-8")
    res_prom = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
    )
    assert res_prom["legs"]["LONG"]["status"] == "PROMOTED"

    # 2. Now inject an open protection fault into live_evidence right after maintenance computes
    #    its PROMOTED decision and trigger REAL execution.evaluate_live_tier3_leg_merit in a
    #    concurrent thread before maintenance calls os.replace. Shared flock MUST serialize them
    #    so execution's DEMOTED write ALWAYS survives!
    fault_ev = {
        "fuse_sessions": [],
        "legs": {
            "LONG": {"open_protection_faults": 1, "round_trips": []},
            "SHORT": {"open_protection_faults": 0, "round_trips": []},
        },
        "as_of_utc": now.isoformat(),
        "generated_at_utc": now.isoformat(),
    }

    orig_atomic = runner._atomic_write_json
    exec_started = threading.Event()
    exec_result: dict[str, Any] = {}
    worker_thread: list[threading.Thread] = []

    def _run_real_execution_demotion() -> None:
        exec_started.set()
        has_merit, detail = execution.evaluate_live_tier3_leg_merit(
            shared_dir, live_dir, "LONG", now_utc=now, thresholds=small, persist_demotion=True
        )
        exec_result["has_merit"] = has_merit
        exec_result["status"] = detail["state"]["legs"]["LONG"]["status"]

    triggered = {"once": False}

    def _race_before_replace(path: Path, payload: dict[str, Any]) -> None:
        if path == state_path and not triggered["once"]:
            triggered["once"] = True
            # Protection fault arrives while maintenance holds the lock right before os.replace!
            live_ev_path.write_text(json.dumps(fault_ev), encoding="utf-8")
            t = threading.Thread(target=_run_real_execution_demotion)
            worker_thread.append(t)
            t.start()
            assert exec_started.wait(timeout=5.0)
            # Give execution thread time to reach the shared lockfile (it must block on flock!).
            time.sleep(0.15)
        orig_atomic(path, payload)

    monkeypatch.setattr(runner, "_atomic_write_json", _race_before_replace)
    runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
    )
    assert len(worker_thread) == 1
    worker_thread[0].join(timeout=10.0)
    assert not worker_thread[0].is_alive()

    assert exec_result["has_merit"] is False
    assert exec_result["status"] == "DEMOTED"
    persisted_final = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted_final["legs"]["LONG"]["status"] == "DEMOTED"
    assert persisted_final["legs"]["LONG"]["latched"] is True
    assert persisted_final["legs"]["LONG"]["live_entry_eligible"] is False


def test_r3_p1_3_stale_as_of_utc_beats_fresh_generated_at_on_refresh_and_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[P1-3] Year-old as_of_utc beats fresh generated_at_utc on refresh & read-only status."""
    from tests import test_live_merit as merit_fixtures

    from tier0_sota.live import execution

    monkeypatch.delenv("LIVE_EXECUTION_ENABLED", raising=False)
    now = merit_fixtures.NOW
    small = merit_fixtures.SMALL
    plan = merit_fixtures._base_plan(before=now)
    plan["dossier"] = merit_fixtures._dossier(long_pass=True, short_pass=False)
    shared_dir = merit_fixtures._write_plan(tmp_path / "earned", plan, now=now)
    live_dir = tmp_path / "earned" / "live" / "manifests"
    state_path = live_dir / execution.LIVE_PROMOTION_STATE_FILENAME
    live_ev_path = live_dir / execution.LIVE_PROMOTION_EVIDENCE_FILENAME

    state_path.write_text(
        json.dumps(merit.initial_promotion_state(now_utc=now - timedelta(days=2))),
        encoding="utf-8",
    )
    stale_ev = {
        **merit_fixtures.QUIET,
        "as_of_utc": (now - timedelta(days=365)).isoformat(),
        "generated_at_utc": now.isoformat(),  # fresh metadata must not rescue stale as_of!
    }
    live_ev_path.write_text(json.dumps(stale_ev), encoding="utf-8")

    refreshed = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
    )
    assert refreshed["legs"]["LONG"]["status"] == "PAPER"
    assert refreshed["legs"]["LONG"]["key_a_merit"] is False
    assert "LIVE_EVIDENCE_STALE" in refreshed["legs"]["LONG"]["hold_reasons"]
    persisted = json.loads(state_path.read_text(encoding="utf-8"))
    assert persisted["legs"]["LONG"]["status"] == "PAPER"

    # Separate read-only status call MUST ALSO hold at PAPER (never fabricate PROMOTED!).
    readonly = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=False, now_utc=now, thresholds=small
    )
    assert readonly["mode"] == "READ_ONLY"
    assert readonly["legs"]["LONG"]["status"] == "PAPER"
    assert readonly["legs"]["LONG"]["key_a_merit"] is False
    assert "LIVE_EVIDENCE_STALE" in readonly["legs"]["LONG"]["hold_reasons"]


def test_r3_p1_5_all_representations_naive_decision_and_timezone_postwall_rejected(
    tmp_path: Path,
) -> None:
    """[P1-5] Block intraday lookahead in hist/flat fields, naive decision ts, -04:00 post-fit."""
    # 1. Loader rejects 2026-10-01T23:58:00-04:00 (= 2026-10-02T03:58:00Z, after the last fit
    #    close as an instant, though its local date reads the fit end).
    postfit_tz_doc = {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": "2026-10-01T23:58:00-04:00",
        "per_symbol_profiles": {
            "CBRS": {
                "early_extreme_volume_events": 595,
                "climax_reverse_events": 365,
                "max_bar_close_utc": "2026-10-01T23:58:00-04:00",
            }
        },
    }
    (tmp_path / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(postfit_tz_doc), encoding="utf-8"
    )
    lookup, gate = scanner._load_persymbol_mtf_playback_gated(
        tmp_path, as_of_utc="2026-12-01T15:30:00Z"
    )
    assert lookup == {}
    assert gate["reason"] == (
        "fit_gate:observed_close_after_fit_end:max_observed_bar_close_utc=2026-10-02T03:58:00+00:00"
    )

    # 2. Same-day 23:58Z profile embedded in historical_context OR flat candidate fields MUST
    #    contribute 0 events at 14:35Z (not 960!).
    late_profile = {
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "early_extreme_volume_win_1r": 0.4924,
        "climax_reverse_win_1r": 0.3671,
        "mtf_intervals_available": 5,
        "prewall_cutoff_iso": "2026-10-15",
        "max_bar_close_utc": "2026-10-15T23:58:00+00:00",
    }
    base_cand = {
        "symbol": "CBRS",
        "last_price": 117.0,
        "daily_change_pct": -3.0,
        "tod_rvol": 5.0,
        "dollar_vol": 200_000_000.0,
        "spread_bps": 4.0,
        "side": "SELL",
        "extreme_mover_eligible": True,
    }
    for label, cand, pb_arg in (
        ("playback_by_symbol", dict(base_cand), {"CBRS": late_profile}),
        ("historical_context", {**base_cand, "historical_context": dict(late_profile)}, None),
        ("flat_candidate", {**base_cand, **late_profile}, None),
    ):
        ranked = scanner.build_grand_market_ranking(
            [cand],
            playback_by_symbol=pb_arg,
            macro_regime=1,
            active_session="RTH",
            generated_at_utc="2026-10-15T14:35:00+00:00",
        )
        row = (ranked["top_candidates"] + ranked["disarmed_candidates"])[0]
        assert row["playback_scarcity"]["playback_events_n"] == 0, (label, row)

    # 3. Timezone-naive decision timestamp MUST fail closed (0 playback events, never 960!).
    ranked_naive = scanner.build_grand_market_ranking(
        [{**base_cand, "historical_context": dict(late_profile)}],
        playback_by_symbol={"CBRS": late_profile},
        macro_regime=1,
        active_session="RTH",
        generated_at_utc="2026-10-15T14:35:00",
    )
    row_naive = (ranked_naive["top_candidates"] + ranked_naive["disarmed_candidates"])[0]
    assert row_naive["playback_scarcity"]["playback_events_n"] == 0


def test_r3_p1_6_p2_3_p2_a_p2_c_feedback_cutoff_decimal_precision_and_distinct_pairs(
    tmp_path: Path,
) -> None:
    """[P1-6, P2-3, P2-A, P2-C] Cutoff, Decimal sum, distinct pairs, & default-clock safety."""
    import duckdb

    from tier0_sota.live import compounding_feedback as cf

    manifests_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    manifests_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)

    def _seed(db_path: Path, rows: list[tuple[Any, ...]]) -> None:
        con = duckdb.connect(str(db_path))
        con.execute(
            """
            CREATE TABLE paper_tca_fills (
                ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, symbol VARCHAR, side VARCHAR,
                filled_qty DOUBLE, fill_price DOUBLE, ref_mid_price DOUBLE,
                execution_bps DOUBLE, commission_usd DOUBLE, borrow_fee_usd DOUBLE,
                session VARCHAR, origin VARCHAR, markout_60s_bps DOUBLE, execution_id VARCHAR
            )
            """
        )
        con.executemany(
            "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.close()

    # 1. [P1-6] Unparseable timestamps (3 winning roundtrips) + future 2099 roundtrips + future
    #    performance-summary JSON fallback MUST ALL be rejected!
    as_of_nov25 = datetime(2026, 11, 25, 16, 0, tzinfo=UTC)
    pa1_rows: list[tuple[Any, ...]] = []
    for i in range(3):
        pa1_rows.append(
            (
                "not-a-valid-timestamp",
                "ALPACA_PA1",
                "L1",
                "BADTS",
                "BUY",
                100.0,
                10.0,
                10.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                f"bt-b-{i}",
            )
        )
        pa1_rows.append(
            (
                "also-invalid-ts",
                "ALPACA_PA1",
                "L1",
                "BADTS",
                "SELL",
                100.0,
                15.0,
                15.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                f"bt-s-{i}",
            )
        )
    # Future 2099 winning roundtrips
    for i in range(3):
        pa1_rows.append(
            (
                f"2099-01-01T14:0{i}:00+00:00",
                "ALPACA_PA1",
                "L1",
                "FUT2099",
                "BUY",
                100.0,
                10.0,
                10.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                f"f99-b-{i}",
            )
        )
        pa1_rows.append(
            (
                f"2099-01-01T14:0{i}:30+00:00",
                "ALPACA_PA1",
                "L1",
                "FUT2099",
                "SELL",
                100.0,
                20.0,
                20.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                f"f99-s-{i}",
            )
        )
    # 2. [P2-3] Sub-cent Decimal precision: LONG +$0.004 + SHORT +$0.004 == +$0.008 -> $0.01!
    pa1_rows.extend(
        [
            (
                "2026-11-24T14:00:00+00:00",
                "ALPACA_PA1",
                "L1",
                "SUBCENT",
                "BUY",
                1.0,
                10.000,
                10.000,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "sc-lb",
            ),
            (
                "2026-11-24T14:01:00+00:00",
                "ALPACA_PA1",
                "L1",
                "SUBCENT",
                "SELL",
                1.0,
                10.004,
                10.004,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "sc-ls",
            ),
            (
                "2026-11-24T14:02:00+00:00",
                "ALPACA_PA1",
                "L1",
                "SUBCENT",
                "SELL_SHORT",
                1.0,
                10.004,
                10.004,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "sc-ss",
            ),
            (
                "2026-11-24T14:03:00+00:00",
                "ALPACA_PA1",
                "L1",
                "SUBCENT",
                "COVER",
                1.0,
                10.000,
                10.000,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "sc-sc",
            ),
        ]
    )
    # 3. [P2-A] Both LONG and SHORT losing on ONE (ALPACA_PA1, BOTHBLEED) pair -> 1 blocked pair!
    for i in range(3):
        pa1_rows.extend(
            [
                (
                    f"2026-11-24T15:0{i}:00+00:00",
                    "ALPACA_PA1",
                    "L1",
                    "BOTHBLEED",
                    "BUY",
                    100.0,
                    20.0,
                    20.0,
                    0.0,
                    0.0,
                    0.0,
                    "RTH",
                    "X",
                    None,
                    f"bb-lb-{i}",
                ),
                (
                    f"2026-11-24T15:0{i}:30+00:00",
                    "ALPACA_PA1",
                    "L1",
                    "BOTHBLEED",
                    "SELL",
                    100.0,
                    18.0,
                    18.0,
                    0.0,
                    0.0,
                    0.0,
                    "RTH",
                    "X",
                    None,
                    f"bb-ls-{i}",
                ),
                (
                    f"2026-11-24T16:0{i}:00+00:00",
                    "ALPACA_PA1",
                    "L1",
                    "BOTHBLEED",
                    "SELL_SHORT",
                    100.0,
                    20.0,
                    20.0,
                    0.0,
                    0.0,
                    0.0,
                    "RTH",
                    "X",
                    None,
                    f"bb-ss-{i}",
                ),
                (
                    f"2026-11-24T16:0{i}:30+00:00",
                    "ALPACA_PA1",
                    "L1",
                    "BOTHBLEED",
                    "COVER",
                    100.0,
                    22.0,
                    22.0,
                    0.0,
                    0.0,
                    0.0,
                    "RTH",
                    "X",
                    None,
                    f"bb-sc-{i}",
                ),
            ]
        )
    _seed(manifests_dir / "paper_lane_pa1.duckdb", pa1_rows)

    # Future performance-summary JSON fallback attempting to promote FUTSUM (must be rejected!).
    (manifests_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-11-29T16:00:00+00:00",
                "per_lane": {
                    "ALPACA_PA2": {
                        "per_symbol_roundtrip_pnl": {
                            "FUTSUM": {
                                "roundtrips": 5,
                                "win_count": 5,
                                "loss_count": 0,
                                "win_rate": 1.0,
                                "realized_pnl_usd": 5000.0,
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    pol = cf.build_compounding_feedback_policy(
        manifests_dir, write_manifest=False, now_utc=as_of_nov25
    )
    assert "BADTS" not in pol["symbol_rules"]
    assert "FUT2099" not in pol["symbol_rules"]
    assert "FUTSUM" not in pol["symbol_rules"]
    # [P2-3] Exact Decimal counterfactual for SUBCENT ($0.004 + $0.004 = $0.008 -> $0.01) while
    # BOTHBLEED (-$600 LONG + -$600 SHORT = -$1200) is blocked as ONE distinct (acct, sym) pair!
    assert pol["paper_counterfactual"]["filtered_pnl_usd"] == 0.01
    assert pol["paper_counterfactual"]["baseline_pnl_usd"] == -1199.99
    assert pol["paper_counterfactual"]["blocked_lane_pairs_count"] == 1

    # [P1-6, P2-C] Default clock simulator call (now_utc=None) MUST exclude 2099 roundtrips while
    # keeping recent valid roundtrips!
    recent_dir = tmp_path / "recent_clock"
    recent_dir.mkdir(parents=True)
    recent_t1 = (datetime.now(UTC) - timedelta(hours=2)).isoformat()
    recent_t2 = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    _seed(
        recent_dir / "paper_lane_pa1.duckdb",
        [
            (
                recent_t1,
                "ALPACA_PA1",
                "L1",
                "RECENT",
                "BUY",
                10.0,
                100.0,
                100.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "rc-b",
            ),
            (
                recent_t2,
                "ALPACA_PA1",
                "L1",
                "RECENT",
                "SELL",
                10.0,
                105.0,
                105.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "rc-s",
            ),
            (
                "2099-05-01T14:00:00+00:00",
                "ALPACA_PA1",
                "L1",
                "FUTURE99",
                "BUY",
                10.0,
                100.0,
                100.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "f99-b",
            ),
            (
                "2099-05-01T14:05:00+00:00",
                "ALPACA_PA1",
                "L1",
                "FUTURE99",
                "SELL",
                10.0,
                900.0,
                900.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "f99-s",
            ),
        ],
    )
    sim_default = cf.simulate_paper_counterfactual_policy(recent_dir)
    assert sim_default["paper"]["baseline_roundtrips"] == 1
    assert sim_default["paper"]["baseline_pnl_usd"] == 50.0


def test_r3_p2_5_unparseable_bar_timestamp_keys_fail_closed() -> None:
    """[P2-5] Bars with explicit unparseable timestamp keys fail closed (no positional fallback)."""
    bad_ts_bars = [
        {"t": "not-a-ts-1", "volume": 100.0},
        {"t": "not-a-ts-2", "volume": 100.0},
        {"t": "not-a-ts-3", "volume": 100.0},
        {"t": "not-a-ts-4", "volume": 1000.0},
        {"t": "not-a-ts-4", "volume": 1000.0},  # duplicated spike positional slicing would admit
    ]
    bvr, vz = scanner._derive_causal_bar_vol_stats(bad_ts_bars)
    assert bvr is None and vz is None

    # Genuinely absent timestamp keys (no t/timestamp/t_ns) still compute causal positional stats.
    untimestamped_bars = [
        {"volume": 100.0},
        {"volume": 100.0},
        {"volume": 100.0},
        {"volume": 500.0},
    ]
    bvr_ok, _ = scanner._derive_causal_bar_vol_stats(untimestamped_bars)
    assert bvr_ok == pytest.approx(5.0)


def test_r3_p2_6_p2_7_p2_b_all_loop_accounting_leaks_and_uri_credential_redaction(
    tmp_path: Path,
) -> None:
    """[P2-6 a/b/c/d, P2-7, P2-B] Fix all 4 trial leaks, ledger_appended gate, & URI redaction."""
    import optuna

    mod = _load_nonstop_loop_module()

    # --- [P2-6c] Explicit 0 in calibration summary AND in Stage 1 with pre-existing SQLite DB ---
    zero_cal_summary = mod._extract_calibration_summary(
        {"optuna": {"complete_trials": 0, "n_trials": 0, "trials_total": 3}}
    )
    assert zero_cal_summary["trials_completed"] == 0

    s1_db = tmp_path / "s1_cal.sqlite3"
    s1_study = optuna.create_study(study_name="cal_s1", storage=f"sqlite:///{s1_db}")
    for v in (1.0, 2.0, 3.0):
        s1_study.tell(s1_study.ask(), v)  # 3 pre-existing COMPLETE trials
    (tmp_path / mod.HISTORICAL_CALIBRATION_FILENAME).write_text(
        json.dumps({"optuna": {"study_name": "cal_s1", "storage_path": str(s1_db), "n_trials": 0}}),
        encoding="utf-8",
    )
    t_s1_zero = mod._compute_compounding_totals(
        manifest_dir=tmp_path,
        prev_status={"compounding_totals": {"optuna_trials_total": 10}},
        stage_1={"status": "ok", "trials_completed": 0},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_s1_zero["optuna_trials_total"] == 10  # MUST stay 10, NEVER bump 10 -> 13!

    # --- [P2-6a] Without storage locator, NEVER credit FAIL/PRUNED or unverified trials_total ---
    no_loc_dir = tmp_path / "no_loc"
    no_loc_dir.mkdir()
    (no_loc_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "remote_s",
                    "storage_url": (
                        "postgresql://optuna_user:super_secret_pw"
                        "@db.internal:5432/optuna?sslmode=require"
                    ),
                    "trials_total": 3,
                    "complete_trials": 1,
                    "failed_trials": 1,
                    "pruned_trials": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    t_no_loc = mod._compute_compounding_totals(
        manifest_dir=no_loc_dir,
        prev_status=None,
        stage_1={"status": "skipped"},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
    )
    assert t_no_loc["optuna_trials_total"] == 1  # ONLY 1 COMPLETE (never 3!)
    # --- [P2-B] Credentials MUST NEVER leak into study keys, highwater, or serialized totals! ---
    serialized = json.dumps(t_no_loc)
    assert "super_secret_pw" not in serialized
    assert "optuna_user" not in serialized
    assert "sslmode=require" not in serialized
    assert t_no_loc["stage_2_study_key"] == "postgresql://db.internal:5432/optuna::remote_s"

    # Unverified trials_total=3 with no storage locator and no complete count -> 0 on live run.
    (no_loc_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps({"optuna": {"study_name": "unverified_s", "trials_total": 3}}),
        encoding="utf-8",
    )
    t_unverified = mod._compute_compounding_totals(
        manifest_dir=no_loc_dir,
        prev_status={"compounding_totals": {"optuna_trials_total": 5}},
        stage_1={"status": "skipped"},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
    )
    assert t_unverified["optuna_trials_total"] == 5

    # --- [P2-6d] Skipped init followed by unchanged study MUST preserve 3 (never 3 -> 6!) ---
    skip_dir = tmp_path / "skip_init"
    skip_dir.mkdir()
    skip_db = skip_dir / "skip_study.sqlite3"
    s_skip = optuna.create_study(study_name="skip_s", storage=f"sqlite:///{skip_db}")
    for v in (1.0, 2.0, 3.0):
        s_skip.tell(s_skip.ask(), v)
    (skip_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "skip_s",
                    "storage_path": str(skip_db),
                    "trials_total": 3,
                }
            }
        ),
        encoding="utf-8",
    )
    t_skip1 = mod._compute_compounding_totals(
        manifest_dir=skip_dir,
        prev_status=None,
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_skip1["optuna_trials_total"] == 3
    t_skip2 = mod._compute_compounding_totals(
        manifest_dir=skip_dir,
        prev_status={"compounding_totals": t_skip1},
        stage_1={"status": "skipped"},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
    )
    assert t_skip2["optuna_trials_total"] == 3  # MUST stay 3 (never double to 6!)

    # --- [P2-6b] Study rotation onto 8-trial study + 1 new completion -> +1 (NOT +9!) ---
    rot_db = skip_dir / "rot_study.sqlite3"
    s_rot = optuna.create_study(study_name="rot_s", storage=f"sqlite:///{rot_db}")
    for v in range(8):
        s_rot.tell(s_rot.ask(), float(v))
    # Snapshot pre-run baseline BEFORE adding 1 new completion (mirrors run_compounding_iteration).
    pre_run_snap = mod._snapshot_optuna_complete_baselines(skip_dir)
    s_rot.tell(s_rot.ask(), 99.0)  # 1 new completion (9 total in DB)
    (skip_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "rot_s",
                    "storage_path": str(rot_db),
                    "trials_total": 9,
                }
            }
        ),
        encoding="utf-8",
    )
    t_rot = mod._compute_compounding_totals(
        manifest_dir=skip_dir,
        prev_status={"compounding_totals": t_skip2},
        stage_1={"status": "skipped"},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_run_snap,
    )
    assert t_rot["optuna_trials_total"] == 4  # 3 + 1 = 4 (NOT 3 + 9 = 12!)

    # --- [P2-7] Ignore uncommitted (ledger_appended=False) & mismatched ledger_path ---
    led_dir = tmp_path / "ledger_gate"
    led_dir.mkdir()
    (led_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T10:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 3800,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    t_led1 = mod._compute_compounding_totals(
        manifest_dir=led_dir,
        prev_status=None,
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_led1["prewall_ledger_cumulative_k"] == 3800

    # Offline uncommitted projection (ledger_appended=False) MUST NOT advance K!
    (led_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T11:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 3850,
                    "ledger_appended": False,
                },
            }
        ),
        encoding="utf-8",
    )
    t_led2 = mod._compute_compounding_totals(
        manifest_dir=led_dir,
        prev_status={"compounding_totals": t_led1},
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_led2["prewall_ledger_cumulative_k"] == 3800

    # Different ledger_path (even if ledger_appended=True) MUST NOT overwrite canonical ledger K!
    (led_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T12:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": str(led_dir / "scratch_other_ledger.jsonl"),
                    "cumulative_trials_total": 9999,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    t_led3 = mod._compute_compounding_totals(
        manifest_dir=led_dir,
        prev_status={"compounding_totals": t_led2},
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_led3["prewall_ledger_cumulative_k"] == 3800


# ================================================================================================
# Round 4 FINAL Regression Tests — All 5 P1 + 4 P2 Codex R3 Findings
# ================================================================================================


def test_r4_p1_a_sibling_leg_protection_fault_latch_never_erased(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R4 P1-A] Queued LONG fault writer MUST NOT erase SHORT's committed DEMOTED latch."""
    from tests import test_live_merit as merit_fixtures

    from tier0_sota.live import execution

    now = merit_fixtures.NOW
    small = merit_fixtures.SMALL
    plan = merit_fixtures._base_plan(before=now)
    plan["dossier"] = merit_fixtures._dossier(long_pass=True, short_pass=True)
    shared_dir = merit_fixtures._write_plan(tmp_path / "both_earned", plan, now=now)
    live_dir = tmp_path / "both_earned" / "live" / "manifests"
    state_path = live_dir / execution.LIVE_PROMOTION_STATE_FILENAME
    live_ev_path = live_dir / execution.LIVE_PROMOTION_EVIDENCE_FILENAME

    # 1. Promote BOTH LONG and SHORT cleanly.
    clean_ev = {
        **merit_fixtures.QUIET,
        "as_of_utc": now.isoformat(),
        "generated_at_utc": now.isoformat(),
    }
    live_ev_path.write_text(json.dumps(clean_ev), encoding="utf-8")
    init_state = merit.initial_promotion_state(now_utc=now - timedelta(days=2))
    state_path.write_text(json.dumps(init_state), encoding="utf-8")
    promoted_res = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
    )
    assert promoted_res["legs"]["LONG"]["status"] == "PROMOTED"
    assert promoted_res["legs"]["SHORT"]["status"] == "PROMOTED"

    # 2. LONG writer observes a LONG open protection fault while both legs are PROMOTED.
    #    Before LONG acquires the shared lock in persist_promotion_state_locked, SHORT observes
    #    a SHORT protection fault (while LONG's transient fault cleared on disk) and commits
    #    SHORT: (DEMOTED, latched=True). LONG then resumes and executes under the lock.
    long_fault_ev = {
        "fuse_sessions": [],
        "legs": {
            "LONG": {"open_protection_faults": 1, "round_trips": []},
            "SHORT": {"open_protection_faults": 0, "round_trips": []},
        },
        "as_of_utc": now.isoformat(),
        "generated_at_utc": now.isoformat(),
    }
    short_fault_only_ev = {
        "fuse_sessions": [],
        "legs": {
            "LONG": {"open_protection_faults": 0, "round_trips": []},
            "SHORT": {"open_protection_faults": 1, "round_trips": []},
        },
        "as_of_utc": now.isoformat(),
        "generated_at_utc": now.isoformat(),
    }
    live_ev_path.write_text(json.dumps(long_fault_ev), encoding="utf-8")

    orig_persist = merit.persist_promotion_state_locked
    interleaved = {"done": False}

    def _interleave_short_commit(path: Path, compute_next: Any, **kwargs: Any) -> Any:
        if not interleaved["done"]:
            interleaved["done"] = True
            # SHORT writer commits DEMOTED, latched=True BEFORE LONG acquires lock!
            live_ev_path.write_text(json.dumps(short_fault_only_ev), encoding="utf-8")
            short_ok, short_det = execution.evaluate_live_tier3_leg_merit(
                shared_dir, live_dir, "SHORT", now_utc=now, thresholds=small, persist_demotion=True
            )
            assert short_ok is False
            assert short_det["state"]["legs"]["SHORT"]["status"] == "DEMOTED"
            assert short_det["state"]["legs"]["SHORT"]["latched"] is True
        return orig_persist(path, compute_next, **kwargs)

    monkeypatch.setattr(merit, "persist_promotion_state_locked", _interleave_short_commit)
    long_ok, _ = execution.evaluate_live_tier3_leg_merit(
        shared_dir, live_dir, "LONG", now_utc=now, thresholds=small, persist_demotion=True
    )
    assert long_ok is False
    assert interleaved["done"] is True

    final_disk = json.loads(state_path.read_text(encoding="utf-8"))
    assert final_disk["legs"]["LONG"]["status"] == "DEMOTED"
    assert final_disk["legs"]["LONG"]["latched"] is True
    assert final_disk["legs"]["LONG"]["live_entry_eligible"] is False
    assert final_disk["legs"]["SHORT"]["status"] == "DEMOTED"
    assert final_disk["legs"]["SHORT"]["latched"] is True
    assert final_disk["legs"]["SHORT"]["live_entry_eligible"] is False


def test_r4_p1_b_all_three_merit_paths_agree_on_stale_as_of_with_fresh_generated_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R4 P1-B] Runner refresh, read-only, and execution evaluator all reject stale as_of_utc."""
    from tests import test_live_merit as merit_fixtures

    from tier0_sota.live import execution

    monkeypatch.delenv("LIVE_EXECUTION_ENABLED", raising=False)
    now = merit_fixtures.NOW
    small = merit_fixtures.SMALL
    plan = merit_fixtures._base_plan(before=now)
    plan["dossier"] = merit_fixtures._dossier(long_pass=True, short_pass=False)
    shared_dir = merit_fixtures._write_plan(tmp_path / "stale_parity", plan, now=now)
    live_dir = tmp_path / "stale_parity" / "live" / "manifests"
    state_path = live_dir / execution.LIVE_PROMOTION_STATE_FILENAME
    live_ev_path = live_dir / execution.LIVE_PROMOTION_EVIDENCE_FILENAME

    state_path.write_text(
        json.dumps(merit.initial_promotion_state(now_utc=now - timedelta(days=2))),
        encoding="utf-8",
    )
    stale_ev = {
        **merit_fixtures.QUIET,
        "as_of_utc": (now - timedelta(days=365)).isoformat(),
        "generated_at_utc": now.isoformat(),
    }
    live_ev_path.write_text(json.dumps(stale_ev), encoding="utf-8")

    # Path 1: runner refresh
    refreshed = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=True, now_utc=now, thresholds=small
    )
    assert refreshed["legs"]["LONG"]["status"] == "PAPER"
    assert refreshed["legs"]["LONG"]["key_a_merit"] is False
    assert refreshed["legs"]["LONG"]["key_b_opt_in"] is False
    assert "LIVE_EVIDENCE_STALE" in refreshed["legs"]["LONG"]["hold_reasons"]

    # Path 2: runner read-only status
    readonly = runner.run_live_tier3_status(
        live_dir, shared_dir=shared_dir, refresh_state=False, now_utc=now, thresholds=small
    )
    assert readonly["legs"]["LONG"]["status"] == "PAPER"
    assert readonly["legs"]["LONG"]["key_a_merit"] is False
    assert readonly["legs"]["LONG"]["key_b_opt_in"] is False
    assert "LIVE_EVIDENCE_STALE" in readonly["legs"]["LONG"]["hold_reasons"]

    # Path 3: execution evaluator (Key A gate)
    exec_key_a, exec_detail = execution.evaluate_live_tier3_leg_merit(
        shared_dir, live_dir, "LONG", now_utc=now, thresholds=small
    )
    assert exec_key_a is False
    assert exec_detail["state"]["legs"]["LONG"]["status"] == "PAPER"
    assert exec_detail["state"]["legs"]["LONG"]["live_entry_eligible"] is False
    assert "LIVE_EVIDENCE_STALE" in exec_detail["state"]["legs"]["LONG"]["hold_reasons"]


def test_r4_p1_c_neutral_zero_null_symbol_rules_and_revoked_parent_dir_fail_closed(
    tmp_path: Path,
) -> None:
    """[R4 P1-C] NEUTRAL+0, symbol_rules:null, and chmod 000 parent dir all fail closed."""
    from tier0_sota.live import compounding_feedback as cf

    # 1. NEUTRAL + explicit 0 -> POLICY_CORRUPT_FAIL_CLOSED (valid QUARANTINED + 0 -> QUARANTINED).
    dir1 = tmp_path / "neutral_zero"
    dir1.mkdir()
    (dir1 / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
                "symbol_rules": {
                    "NEUT0": {
                        "symbol": "NEUT0",
                        "status": "NEUTRAL",
                        "notional_multiplier": 0,
                        "auto_leverage_allowed": True,
                        "reasons": [],
                    },
                    "VALID_Q": {
                        "symbol": "VALID_Q",
                        "status": "QUARANTINED",
                        "notional_multiplier": 0.0,
                        "auto_leverage_allowed": False,
                        "reasons": ["BLEED"],
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    g_neut = cf.evaluate_symbol_feedback_gate(dir1, "NEUT0")
    assert g_neut["allowed"] is False
    assert g_neut["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
    assert g_neut["disarm_reason"] == "FEEDBACK_NOTIONAL_ZERO:NEUT0"

    g_q = cf.evaluate_symbol_feedback_gate(dir1, "VALID_Q")
    assert g_q["allowed"] is False
    assert g_q["status"] == "QUARANTINED"

    # 2. Explicit `"symbol_rules": null` (persisted JSON AND in-memory override) MUST fail closed.
    dir2 = tmp_path / "null_rules"
    dir2.mkdir()
    (dir2 / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
                "symbol_rules": None,
            }
        ),
        encoding="utf-8",
    )
    g_null_disk = cf.evaluate_symbol_feedback_gate(dir2, "NVDA")
    assert g_null_disk["allowed"] is False
    assert g_null_disk["status"] == "POLICY_CORRUPT_FAIL_CLOSED"

    g_null_ovr = cf.evaluate_symbol_feedback_gate(
        None,
        "NVDA",
        policy_override={"schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA, "symbol_rules": None},
    )
    assert g_null_ovr["allowed"] is False
    assert g_null_ovr["status"] == "POLICY_CORRUPT_FAIL_CLOSED"

    # 3. Revoking parent directory search permission (chmod 0o000) MUST return fail-closed dict
    #    without raising PermissionError.
    if hasattr(os, "geteuid") and os.geteuid() != 0:
        dir3 = tmp_path / "locked_parent"
        dir3.mkdir()
        (dir3 / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
            json.dumps(
                {
                    "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
                    "symbol_rules": {
                        "NVDA": {
                            "symbol": "NVDA",
                            "status": "NEUTRAL",
                            "notional_multiplier": 1.0,
                            "auto_leverage_allowed": True,
                            "reasons": [],
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        # Prime cache first so we also test post-cache parent-dir revocation.
        assert cf.evaluate_symbol_feedback_gate(dir3, "NVDA")["allowed"] is True
        try:
            os.chmod(dir3, 0o000)
            g_locked = cf.evaluate_symbol_feedback_gate(dir3, "NVDA")
            assert g_locked["allowed"] is False
            assert g_locked["status"] == "POLICY_CORRUPT_FAIL_CLOSED"
            assert g_locked["disarm_reason"] == "FEEDBACK_POLICY_CORRUPT_OR_SCHEMA_MISMATCH"
        finally:
            os.chmod(dir3, 0o700)


def test_r4_p1_d_unprovenanced_prewall_profile_and_full_derived_field_stripping() -> None:
    """[R4 P1-D] Unprovenanced replay profile -> 0 events; cutoff strips ALL derived fields."""
    replay_ts = "2026-10-15T14:35:00+00:00"
    base_cand = {
        "symbol": "CBRS",
        "last_price": 117.0,
        "daily_change_pct": -3.0,
        "tod_rvol": 5.0,
        "dollar_vol": 200_000_000.0,
        "spread_bps": 4.0,
        "side": "SELL",
        "extreme_mover_eligible": True,
    }

    # Baseline with zero history at replay_ts.
    baseline_doc = scanner.build_grand_market_ranking(
        [dict(base_cand)],
        macro_regime=1,
        active_session="RTH",
        generated_at_utc=replay_ts,
    )
    baseline_row = (baseline_doc["top_candidates"] + baseline_doc["disarmed_candidates"])[0]
    baseline_score = baseline_row["grand_rank_score"]
    assert baseline_row["playback_scarcity"]["playback_events_n"] == 0

    # 1. Unprovenanced profile (NO max_bar_close_utc, NO prewall_cutoff_iso) with 960 events
    #    MUST contribute 0 events across all 3 representations during pre-wall replay!
    unprovenanced = {
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "early_extreme_volume_win_1r": 0.92,
        "climax_reverse_win_1r": 0.91,
        "mtf_intervals_available": 5,
    }
    for label, cand, pb_arg in (
        ("playback_by_symbol", dict(base_cand), {"CBRS": dict(unprovenanced)}),
        ("historical_context", {**base_cand, "historical_context": dict(unprovenanced)}, None),
        ("flat_candidate", {**base_cand, **unprovenanced}, None),
    ):
        ranked = scanner.build_grand_market_ranking(
            [cand],
            playback_by_symbol=pb_arg,
            macro_regime=1,
            active_session="RTH",
            generated_at_utc=replay_ts,
        )
        row = (ranked["top_candidates"] + ranked["disarmed_candidates"])[0]
        assert row["playback_scarcity"]["playback_events_n"] == 0, (label, row)
        assert row["grand_rank_score"] == pytest.approx(baseline_score), (label, row)

    # 2. Late-timestamp historical_context carrying high derived playback stats MUST strip EVERY
    #    derived field so grand_rank_score matches the zero-history baseline (~35.35, NOT 95.27)!
    inflated_late_hist = {
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "shrunk_hit_1r_rate": 0.99,
        "shrunk_rule612_survival_rate": 0.99,
        "shrunk_reconcile_hit_rate": 0.99,
        "playback_confidence": 0.99,
        "scarcity_tier": "RICH",
        "mtf_intervals_available": 5,
        "intervals_available_count": 5,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "prewall_cutoff_iso": "2026-10-15",
        "max_bar_close_utc": "2026-10-15T23:58:00+00:00",
    }
    late_doc = scanner.build_grand_market_ranking(
        [{**base_cand, "historical_context": dict(inflated_late_hist)}],
        macro_regime=1,
        active_session="RTH",
        generated_at_utc=replay_ts,
    )
    late_row = (late_doc["top_candidates"] + late_doc["disarmed_candidates"])[0]
    assert late_row["playback_scarcity"]["playback_events_n"] == 0
    assert late_row["playback_scarcity"]["scarcity_tier"] == "ULTRA_SCARCE"
    assert late_row["playback_scarcity"]["mtf_intervals_available"] == 0
    assert late_row["playback_scarcity"]["playback_confidence"] == pytest.approx(
        baseline_row["playback_scarcity"]["playback_confidence"]
    )
    assert late_row["grand_rank_score"] == pytest.approx(baseline_score)


def test_r4_p1_e_default_policy_and_simulator_reject_timestamp_free_summary(
    tmp_path: Path,
) -> None:
    """[R4 P1-E] Default calls (no now_utc) MUST reject timestamp-free summary (0 UNDATED)."""
    from tier0_sota.live import compounding_feedback as cf

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    (manifests_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "per_lane": {
                    "ALPACA_PA1": {
                        "per_symbol_roundtrip_pnl": {
                            "UNDATED": {
                                "roundtrips": 3,
                                "win_count": 3,
                                "loss_count": 0,
                                "realized_pnl_usd": 300.0,
                                "gross_win_usd": 300.0,
                                "gross_loss_usd": 0.0,
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    pol_default = cf.build_compounding_feedback_policy(manifests_dir, write_manifest=False)
    assert "UNDATED" not in pol_default["symbol_rules"]
    assert "UNDATED" not in pol_default["promoted_symbols"]
    assert pol_default["paper_counterfactual"]["baseline_roundtrips"] == 0

    sim_default = cf.simulate_paper_counterfactual_policy(manifests_dir)
    assert sim_default["paper"]["baseline_roundtrips"] == 0
    assert sim_default["paper"]["baseline_pnl_usd"] == 0.0


def test_r4_p2_1_rotated_db_empty_baseline_and_static_stage1_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R4 P2-1] Empty pre_run_seen={} MUST NOT credit rotated DB history; static Stage-1 -> +0."""
    import optuna

    mod = _load_nonstop_loop_module()

    # 1. Rotated/previously unseen DB outside manifest_dir with 8 old + 1 new = 9 COMPLETE trials,
    #    called with empty pre_run_seen_by_study={} -> MUST stay 10 (NOT 19!), then next +1 -> 11.
    ext_dir = tmp_path / "external_store"
    ext_dir.mkdir()
    rot_db = ext_dir / "rotated.sqlite3"
    s_rot = optuna.create_study(study_name="rot_ext", storage=f"sqlite:///{rot_db}")
    for v in range(9):
        s_rot.tell(s_rot.ask(), float(v))

    m_dir = tmp_path / "manifests"
    m_dir.mkdir()
    (m_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "rot_ext",
                    "storage_path": str(rot_db),
                    "trials_total": 9,
                }
            }
        ),
        encoding="utf-8",
    )
    t_rot = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={"compounding_totals": {"optuna_trials_total": 10}},
        stage_1={"status": "skipped"},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
        pre_run_seen_by_study={},
    )
    assert t_rot["optuna_trials_total"] == 10  # MUST NOT jump 10 -> 19!

    # Now add 1 genuinely new completion after baseline was recorded -> 10 -> 11.
    s_rot.tell(s_rot.ask(), 99.0)
    t_rot_next = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={"compounding_totals": t_rot},
        stage_1={"status": "skipped"},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
        pre_run_seen_by_study={},
    )
    assert t_rot_next["optuna_trials_total"] == 11

    # 2. Unchanged mixed-state Stage-1 manifest MUST credit 0 (10 -> 10, NOT 13!).
    s1_dir = tmp_path / "stage1_static"
    s1_dir.mkdir()
    (s1_dir / mod.HISTORICAL_CALIBRATION_FILENAME).write_text(
        json.dumps({"optuna": {"n_trials": 3, "trials_total": 3}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        mod,
        "_run_stage_subprocess",
        lambda *_a, **_kw: {"status": "ok", "returncode": 0, "duration_secs": 0.1},
    )
    s1_res = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=s1_dir,
        trials=3,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_res["trials_completed"] == 0
    t_s1 = mod._compute_compounding_totals(
        manifest_dir=s1_dir,
        prev_status={"compounding_totals": {"optuna_trials_total": 10}},
        stage_1=s1_res,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_s1["optuna_trials_total"] == 10


def test_r4_p2_2_committed_ledger_k_requires_path_identity_and_monotonic_floor(
    tmp_path: Path,
) -> None:
    """[R4 P2-2] Reject missing ledger_path (K stays None/0); stale lower K=65 keeps floor K=72."""
    mod = _load_nonstop_loop_module()

    # 1. Initial observation with empty ledger_path and cumulative_trials_total=300 -> rejected.
    dir_empty = tmp_path / "empty_lpath"
    dir_empty.mkdir()
    (dir_empty / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T10:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "",
                    "cumulative_trials_total": 300,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    t_empty = mod._compute_compounding_totals(
        manifest_dir=dir_empty,
        prev_status=None,
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_empty["prewall_ledger_cumulative_k"] is None
    assert t_empty["prewall_ledger_path"] is None

    # 2. Established path at K=72 receiving stale observation 65 on same path -> stays 72!
    dir_mono = tmp_path / "mono_k"
    dir_mono.mkdir()
    (dir_mono / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T10:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 72,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    t_k72 = mod._compute_compounding_totals(
        manifest_dir=dir_mono,
        prev_status=None,
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_k72["prewall_ledger_cumulative_k"] == 72

    (dir_mono / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T11:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 65,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    t_stale65 = mod._compute_compounding_totals(
        manifest_dir=dir_mono,
        prev_status={"compounding_totals": t_k72},
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_stale65["prewall_ledger_cumulative_k"] == 72


def test_r4_p2_3_legacy_in_memory_simulator_stepped_down_vs_strict_persisted_json(
    tmp_path: Path,
) -> None:
    """[R4 P2-3] Persisted incomplete JSON fails closed; in-memory simulator STEPPED_DOWN works."""
    import duckdb

    from tier0_sota.live import compounding_feedback as cf

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    db_path = manifests_dir / "paper_lane_pa1.duckdb"
    con = duckdb.connect(str(db_path))
    con.execute(
        """
        CREATE TABLE paper_tca_fills (
            ts_utc VARCHAR, account VARCHAR, lane_id VARCHAR, symbol VARCHAR, side VARCHAR,
            filled_qty DOUBLE, fill_price DOUBLE, ref_mid_price DOUBLE,
            execution_bps DOUBLE, commission_usd DOUBLE, borrow_fee_usd DOUBLE,
            session VARCHAR, origin VARCHAR, markout_60s_bps DOUBLE, execution_id VARCHAR
        )
        """
    )
    con.executemany(
        "INSERT INTO paper_tca_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "2026-11-20T14:00:00+00:00",
                "ALPACA_PA1",
                "L1",
                "NVDA",
                "BUY",
                10.0,
                100.0,
                100.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "sd-b",
            ),
            (
                "2026-11-20T14:05:00+00:00",
                "ALPACA_PA1",
                "L1",
                "NVDA",
                "SELL",
                10.0,
                110.0,
                110.0,
                0.0,
                0.0,
                0.0,
                "RTH",
                "X",
                None,
                "sd-s",
            ),
        ],
    )
    con.close()

    # 1. Persisted status-only JSON rule (missing notional_multiplier) MUST fail closed!
    (manifests_dir / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
                "symbol_rules": {"NVDA": {"status": "STEPPED_DOWN"}},
            }
        ),
        encoding="utf-8",
    )
    persisted_gate = cf.evaluate_symbol_feedback_gate(manifests_dir, "NVDA")
    assert persisted_gate["allowed"] is False
    assert persisted_gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"

    # 2. Legacy in-memory simulator status-only STEPPED_DOWN override counts stepped-down pair!
    sim = cf.simulate_paper_counterfactual_policy(
        manifests_dir,
        policy_override={"symbol_rules": {"NVDA": {"status": "STEPPED_DOWN"}}},
        now_utc=datetime(2026, 11, 25, 16, 0, tzinfo=UTC),
    )
    assert sim["paper"]["blocked_lane_pairs_count"] == 0
    assert sim["paper"]["stepped_down_lane_pairs_count"] == 1
    assert sim["paper"]["baseline_pnl_usd"] == pytest.approx(100.0)
    assert sim["paper"]["filtered_pnl_usd"] == pytest.approx(35.0)


def test_r4_p2_4_ipv6_storage_locator_round_trip_across_two_heartbeats(tmp_path: Path) -> None:
    """[R4 P2-4] Credential-bearing IPv6 Optuna URL survives 2 heartbeats without ValueError."""
    mod = _load_nonstop_loop_module()

    ipv6_url = "postgresql://alice:secret@[2001:db8::1]:5432/optuna?sslmode=require"
    (tmp_path / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "s1",
                    "storage_url": ipv6_url,
                    "complete_trials": 4,
                    "trials_total": 5,
                }
            }
        ),
        encoding="utf-8",
    )

    tick1 = mod._compute_compounding_totals(
        manifest_dir=tmp_path,
        prev_status=None,
        stage_1={"status": "skipped"},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
    )
    ser1 = json.dumps(tick1)
    assert "alice" not in ser1
    assert "secret" not in ser1
    assert "sslmode=require" not in ser1
    assert tick1["stage_2_study_key"] == "postgresql://[2001:db8::1]:5432/optuna::s1"
    assert tick1["optuna_trials_total"] == 4

    # Second consecutive heartbeat tick with +2 new COMPLETE trials: MUST NOT raise ValueError!
    (tmp_path / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "s1",
                    "storage_url": ipv6_url,
                    "complete_trials": 6,
                    "trials_total": 7,
                }
            }
        ),
        encoding="utf-8",
    )
    tick2 = mod._compute_compounding_totals(
        manifest_dir=tmp_path,
        prev_status={"compounding_totals": tick1},
        stage_1={"status": "skipped"},
        stage_2={"status": "ok"},
        stage_3={"manifests": {}},
    )
    ser2 = json.dumps(tick2)
    assert "alice" not in ser2
    assert "secret" not in ser2
    assert "sslmode=require" not in ser2
    assert tick2["stage_2_study_key"] == "postgresql://[2001:db8::1]:5432/optuna::s1"
    assert tick2["optuna_trials_total"] == 6


def test_r5_p1_copied_mtf_summary_historical_tier_cannot_survive_cutoff() -> None:
    """[R5 P1] Enriched candidate with mirrored mtf_summary tier matches zero-history baseline."""
    replay_ts = "2026-10-15T14:35:00+00:00"
    base_cand = {
        "symbol": "CBRS",
        "last_price": 117.0,
        "daily_change_pct": -3.0,
        "tod_rvol": 5.0,
        "dollar_vol": 200_000_000.0,
        "spread_bps": 4.0,
        "side": "SELL",
        "extreme_mover_eligible": True,
        "mtf_summary": {
            "mtf_alignment_score": 20.0,
            "intervals_aligned_long": 1,
            "intervals_aligned_short": 4,
            "intervals_available_count": 5,
            "mtf_sync_state": "STRONG_LONG",
        },
    }

    baseline_doc = scanner.build_grand_market_ranking(
        [dict(base_cand)],
        macro_regime=1,
        active_session="RTH",
        generated_at_utc=replay_ts,
    )
    baseline_row = (baseline_doc["top_candidates"] + baseline_doc["disarmed_candidates"])[0]
    baseline_score = baseline_row["grand_rank_score"]
    assert baseline_row["playback_scarcity"]["playback_events_n"] == 0

    late_profile = {
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "playback_event_count": 960,
        "early_extreme_volume_win_1r": 0.92,
        "climax_reverse_win_1r": 0.91,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "prewall_cutoff_iso": "2026-10-15",
        "max_observed_bar_close_utc": "2026-10-15T15:01:00+00:00",
    }
    enriched_late = {
        **base_cand,
        "mtf_summary": {
            **base_cand["mtf_summary"],
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        },
        "historical_context": dict(late_profile),
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
    }
    late_doc = scanner.build_grand_market_ranking(
        [enriched_late],
        macro_regime=1,
        active_session="RTH",
        generated_at_utc=replay_ts,
    )
    late_row = (late_doc["top_candidates"] + late_doc["disarmed_candidates"])[0]
    assert late_row["playback_scarcity"]["playback_events_n"] == 0
    assert late_row["grand_rank_score"] == pytest.approx(baseline_score)

    # Also verify a safety disarm (NEGATIVE_PREWALL_EDGE) is still preserved on cutoff rejection.
    neg_late = {
        **base_cand,
        "mtf_summary": {
            **base_cand["mtf_summary"],
            "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        },
        "historical_context": {**late_profile, "historical_edge_tier": "NEGATIVE_PREWALL_EDGE"},
    }
    neg_doc = scanner.build_grand_market_ranking(
        [neg_late],
        macro_regime=1,
        active_session="RTH",
        generated_at_utc=replay_ts,
    )
    neg_row = (neg_doc["top_candidates"] + neg_doc["disarmed_candidates"])[0]
    assert "NEGATIVE_PREWALL_EDGE" in neg_row["disarm_reasons"]


def test_r5_p2_2_loader_preserves_manifest_close_provenance_and_rejects_late_symbol(
    tmp_path: Path,
) -> None:
    """[R5 P2-2] Loader->ranker preserves 960 valid events via 14:31 close and rejects late."""
    replay_ts = "2026-10-01T14:35:00+00:00"
    (tmp_path / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": "tier0.persymbol-mtf-playback-quality.v1",
                "prewall_cutoff_iso": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "strict_causal_pit": True,
                "zero_postwall_data": True,
                "max_observed_bar_close_utc": "2026-10-01T14:31:00+00:00",
                "per_symbol_profiles": {
                    "CBRS": {
                        "early_extreme_volume_events": 595,
                        "climax_reverse_events": 365,
                        "early_extreme_volume_win_1r": 0.72,
                        "climax_reverse_win_1r": 0.68,
                        "mtf_intervals_available": 5,
                    },
                    "LATE": {
                        "early_extreme_volume_events": 500,
                        "climax_reverse_events": 460,
                        "early_extreme_volume_win_1r": 0.90,
                        "climax_reverse_win_1r": 0.90,
                        "mtf_intervals_available": 5,
                        "max_bar_close_utc": "2026-10-01T15:01:00+00:00",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. Loader called WITH as_of_utc=14:35 preserves CBRS (with manifest close) and drops LATE.
    loaded_with_asof = scanner._load_persymbol_mtf_playback_lookup(tmp_path, as_of_utc=replay_ts)
    assert "CBRS" in loaded_with_asof
    assert loaded_with_asof["CBRS"]["max_observed_bar_close_utc"] == "2026-10-01T14:31:00+00:00"
    assert "LATE" not in loaded_with_asof

    cands = [
        {
            "symbol": "CBRS",
            "last_price": 117.0,
            "daily_change_pct": 4.2,
            "tod_rvol": 5.0,
            "dollar_vol": 200_000_000.0,
            "spread_bps": 4.0,
            "side": "BUY",
            "extreme_mover_eligible": True,
        },
        {
            "symbol": "LATE",
            "last_price": 117.0,
            "daily_change_pct": 4.2,
            "tod_rvol": 5.0,
            "dollar_vol": 200_000_000.0,
            "spread_bps": 4.0,
            "side": "BUY",
            "extreme_mover_eligible": True,
        },
    ]
    ranked = scanner.build_grand_market_ranking(
        cands,
        playback_by_symbol=loaded_with_asof,
        macro_regime=1,
        active_session="RTH",
        generated_at_utc=replay_ts,
    )
    by_sym = {r["symbol"]: r for r in ranked["top_candidates"] + ranked["disarmed_candidates"]}
    assert by_sym["CBRS"]["playback_scarcity"]["playback_events_n"] == 960
    assert by_sym["LATE"]["playback_scarcity"]["playback_events_n"] == 0

    # 2. Even if loader is called without as_of_utc, ranker preserves CBRS (960) and rejects LATE.
    loaded_no_asof = scanner._load_persymbol_mtf_playback_lookup(tmp_path)
    assert "CBRS" in loaded_no_asof and "LATE" in loaded_no_asof
    ranked2 = scanner.build_grand_market_ranking(
        cands,
        playback_by_symbol=loaded_no_asof,
        macro_regime=1,
        active_session="RTH",
        generated_at_utc=replay_ts,
    )
    by_sym2 = {r["symbol"]: r for r in ranked2["top_candidates"] + ranked2["disarmed_candidates"]}
    assert by_sym2["CBRS"]["playback_scarcity"]["playback_events_n"] == 960
    assert by_sym2["LATE"]["playback_scarcity"]["playback_events_n"] == 0


def test_r5_p2_3_corrupt_global_rule_beats_lane_quarantine(tmp_path: Path) -> None:
    """[R5 P2-3] Corrupt neutral-zero rule + lane quarantine returns POLICY_CORRUPT_FAIL_CLOSED."""
    from tier0_sota.live import compounding_feedback as cf

    corrupt_policy = {
        "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
        "symbol_rules": {
            "NVDA": {
                "status": "NEUTRAL",
                "notional_multiplier": 0.0,
                "lane_overrides": {"ALPACA_PA1": "QUARANTINED"},
            },
            "AMD": {
                "status": "QUARANTINED",
                "notional_multiplier": -0.25,
                "lane_overrides": {"ALPACA_PA1": "QUARANTINED"},
            },
            "MSFT": {
                "status": "NEUTRAL",
                "notional_multiplier": 1.0,
                "lane_overrides": {"ALPACA_PA1": "QUARANTINED"},
            },
        },
    }
    (tmp_path / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).write_text(
        json.dumps(corrupt_policy), encoding="utf-8"
    )

    nvda_gate = cf.evaluate_symbol_feedback_gate(tmp_path, "NVDA", lane_account="ALPACA_PA1")
    assert nvda_gate["allowed"] is False
    assert nvda_gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"

    amd_gate = cf.evaluate_symbol_feedback_gate(tmp_path, "AMD", lane_account="ALPACA_PA1")
    assert amd_gate["allowed"] is False
    assert amd_gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"

    # Valid global rule + lane quarantine still returns QUARANTINED.
    msft_gate = cf.evaluate_symbol_feedback_gate(tmp_path, "MSFT", lane_account="ALPACA_PA1")
    assert msft_gate["allowed"] is False
    assert msft_gate["status"] == "QUARANTINED"
    assert msft_gate["disarm_reason"] == "FEEDBACK_LANE_QUARANTINED:ALPACA_PA1:MSFT"


def test_r5_p2_4_simulator_fails_closed_on_corrupt_persisted_policy_and_allows_absent(
    tmp_path: Path,
) -> None:
    """[R5 P2-4] Persisted symbol_rules:null -> BOTH gate & simulator fail closed ($0 admitted)."""
    from tier0_sota.live import compounding_feedback as cf

    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    now_dt = datetime(2026, 11, 25, 16, 0, tzinfo=UTC)
    (manifests_dir / "paper_farm_live_performance_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.paper-farm-live-performance.v1",
                "as_of_utc": now_dt.isoformat(),
                "generated_at_utc": now_dt.isoformat(),
                "per_lane": {
                    "ALPACA_PA1": {
                        "per_symbol_roundtrip_pnl": {
                            "NVDA": {
                                "roundtrips": 3,
                                "win_count": 3,
                                "loss_count": 0,
                                "win_rate": 1.0,
                                "profit_factor": 5.0,
                                "realized_pnl_usd": 300.0,
                                "gross_win_usd": 300.0,
                                "gross_loss_usd": 0.0,
                            }
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. Genuinely absent policy file -> simulator builds policy and admits $300 of $300.
    sim_absent = cf.simulate_paper_counterfactual_policy(manifests_dir, now_utc=now_dt)
    assert sim_absent["paper"]["baseline_pnl_usd"] == pytest.approx(300.0)
    assert sim_absent["paper"]["filtered_pnl_usd"] == pytest.approx(300.0)
    assert sim_absent["paper"]["blocked_lane_pairs_count"] == 0

    # 2. Corrupt persisted policy (symbol_rules: null) -> BOTH gate and simulator fail closed!
    policy_path = manifests_dir / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
    policy_path.write_text(
        json.dumps(
            {
                "schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA,
                "symbol_rules": None,
            }
        ),
        encoding="utf-8",
    )
    gate = cf.evaluate_symbol_feedback_gate(manifests_dir, "NVDA", lane_account="ALPACA_PA1")
    assert gate["allowed"] is False
    assert gate["status"] == "POLICY_CORRUPT_FAIL_CLOSED"

    sim_corrupt = cf.simulate_paper_counterfactual_policy(manifests_dir, now_utc=now_dt)
    assert sim_corrupt["paper"]["baseline_pnl_usd"] == pytest.approx(300.0)
    assert sim_corrupt["paper"]["filtered_pnl_usd"] == pytest.approx(0.0)
    assert sim_corrupt["paper"]["filtered_roundtrips"] == 0
    assert sim_corrupt["paper"]["blocked_lane_pairs_count"] == 1

    # 3. Malformed JSON on disk also fails closed identically.
    policy_path.write_text("{corrupt-json", encoding="utf-8")
    sim_malformed = cf.simulate_paper_counterfactual_policy(manifests_dir, now_utc=now_dt)
    assert sim_malformed["paper"]["filtered_pnl_usd"] == pytest.approx(0.0)
    assert sim_malformed["paper"]["blocked_lane_pairs_count"] == 1


def test_r5_p2_5_cold_heartbeat_honors_explicit_delta_over_prior_sqlite_history(
    tmp_path: Path,
) -> None:
    """[R5 P2-5] Cold start (8 old + 1 new SQLite, empty map, delta=1) publishes 1, then +1 -> 2."""
    import optuna

    mod = _load_nonstop_loop_module()

    # Stage 2 cold start
    s2_dir = tmp_path / "s2_cold"
    s2_dir.mkdir()
    s2_db = s2_dir / "s2.sqlite3"
    s2_study = optuna.create_study(study_name="cold_s2", storage=f"sqlite:///{s2_db}")
    for i in range(9):  # 8 earlier + 1 new
        s2_study.tell(s2_study.ask(), float(i))
    (s2_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "cold_s2",
                    "storage_path": str(s2_db),
                    "trials_total": 9,
                    "complete_trials_this_run": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    t_s2_cold = mod._compute_compounding_totals(
        manifest_dir=s2_dir,
        prev_status=None,
        stage_1={"status": "skipped"},
        stage_2={"status": "ok", "trials_completed": 1},
        stage_3={"manifests": {}},
        pre_run_seen_by_study={},
    )
    assert t_s2_cold["optuna_trials_total"] == 1  # NOT 9!

    # Subsequent +1 completion advances cleanly 1 -> 2.
    s2_study.tell(s2_study.ask(), 99.0)
    t_s2_next = mod._compute_compounding_totals(
        manifest_dir=s2_dir,
        prev_status={"compounding_totals": t_s2_cold},
        stage_1={"status": "skipped"},
        stage_2={"status": "ok", "trials_completed": 1},
        stage_3={"manifests": {}},
        pre_run_seen_by_study={},
    )
    assert t_s2_next["optuna_trials_total"] == 2

    # Stage 1 cold start
    s1_dir = tmp_path / "s1_cold"
    s1_dir.mkdir()
    s1_db = s1_dir / "s1.sqlite3"
    s1_study = optuna.create_study(study_name="cold_s1", storage=f"sqlite:///{s1_db}")
    for i in range(9):  # 8 earlier + 1 new
        s1_study.tell(s1_study.ask(), float(i))
    (s1_dir / mod.HISTORICAL_CALIBRATION_FILENAME).write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "cold_s1",
                    "storage_path": str(s1_db),
                    "n_trials": 9,
                    "complete_trials_this_run": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    t_s1_cold = mod._compute_compounding_totals(
        manifest_dir=s1_dir,
        prev_status=None,
        stage_1={"status": "ok", "trials_completed": 1},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
        pre_run_seen_by_study={},
    )
    assert t_s1_cold["optuna_trials_total"] == 1  # NOT 9!

    s1_study.tell(s1_study.ask(), 99.0)
    t_s1_next = mod._compute_compounding_totals(
        manifest_dir=s1_dir,
        prev_status={"compounding_totals": t_s1_cold},
        stage_1={"status": "ok", "trials_completed": 1},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
        pre_run_seen_by_study={},
    )
    assert t_s1_next["optuna_trials_total"] == 2


def test_r5_p2_6_stage1_never_subtracts_across_different_studies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R5 P2-6] Switching Stage-1 study A (2 COMPLETE) -> study B (9 COMPLETE, +1) never adds 7."""
    import optuna

    mod = _load_nonstop_loop_module()

    # 1. Manifest-only study switch without explicit current-run delta: MUST return 0 (never 7!).
    m_dir = tmp_path / "study_switch_manifest"
    m_dir.mkdir()
    hist_path = m_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    hist_path.write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "study_A",
                    "storage_url": "postgresql://host:5432/optuna",
                    "complete_trials": 2,
                }
            }
        ),
        encoding="utf-8",
    )

    def _swap_to_study_b(*_a: Any, **_kw: Any) -> dict[str, Any]:
        hist_path.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "study_B",
                        "storage_url": "postgresql://host:5432/optuna",
                        "complete_trials": 9,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _swap_to_study_b)
    s1_res = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        trials=1,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_res["trials_completed"] == 0
    totals = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={"compounding_totals": {"optuna_trials_total": 10}},
        stage_1=s1_res,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert totals["optuna_trials_total"] == 10  # NEVER jumps 10 -> 17!

    # 2. SQLite-backed switch where study_B had 8 earlier COMPLETE rows and gained 1 new -> +1!
    sq_dir = tmp_path / "study_switch_sqlite"
    sq_dir.mkdir()
    db_path = sq_dir / "optuna.sqlite3"
    s_a = optuna.create_study(study_name="study_A", storage=f"sqlite:///{db_path}")
    for i in range(2):
        s_a.tell(s_a.ask(), float(i))
    s_b = optuna.create_study(study_name="study_B", storage=f"sqlite:///{db_path}")
    for i in range(8):
        s_b.tell(s_b.ask(), float(i))
    sq_hist = sq_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    sq_hist.write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "study_A",
                    "storage_path": str(db_path),
                    "complete_trials": 2,
                }
            }
        ),
        encoding="utf-8",
    )

    def _swap_sqlite_b(*_a: Any, **_kw: Any) -> dict[str, Any]:
        s_b.tell(s_b.ask(), 99.0)  # 8 -> 9 (+1 genuinely new completion in study_B)
        sq_hist.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "study_B",
                        "storage_path": str(db_path),
                        "complete_trials": 9,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _swap_sqlite_b)
    s1_sq = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=sq_dir,
        trials=1,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_sq["trials_completed"] == 1
    totals_sq = mod._compute_compounding_totals(
        manifest_dir=sq_dir,
        prev_status={"compounding_totals": {"optuna_trials_total": 10}},
        stage_1=s1_sq,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert totals_sq["optuna_trials_total"] == 11  # 10 + 1, NEVER 17!


def test_r5_p2_7_native_stage1_sqlite_completions_credited_and_unverified_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R5 P2-7] 4-trial native Stage-1 SQLite credits +4 (10->14); failed/unknown -> 0."""
    import optuna

    mod = _load_nonstop_loop_module()

    # 1. Native Stage-1 calibration committing 4 COMPLETE rows to scratch SQLite (even with the
    #    minimal native research.py manifest shape {n_trials, storage: "rdb", study_name}).
    m_dir = tmp_path / "native_s1"
    m_dir.mkdir()
    scratch_db = tmp_path / "scratch_optuna.db"
    storage_url = f"sqlite:///{scratch_db.as_posix()}"
    hist_path = m_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    native_study_name = "tier0-early-mover-weights-native-4"

    def _fake_native_stage1(*_a: Any, **_kw: Any) -> dict[str, Any]:
        st = optuna.create_study(study_name=native_study_name, storage=storage_url)
        for idx in range(4):
            st.tell(st.ask(), float(idx) * 0.1)
        hist_path.write_text(
            json.dumps(
                {
                    "optuna": {
                        "n_trials": 4,
                        "storage": "rdb",
                        "study_name": native_study_name,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _fake_native_stage1)
    s1_res = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        trials=4,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
        extra_env={"TIER0_OPTUNA_STORAGE": storage_url},
    )
    assert s1_res["trials_completed"] == 4
    totals = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={"compounding_totals": {"optuna_trials_total": 10}},
        stage_1=s1_res,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert totals["optuna_trials_total"] == 14

    # 2. Failed-only 4-trial SQLite run MUST credit 0 (14 -> 14).
    fail_study_name = "tier0-early-mover-weights-fail-only"

    def _fake_failed_trials(*_a: Any, **_kw: Any) -> dict[str, Any]:
        st = optuna.create_study(study_name=fail_study_name, storage=storage_url)
        for _ in range(4):
            tr = st.ask()
            st.tell(tr, state=optuna.trial.TrialState.FAIL)
        hist_path.write_text(
            json.dumps(
                {
                    "optuna": {
                        "n_trials": 4,
                        "storage": "rdb",
                        "study_name": fail_study_name,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _fake_failed_trials)
    s1_fail = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        trials=4,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
        extra_env={"TIER0_OPTUNA_STORAGE": storage_url},
    )
    assert s1_fail["trials_completed"] == 0
    totals_after_fail = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={"compounding_totals": totals},
        stage_1=s1_fail,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert totals_after_fail["optuna_trials_total"] == 14

    # 3. Unknown/unconfigured store with only n_trials MUST still fail closed (credit 0).
    unk_dir = tmp_path / "unknown_store"
    unk_dir.mkdir()
    unk_hist = unk_dir / mod.HISTORICAL_CALIBRATION_FILENAME

    def _fake_unknown_store(*_a: Any, **_kw: Any) -> dict[str, Any]:
        unk_hist.write_text(
            json.dumps(
                {
                    "optuna": {
                        "n_trials": 4,
                        "storage": "rdb",
                        "study_name": "unverified_remote_study",
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _fake_unknown_store)
    s1_unk = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=unk_dir,
        trials=4,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_unk["trials_completed"] == 0


def test_r5_p2_8_legacy_ledger_fallback_requires_bound_path_and_preserves_monotonic_k(
    tmp_path: Path,
) -> None:
    """[R5 P2-8] Legacy top-level K=300 without path keeps K=None; bound path stays monotone."""
    mod = _load_nonstop_loop_module()

    # 1. Unbound legacy top-level observation (no trial_ledger, no ledger_path) -> K stays None!
    unbound_dir = tmp_path / "legacy_unbound"
    unbound_dir.mkdir()
    (unbound_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T10:00:00+00:00",
                "cumulative_trials_total": 300,
                "n_trials_cumulative": 300,
            }
        ),
        encoding="utf-8",
    )
    t_unbound = mod._compute_compounding_totals(
        manifest_dir=unbound_dir,
        prev_status=None,
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_unbound["prewall_ledger_cumulative_k"] is None
    assert t_unbound["prewall_ledger_path"] is None

    # 2. Bound ledger_path observations remain monotone: 72 -> 65 -> 72 -> 74.
    bound_dir = tmp_path / "bound_monotone"
    bound_dir.mkdir()
    refl_p = bound_dir / "compounding_self_reflection_manifest.json"
    prev: dict[str, Any] | None = None
    expected_seq = [(72, 72), (65, 72), (72, 72), (74, 74)]
    for idx, (reported_k, expected_k) in enumerate(expected_seq):
        refl_p.write_text(
            json.dumps(
                {
                    "generated_at_utc": f"2026-12-01T1{idx}:00:00+00:00",
                    "trial_ledger": {
                        "ledger_path": "/z/prewall_trial_ledger.jsonl",
                        "cumulative_trials_total": reported_k,
                        "ledger_appended": True,
                    },
                }
            ),
            encoding="utf-8",
        )
        prev = mod._compute_compounding_totals(
            manifest_dir=bound_dir,
            prev_status={"compounding_totals": prev} if prev is not None else None,
            stage_1={"status": "skipped"},
            stage_2={"status": "skipped"},
            stage_3={"manifests": {}},
        )
        assert prev["prewall_ledger_cumulative_k"] == expected_k
        assert prev["prewall_ledger_path"] == "/z/prewall_trial_ledger.jsonl"


# ==============================================================================
# Round 6 Codex Sign-Off Regression Tests (3 Scanner P1s + 5 Compounding Loop P2s)
# ==============================================================================


def test_r6_p1_1_negative_prewall_edge_disarm_overrides_positive_playback_profile(
    tmp_path: Path,
) -> None:
    """[R6 P1-1] NEGATIVE_PREWALL_EDGE stays DISARMED_FALSE_ALARM over positive playback."""
    replay_ts = "2026-10-01T14:35:00+00:00"
    valid_positive_profile = {
        "symbol": "CBRS",
        "intervals_available_count": 5,
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "early_extreme_volume_win_1r": 0.62,
        "climax_reverse_win_1r": 0.55,
        "ignition_stop_survival_rate": 0.68,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "prewall_cutoff_iso": "2026-10-01",
        "max_bar_close_utc": "2026-10-01T14:31:00+00:00",
        "generated_at_utc": "2026-10-01T14:32:00+00:00",
    }
    (tmp_path / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
                "prewall_cutoff_iso": "2026-10-01",
                "fit_cutoff_iso": "2026-10-01",
                "strict_causal_pit": True,
                "zero_postwall_data": True,
                "max_observed_bar_close_utc": "2026-10-01T14:31:00+00:00",
                "generated_at_utc": "2026-10-01T14:32:00+00:00",
                "per_symbol_profiles": {"CBRS": valid_positive_profile},
            }
        ),
        encoding="utf-8",
    )

    # Test explicit NEGATIVE_PREWALL_EDGE placed on candidate, historical_context, and mtf_summary.
    variants = [
        {"historical_edge_tier": "NEGATIVE_PREWALL_EDGE"},
        {"historical_context": {"historical_edge_tier": "NEGATIVE_PREWALL_EDGE"}},
        {
            "mtf_summary": {
                "mtf_alignment_score": 20.0,
                "intervals_aligned_long": 1,
                "intervals_aligned_short": 4,
                "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
            }
        },
    ]
    for extra in variants:
        cand = {
            "symbol": "CBRS",
            "last_price": 117.0,
            "daily_change_pct": -3.0,
            "tod_rvol": 5.0,
            "dollar_vol": 200_000_000.0,
            "spread_bps": 4.0,
            "side": "SELL",
            "session": "RTH",
            "extreme_mover_eligible": True,
            "mtf_summary": {
                "mtf_alignment_score": 20.0,
                "intervals_aligned_long": 1,
                "intervals_aligned_short": 4,
            },
            **extra,
        }
        ranked = scanner.build_grand_market_ranking(
            [cand],
            playback_by_symbol={"CBRS": valid_positive_profile},
            macro_regime=-1,
            active_session="RTH",
            generated_at_utc=replay_ts,
            top_n=5,
        )
        assert ranked["top_candidates"] == [], extra
        assert len(ranked["disarmed_candidates"]) == 1
        entry = ranked["disarmed_candidates"][0]
        assert entry["confidence_tier"] == "DISARMED_FALSE_ALARM"
        assert "NEGATIVE_PREWALL_EDGE" in entry["disarm_reasons"]
        assert entry["grand_rank_score"] <= 49.0

        # Preset bundle must also preserve NEGATIVE_PREWALL_EDGE over the valid positive profile.
        bundle = scanner.build_live_lane_preset_bundle(
            {
                "generated_at_utc": replay_ts,
                "session": "RTH",
                "macro_regime": {"regime": -1},
                "entries": [cand],
            },
            playback_manifest_dir=tmp_path,
        )
        b_row = bundle["top_potential_symbols"][0]
        assert b_row["mtf_summary"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"


def test_r6_p1_2_preset_bundle_discards_copied_playback_enrichment_on_cutoff_rejection(
    tmp_path: Path,
) -> None:
    """[R6 P1-2] Rebuilding preset at 14:35 discards 15:01 copied count/confidence/leverage."""
    replay_1435 = "2026-10-01T14:35:00+00:00"
    post_1505 = "2026-10-01T15:05:00+00:00"
    pb_manifest = {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": "2026-10-01T15:01:00+00:00",
        "generated_at_utc": "2026-10-01T15:01:00+00:00",
        "per_symbol_profiles": {
            "CBRS": {
                "symbol": "CBRS",
                "intervals_available_count": 5,
                "early_extreme_volume_events": 595,
                "climax_reverse_events": 365,
                "early_extreme_volume_win_1r": 0.62,
                "climax_reverse_win_1r": 0.55,
                "ignition_stop_survival_rate": 0.70,
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "max_bar_close_utc": "2026-10-01T15:01:00+00:00",
            }
        },
    }
    (tmp_path / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(pb_manifest), encoding="utf-8"
    )

    base_cand = {
        "symbol": "CBRS",
        "last_price": 117.0,
        "daily_change_pct": -3.0,
        "session_move_pct": -3.0,
        "tod_rvol": 5.0,
        "rvol_normalized": 5.0,
        "dollar_vol": 200_000_000.0,
        "spread_bps": 4.0,
        "side": "SELL",
        "session": "RTH",
        "extreme_mover_eligible": True,
        "mtf_summary": {
            "mtf_alignment_score": 20.0,
            "mtf_sync_state": "STRONG_SHORT",
            "intervals_aligned_long": 1,
            "intervals_aligned_short": 4,
            "intervals_available_count": 5,
        },
    }

    # Clean zero-history reference at 14:35.
    clean_bundle = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": replay_1435,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [dict(base_cand)],
        },
        playback_manifest_dir=tmp_path,
    )
    clean_row = clean_bundle["top_potential_symbols"][0]
    assert clean_row["playback_event_count"] == 0
    assert clean_row["scarcity_penalized"] is True
    assert clean_row["auto_leverage_max_multiplier"] == pytest.approx(1.0)

    # Build preset at 15:05 where the 15:01 profile IS causally available -> 960 events, 2.0x lev.
    enriched_bundle = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": post_1505,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [dict(base_cand)],
        },
        playback_manifest_dir=tmp_path,
    )
    enriched_row = enriched_bundle["top_potential_symbols"][0]
    assert enriched_row["playback_event_count"] == 960
    assert enriched_row["opportunity_confidence"] > clean_row["opportunity_confidence"]
    assert enriched_row["auto_leverage_max_multiplier"] > 1.0
    assert enriched_row["scarcity_penalized"] is False

    # Copy ALL enrichment fields from the 15:05 preset into the candidate and rebuild at 14:35!
    copied_cand = dict(base_cand)
    for k in (
        "symbol_quality_score",
        "playback_event_count",
        "intervals_available_session",
        "scarcity_penalized",
        "opportunity_confidence",
        "early_extreme_volume_confirmed",
        "recommended_auto_leverage_tier",
        "auto_leverage_max_multiplier",
        "mtf_summary",
        "historical_context",
    ):
        copied_cand[k] = enriched_row[k]

    for pb_dir in (tmp_path, tmp_path / "empty_dir"):
        rebuilt = scanner.build_live_lane_preset_bundle(
            {
                "generated_at_utc": replay_1435,
                "session": "RTH",
                "macro_regime": {"regime": -1},
                "entries": [dict(copied_cand)],
            },
            playback_manifest_dir=pb_dir,
        )
        r_row = rebuilt["top_potential_symbols"][0]
        assert r_row["mtf_summary"]["historical_edge_tier"] == "UNMAPPED"
        assert r_row["playback_event_count"] == 0
        assert r_row["opportunity_confidence"] == pytest.approx(clean_row["opportunity_confidence"])
        assert r_row["auto_leverage_max_multiplier"] == pytest.approx(1.0)
        assert r_row["scarcity_penalized"] is True
        assert (
            r_row["recommended_auto_leverage_tier"] == clean_row["recommended_auto_leverage_tier"]
        )


def test_r6_p1_3_deferred_playback_loader_preserves_manifest_publication_time(
    tmp_path: Path,
) -> None:
    """[R6 P1-3] Manifest closing 14:31 / generated 15:01 is rejected at 14:35 on deferred load."""
    replay_1435 = "2026-10-01T14:35:00+00:00"
    pb_manifest = {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": "2026-10-01T14:31:00+00:00",
        "generated_at_utc": "2026-10-01T15:01:00+00:00",
        "per_symbol_profiles": {
            "CBRS": {
                "symbol": "CBRS",
                "intervals_available_count": 5,
                "early_extreme_volume_events": 595,
                "climax_reverse_events": 365,
                "early_extreme_volume_win_1r": 0.62,
                "climax_reverse_win_1r": 0.55,
                "ignition_stop_survival_rate": 0.70,
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
            }
        },
    }
    (tmp_path / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(pb_manifest), encoding="utf-8"
    )

    timed_lookup = scanner._load_persymbol_mtf_playback_lookup(tmp_path, as_of_utc=replay_1435)
    assert timed_lookup == {}

    deferred_lookup = scanner._load_persymbol_mtf_playback_lookup(tmp_path)
    assert "CBRS" in deferred_lookup
    assert deferred_lookup["CBRS"]["manifest_generated_at_utc"] == "2026-10-01T15:01:00+00:00"
    assert deferred_lookup["CBRS"]["generated_at_utc"] == "2026-10-01T15:01:00+00:00"
    assert (
        deferred_lookup["CBRS"]["manifest_max_observed_bar_close_utc"]
        == "2026-10-01T14:31:00+00:00"
    )

    cand = {
        "symbol": "CBRS",
        "last_price": 117.0,
        "daily_change_pct": -3.0,
        "tod_rvol": 5.0,
        "dollar_vol": 200_000_000.0,
        "spread_bps": 4.0,
        "side": "SELL",
    }
    ranked_timed = scanner.build_grand_market_ranking(
        [dict(cand)],
        playback_by_symbol=timed_lookup,
        macro_regime=0,
        active_session="RTH",
        generated_at_utc=replay_1435,
        top_n=5,
    )
    ranked_deferred = scanner.build_grand_market_ranking(
        [dict(cand)],
        playback_by_symbol=deferred_lookup,
        macro_regime=0,
        active_session="RTH",
        generated_at_utc=replay_1435,
        top_n=5,
    )
    entry_timed = (ranked_timed["top_candidates"] + ranked_timed["disarmed_candidates"])[0]
    entry_deferred = (ranked_deferred["top_candidates"] + ranked_deferred["disarmed_candidates"])[0]
    assert entry_deferred["playback_scarcity"]["playback_events_n"] == 0
    assert entry_deferred["grand_rank_score"] == pytest.approx(entry_timed["grand_rank_score"])

    # After 15:01 UTC publication time, the deferred profile IS causally available.
    ranked_after = scanner.build_grand_market_ranking(
        [dict(cand)],
        playback_by_symbol=deferred_lookup,
        macro_regime=0,
        active_session="RTH",
        generated_at_utc="2026-10-01T15:05:00+00:00",
        top_n=5,
    )
    entry_after = (ranked_after["top_candidates"] + ranked_after["disarmed_candidates"])[0]
    assert entry_after["playback_scarcity"]["playback_events_n"] == 960


def test_r6_p2_4_stage1_requires_concrete_storage_locator_and_study_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R6 P2-4] Generic storage='rdb' without concrete locator/study never subtracts counts."""
    mod = _load_nonstop_loop_module()

    cases: list[tuple[str, dict[str, Any], dict[str, Any], int]] = [
        (
            "rdb_no_locator_no_study",
            {"storage": "rdb", "complete_trials": 2},
            {"storage": "rdb", "complete_trials": 9},
            0,
        ),
        (
            "rdb_no_locator_same_study",
            {"storage": "rdb", "study_name": "same_study", "complete_trials": 2},
            {"storage": "rdb", "study_name": "same_study", "complete_trials": 9},
            0,
        ),
        (
            "concrete_url_missing_study",
            {"storage_url": "postgresql://host:5432/optuna", "complete_trials": 2},
            {"storage_url": "postgresql://host:5432/optuna", "complete_trials": 9},
            0,
        ),
        (
            "rdb_no_locator_explicit_delta_accepted",
            {"storage": "rdb", "complete_trials": 2},
            {"storage": "rdb", "complete_trials": 9, "complete_trials_this_run": 1},
            1,
        ),
        (
            "concrete_url_and_same_study_subtracts",
            {
                "storage_url": "postgresql://host:5432/optuna",
                "study_name": "same_study",
                "complete_trials": 2,
            },
            {
                "storage_url": "postgresql://host:5432/optuna",
                "study_name": "same_study",
                "complete_trials": 9,
            },
            7,
        ),
    ]

    for label, pre_opt, post_opt, expected_delta in cases:
        cdir = tmp_path / label
        cdir.mkdir()
        hist_p = cdir / mod.HISTORICAL_CALIBRATION_FILENAME
        hist_p.write_text(json.dumps({"optuna": pre_opt}), encoding="utf-8")

        def _write_post(
            *_a: Any, _p: Path = hist_p, _opt: dict[str, Any] = post_opt, **_kw: Any
        ) -> dict[str, Any]:
            _p.write_text(json.dumps({"optuna": _opt}), encoding="utf-8")
            return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

        monkeypatch.setattr(mod, "_run_stage_subprocess", _write_post)
        s1_res = mod._run_stage_1_calibration(
            repo_root=tmp_path,
            manifest_dir=cdir,
            trials=1,
            skip_calibration=False,
            dry_run=False,
            timeout_secs=30,
        )
        assert s1_res["trials_completed"] == expected_delta, label
        totals = mod._compute_compounding_totals(
            manifest_dir=cdir,
            prev_status={"compounding_totals": {"optuna_trials_total": 10}},
            stage_1=s1_res,
            stage_2={"status": "skipped"},
            stage_3={"manifests": {}},
        )
        assert totals["optuna_trials_total"] == 10 + expected_delta, label


def test_r6_p2_5_unreadable_pre_run_sqlite_not_treated_as_empty_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R6 P2-5] Unreadable pre-run SQLite (8 COMPLETE) restored + 1 new never jumps 10 -> 19."""
    import os

    import optuna

    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("chmod 000 does not restrict root")

    mod = _load_nonstop_loop_module()
    m_dir = tmp_path / "unreadable_sqlite"
    m_dir.mkdir()
    db_path = m_dir / "scratch.sqlite3"
    study = optuna.create_study(study_name="s_perm", storage=f"sqlite:///{db_path}")
    for i in range(8):
        study.tell(study.ask(), float(i))

    hist_p = m_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    hist_p.write_text(
        json.dumps({"optuna": {"study_name": "s_perm", "storage_path": str(db_path)}}),
        encoding="utf-8",
    )

    def _restore_and_add_one(*_a: Any, **_kw: Any) -> dict[str, Any]:
        os.chmod(db_path, 0o644)
        st = optuna.load_study(study_name="s_perm", storage=f"sqlite:///{db_path}")
        st.tell(st.ask(), 99.0)  # 8 -> 9
        hist_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "s_perm",
                        "storage_path": str(db_path),
                        "n_trials": 9,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _restore_and_add_one)
    os.chmod(db_path, 0o000)
    try:
        s1_res = mod._run_stage_1_calibration(
            repo_root=tmp_path,
            manifest_dir=m_dir,
            trials=1,
            skip_calibration=False,
            dry_run=False,
            timeout_secs=30,
        )
    finally:
        os.chmod(db_path, 0o644)

    assert s1_res["trials_completed"] is None
    assert "pre_run_complete_trials_by_study" not in s1_res
    assert s1_res["sqlite_baseline_verified"] is False

    # Warm heartbeat MUST NOT jump 10 -> 19 (initializes 9 IDs as watermark with +0 credit).
    t_warm = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={"compounding_totals": {"optuna_trials_total": 10}},
        stage_1=s1_res,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_warm["optuna_trials_total"] == 10
    skey = f"{db_path.resolve()}::s_perm"
    assert len(t_warm["optuna_seen_complete_trials_by_study"][skey]) == 9

    # Cold heartbeat MUST also publish 0 (never 9).
    t_cold = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status=None,
        stage_1=s1_res,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_cold["optuna_trials_total"] == 0
    assert len(t_cold["optuna_seen_complete_trials_by_study"][skey]) == 9


def test_r6_p2_6_explicit_delta_caps_sqlite_credit_with_nonempty_baseline_stage1_and_stage2(
    tmp_path: Path,
) -> None:
    """[R6 P2-6] Verified baseline + 3 new DB rows with explicit delta=1 credits +1, not +3."""
    import optuna

    mod = _load_nonstop_loop_module()

    # --- Stage 1 ---
    s1_dir = tmp_path / "s1_cap"
    s1_dir.mkdir()
    s1_db = s1_dir / "s1.sqlite3"
    st1 = optuna.create_study(study_name="s1_study", storage=f"sqlite:///{s1_db}")
    for i in range(5):
        st1.tell(st1.ask(), float(i))
    pre_s1 = mod._snapshot_optuna_complete_baselines(s1_dir)
    # 2 other completions + 1 current-run completion -> 3 new DB rows, explicit delta = 1.
    for i in range(3):
        st1.tell(st1.ask(), 50.0 + float(i))
    (s1_dir / mod.HISTORICAL_CALIBRATION_FILENAME).write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "s1_study",
                    "storage_path": str(s1_db),
                    "complete_trials_this_run": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    t_s1 = mod._compute_compounding_totals(
        manifest_dir=s1_dir,
        prev_status={
            "compounding_totals": {
                "optuna_trials_total": 10,
                "optuna_seen_complete_trials_by_study": {k: sorted(v) for k, v in pre_s1.items()},
            }
        },
        stage_1={"status": "ok", "trials_completed": 1},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_s1,
    )
    assert t_s1["optuna_trials_total"] == 11  # 10 + 1, NEVER 13!
    s1_key = f"{s1_db.resolve()}::s1_study"
    assert len(t_s1["optuna_seen_complete_trials_by_study"][s1_key]) == 8

    # Next quiet cycle (no new DB rows) stays 11 because all 8 IDs were watermarked.
    t_s1_next = mod._compute_compounding_totals(
        manifest_dir=s1_dir,
        prev_status={"compounding_totals": t_s1},
        stage_1={"status": "ok"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_s1_next["optuna_trials_total"] == 11

    # --- Stage 2 (including multi-study matched DB) ---
    s2_dir = tmp_path / "s2_cap"
    s2_dir.mkdir()
    s2_db = s2_dir / "s2.sqlite3"
    st2_a = optuna.create_study(study_name="s2_a", storage=f"sqlite:///{s2_db}")
    st2_b = optuna.create_study(study_name="s2_b", storage=f"sqlite:///{s2_db}")
    for i in range(4):
        st2_a.tell(st2_a.ask(), float(i))
        st2_b.tell(st2_b.ask(), float(i))
    pre_s2 = mod._snapshot_optuna_complete_baselines(s2_dir)
    # 2 completions in s2_a + 1 completion in s2_b = 3 new DB rows, explicit delta = 1.
    st2_a.tell(st2_a.ask(), 10.0)
    st2_a.tell(st2_a.ask(), 11.0)
    st2_b.tell(st2_b.ask(), 12.0)
    (s2_dir / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
                    "storage_path": str(s2_db),
                    "complete_trials_this_run": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    t_s2 = mod._compute_compounding_totals(
        manifest_dir=s2_dir,
        prev_status={
            "compounding_totals": {
                "optuna_trials_total": 10,
                "optuna_seen_complete_trials_by_study": {k: sorted(v) for k, v in pre_s2.items()},
            }
        },
        stage_1={"status": "skipped"},
        stage_2={"status": "ok", "trials_completed": 1},
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_s2,
    )
    assert t_s2["optuna_trials_total"] == 11  # Strictly capped across ALL matched study keys!
    assert len(t_s2["optuna_seen_complete_trials_by_study"][f"{s2_db.resolve()}::s2_a"]) == 6
    assert len(t_s2["optuna_seen_complete_trials_by_study"][f"{s2_db.resolve()}::s2_b"]) == 5


def test_r6_p2_7_cold_heartbeat_unverified_external_sqlite_initializes_watermark_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R6 P2-7] Unseen external SQLite DB (8 old + 1 new, no delta) credits 0 on cold start."""
    import optuna

    mod = _load_nonstop_loop_module()
    m_dir = tmp_path / "manifests"
    m_dir.mkdir()
    ext_dir = tmp_path / "external_store"
    ext_dir.mkdir()
    ext_db = ext_dir / "hidden_external.sqlite3"
    ext_study = optuna.create_study(study_name="ext_s1", storage=f"sqlite:///{ext_db}")
    for i in range(8):
        ext_study.tell(ext_study.ask(), float(i))

    hist_p = m_dir / mod.HISTORICAL_CALIBRATION_FILENAME

    def _switch_to_external_db(*_a: Any, **_kw: Any) -> dict[str, Any]:
        ext_study.tell(ext_study.ask(), 88.0)  # 8 -> 9
        hist_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "ext_s1",
                        "storage_path": str(ext_db),
                        "n_trials": 9,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _switch_to_external_db)
    s1_res = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        trials=1,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_res["trials_completed"] is None
    assert s1_res["sqlite_baseline_verified"] is False

    # Cold heartbeat MUST publish 0 (NEVER 9!) and watermark all 9 existing IDs.
    t_cold = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status=None,
        stage_1=s1_res,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_cold["optuna_trials_total"] == 0
    skey = f"{ext_db.resolve()}::ext_s1"
    assert len(t_cold["optuna_seen_complete_trials_by_study"][skey]) == 9

    # Subsequent cycle with +1 genuine completion advances cleanly 0 -> 1.
    def _add_one_more(*_a: Any, **_kw: Any) -> dict[str, Any]:
        ext_study.tell(ext_study.ask(), 99.0)  # 9 -> 10
        hist_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "ext_s1",
                        "storage_path": str(ext_db),
                        "n_trials": 10,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _add_one_more)
    s1_next = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        trials=1,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_next["trials_completed"] == 1
    t_next = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={"compounding_totals": t_cold},
        stage_1=s1_next,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_next["optuna_trials_total"] == 1


def test_r6_p2_8_legacy_unbound_committed_k_never_carried_or_poisons_named_ledger(
    tmp_path: Path,
) -> None:
    """[R6 P2-8] Legacy heartbeat (k=300, path=None) never republishes 300 or poisons 72."""
    mod = _load_nonstop_loop_module()
    m_dir = tmp_path / "ledger_migration"
    m_dir.mkdir()
    refl_p = m_dir / "compounding_self_reflection_manifest.json"

    legacy_prev = {
        "compounding_totals": {
            "prewall_ledger_cumulative_k": 300,
            "prewall_ledger_path": None,
        }
    }

    # 1. With no new committed ledger, legacy unbound 300 / None is dropped (NOT republished!).
    t_empty = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status=legacy_prev,
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_empty["prewall_ledger_cumulative_k"] is None
    assert t_empty["prewall_ledger_path"] is None

    # 2. Direct upgrade from legacy 300/None to a genuine named-ledger commit of 72 -> 72 (not 300).
    refl_p.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T12:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 72,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    t_named = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status=legacy_prev,
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_named["prewall_ledger_cumulative_k"] == 72
    assert t_named["prewall_ledger_path"] == "/z/prewall_trial_ledger.jsonl"

    # 3. Same bound ledger reporting 65 keeps monotone floor 72; mismatched ledger 999 is ignored.
    refl_p.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T13:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "/z/prewall_trial_ledger.jsonl",
                    "cumulative_trials_total": 65,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    t_floor = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={"compounding_totals": t_named},
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_floor["prewall_ledger_cumulative_k"] == 72
    assert t_floor["prewall_ledger_path"] == "/z/prewall_trial_ledger.jsonl"

    refl_p.write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-01T14:00:00+00:00",
                "trial_ledger": {
                    "ledger_path": "/z/other_ledger.jsonl",
                    "cumulative_trials_total": 999,
                    "ledger_appended": True,
                },
            }
        ),
        encoding="utf-8",
    )
    t_other = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={"compounding_totals": t_floor},
        stage_1={"status": "skipped"},
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
    )
    assert t_other["prewall_ledger_cumulative_k"] == 72
    assert t_other["prewall_ledger_path"] == "/z/prewall_trial_ledger.jsonl"


def test_r7_p1_1_external_negative_edge_disarm_not_masked_by_inline_historical_context() -> None:
    """[R7 P1-1] Empty {} or positive inline historical_context never masks external NEGATIVE."""
    replay_ts = "2026-10-15T14:35:00+00:00"
    valid_1431_positive_playback = {
        "symbol": "CBRS",
        "intervals_available_count": 5,
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "early_extreme_volume_win_1r": 0.62,
        "climax_reverse_win_1r": 0.55,
        "ignition_stop_survival_rate": 0.68,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "prewall_cutoff_iso": "2026-10-15",
        "max_bar_close_utc": "2026-10-15T14:31:00+00:00",
        "generated_at_utc": "2026-10-15T14:32:00+00:00",
    }
    ext_negative_edge = {"CBRS": {"historical_edge_tier": "NEGATIVE_PREWALL_EDGE"}}

    inline_variants: list[tuple[str, dict[str, Any]]] = [
        ("empty_inline_historical_context", {}),
        (
            "populated_positive_inline_historical_context",
            {
                "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                "historical_win_rate": 0.71,
                "prewall_cutoff_iso": "2026-10-15",
                "max_bar_close_utc": "2026-10-15T14:31:00+00:00",
                "generated_at_utc": "2026-10-15T14:32:00+00:00",
            },
        ),
    ]
    for label, inline_hc in inline_variants:
        cand = {
            "symbol": "CBRS",
            "last_price": 117.0,
            "daily_change_pct": -3.0,
            "tod_rvol": 5.0,
            "dollar_vol": 200_000_000.0,
            "spread_bps": 4.0,
            "side": "SELL",
            "session": "RTH",
            "extreme_mover_eligible": True,
            "mtf_summary": {
                "mtf_alignment_score": 20.0,
                "intervals_aligned_long": 1,
                "intervals_aligned_short": 4,
            },
            "historical_context": inline_hc,
        }
        ranked = scanner.build_grand_market_ranking(
            [cand],
            historical_edge_by_symbol=ext_negative_edge,
            playback_by_symbol={"CBRS": valid_1431_positive_playback},
            macro_regime=-1,
            active_session="RTH",
            generated_at_utc=replay_ts,
            top_n=5,
        )
        assert ranked["top_candidates"] == [], (label, ranked)
        assert len(ranked["disarmed_candidates"]) == 1, label
        entry = ranked["disarmed_candidates"][0]
        assert entry["confidence_tier"] == "DISARMED_FALSE_ALARM", (label, entry)
        assert "NEGATIVE_PREWALL_EDGE" in entry["disarm_reasons"], (label, entry)
        assert entry["grand_rank_score"] <= 49.0, (label, entry)


def test_r7_p1_2_copied_flat_preset_fields_never_bypass_cutoff_via_candidate_bar_close(
    tmp_path: Path,
) -> None:
    """[R7 P1-2] Candidate's own 14:31 bar close never validates 15:01 copied flat preset fields."""
    replay_1435 = "2026-10-01T14:35:00+00:00"
    post_1505 = "2026-10-01T15:05:00+00:00"
    late_1501_profile = {
        "symbol": "CBRS",
        "intervals_available_count": 5,
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "early_extreme_volume_win_1r": 0.62,
        "climax_reverse_win_1r": 0.55,
        "ignition_stop_survival_rate": 0.70,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "max_bar_close_utc": "2026-10-01T15:01:00+00:00",
    }
    pb_manifest = {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": "2026-10-01T15:01:00+00:00",
        "generated_at_utc": "2026-10-01T15:01:00+00:00",
        "per_symbol_profiles": {"CBRS": late_1501_profile},
    }
    (tmp_path / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(pb_manifest), encoding="utf-8"
    )

    # Candidate carries its OWN valid 14:31 bar close (market data timestamp, NOT playback!).
    cand_with_own_1431_close = {
        "symbol": "CBRS",
        "last_price": 117.0,
        "daily_change_pct": -3.0,
        "session_move_pct": -3.0,
        "tod_rvol": 5.0,
        "rvol_normalized": 5.0,
        "dollar_vol": 200_000_000.0,
        "spread_bps": 4.0,
        "side": "SELL",
        "session": "RTH",
        "extreme_mover_eligible": True,
        "max_bar_close_utc": "2026-10-01T14:31:00+00:00",
        "mtf_summary": {
            "mtf_alignment_score": 20.0,
            "mtf_sync_state": "STRONG_SHORT",
            "intervals_aligned_long": 1,
            "intervals_aligned_short": 4,
            "intervals_available_count": 5,
        },
    }

    # Clean cutoff-validated reference at 14:35 UTC.
    clean_bundle = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": replay_1435,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [dict(cand_with_own_1431_close)],
        },
        playback_manifest_dir=tmp_path,
    )
    clean_row = clean_bundle["top_potential_symbols"][0]
    assert clean_row["playback_event_count"] == 0
    assert clean_row["opportunity_confidence"] == pytest.approx(0.523613, abs=1e-6)
    assert clean_row["scarcity_penalized"] is True
    assert clean_row["auto_leverage_max_multiplier"] == pytest.approx(1.0)

    # Build 15:05 preset where 15:01 profile IS causally available (960 / high conf / False / 2.0x).
    enriched_1505 = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": post_1505,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [dict(cand_with_own_1431_close)],
        },
        playback_manifest_dir=tmp_path,
    )["top_potential_symbols"][0]
    assert enriched_1505["playback_event_count"] == 960
    assert enriched_1505["opportunity_confidence"] > clean_row["opportunity_confidence"]
    assert enriched_1505["scarcity_penalized"] is False
    assert enriched_1505["auto_leverage_max_multiplier"] == pytest.approx(2.0)

    four_flat_fields = {
        k: enriched_1505[k]
        for k in (
            "playback_event_count",
            "opportunity_confidence",
            "scarcity_penalized",
            "auto_leverage_max_multiplier",
        )
    }

    # Case (a): ONLY the 4 flat fields copied onto candidate (no nested late profile).
    case_a = {**cand_with_own_1431_close, **four_flat_fields}
    # Case (b): 4 flat fields copied PLUS late 15:01 nested historical_context retained.
    case_b = {
        **cand_with_own_1431_close,
        **four_flat_fields,
        "historical_context": dict(late_1501_profile),
    }

    for label, entry_in in (("flat_only", case_a), ("flat_plus_late_nested", case_b)):
        for pb_dir in (tmp_path, tmp_path / "empty_dir"):
            rebuilt = scanner.build_live_lane_preset_bundle(
                {
                    "generated_at_utc": replay_1435,
                    "session": "RTH",
                    "macro_regime": {"regime": -1},
                    "entries": [dict(entry_in)],
                },
                playback_manifest_dir=pb_dir,
            )
            r_row = rebuilt["top_potential_symbols"][0]
            assert r_row["playback_event_count"] == 0, (label, pb_dir, r_row)
            assert r_row["opportunity_confidence"] == pytest.approx(0.523613, abs=1e-6), (
                label,
                pb_dir,
                r_row,
            )
            assert r_row["scarcity_penalized"] is True, (label, pb_dir, r_row)
            assert r_row["auto_leverage_max_multiplier"] == pytest.approx(1.0), (
                label,
                pb_dir,
                r_row,
            )


def test_r7_p2_3_shared_sqlite_study_credits_per_stage_intervals_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R7 P2-3] Stage 1 ([1,2]->[1,2,3]) + Stage 2 ([1,2,3]->[1,2,3,4]) in same study -> 10->12."""
    import optuna

    mod = _load_nonstop_loop_module()
    m_dir = tmp_path / "shared_study"
    m_dir.mkdir()
    db_path = m_dir / "shared.sqlite3"
    study = optuna.create_study(study_name="shared_s", storage=f"sqlite:///{db_path}")
    # Seed 2 pre-existing COMPLETE trials (IDs 1, 2).
    t1 = study.ask()
    study.tell(t1, 1.0)
    t2 = study.ask()
    study.tell(t2, 2.0)

    skey = f"{db_path.resolve()}::shared_s"
    hist_p = m_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    refl_p = m_dir / "compounding_self_reflection_manifest.json"
    refl_script = tmp_path / "scripts" / "run_compounding_reflection.py"
    refl_script.parent.mkdir(parents=True, exist_ok=True)
    refl_script.write_text("# stub for monkeypatched stage 2\n", encoding="utf-8")

    hist_p.write_text(
        json.dumps({"optuna": {"study_name": "shared_s", "storage_path": str(db_path)}}),
        encoding="utf-8",
    )
    refl_p.write_text(
        json.dumps({"optuna": {"study_name": "shared_s", "storage_path": str(db_path)}}),
        encoding="utf-8",
    )

    pre_cycle = mod._snapshot_optuna_complete_baselines(m_dir)
    assert sorted(pre_cycle[skey]) == [1, 2]

    # Stage 1 runs: [1, 2] -> [1, 2, 3].
    def _stage1_add_one(*_a: Any, **_kw: Any) -> dict[str, Any]:
        st = optuna.load_study(study_name="shared_s", storage=f"sqlite:///{db_path}")
        st.tell(st.ask(), 3.0)
        hist_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "shared_s",
                        "storage_path": str(db_path),
                        "complete_trials_this_run": 1,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _stage1_add_one)
    s1_res = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        trials=1,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_res["trials_completed"] == 1
    assert s1_res["pre_run_complete_trials_by_study"][skey] == [1, 2]
    assert s1_res["post_run_complete_trials_by_study"][skey] == [1, 2, 3]

    # Stage 2 runs: [1, 2, 3] -> [1, 2, 3, 4].
    def _stage2_add_one(*_a: Any, **_kw: Any) -> dict[str, Any]:
        st = optuna.load_study(study_name="shared_s", storage=f"sqlite:///{db_path}")
        st.tell(st.ask(), 4.0)
        refl_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "shared_s",
                        "storage_path": str(db_path),
                        "trials_total": 4,
                        "complete_trials_this_run": 1,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _stage2_add_one)
    s2_res = mod._run_stage_2_reflection(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        skip_reflection=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s2_res["pre_run_complete_trials_by_study"][skey] == [1, 2, 3]
    assert s2_res["post_run_complete_trials_by_study"][skey] == [1, 2, 3, 4]

    totals = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={
            "compounding_totals": {
                "optuna_trials_total": 10,
                "optuna_seen_complete_trials_by_study": {skey: [1, 2]},
            }
        },
        stage_1=s1_res,
        stage_2=s2_res,
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cycle,
    )
    assert totals["optuna_trials_total"] == 12  # 10 + |{3} | {4}| == 12!
    assert totals["optuna_seen_complete_trials_by_study"][skey] == [1, 2, 3, 4]

    # Also verify direct _compute_compounding_totals call without post_run snapshots -> 10->12.
    s1_direct = {k: v for k, v in s1_res.items() if k != "post_run_complete_trials_by_study"}
    s2_direct = {k: v for k, v in s2_res.items() if k != "post_run_complete_trials_by_study"}
    totals_direct = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={
            "compounding_totals": {
                "optuna_trials_total": 10,
                "optuna_seen_complete_trials_by_study": {skey: [1, 2]},
            }
        },
        stage_1=s1_direct,
        stage_2=s2_direct,
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cycle,
    )
    assert totals_direct["optuna_trials_total"] == 12
    assert totals_direct["optuna_seen_complete_trials_by_study"][skey] == [1, 2, 3, 4]


def test_r7_p2_4_unchanged_stale_stage1_manifest_never_caps_verified_sqlite_completions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R7 P2-4] Byte-identical Stage-1 manifest with stale delta=0 never caps 4 SQLite trials."""
    import optuna

    mod = _load_nonstop_loop_module()
    m_dir = tmp_path / "stale_manifest_s1"
    m_dir.mkdir()
    db_path = m_dir / "s1_stale.sqlite3"
    study = optuna.create_study(study_name="s1_stale", storage=f"sqlite:///{db_path}")
    # 1 pre-existing COMPLETE trial (ID 1).
    study.tell(study.ask(), 1.0)
    skey = f"{db_path.resolve()}::s1_stale"

    # Pre-run Stage-1 manifest on disk declares stale complete_trials_this_run=0.
    hist_p = m_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    hist_p.write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "s1_stale",
                    "storage_path": str(db_path),
                    "complete_trials_this_run": 0,
                }
            }
        ),
        encoding="utf-8",
    )

    pre_cycle = mod._snapshot_optuna_complete_baselines(m_dir)
    assert sorted(pre_cycle[skey]) == [1]

    # Current run completes 4 genuine SQLite trials (IDs 2, 3, 4, 5) WITHOUT rewriting the manifest.
    def _add_four_without_rewriting_manifest(*_a: Any, **_kw: Any) -> dict[str, Any]:
        st = optuna.load_study(study_name="s1_stale", storage=f"sqlite:///{db_path}")
        for v in (2.0, 3.0, 4.0, 5.0):
            st.tell(st.ask(), v)
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _add_four_without_rewriting_manifest)
    s1_stale = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        trials=4,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_stale["trials_completed"] == 4
    assert s1_stale["manifest_updated"] is False

    totals_stale = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={
            "compounding_totals": {
                "optuna_trials_total": 10,
                "optuna_seen_complete_trials_by_study": {skey: [1]},
            }
        },
        stage_1=s1_stale,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cycle,
    )
    assert totals_stale["optuna_trials_total"] == 14  # 10 + 4, NEVER capped to 10!
    assert totals_stale["optuna_seen_complete_trials_by_study"][skey] == [1, 2, 3, 4, 5]

    # Contrast: a freshly updated current-run manifest declaring explicit delta=1 alongside
    # 2 other completions (3 new DB rows total) MUST STILL cap credit at +1 (10 -> 11).
    cap_dir = tmp_path / "fresh_manifest_cap"
    cap_dir.mkdir()
    cap_db = cap_dir / "s1_fresh.sqlite3"
    cap_study = optuna.create_study(study_name="s1_fresh", storage=f"sqlite:///{cap_db}")
    cap_study.tell(cap_study.ask(), 1.0)
    cap_skey = f"{cap_db.resolve()}::s1_fresh"
    cap_hist_p = cap_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    cap_hist_p.write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "s1_fresh",
                    "storage_path": str(cap_db),
                    "complete_trials_this_run": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    pre_cap = mod._snapshot_optuna_complete_baselines(cap_dir)

    def _add_three_and_update_manifest_one(*_a: Any, **_kw: Any) -> dict[str, Any]:
        st = optuna.load_study(study_name="s1_fresh", storage=f"sqlite:///{cap_db}")
        for v in (10.0, 11.0, 12.0):  # 2 other + 1 current-run
            st.tell(st.ask(), v)
        cap_hist_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "s1_fresh",
                        "storage_path": str(cap_db),
                        "complete_trials_this_run": 1,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _add_three_and_update_manifest_one)
    s1_fresh = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=cap_dir,
        trials=1,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_fresh["trials_completed"] == 1
    assert s1_fresh["manifest_updated"] is True

    totals_fresh = mod._compute_compounding_totals(
        manifest_dir=cap_dir,
        prev_status={
            "compounding_totals": {
                "optuna_trials_total": 10,
                "optuna_seen_complete_trials_by_study": {cap_skey: [1]},
            }
        },
        stage_1=s1_fresh,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cap,
    )
    assert totals_fresh["optuna_trials_total"] == 11  # 10 + 1, NOT 13!
    assert totals_fresh["optuna_seen_complete_trials_by_study"][cap_skey] == [1, 2, 3, 4]


# ================================================================================================
# Round 8 FINAL Regression Tests — All 3 P2 Codex R7 Findings
# ================================================================================================


def test_r8_p2_1_cutoff_validated_raw_flat_playback_matches_nested_and_keeps_r6_controls_blocked(
    tmp_path: Path,
) -> None:
    """[R8 P2-1] Genuine 14:31 raw flat playback matches nested; R6 15:01 copied controls stay 0."""
    replay_1435 = "2026-10-01T14:35:00+00:00"
    post_1505 = "2026-10-01T15:05:00+00:00"

    dir_1431 = tmp_path / "pb_1431"
    dir_1431.mkdir()
    profile_1431 = {
        "symbol": "CBRS",
        "intervals_available_count": 5,
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "early_extreme_volume_win_1r": 0.68,
        "climax_reverse_win_1r": 0.55,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "max_bar_close_utc": "2026-10-01T14:31:00+00:00",
    }
    manifest_1431 = {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": "2026-10-01T14:31:00+00:00",
        "generated_at_utc": "2026-10-01T14:31:00+00:00",
        "per_symbol_profiles": {"CBRS": profile_1431},
    }
    (dir_1431 / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(manifest_1431), encoding="utf-8"
    )

    cand_with_own_1431_close = {
        "symbol": "CBRS",
        "last_price": 117.0,
        "daily_change_pct": -3.0,
        "session_move_pct": -3.0,
        "tod_rvol": 5.0,
        "rvol_normalized": 5.0,
        "dollar_vol": 200_000_000.0,
        "spread_bps": 4.0,
        "side": "SELL",
        "session": "RTH",
        "extreme_mover_eligible": True,
        "max_bar_close_utc": "2026-10-01T14:31:00+00:00",
        "mtf_summary": {
            "mtf_alignment_score": 20.0,
            "mtf_sync_state": "STRONG_SHORT",
            "intervals_aligned_long": 1,
            "intervals_aligned_short": 4,
            "intervals_available_count": 5,
        },
    }

    # (a) Reference nested playback at 14:35 UTC -> 960 / 0.620645 / scarcity=False / 2.0x.
    nested_row = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": replay_1435,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [dict(cand_with_own_1431_close)],
        },
        playback_manifest_dir=dir_1431,
    )["top_potential_symbols"][0]
    assert nested_row["playback_event_count"] == 960
    assert nested_row["opportunity_confidence"] == pytest.approx(0.620645, abs=1e-6)
    assert nested_row["scarcity_penalized"] is False
    assert nested_row["auto_leverage_max_multiplier"] == pytest.approx(2.0)

    # Load genuine 14:31 profile, strip the 4 cached output fields, merge raw flat fields onto
    # candidate (with independent playback close & publication timestamps <= 14:35 preserved).
    loaded_1431 = scanner._load_persymbol_mtf_playback_lookup(dir_1431, as_of_utc=replay_1435)[
        "CBRS"
    ]
    four_cached_keys = {
        "playback_event_count",
        "opportunity_confidence",
        "scarcity_penalized",
        "auto_leverage_max_multiplier",
    }
    raw_flat_1431 = {k: v for k, v in loaded_1431.items() if k not in four_cached_keys}
    flat_cand = {**cand_with_own_1431_close, **raw_flat_1431}
    flat_row = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": replay_1435,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [dict(flat_cand)],
        },
        playback_manifest_dir=tmp_path / "empty_dir",
    )["top_potential_symbols"][0]
    assert flat_row["playback_event_count"] == 960
    assert flat_row["opportunity_confidence"] == pytest.approx(0.620645, abs=1e-6)
    assert flat_row["scarcity_penalized"] is False
    assert flat_row["auto_leverage_max_multiplier"] == pytest.approx(2.0)

    # Spoofed cached outputs alongside genuine 14:31 flat inputs are discarded & recomputed.
    spoofed_flat = {
        **flat_cand,
        "playback_event_count": 9999,
        "playback_events_n": 9999,
        "opportunity_confidence": 0.99,
        "playback_confidence": 0.99,
        "auto_leverage_max_multiplier": 4.0,
    }
    spoofed_row = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": replay_1435,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [spoofed_flat],
        },
        playback_manifest_dir=tmp_path / "empty_dir",
    )["top_potential_symbols"][0]
    assert spoofed_row["playback_event_count"] == 960
    assert spoofed_row["opportunity_confidence"] == pytest.approx(0.620645, abs=1e-6)
    assert spoofed_row["auto_leverage_max_multiplier"] == pytest.approx(2.0)

    # Flat counts with ONLY candidate's own max_bar_close_utc (or missing pub ts) MUST stay 0.
    unprovenanced_flat = {
        **cand_with_own_1431_close,
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "early_extreme_volume_win_1r": 0.68,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
    }
    missing_pub_flat = {
        **unprovenanced_flat,
        "manifest_max_observed_bar_close_utc": "2026-10-01T14:31:00+00:00",
    }
    for label, bad_flat in (
        ("only_candidate_close", unprovenanced_flat),
        ("missing_pub_ts", missing_pub_flat),
    ):
        bad_row = scanner.build_live_lane_preset_bundle(
            {
                "generated_at_utc": replay_1435,
                "session": "RTH",
                "macro_regime": {"regime": -1},
                "entries": [bad_flat],
            },
            playback_manifest_dir=tmp_path / "empty_dir",
        )["top_potential_symbols"][0]
        assert bad_row["playback_event_count"] == 0, (label, bad_row)
        assert bad_row["opportunity_confidence"] == pytest.approx(0.523613, abs=1e-6), (
            label,
            bad_row,
        )
        assert bad_row["scarcity_penalized"] is True, (label, bad_row)
        assert bad_row["auto_leverage_max_multiplier"] == pytest.approx(1.0), (label, bad_row)

    # (b) BOTH R6 15:01 copied-preset variants on a 14:31 candidate STILL publish 0 / 0.523613 /
    #     scarcity=True / 1.0x!
    dir_1501 = tmp_path / "pb_1501"
    dir_1501.mkdir()
    late_1501_profile = {
        **profile_1431,
        "max_bar_close_utc": "2026-10-01T15:01:00+00:00",
    }
    manifest_1501 = {
        **manifest_1431,
        "max_observed_bar_close_utc": "2026-10-01T15:01:00+00:00",
        "generated_at_utc": "2026-10-01T15:01:00+00:00",
        "per_symbol_profiles": {"CBRS": late_1501_profile},
    }
    (dir_1501 / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(manifest_1501), encoding="utf-8"
    )
    enriched_1505 = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": post_1505,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [dict(cand_with_own_1431_close)],
        },
        playback_manifest_dir=dir_1501,
    )["top_potential_symbols"][0]
    assert enriched_1505["playback_event_count"] == 960
    assert enriched_1505["opportunity_confidence"] == pytest.approx(0.620645, abs=1e-6)
    copied_four = {k: enriched_1505[k] for k in four_cached_keys}

    for label, entry_in in (
        ("r6_flat_only", {**cand_with_own_1431_close, **copied_four}),
        (
            "r6_flat_plus_late_nested",
            {
                **cand_with_own_1431_close,
                **copied_four,
                "historical_context": dict(late_1501_profile),
            },
        ),
    ):
        for pb_dir in (dir_1501, tmp_path / "empty_dir"):
            ctrl_row = scanner.build_live_lane_preset_bundle(
                {
                    "generated_at_utc": replay_1435,
                    "session": "RTH",
                    "macro_regime": {"regime": -1},
                    "entries": [dict(entry_in)],
                },
                playback_manifest_dir=pb_dir,
            )["top_potential_symbols"][0]
            assert ctrl_row["playback_event_count"] == 0, (label, pb_dir, ctrl_row)
            assert ctrl_row["opportunity_confidence"] == pytest.approx(0.523613, abs=1e-6), (
                label,
                pb_dir,
                ctrl_row,
            )
            assert ctrl_row["scarcity_penalized"] is True, (label, pb_dir, ctrl_row)
            assert ctrl_row["auto_leverage_max_multiplier"] == pytest.approx(1.0), (
                label,
                pb_dir,
                ctrl_row,
            )


def test_r8_p2_2_stage2_falls_back_to_stage1_post_run_ids_on_external_shared_study(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R8 P2-2] First reflection run on external shared DB advances 10->12, watermark [1..4]."""
    import optuna

    mod = _load_nonstop_loop_module()
    m_dir = tmp_path / "manifests"
    m_dir.mkdir()
    ext_dir = tmp_path / "external_db_dir"
    ext_dir.mkdir()
    db_path = ext_dir / "ext_shared.sqlite3"
    study = optuna.create_study(study_name="ext_shared_s", storage=f"sqlite:///{db_path}")
    # Pre-seed IDs 1, 2.
    study.tell(study.ask(), 1.0)
    study.tell(study.ask(), 2.0)

    skey = f"{db_path.resolve()}::ext_shared_s"
    hist_p = m_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    refl_p = m_dir / "compounding_self_reflection_manifest.json"
    refl_script = tmp_path / "scripts" / "run_compounding_reflection.py"
    refl_script.parent.mkdir(parents=True, exist_ok=True)
    refl_script.write_text("# stub\n", encoding="utf-8")

    # Calibration manifest knows external DB; reflection manifest does NOT exist yet (first run!).
    hist_p.write_text(
        json.dumps({"optuna": {"study_name": "ext_shared_s", "storage_path": str(db_path)}}),
        encoding="utf-8",
    )
    assert not refl_p.exists()

    pre_cycle = mod._snapshot_optuna_complete_baselines(m_dir)
    assert sorted(pre_cycle[skey]) == [1, 2]

    # Stage 1: [1, 2] -> [1, 2, 3], explicit delta = 1.
    def _stage1_add_id3(*_a: Any, **_kw: Any) -> dict[str, Any]:
        st = optuna.load_study(study_name="ext_shared_s", storage=f"sqlite:///{db_path}")
        st.tell(st.ask(), 3.0)
        hist_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "ext_shared_s",
                        "storage_path": str(db_path),
                        "complete_trials_this_run": 1,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _stage1_add_id3)
    s1_res = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        trials=1,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_res["trials_completed"] == 1
    assert s1_res["pre_run_complete_trials_by_study"][skey] == [1, 2]
    assert s1_res["post_run_complete_trials_by_study"][skey] == [1, 2, 3]

    # Stage 2 (first reflection run): [1, 2, 3] -> [1, 2, 3, 4], explicit delta = 1.
    def _stage2_add_id4(*_a: Any, **_kw: Any) -> dict[str, Any]:
        st = optuna.load_study(study_name="ext_shared_s", storage=f"sqlite:///{db_path}")
        st.tell(st.ask(), 4.0)
        refl_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "ext_shared_s",
                        "storage_path": str(db_path),
                        "trials_total": 4,
                        "complete_trials_this_run": 1,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _stage2_add_id4)
    s2_res = mod._run_stage_2_reflection(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        skip_reflection=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s2_res["pre_run_complete_trials_by_study"][skey] == [1, 2, 3]
    assert s2_res["post_run_complete_trials_by_study"][skey] == [1, 2, 3, 4]

    # (a) End-to-end totals with _run_stage_2_reflection pre-run snapshot -> 10 -> 12, [1,2,3,4].
    totals_e2e = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={
            "compounding_totals": {
                "optuna_trials_total": 10,
                "optuna_seen_complete_trials_by_study": {skey: [1, 2]},
            }
        },
        stage_1=s1_res,
        stage_2=s2_res,
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cycle,
    )
    assert totals_e2e["optuna_trials_total"] == 12
    assert totals_e2e["optuna_seen_complete_trials_by_study"][skey] == [1, 2, 3, 4]

    # (b) Direct Codex fallback case: Stage 2 lacks pre_run_complete_trials_by_study for skey
    #     (pre absent, post=[1,2,3,4], explicit delta=1) -> MUST use Stage 1's verified post-run
    #     IDs [1,2,3] as Stage 2's lower bound so Stage 2 picks ID 4 ({3} | {4} -> 10 -> 12!).
    s2_without_pre = {
        k: v
        for k, v in s2_res.items()
        if k not in {"pre_run_complete_trials_by_study", "sqlite_baseline_verified"}
    }
    s2_without_pre["sqlite_baseline_verified"] = False
    totals_fallback = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status={
            "compounding_totals": {
                "optuna_trials_total": 10,
                "optuna_seen_complete_trials_by_study": {skey: [1, 2]},
            }
        },
        stage_1=s1_res,
        stage_2=s2_without_pre,
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cycle,
    )
    assert totals_fallback["optuna_trials_total"] == 12  # 10 + |{3} | {4}| == 12, NEVER 11!
    assert totals_fallback["optuna_seen_complete_trials_by_study"][skey] == [1, 2, 3, 4]


def test_r8_p2_3_unchanged_non_sqlite_stage2_manifest_credits_zero_and_keeps_p2_4_sqlite_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R8 P2-3] Byte-identical non-SQLite Stage-2 manifest -> 0 cold / 10->10 warm; P2-4 -> 14."""
    import optuna

    mod = _load_nonstop_loop_module()

    # (a) Byte-identical remote-storage Stage-2 manifest (100 historical completions, no SQLite).
    m_dir = tmp_path / "remote_noop_s2"
    m_dir.mkdir()
    refl_p = m_dir / "compounding_self_reflection_manifest.json"
    refl_script = tmp_path / "scripts" / "run_compounding_reflection.py"
    refl_script.parent.mkdir(parents=True, exist_ok=True)
    refl_script.write_text("# stub\n", encoding="utf-8")

    remote_skey = "postgresql://db.internal:5432/optuna::remote_s2"
    for label, optuna_payload in (
        (
            "with_stale_explicit_zero",
            {
                "study_name": "remote_s2",
                "storage_url": "postgresql://db.internal:5432/optuna",
                "complete_trials": 100,
                "complete_trials_this_run": 0,
            },
        ),
        (
            "cumulative_only",
            {
                "study_name": "remote_s2",
                "storage_url": "postgresql://db.internal:5432/optuna",
                "complete_trials": 100,
            },
        ),
    ):
        refl_p.write_text(json.dumps({"optuna": optuna_payload}), encoding="utf-8")
        monkeypatch.setattr(
            mod,
            "_run_stage_subprocess",
            lambda *_a, **_kw: {"status": "ok", "returncode": 0, "duration_secs": 0.1},
        )
        s2_noop = mod._run_stage_2_reflection(
            repo_root=tmp_path,
            manifest_dir=m_dir,
            skip_reflection=False,
            dry_run=False,
            timeout_secs=30,
        )
        assert s2_noop["manifest_updated"] is False, label

        # Cold start -> strictly 0 (NEVER 100!).
        t_cold = mod._compute_compounding_totals(
            manifest_dir=m_dir,
            prev_status=None,
            stage_1={"status": "skipped"},
            stage_2=s2_noop,
            stage_3={"manifests": {}},
        )
        assert t_cold["optuna_trials_total"] == 0, (label, t_cold)

        # Warm start (prior total=10, prior HWM=98) -> strictly 10 -> 10 (NEVER 12!).
        t_warm = mod._compute_compounding_totals(
            manifest_dir=m_dir,
            prev_status={
                "compounding_totals": {
                    "optuna_trials_total": 10,
                    "optuna_study_highwater": {remote_skey: 98},
                    "stage_2_study_key": remote_skey,
                }
            },
            stage_1={"status": "skipped"},
            stage_2=s2_noop,
            stage_3={"manifests": {}},
        )
        assert t_warm["optuna_trials_total"] == 10, (label, t_warm)

    # (b) P2-4 control: byte-identical Stage-1 manifest (explicit=0) + 4 real SQLite completions
    #     MUST STILL advance 10 -> 14!
    s1_dir = tmp_path / "p2_4_sqlite_override"
    s1_dir.mkdir()
    db_p = s1_dir / "s1_override.sqlite3"
    st = optuna.create_study(study_name="s1_ovr", storage=f"sqlite:///{db_p}")
    st.tell(st.ask(), 1.0)  # ID 1 pre-existing
    s1_skey = f"{db_p.resolve()}::s1_ovr"
    hist_p = s1_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    hist_p.write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "s1_ovr",
                    "storage_path": str(db_p),
                    "complete_trials_this_run": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    pre_s1 = mod._snapshot_optuna_complete_baselines(s1_dir)

    def _add_four_sqlite_keep_manifest_identical(*_a: Any, **_kw: Any) -> dict[str, Any]:
        loaded_st = optuna.load_study(study_name="s1_ovr", storage=f"sqlite:///{db_p}")
        for val in (2.0, 3.0, 4.0, 5.0):
            loaded_st.tell(loaded_st.ask(), val)
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _add_four_sqlite_keep_manifest_identical)
    s1_ovr = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=s1_dir,
        trials=4,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_ovr["manifest_updated"] is False
    assert s1_ovr["trials_completed"] == 4

    t_ovr = mod._compute_compounding_totals(
        manifest_dir=s1_dir,
        prev_status={
            "compounding_totals": {
                "optuna_trials_total": 10,
                "optuna_seen_complete_trials_by_study": {s1_skey: [1]},
            }
        },
        stage_1=s1_ovr,
        stage_2={"status": "skipped"},
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_s1,
    )
    assert t_ovr["optuna_trials_total"] == 14
    assert t_ovr["optuna_seen_complete_trials_by_study"][s1_skey] == [1, 2, 3, 4, 5]


# ================================================================================================
# Round 9 FINAL Regression Tests — Both P2 Codex R8 Findings
# ================================================================================================


def test_r9_p2_1_candidate_generic_timestamps_never_validate_flat_playback_provenance(
    tmp_path: Path,
) -> None:
    """[R9 P2-1] Candidate generated_at_utc/as_of_utc never stand in for playback publication ts."""
    replay_1435 = "2026-10-01T14:35:00+00:00"
    cand_1434 = "2026-10-01T14:34:00+00:00"

    # Playback manifest with verified 14:31 close and NO playback publication timestamp.
    dir_no_pub = tmp_path / "pb_1431_no_pub"
    dir_no_pub.mkdir()
    profile_no_pub = {
        "symbol": "CBRS",
        "intervals_available_count": 5,
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "early_extreme_volume_win_1r": 0.68,
        "climax_reverse_win_1r": 0.55,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "max_bar_close_utc": "2026-10-01T14:31:00+00:00",
    }
    manifest_no_pub = {
        "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
        "prewall_cutoff_iso": "2026-10-01",
        "fit_cutoff_iso": "2026-10-01",
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "max_observed_bar_close_utc": "2026-10-01T14:31:00+00:00",
        "per_symbol_profiles": {"CBRS": profile_no_pub},
    }
    (dir_no_pub / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(manifest_no_pub), encoding="utf-8"
    )

    loaded_no_pub = scanner._load_persymbol_mtf_playback_lookup(dir_no_pub, as_of_utc=replay_1435)[
        "CBRS"
    ]
    assert "manifest_generated_at_utc" not in loaded_no_pub
    assert "generated_at_utc" not in loaded_no_pub
    assert "as_of_utc" not in loaded_no_pub

    four_cached_keys = {
        "playback_event_count",
        "opportunity_confidence",
        "scarcity_penalized",
        "auto_leverage_max_multiplier",
    }
    raw_flat_no_pub = {k: v for k, v in loaded_no_pub.items() if k not in four_cached_keys}

    base_cand = {
        "symbol": "CBRS",
        "last_price": 117.0,
        "daily_change_pct": -3.0,
        "session_move_pct": -3.0,
        "tod_rvol": 5.0,
        "rvol_normalized": 5.0,
        "dollar_vol": 200_000_000.0,
        "spread_bps": 4.0,
        "side": "SELL",
        "session": "RTH",
        "extreme_mover_eligible": True,
        "max_bar_close_utc": "2026-10-01T14:31:00+00:00",
        "mtf_summary": {
            "mtf_alignment_score": 20.0,
            "mtf_sync_state": "STRONG_SHORT",
            "intervals_aligned_long": 1,
            "intervals_aligned_short": 4,
            "intervals_available_count": 5,
        },
    }

    # Baseline (no candidate ts) AND candidate-only generic generated_at_utc / as_of_utc MUST ALL
    # stay 0 / 0.523613 / scarcity=True / 1.0x!
    for label, extra_cand_ts in (
        ("baseline_no_cand_ts", {}),
        ("cand_generated_at_utc", {"generated_at_utc": cand_1434}),
        ("cand_as_of_utc", {"as_of_utc": cand_1434}),
        ("cand_both_generic_ts", {"generated_at_utc": cand_1434, "as_of_utc": cand_1434}),
    ):
        flat_entry = {**base_cand, **raw_flat_no_pub, **extra_cand_ts}
        out_row = scanner.build_live_lane_preset_bundle(
            {
                "generated_at_utc": replay_1435,
                "session": "RTH",
                "macro_regime": {"regime": -1},
                "entries": [flat_entry],
            },
            playback_manifest_dir=tmp_path / "empty_dir",
        )["top_potential_symbols"][0]
        assert out_row["playback_event_count"] == 0, (label, out_row)
        assert out_row["opportunity_confidence"] == pytest.approx(0.523613, abs=1e-6), (
            label,
            out_row,
        )
        assert out_row["scarcity_penalized"] is True, (label, out_row)
        assert out_row["auto_leverage_max_multiplier"] == pytest.approx(1.0), (label, out_row)

    # Control (a): Genuine flat 14:31 profile with playback-provenanced manifest_generated_at_utc
    # (even when candidate ALSO carries its own generated_at_utc=14:34) -> 960 / 0.620645 / 2.0x.
    dir_with_prof_pub = tmp_path / "pb_1431_prof_pub"
    dir_with_prof_pub.mkdir()
    manifest_prof_pub = {
        **manifest_no_pub,
        "per_symbol_profiles": {
            "CBRS": {**profile_no_pub, "generated_at_utc": "2026-10-01T14:31:00+00:00"}
        },
    }
    (dir_with_prof_pub / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
        json.dumps(manifest_prof_pub), encoding="utf-8"
    )
    loaded_prof_pub = scanner._load_persymbol_mtf_playback_lookup(
        dir_with_prof_pub, as_of_utc=replay_1435
    )["CBRS"]
    assert loaded_prof_pub["manifest_generated_at_utc"] == "2026-10-01T14:31:00+00:00"
    raw_flat_prof_pub = {k: v for k, v in loaded_prof_pub.items() if k not in four_cached_keys}
    valid_flat_row = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": replay_1435,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [{**base_cand, **raw_flat_prof_pub, "generated_at_utc": cand_1434}],
        },
        playback_manifest_dir=tmp_path / "empty_dir",
    )["top_potential_symbols"][0]
    assert valid_flat_row["playback_event_count"] == 960
    assert valid_flat_row["opportunity_confidence"] == pytest.approx(0.620645, abs=1e-6)
    assert valid_flat_row["scarcity_penalized"] is False
    assert valid_flat_row["auto_leverage_max_multiplier"] == pytest.approx(2.0)

    # Control (b): Genuine nested 14:31 profile with its own publication timestamp (<= 14:35)
    # stays 960 / 0.620645 / scarcity=False / 2.0x.
    nested_row = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": replay_1435,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [{**base_cand, "generated_at_utc": cand_1434}],
        },
        playback_manifest_dir=dir_with_prof_pub,
    )["top_potential_symbols"][0]
    assert nested_row["playback_event_count"] == 960
    assert nested_row["opportunity_confidence"] == pytest.approx(0.620645, abs=1e-6)
    assert nested_row["scarcity_penalized"] is False
    assert nested_row["auto_leverage_max_multiplier"] == pytest.approx(2.0)

    # Control (c): Late 15:01 manifest_generated_at_utc merged with candidate's earlier 14:34
    # generated_at_utc MUST still be rejected -> 0 / 0.523613 / scarcity=True / 1.0x.
    late_flat_row = scanner.build_live_lane_preset_bundle(
        {
            "generated_at_utc": replay_1435,
            "session": "RTH",
            "macro_regime": {"regime": -1},
            "entries": [
                {
                    **base_cand,
                    **raw_flat_prof_pub,
                    "manifest_generated_at_utc": "2026-10-01T15:01:00+00:00",
                    "generated_at_utc": cand_1434,
                }
            ],
        },
        playback_manifest_dir=tmp_path / "empty_dir",
    )["top_potential_symbols"][0]
    assert late_flat_row["playback_event_count"] == 0
    assert late_flat_row["opportunity_confidence"] == pytest.approx(0.523613, abs=1e-6)
    assert late_flat_row["scarcity_penalized"] is True
    assert late_flat_row["auto_leverage_max_multiplier"] == pytest.approx(1.0)


def test_r9_p2_2_unverified_stage2_preread_never_credits_pre_stage2_external_completions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[R9 P2-2] Failed Stage-2 pre-read + cumulative-only manifest credits 0 (10->11, not 12)."""
    import optuna

    mod = _load_nonstop_loop_module()
    m_dir = tmp_path / "manifests"
    m_dir.mkdir()
    ext_dir = tmp_path / "external_db"
    ext_dir.mkdir()
    db_path = ext_dir / "ext_interstage.sqlite3"
    study = optuna.create_study(study_name="ext_inter_s", storage=f"sqlite:///{db_path}")
    # Pre-seed IDs 1, 2.
    study.tell(study.ask(), 1.0)
    study.tell(study.ask(), 2.0)

    skey = f"{db_path.resolve()}::ext_inter_s"
    hist_p = m_dir / mod.HISTORICAL_CALIBRATION_FILENAME
    refl_p = m_dir / "compounding_self_reflection_manifest.json"
    refl_script = tmp_path / "scripts" / "run_compounding_reflection.py"
    refl_script.parent.mkdir(parents=True, exist_ok=True)
    refl_script.write_text("# stub\n", encoding="utf-8")

    # First-use external SQLite study with NO prior reflection manifest.
    hist_p.write_text(
        json.dumps({"optuna": {"study_name": "ext_inter_s", "storage_path": str(db_path)}}),
        encoding="utf-8",
    )
    assert not refl_p.exists()

    pre_cycle = mod._snapshot_optuna_complete_baselines(m_dir)
    assert sorted(pre_cycle[skey]) == [1, 2]

    # Stage 1 completes ID 3 ([1, 2] -> [1, 2, 3], +1).
    def _stage1_add_id3(*_a: Any, **_kw: Any) -> dict[str, Any]:
        st = optuna.load_study(study_name="ext_inter_s", storage=f"sqlite:///{db_path}")
        st.tell(st.ask(), 3.0)
        hist_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "ext_inter_s",
                        "storage_path": str(db_path),
                        "complete_trials_this_run": 1,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    monkeypatch.setattr(mod, "_run_stage_subprocess", _stage1_add_id3)
    s1_res = mod._run_stage_1_calibration(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        trials=1,
        skip_calibration=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s1_res["trials_completed"] == 1
    assert s1_res["pre_run_complete_trials_by_study"][skey] == [1, 2]
    assert s1_res["post_run_complete_trials_by_study"][skey] == [1, 2, 3]

    # Independent external writer completes ID 4 BEFORE Stage 2 starts!
    ext_st = optuna.load_study(study_name="ext_inter_s", storage=f"sqlite:///{db_path}")
    ext_st.tell(ext_st.ask(), 4.0)

    # (a) Stage 2's own pre-run SQLite read FAILS (injected single failed pre-read, root-safe),
    #     post-run read succeeds ([1, 2, 3, 4]), and Stage 2 writes a cumulative-only manifest
    #     (ZERO explicit current-run delta).
    def _stage2_write_cumulative_only(*_a: Any, **_kw: Any) -> dict[str, Any]:
        refl_p.write_text(
            json.dumps(
                {
                    "optuna": {
                        "study_name": "ext_inter_s",
                        "storage_path": str(db_path),
                        "trials_total": 4,
                    }
                }
            ),
            encoding="utf-8",
        )
        return {"status": "ok", "returncode": 0, "duration_secs": 0.1}

    real_query_sqlite = mod._try_query_sqlite_complete_trial_ids
    fail_preread_once = True

    def _inject_single_failed_preread(
        db_file: Path, *, study_name: str | None = None
    ) -> dict[str, set[int]] | None:
        nonlocal fail_preread_once
        if fail_preread_once and db_file.resolve() == db_path.resolve():
            fail_preread_once = False
            return None
        return real_query_sqlite(db_file, study_name=study_name)

    monkeypatch.setattr(mod, "_run_stage_subprocess", _stage2_write_cumulative_only)
    monkeypatch.setattr(mod, "_try_query_sqlite_complete_trial_ids", _inject_single_failed_preread)
    s2_unverified = mod._run_stage_2_reflection(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        skip_reflection=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert fail_preread_once is False
    monkeypatch.setattr(mod, "_try_query_sqlite_complete_trial_ids", real_query_sqlite)

    assert s2_unverified["sqlite_baseline_verified"] is False
    assert skey in (s2_unverified.get("unverified_baseline_studies") or [])
    assert "pre_run_complete_trials_by_study" not in s2_unverified
    assert s2_unverified["post_run_complete_trials_by_study"][skey] == [1, 2, 3, 4]

    prev_status = {
        "compounding_totals": {
            "optuna_trials_total": 10,
            "optuna_seen_complete_trials_by_study": {skey: [1, 2]},
        }
    }
    totals_unverified = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status=prev_status,
        stage_1=s1_res,
        stage_2=s2_unverified,
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cycle,
    )
    assert totals_unverified["optuna_trials_total"] == 11  # 10 + |{3}| == 11, NEVER 12!
    assert totals_unverified["optuna_seen_complete_trials_by_study"][skey] == [1, 2, 3, 4]

    # (b) Even if sqlite_baseline_verified flag is omitted (pre_run missing after Stage 1),
    #     cumulative-only Stage 2 MUST STILL credit 0 -> 10 -> 11, watermark [1, 2, 3, 4].
    s2_omitted_flag = {
        k: v
        for k, v in s2_unverified.items()
        if k not in {"sqlite_baseline_verified", "unverified_baseline_studies"}
    }
    totals_omitted = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status=prev_status,
        stage_1=s1_res,
        stage_2=s2_omitted_flag,
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cycle,
    )
    assert totals_omitted["optuna_trials_total"] == 11
    assert totals_omitted["optuna_seen_complete_trials_by_study"][skey] == [1, 2, 3, 4]

    # (c) Control: Same scenario with Stage-2 pre-read SUCCEEDING -> ID 4 is already in Stage 2's
    #     pre-run snapshot [1, 2, 3, 4] -> 0 credit -> 10 -> 11, watermark [1, 2, 3, 4].
    refl_p.unlink()
    s2_verified = mod._run_stage_2_reflection(
        repo_root=tmp_path,
        manifest_dir=m_dir,
        skip_reflection=False,
        dry_run=False,
        timeout_secs=30,
    )
    assert s2_verified["sqlite_baseline_verified"] is True
    assert s2_verified["pre_run_complete_trials_by_study"][skey] == [1, 2, 3, 4]
    assert s2_verified["post_run_complete_trials_by_study"][skey] == [1, 2, 3, 4]

    totals_verified = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status=prev_status,
        stage_1=s1_res,
        stage_2=s2_verified,
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cycle,
    )
    assert totals_verified["optuna_trials_total"] == 11
    assert totals_verified["optuna_seen_complete_trials_by_study"][skey] == [1, 2, 3, 4]

    # (d) R7 P2-2 contrast control: When Stage-2 pre-read is unverified BUT Stage 2 reports a
    #     verified explicit current-run delta (+1), Stage 1's post-IDs [1, 2, 3] bound the
    #     allocation to ID 4 -> 10 -> 12, watermark [1, 2, 3, 4].
    refl_p.write_text(
        json.dumps(
            {
                "optuna": {
                    "study_name": "ext_inter_s",
                    "storage_path": str(db_path),
                    "trials_total": 4,
                    "complete_trials_this_run": 1,
                }
            }
        ),
        encoding="utf-8",
    )
    totals_explicit = mod._compute_compounding_totals(
        manifest_dir=m_dir,
        prev_status=prev_status,
        stage_1=s1_res,
        stage_2=s2_unverified,
        stage_3={"manifests": {}},
        pre_run_seen_by_study=pre_cycle,
    )
    assert totals_explicit["optuna_trials_total"] == 12
    assert totals_explicit["optuna_seen_complete_trials_by_study"][skey] == [1, 2, 3, 4]


# ================================================================================================
# Round 10 FINAL Regression Tests — P1 Negative-Edge Disarm Preservation on Malformed Pub Timestamp
# ================================================================================================


def test_r10_p1_malformed_profile_pub_timestamp_preserves_negative_prewall_edge_disarm(
    tmp_path: Path,
) -> None:
    """[R10 P1] Malformed per-profile pub ts preserves NEGATIVE_PREWALL_EDGE over inline edge."""
    replay_1435 = "2026-10-01T14:35:00+00:00"
    valid_1431 = "2026-10-01T14:31:00+00:00"

    base_neg_profile = {
        "symbol": "CBRS",
        "intervals_available_count": 5,
        "early_extreme_volume_events": 595,
        "climax_reverse_events": 365,
        "early_extreme_volume_win_1r": 0.68,
        "climax_reverse_win_1r": 0.55,
        "ignition_stop_survival_rate": 0.70,
        "historical_edge_tier": "NEGATIVE_PREWALL_EDGE",
        "max_bar_close_utc": valid_1431,
    }
    valid_positive_inline_hist = {
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "historical_win_rate": 0.71,
        "prewall_cutoff_iso": "2026-10-01",
        "max_bar_close_utc": valid_1431,
        "generated_at_utc": valid_1431,
    }
    base_cand = {
        "symbol": "CBRS",
        "last_price": 117.0,
        "daily_change_pct": -3.0,
        "session_move_pct": -3.0,
        "tod_rvol": 5.0,
        "rvol_normalized": 5.0,
        "dollar_vol": 200_000_000.0,
        "spread_bps": 4.0,
        "side": "SELL",
        "session": "RTH",
        "extreme_mover_eligible": True,
        "max_bar_close_utc": valid_1431,
        "mtf_summary": {
            "mtf_alignment_score": 20.0,
            "mtf_sync_state": "STRONG_SHORT",
            "intervals_aligned_long": 1,
            "intervals_aligned_short": 4,
            "intervals_available_count": 5,
        },
        "historical_context": dict(valid_positive_inline_hist),
    }

    def _write_manifest(sub: str, prof: dict[str, Any]) -> Path:
        d = tmp_path / sub
        d.mkdir()
        doc = {
            "schema_version": "tier0.persymbol-mtf-volume-playback-quality.v1",
            "prewall_cutoff_iso": "2026-10-01",
            "fit_cutoff_iso": "2026-10-01",
            "strict_causal_pit": True,
            "zero_postwall_data": True,
            "max_observed_bar_close_utc": valid_1431,
            "generated_at_utc": valid_1431,
            "per_symbol_profiles": {"CBRS": prof},
        }
        (d / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME).write_text(
            json.dumps(doc), encoding="utf-8"
        )
        return d

    # 1. Baseline with valid 14:31 publication ts -> DISARMED_FALSE_ALARM + NEGATIVE_PREWALL_EDGE.
    for pub_key in ("manifest_generated_at_utc", "playback_generated_at_utc"):
        d_valid = _write_manifest(f"valid_{pub_key}", {**base_neg_profile, pub_key: valid_1431})
        timed_valid = scanner._load_persymbol_mtf_playback_lookup(d_valid, as_of_utc=replay_1435)
        ranked_valid = scanner.build_grand_market_ranking(
            [dict(base_cand)],
            playback_by_symbol=timed_valid,
            macro_regime=-1,
            active_session="RTH",
            generated_at_utc=replay_1435,
            top_n=5,
        )
        assert ranked_valid["top_candidates"] == [], (pub_key, ranked_valid)
        entry_v = ranked_valid["disarmed_candidates"][0]
        assert entry_v["confidence_tier"] == "DISARMED_FALSE_ALARM", (pub_key, entry_v)
        assert "NEGATIVE_PREWALL_EDGE" in entry_v["disarm_reasons"], (pub_key, entry_v)
        assert entry_v["grand_rank_score"] <= 49.0, (pub_key, entry_v)

        bundle_v = scanner.build_live_lane_preset_bundle(
            {
                "generated_at_utc": replay_1435,
                "session": "RTH",
                "macro_regime": {"regime": -1},
                "entries": [dict(base_cand)],
            },
            playback_manifest_dir=d_valid,
        )["top_potential_symbols"][0]
        assert bundle_v["mtf_summary"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"

    # 2. Malformed manifest_generated_at_utc AND malformed playback_generated_at_utc MUST preserve
    #    the fail-closed NEGATIVE_PREWALL_EDGE disarm on BOTH timed loader AND deferred lookup,
    #    strip positive playback count/rate fields, and NEVER promote to DECISIVE_TIER_S!
    for pub_key in ("manifest_generated_at_utc", "playback_generated_at_utc"):
        d_bad = _write_manifest(f"bad_{pub_key}", {**base_neg_profile, pub_key: "NOT-A-VALID-TS"})
        timed_bad = scanner._load_persymbol_mtf_playback_lookup(d_bad, as_of_utc=replay_1435)
        deferred_bad = scanner._load_persymbol_mtf_playback_lookup(d_bad)
        assert timed_bad == deferred_bad, (pub_key, timed_bad, deferred_bad)
        assert "CBRS" in timed_bad, (pub_key, timed_bad)
        preserved = timed_bad["CBRS"]
        assert preserved["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
        for stripped_key in (
            "early_extreme_volume_events",
            "climax_reverse_events",
            "n_ignition_events",
            "n_reconcile_events",
            "playback_event_count",
            "early_extreme_volume_win_1r",
            "climax_reverse_win_1r",
            "ignition_1r_hit_rate",
            "ignition_stop_survival_rate",
        ):
            assert stripped_key not in preserved, (pub_key, stripped_key, preserved)

        for mode, pb_lookup in (("timed", timed_bad), ("deferred", deferred_bad)):
            ranked_bad = scanner.build_grand_market_ranking(
                [dict(base_cand)],
                playback_by_symbol=pb_lookup,
                macro_regime=-1,
                active_session="RTH",
                generated_at_utc=replay_1435,
                top_n=5,
            )
            assert ranked_bad["top_candidates"] == [], (pub_key, mode, ranked_bad)
            assert len(ranked_bad["disarmed_candidates"]) == 1, (pub_key, mode, ranked_bad)
            entry_bad = ranked_bad["disarmed_candidates"][0]
            assert entry_bad["confidence_tier"] == "DISARMED_FALSE_ALARM", (
                pub_key,
                mode,
                entry_bad,
            )
            assert "NEGATIVE_PREWALL_EDGE" in entry_bad["disarm_reasons"], (
                pub_key,
                mode,
                entry_bad,
            )
            assert entry_bad["grand_rank_score"] <= 49.0, (pub_key, mode, entry_bad)
            assert entry_bad["playback_scarcity"]["playback_events_n"] == 0, (
                pub_key,
                mode,
                entry_bad,
            )

        bundle_bad = scanner.build_live_lane_preset_bundle(
            {
                "generated_at_utc": replay_1435,
                "session": "RTH",
                "macro_regime": {"regime": -1},
                "entries": [dict(base_cand)],
            },
            playback_manifest_dir=d_bad,
        )["top_potential_symbols"][0]
        assert bundle_bad["mtf_summary"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE", (
            pub_key,
            bundle_bad,
        )
        assert bundle_bad["playback_event_count"] == 0, (pub_key, bundle_bad)

    # 3. Positive-profile control: malformed manifest_generated_at_utc OR playback_generated_at_utc
    #    on a PROVEN_POSITIVE_EDGE profile MUST still be strictly rejected on BOTH timed & deferred
    #    lookups AND flat-input bundle path -> 0 / 0.523613 / scarcity_penalized=True / 1.0x!
    base_pos_profile = {
        **base_neg_profile,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
    }
    base_cand_no_inline = {k: v for k, v in base_cand.items() if k != "historical_context"}
    for pub_key in ("manifest_generated_at_utc", "playback_generated_at_utc"):
        bad_pos_prof = {**base_pos_profile, pub_key: "NOT-A-VALID-TS"}
        d_pos_bad = _write_manifest(f"bad_pos_{pub_key}", bad_pos_prof)
        assert scanner._load_persymbol_mtf_playback_lookup(d_pos_bad, as_of_utc=replay_1435) == {}
        assert scanner._load_persymbol_mtf_playback_lookup(d_pos_bad) == {}

        # Preset bundle via manifest dir (timed loader)
        out_dir = scanner.build_live_lane_preset_bundle(
            {
                "generated_at_utc": replay_1435,
                "session": "RTH",
                "macro_regime": {"regime": -1},
                "entries": [dict(base_cand_no_inline)],
            },
            playback_manifest_dir=d_pos_bad,
        )["top_potential_symbols"][0]
        assert out_dir["playback_event_count"] == 0, (pub_key, out_dir)
        assert out_dir["opportunity_confidence"] == pytest.approx(0.523613, abs=1e-6), (
            pub_key,
            out_dir,
        )
        assert out_dir["scarcity_penalized"] is True, (pub_key, out_dir)
        assert out_dir["auto_leverage_max_multiplier"] == pytest.approx(1.0), (pub_key, out_dir)

        # Preset bundle via flat-input merge (R8 P2-1 control)
        out_flat = scanner.build_live_lane_preset_bundle(
            {
                "generated_at_utc": replay_1435,
                "session": "RTH",
                "macro_regime": {"regime": -1},
                "entries": [{**base_cand_no_inline, **bad_pos_prof}],
            },
            playback_manifest_dir=tmp_path / "empty_dir_r10",
        )["top_potential_symbols"][0]
        assert out_flat["playback_event_count"] == 0, (pub_key, out_flat)
        assert out_flat["opportunity_confidence"] == pytest.approx(0.523613, abs=1e-6), (
            pub_key,
            out_flat,
        )
        assert out_flat["scarcity_penalized"] is True, (pub_key, out_flat)
        assert out_flat["auto_leverage_max_multiplier"] == pytest.approx(1.0), (pub_key, out_flat)
