"""Deterministic offline tests for Trading Performance Enactment Wave 1 surgical fixes."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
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

    assert out_path.is_file()
    assert json.loads(out_path.read_text(encoding="utf-8")) == doc
    # Explicit disarmed candidates SLGL & MU MUST always be retained for downstream audit.
    disarmed_syms = {r["symbol"] for r in doc["disarmed_candidates"]}
    assert {"SLGL", "MU"} <= disarmed_syms
    # Serialized disarmed list is bounded: 2 explicit + <= 10 non-explicit = <= 12.
    assert len(doc["disarmed_candidates"]) <= 12
    # Summary disarmed_count still equals the exact total disarmed count across the full sweep.
    assert doc["summary"]["disarmed_count"] >= 302
    assert doc["summary"]["total_candidates"] == 343
    assert doc["summary"]["primary_focus_symbol"] == "NVDA"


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

    # Optuna progression: prev=153, Stage 1 ran 24 trials, Stage 2 study rotated to 39 (3 profiles).
    (tmp_path / "compounding_self_reflection_manifest.json").write_text(
        json.dumps(
            {
                "optuna": {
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
                "trial_ledger": {"cumulative_trials_total": 3794},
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
    assert "OnUnitActiveSec=45s" in tmr_text

    risk_digest = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()
    assert risk_digest == EXPECTED_RISK_SHA256
