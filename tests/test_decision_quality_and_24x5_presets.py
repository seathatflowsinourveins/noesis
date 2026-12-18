from __future__ import annotations

import ast
import hashlib
import inspect
import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, get_args

import duckdb
import polars as pl
import pyarrow.parquet as pq
import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from scripts import build_decision_quality_and_24x5_preset_manifest as builder
from scripts.build_decision_quality_and_24x5_preset_manifest import (
    SCHEMAS,
    read_joined,
    synthetic_events,
)

from tier0_sota import decision_quality_calibration as dq


@pytest.fixture(scope="module")
def manifests() -> tuple[dq.Scorecard, dq.Presets]:
    return dq.build(synthetic_events(), source="SYNTHETIC")


REPO = SCHEMAS.parent
BLOCKED = "SHARED_GATE1_ELIGIBILITY_CHECK_UNAVAILABLE"


def _blocked(f: dq.Falsification, own: str) -> None:
    """Gate 1 closed and nothing promoted, with the block's reason beside the diagnostic."""
    assert not f.gates.hftbacktest_l1_markout and not f.promoted
    assert f.gate1.own_conditions == own
    assert f.gate1.shared_eligibility == dq.shared_gate1_eligibility()
    assert (f.gate1.shared_eligibility.eligible, f.gate1.shared_eligibility.reason) == (
        False,
        BLOCKED,
    )


@pytest.mark.parametrize("bad", [dq.FIT_NS + 1, dq.FIT_NS + dq.MINUTE, "2026-10-02", True])
def test_cutoff_before_access(bad: object) -> None:
    class NoOutcome(dict[str, Any]):
        def __getitem__(self, key: str) -> Any:
            assert key in {"signal_bar_close_ns", "label_end_ns"}
            return super().__getitem__(key)

    assert dq.fit_ns(dq.FIT_NS) == dq.FIT_NS
    with pytest.raises(ValueError, match="inside FIT"):
        dq.build([NoOutcome(signal_bar_close_ns=dq.FIT_NS - 1, label_end_ns=bad)], source="TABLE2")


def test_metrics_direction_and_native_backbone(manifests: tuple[dq.Scorecard, dq.Presets]) -> None:
    score, presets = manifests
    assert len(score.slices) == len(presets.presets) == 8
    assert score.nautilus_pilot.installed_nautilus == "2.0.0rc10"
    for s in score.slices:
        m = s.metrics
        assert m.status == "CALIBRATED"
        assert m.edge_vs_control_bps_2x is not None and m.edge_vs_control_bps_2x > 10
        assert m.control_mean_bps_2x is not None and m.control_mean_bps_2x < 0
        assert m.edge_vs_control_hac_t is not None and m.edge_vs_control_hac_t > 1
        assert m.trigger_precision == pytest.approx(2 / 3)
        assert m.lead_time_p05_bars == 1 and m.lead_time_p50_bars == 3
        assert m.mfe_capture_ratio == pytest.approx((0.6 * 2 - 0.2) / 3 / 1.8)
        assert m.mae_adverse_ratio == pytest.approx(0.2 / 3 / 0.3)
        assert m.gain_protect_capture_bps == pytest.approx(16 / 3)
        assert m.adverse_cut_savings_bps == pytest.approx(4 / 3)
        assert m.fast_sell_precision == pytest.approx(1 / 3)
        assert m.fast_sell_recall == pytest.approx(1 / 4)
        assert m.disarm_precision == pytest.approx(0.4)
        assert m.stop_first_rate == pytest.approx(1 / 3)
        assert s.risk_monitoring.mode == "SHADOW_ONLY"
        assert s.risk_monitoring.threshold is not None
        assert s.risk_monitoring.reference_ucb is not None
        assert s.risk_monitoring.online_lcb is not None
        assert s.risk_monitoring.harmful_shift_detected is False
        assert s.triggered == s.samples == 48
        for f in s.falsification:
            assert (f.cpcv_splits, f.cpcv_oos_paths, f.cpcv_min_samples) == (56, 21, 48)
            assert not f.promoted and not f.gates.hftbacktest_l1_markout
            assert f.round_trip_cost_bps == str(Decimal("13.74") * f.cost_mult)
    assert len(score.cohorts) == 8 and score.n_trials_total == 1
    for cell in score.cohorts:
        assert (cell.samples, cell.triggered, cell.symbols) == (48, 48, 1)
        assert cell.disarmed == 10 and cell.metrics.status == "CALIBRATED"
        assert Decimal(cell.leverage.calibrated_multiple) <= Decimal(cell.leverage.ceiling)
        # One predeclared rule has no PBO estimate and no L1 replay: nothing is promoted.
        assert cell.leverage.basis != "SIX_GATE_PROMOTED"
    assert {s.direction for s in score.slices if s.kind == "REVERSAL"} == {"LONG", "SHORT"}
    assert {s.direction for s in score.slices if s.kind == "REENTRY"} == {"LONG", "SHORT"}


def test_weak_or_late_features_cannot_trigger() -> None:
    first, *rest = synthetic_events(1)
    assert dq.qualifies(dq.Event.model_validate(first)) is True
    for patch in (
        {"mtf_1h": "SHORT"},
        {"mtf_1d": "SHORT"},
        {"mtf_5m": None},
        {"trf_session": "2026-09-28"},
        {"volume_buildup_ratio": 1.99},
    ):
        assert dq.qualifies(dq.Event.model_validate(first | patch)) is False
    assert dq.qualifies(dq.Event.model_validate(first | {"feature_asof_ns": None})) is None
    for row in rest:
        if row["event_kind"] in {"REVERSAL", "REENTRY"}:
            assert dq.qualifies(dq.Event.model_validate(row)) is True
            # Both wait out the cooldown after the prior exit.
            assert dq.qualifies(dq.Event.model_validate(row | {"cooldown_bars": 3})) is False
            assert dq.qualifies(dq.Event.model_validate(row | {"prior_exit_ns": None})) is False
        if row["event_kind"] == "REVERSAL":
            for patch in (
                {"brk_idx": 12},
                {"brk_idx": 3},
                {"bar_vol_ratio": 3.49},
                {"wick_fraction": 0.34},
                {"extension_natr": 1.99},
            ):
                assert dq.qualifies(dq.Event.model_validate(row | patch)) is False
        if row["event_kind"] == "REENTRY":
            against = "SHORT" if row["direction"] == "LONG" else "LONG"
            assert dq.qualifies(dq.Event.model_validate(row | {"mtf_15m": against})) is False


def test_empirical_bayes() -> None:
    flat = dq.empirical_bayes([(5, 10), (10, 20)])
    assert flat[0].fallback == "NONPOSITIVE_VHM" and flat[0].k_bs is None
    fit = dq.empirical_bayes([(2, 20), (9, 20), (21, 25), (18, 20)])
    assert fit[0].fallback == "NONE" and fit[0].k_bs is not None
    assert 0.1 < fit[0].posterior_hit_rate < fit[-1].posterior_hit_rate < 0.9


@pytest.mark.parametrize("direction", ["LONG", "SHORT"])
def test_l1_rust_and_fail_closed(direction: str) -> None:
    rows = [
        dq.Event.model_validate(r)
        for r in synthetic_events(16)
        if r["direction"] == direction and r["session"] == "RTH"
    ]
    feeds = {}
    px = 99.99 if direction == "LONG" else 100.01
    for e in rows:
        t = e.signal_bar_close_ns
        q = pl.DataFrame(
            {
                "t_ns": [t - 1_000_000, t + 10_000_000, e.label_end_ns],
                "bp": [99.99] * 3,
                "ap": [100.01] * 3,
                "bs": [1.0] * 3,
                "as": [1.0] * 3,
            }
        )
        trades = pl.DataFrame({"t_ns": [t + 20_000_000], "p": [px], "s": [20.0]})
        feeds[e.event_id] = (q, trades)
    actual = dq.replay_l1(rows, feeds)
    assert actual is not None and actual.passive_fills == len(rows)
    # The replay meets this module's nine conditions. They are necessary, not sufficient:
    # the gate stays closed until the shared eligibility check exists.
    _blocked(dq.falsification(rows, actual, 1), "MET")
    assert dq.replay_l1(rows, {}) is None
    first = rows[0].event_id
    q, t = feeds[first]
    for bad in (q.head(0), q.drop("bp"), q.with_columns(pl.lit(float("nan")).alias("bp"))):
        assert dq.replay_l1(rows, feeds | {first: (bad, t)}) is None
    assert dq.replay_l1(rows, {first: (q, t)}) is None
    # Each of the nine conditions still decides the diagnostic, one at a time.
    side = "SELL" if actual.side == "BUY" else "BUY"
    for evidence, own in (
        (None, "NO_L1_REPLAY"),
        (actual.model_copy(update={"orders_evaluated": len(rows) + 1}), "NOT_MET"),
        (actual.model_copy(update={"passive_fills": 15}), "NOT_MET"),
        (actual.model_copy(update={"partial_fills": 1}), "NOT_MET"),
        (actual.model_copy(update={"passive_orders_submitted": len(rows) - 1}), "NOT_MET"),
        (actual.model_copy(update={"passive_fills": len(rows) + 1}), "NOT_MET"),
        (actual.model_copy(update={"side": side}), "NOT_MET"),
        (actual.model_copy(update={"markout_bps": float("nan")}), "NOT_MET"),
        (actual.model_copy(update={"markout_bps": -20.01}), "NOT_MET"),
        (actual.model_copy(update={"markout_bps": -20.0}), "MET"),
    ):
        _blocked(dq.falsification(rows, evidence, 2), own)
    assert dq.own_gate1_conditions([], actual) == "NOT_MET"


def test_real_stage_contract_and_selector(
    tmp_path: Path, manifests: tuple[dq.Scorecard, dq.Presets]
) -> None:
    from scripts.nautilus_mcp_server import stage_semi_auto_order_preset

    _, presets = manifests
    assert not hasattr(dq, "select_preset")
    wl_path = tmp_path / "ibkr_borrow_wl.json"
    wl_path.write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "symbol": sym,
                        "shortable": True,
                        "easy_to_borrow": True,
                        "borrow_source": "ibkr_paper_4002",
                        "borrow_as_of_utc": datetime.now(UTC).isoformat(),
                    }
                    for sym in sorted(
                        {
                            str(p.stage_kwargs.preset.symbol)
                            for p in presets.presets
                            if p.stage_kwargs is not None
                        }
                    )
                ],
            }
        ),
        encoding="utf-8",
    )
    watchlist = str(wl_path)
    for p in presets.presets:
        top = p.stage_kwargs
        meta = p.calibration_metadata
        assert top is not None and meta is not None
        stage = stage_semi_auto_order_preset(**top.model_dump(), watchlist_path=watchlist)
        assert (
            stage["ok"] and not stage["semi_auto_confirmed"] and not stage["live_execution_enabled"]
        )
        assert stage["order_type"] == ("STOP_MARKET" if p.session == "RTH" else "STOP_LIMIT")
        assert meta.outside_hours_extended_hours == (p.session != "RTH")
        assert "min_trailing_pct" not in top.preset.model_dump()
        assert meta.min_trailing_pct == "0.0070"
        # 48 synthetic decisions per situation, 32 of them with a true win flag.
        assert (p.samples, meta.winners, meta.spread_evidence) == (48, 32, "FIT_L1")
        with pytest.raises(ValidationError, match="TABLE2 preset"):
            dq.Presets.model_validate(presets.model_dump(mode="json") | {"source": "TABLE2"})
        with pytest.raises(ValidationError):
            dq.Preset.model_validate(
                p.model_dump()
                | {
                    "calibration_metadata": meta.model_dump()
                    | {"gain_protect_lock_floor_r": "1.00"}
                }
            )


def test_table2_projection_and_absent_enrichment(tmp_path: Path) -> None:
    row = synthetic_events(1)[0]
    plain = {"hit_1r", "mfe_r"}  # exporter outcome columns of an IGNITION row
    base = {k: v for k, v in row.items() if dq.Event.model_fields[k].is_required() or k in plain}
    seal = dict(
        trade_date=date(2026, 10, 1),
        window="FIT",
        wall_date=date(2026, 10, 15),
        fit_end_date=date(2026, 10, 1),
        label_truncated_at_wall=False,
    )
    path = tmp_path / "table2.parquet"
    pl.DataFrame([base | seal]).write_parquet(path)
    s, p = dq.build(read_joined(path)[0], source="TABLE2")
    assert s.slices[0].metrics.status == dq.MISSING
    assert s.slices[0].metrics.mfe_capture_ratio is None
    # No daily NATR, so no schedule bucket: no preset at all, never a fallback bucket.
    assert p.presets == [] and not any(x.calibration_metadata for x in p.situations)
    with pytest.raises(ValidationError, match="outcome flag of its kind"):
        dq.Event.model_validate(base | {"hit_1r": None})
    pl.DataFrame([row | seal]).write_parquet(path)
    with pytest.raises(ValueError, match="retired assumed-path columns"):
        read_joined(path)
    assert (
        dq.build([row], source="SYNTHETIC")[0].slices[0].metrics.edge_vs_control_bps_2x is not None
    )
    # Deliberately omit all outcomes so date rejection must beat projection validation.
    for patch in ({"trade_date": date(2026, 10, 2)}, {"label_end_ns": dq.FIT_NS + 1}):
        pl.DataFrame(
            [seal | {"signal_bar_close_ns": dq.FIT_NS - 1, "label_end_ns": dq.FIT_NS} | patch]
        ).write_parquet(path)
        with pytest.raises(ValueError, match="inside FIT|non-FIT Table-2"):
            read_joined(path)[0]


def test_manifest_schema_and_tamper(
    tmp_path: Path, manifests: tuple[dq.Scorecard, dq.Presets]
) -> None:
    for m in manifests:
        _, schema_file = dq.SCHEMA_FILES[m.schema_version]
        validator = Draft202012Validator(json.loads((SCHEMAS / schema_file).read_text()))
        payload = m.model_dump(mode="json")
        assert list(validator.iter_errors(payload)) == []
        assert not validator.is_valid(payload | {"extra": 1})
        assert not validator.is_valid({k: v for k, v in payload.items() if k != "window"})
        assert json.loads((SCHEMAS / schema_file).read_text()) == dq.canonical_schema(
            m.schema_version
        )
        path = tmp_path / schema_file
        digest = dq.publish(path, m, schema_dir=SCHEMAS)
        assert len(digest) == 64 and path.stat().st_mode & 0o777 == 0o600
        assert dq.verify(path, schema_dir=SCHEMAS, expected_schema=m.schema_version) == m
        if isinstance(m, dq.Scorecard):
            payload["slices"][0]["metrics"]["mfe_capture_ratio"] = float("nan")
            with pytest.raises(ValidationError):
                dq.Scorecard.model_validate(payload)
        path.write_text("{}")
        with pytest.raises(ValueError, match="SHA-256"):
            dq.verify(path, schema_dir=SCHEMAS, expected_schema=m.schema_version)
        stale = tmp_path / "stale-schemas"
        stale.mkdir(exist_ok=True)
        published = json.loads((SCHEMAS / schema_file).read_text())
        (stale / schema_file).write_text(json.dumps(published | {"title": "Stale"}))
        with pytest.raises(ValueError, match="drifted from its model"):
            dq.publish(tmp_path / f"drift-{schema_file}", m, schema_dir=stale)


def test_cli_synthetic_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "scanner"))
    dest = tmp_path / "output"
    script = SCHEMAS.parent / "scripts/build_decision_quality_and_24x5_preset_manifest.py"
    evidence = dest / "evidence.json"
    # The script must import this checkout, not whatever the interpreter has installed.
    env = {**os.environ, "PYTHONPATH": str(SCHEMAS.parent / "src"), "TIER0_DUCKDB_THREADS": "1"}
    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--synthetic-smoke",
            "--output-dir",
            str(dest),
            "--evidence-json",
            str(evidence),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    assert result.stdout.count("schema errors=0") == 2
    assert "holdout outcome reads=0 broker calls=0" in result.stdout
    summary = json.loads(evidence.read_text())
    assert summary["source"] == "SYNTHETIC" and summary["promotion_eligible"] is False
    assert len(summary["cohorts"]) == 8 and summary["decisions"] == 8 * 48
    assert summary["sessions_without_prewall_bars"] == []
    outside = subprocess.run(
        [sys.executable, str(script), "--synthetic-smoke", "--output-dir", str(dest)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**env, "PYTHONPATH": str(tmp_path)},
    )
    if outside.returncode:
        assert "ModuleNotFoundError" in outside.stderr or "set PYTHONPATH=src" in outside.stderr


def test_engine_cost_and_bucket_parity() -> None:
    from tier0_sota.engine import TCA_CALIBRATED_COST_BPS_1X, select_pooled_trailing_schedule

    assert Decimal("2") * TCA_CALIBRATED_COST_BPS_1X == dq.COST_BPS == Decimal("13.74")
    for natr, name in (
        ("0.015", "LOW"),
        ("0.0151", "MEDIUM"),
        ("0.03", "MEDIUM"),
        ("0.031", "HIGH"),
    ):
        assert dq.bucket(Decimal(natr)) == name
        assert (
            select_pooled_trailing_schedule(dq._BUCKET_NATR[name])[0]
            == (select_pooled_trailing_schedule(Decimal(natr))[0])
        )


def test_schedule_bucket_reads_the_daily_natr_never_the_exporters_one_minute_natr() -> None:
    assert "natr_pit" not in dq.Event.model_fields
    # Twelve decisions, eight of them winners: the fewest that calibrate a preset.
    rows = [r for r in synthetic_events(12) if r["session"] == "RTH" and r["direction"] == "LONG"]
    wide = [r | {"natr_daily_pit": 0.04} for r in rows]
    _, presets = dq.build(wide, source="SYNTHETIC")
    assert {p.natr_bucket for p in presets.presets} == {"HIGH"}
    assert {s.natr_bucket for s in presets.situations if s.samples} == {"HIGH"}
    for p in presets.presets:
        assert p.stage_kwargs is not None and p.stage_kwargs.preset.natr_pct == "0.04"
    # The exporter's natr_pit is a 1-minute range near 0.002; it is rejected, not bucketed.
    with pytest.raises(ValidationError):
        dq.Event.model_validate(wide[0] | {"natr_pit": 0.002})
    _, none = dq.build([r | {"natr_daily_pit": None} for r in rows], source="SYNTHETIC")
    assert none.presets == [] and not any(s.samples for s in none.situations)


def test_exported_reversal_rows_use_their_own_outcome_flag() -> None:
    row = next(r for r in synthetic_events(1) if r["event_kind"] == "REVERSAL")
    event = dq.Event.model_validate(row)
    assert event.hit_1r is None and event.mfe_r is None  # as the exporter leaves them
    assert event.won is row["reversal_hit"] and event.mfe == row["replay_mfe_r"]
    lost = dq.Event.model_validate(row | {"reversal_hit": False})
    assert lost.won is False
    with pytest.raises(ValidationError, match="outcome flag of its kind"):
        dq.Event.model_validate(row | {"reversal_hit": None, "hit_1r": True})
    # A standalone exported reversal names no prior exit, so no cooldown applies to it.
    alone = row | {"prior_exit_ns": None, "cooldown_bars": None}
    assert dq.qualifies(dq.Event.model_validate(alone)) is True
    # Confirmation on the climax bar itself does not qualify.
    assert dq.qualifies(dq.Event.model_validate(alone | {"climax_idx": 5})) is False


def test_research_gate_keys_are_read_in_one_place() -> None:
    import numpy as np

    from tier0_sota.research import falsify_trade_returns

    rng = np.random.default_rng(0)
    thin = falsify_trade_returns(np.asarray([0.001, -0.001, 0.002]), n_trials_total=1)
    full = falsify_trade_returns(rng.normal(0.0005, 0.01, 96), n_trials_total=1)
    assert thin["verdict"] == "DISCARD_INSUFFICIENT_TRADES" and full["cpcv_oos_paths"] == 21
    for result in (thin, full):
        # Both return shapes of research.py carry exactly the five keys this module reads.
        assert set(result["gate_checks"]) == set(dq.RESEARCH_GATE_KEYS.values())
        gates = dq.research_gates(result)
        assert set(gates) == set(dq.Gates.model_fields) - {"hftbacktest_l1_markout"}
        assert all(type(v) is bool for v in gates.values())
    renamed = {"gate_checks": {f"gate{k}": v for k, v in full["gate_checks"].items()}}
    with pytest.raises(ValueError, match="expected gate keys"):
        dq.research_gates(renamed)
    with pytest.raises(ValueError, match="expected gate keys"):
        dq.research_gates({"gate_checks": full["gate_checks"] | {"2_return_positive": None}})

    fill = dict(passive_order_submitted=True, partially_filled=False, passive_filled=True)
    assert dq.research_l1_fill(fill | {"markout_bps": 1.5, "fill_price": 10.0}) == (
        True,
        False,
        1.5,
    )
    # A fill with no observable markout: 0.0-with-no-price today, None once research reports it so.
    for unobserved in (
        {"markout_bps": 0.0, "fill_price": None},
        {"markout_bps": None, "fill_price": 10.0, "markout_observable": False},
        {"markout_bps": float("nan"), "fill_price": 10.0},
    ):
        assert dq.research_l1_fill(fill | unobserved) == (True, False, None)
    with pytest.raises(ValueError, match="expected keys"):
        dq.research_l1_fill({"passive_filled": True, "markout_bps": 1.0})


def test_presets_are_offline_shadow_only_and_every_field_states_its_unit(
    manifests: tuple[dq.Scorecard, dq.Presets],
) -> None:
    _, presets = manifests
    schema = dq.canonical_schema(presets.schema_version)

    def walk(node: Any, path: str = "") -> None:
        if isinstance(node, dict):
            for name, prop in (node.get("properties") or {}).items():
                assert prop.get("description"), f"{path}.{name} has no description"
            for key, child in node.items():
                walk(child, f"{path}/{key}")
        elif isinstance(node, list):
            for child in node:
                walk(child, path)

    walk(schema)
    defs = schema["$defs"]
    meta, stage, fast = (
        defs[name]["properties"] for name in ("CalibrationMetadata", "StagePreset", "FastSell")
    )
    units = {
        "fraction of price": [
            meta["min_trailing_pct"],
            meta["min_trailing_evidence_q95"],
            stage["natr_pct"],
        ],
        "basis points": [
            stage["limit_collar_bps"],
            stage["spread_bps"],
            meta["outside_hours_max_spread_bps"],
        ],
        "R multiple": [
            meta["gain_protect_arm_r"],
            meta["gain_protect_lock_floor_r"],
            fast["adverse_cut_r"],
            fast["trigger_r"],
        ],
        "bar count": [fast["ema_vwap_break_bars"]],
        "nanoseconds": [
            defs["Preset"]["properties"]["last_evidence_ns"],
            schema["properties"]["fit_cutoff_ns"],
        ],
    }
    for unit, fields in units.items():
        for field in fields:
            assert unit in field["description"], (unit, field["description"])
    assert "limit_collar_pct, is a fraction" in stage["limit_collar_bps"]["description"]
    assert "per symbol with no session branch" in meta["min_trailing_pct"]["description"]
    assert "never a stop-limit order resting at the broker" in stage["order_type"]["description"]
    assert "per symbol" in (dq.Preset.__doc__ or "") and "clamps it per session" in (
        dq.Preset.__doc__ or ""
    )

    # Shadow only: the flags are false and cannot be set.
    assert presets.promotion_eligible is False
    for p in presets.presets:
        assert p.stage_kwargs is not None and p.promotion_eligible is False
        ticket = p.stage_kwargs.preset
        assert p.stage_kwargs.live_intake is False and ticket.qty == 1
        assert ticket.auto_reverse is False and ticket.auto_reentry is False
        for model, patch in (
            (dq.Preset, p.model_dump() | {"promotion_eligible": True}),
            (dq.StageKwargs, p.stage_kwargs.model_dump() | {"live_intake": True}),
            (dq.StagePreset, ticket.model_dump() | {"qty": 2}),
            (dq.StagePreset, ticket.model_dump() | {"auto_reverse": True}),
        ):
            with pytest.raises(ValidationError):
                model.model_validate(patch)
    with pytest.raises(ValidationError):
        dq.Presets.model_validate(presets.model_dump() | {"promotion_eligible": True})

    # No consumer: no package module names the calibration module or its contracts.
    package = SCHEMAS.parent / "src" / "tier0_sota"
    own = {"decision_quality_calibration.py", "table2_event_enrichment.py"}
    tokens = (
        "decision_quality_calibration",
        "lossless-24x5-preset-calibration",
        "lossless_24x5_preset_calibration",
        "decision-quality-scorecard",
    )
    readers = [
        str(path.relative_to(package))
        for path in sorted(package.rglob("*.py"))
        if path.name not in own and any(token in path.read_text() for token in tokens)
    ]
    assert readers == []


def test_outside_hours_order_shape_is_pinned_to_the_engine_session_profile(
    manifests: tuple[dq.Scorecard, dq.Presets],
) -> None:
    from tier0_sota.engine import get_session_protection_profile, select_pooled_trailing_schedule

    _, presets = manifests
    assert {p.session for p in presets.presets} == set(dq.SESSIONS)
    for p in presets.presets:
        assert p.stage_kwargs is not None and p.calibration_metadata is not None
        ticket, meta = p.stage_kwargs.preset, p.calibration_metadata
        _, schedule = select_pooled_trailing_schedule(Decimal(ticket.natr_pct))
        profile = get_session_protection_profile(p.session, schedule)
        outside = p.session != "RTH"
        # extended_hours is true outside RTH and false in RTH.
        assert meta.outside_hours_extended_hours is outside
        # The order mode and the collar are the engine session profile's, copied unchanged.
        assert ticket.order_type == profile.order_mode
        assert ticket.order_type == ("STOP_LIMIT" if outside else "STOP_MARKET")
        collar = Decimal(ticket.limit_collar_bps)
        assert collar == profile.limit_collar_bps == profile.limit_collar_pct * 10_000
        assert (collar > 0) is outside
        if outside:
            assert Decimal(meta.outside_hours_max_spread_bps) <= collar
        other = "STOP_MARKET" if outside else "STOP_LIMIT"
        for patch in ({"order_type": other}, {"limit_collar_bps": str(collar + 1)}):
            with pytest.raises(ValidationError, match="unsafe session order type or collar"):
                dq.StagePreset.model_validate(ticket.model_dump() | patch)
        flipped = meta.model_dump() | {"outside_hours_extended_hours": not outside}
        with pytest.raises(ValidationError, match="extended-hours flag mismatch"):
            dq.Preset.model_validate(p.model_dump() | {"calibration_metadata": flipped})


SEAL: dict[str, Any] = dict(
    trade_date=date(2026, 9, 30),
    window="FIT",
    wall_date=date(2026, 10, 15),
    fit_end_date=date(2026, 10, 1),
    label_truncated_at_wall=False,
)
EXPORTED = (
    "event_id", "symbol", "event_kind", "direction", "session", "liq_cohort",
    "signal_bar_close_ns", "label_end_ns", "entry_price", "hit_1r", "mfe_r",
)  # fmt: skip


def _receipt_for(export: Path, added: Path) -> dict[str, Any]:
    return {
        "schema_version": "tier0.table2-event-enrichment-receipt.v2",
        "events_parquet_sha256": hashlib.sha256(export.read_bytes()).hexdigest(),
        "enrichment_parquet_sha256": hashlib.sha256(added.read_bytes()).hexdigest(),
    }


def _clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if k in dq.HISTORICAL_EVENT_FIELDS} for r in rows]


def _write_pair(
    folder: Path, rows: list[dict[str, Any]], patches: list[dict[str, Any]] | None = None
) -> tuple[Path, Path, dict[str, Any]]:
    """A synthetic FIT export and its clean v2 enrichment, plus a matching v2 receipt."""
    folder.mkdir(parents=True, exist_ok=True)
    export, added = folder / "events.parquet", folder / "enrichment.parquet"
    pl.DataFrame([{k: r[k] for k in EXPORTED} | SEAL for r in rows]).write_parquet(export)
    extra = [
        {
            k: v
            for k, v in r.items()
            if k == "event_id" or (k not in EXPORTED and k in builder.ENRICHMENT_COLUMNS)
        }
        | {"enrichment_status": "OK"}
        | patch
        for r, patch in zip(rows, patches or [{}] * len(rows), strict=True)
    ]
    frame = pl.DataFrame(extra, infer_schema_length=None)
    for col in ("feature_asof_ns", "delayed_entry_ns", "prior_exit_ns"):
        if col in frame.columns:
            frame = frame.with_columns(pl.col(col).cast(pl.Int64))
    frame.write_parquet(added)
    return export, added, _receipt_for(export, added)


def test_a_managed_exit_needs_a_clock_inside_its_label_window_before_any_outcome_loads(
    tmp_path: Path,
) -> None:
    rows = [r for r in synthetic_events(16) if r["direction"] == "LONG" and r["session"] == "RTH"]
    assert len(rows) == 16 and all(r["exit_ns"] == r["label_end_ns"] for r in rows)
    export, added, receipt = _write_pair(tmp_path / "good", rows)
    good, skipped, guards, digests = read_joined(export, added, receipt=receipt)
    assert len(good) == 16 and skipped == {}
    # Every guard is counted over the rows the clock pass read, and a file is scored only
    # when each of them is zero.
    assert guards == dict(
        rows_checked=16,
        rows_refused_on_a_clock=0,
        rows_outside_fit=0,
        skipped_rows_carrying_a_value=0,
    )
    assert set(digests) == {"events_parquet_sha256", "enrichment_parquet_sha256"}
    score, presets = dq.build(good, source="TABLE2")
    # The count is computed from the decisions that were scored, and only 0 can be published.
    assert score.holdout_outcome_reads == presets.holdout_outcome_reads == 0
    for model in (dq.Scorecard, dq.Presets):
        assert model.model_fields["holdout_outcome_reads"].is_required()
    payload = score.model_dump(mode="json")
    with pytest.raises(ValidationError):
        dq.Scorecard.model_validate(payload | {"holdout_outcome_reads": 16})

    # The reviewer's probe: an exit twelve hours after the FIT cutoff, priced 2% above entry.
    late = dq.FIT_NS + 12 * 60 * dq.MINUTE
    cases: dict[str, tuple[list[dict[str, Any]], str]] = {
        "after the FIT cutoff": ([{"exit_ns": late, "exit_price": 102.0}] * 16, "inside FIT"),
        "no exit clock": ([{"exit_ns": None}] * 16, "without its exit clock"),
        "before the signal": (
            [{"exit_ns": r["signal_bar_close_ns"] - 1} for r in rows],
            "outside its label window",
        ),
        "after the label end": (
            [{"exit_ns": r["label_end_ns"] + 1} for r in rows],
            "outside its label window",
        ),
    }
    for _name, (patches, message) in cases.items():
        with pytest.raises(ValueError, match=message):
            dq.build(
                [r | patch for r, patch in zip(rows, patches, strict=True)], source="SYNTHETIC"
            )

    # Retired exit columns in a parquet file are refused at the footer before any row loads.
    for col in ("exit_ns", "exit_price"):
        e2, a2, _ = _write_pair(tmp_path / f"retired-{col}", rows)
        pl.read_parquet(a2).with_columns(pl.lit(late).alias(col)).write_parquet(a2)
        with pytest.raises(ValueError, match="retired assumed-path columns"):
            read_joined(e2, a2, receipt=_receipt_for(e2, a2))

    # The counter itself, on decisions built past validation.
    unchecked = [dq.Event.model_validate(r).model_copy(update={"exit_ns": late}) for r in rows]
    assert dq.holdout_outcome_reads(unchecked) == 16
    assert dq.holdout_outcome_reads([dq.Event.model_validate(r) for r in good]) == 0


ZSTD_FRAME = bytes.fromhex("28b52ffd")
# What the joined reader's first pass may decode: the join key, the clocks, the sealed dates
# and the enrichment's own status. Every other column is an input value or an outcome.
READABLE = frozenset({"event_id", "enrichment_status", *builder.CLOCKS, *builder.SEAL_COLS})


def damage_pages(
    path: Path, readable: frozenset[str], *, statistics: tuple[str, ...] = ()
) -> list[str]:
    """Rewrite `path` so only the `readable` columns can be decoded; return the others.

    The file is written with Zstandard, without dictionary encoding and without statistics
    (except for the `statistics` columns, when a reader demands them of its clocks), so
    nothing but a data page can answer for a damaged column: not a null count, not a
    minimum, not a dictionary. Each damaged column chunk keeps its page header and loses the
    compressed frame behind it.
    """
    table = pq.read_table(path)
    pq.write_table(
        table,
        path,
        compression="zstd",
        use_dictionary=False,
        write_statistics=list(statistics) or False,
    )
    footer = pq.read_metadata(path)
    data = bytearray(path.read_bytes())
    damaged: set[str] = set()
    for g in range(footer.num_row_groups):
        for c in range(footer.num_columns):
            chunk = footer.row_group(g).column(c)
            if chunk.path_in_schema in readable:
                continue
            assert chunk.compression == "ZSTD" and not chunk.has_dictionary_page
            assert chunk.statistics is None
            start, stop = chunk.data_page_offset, chunk.data_page_offset
            stop += chunk.total_compressed_size
            frame = data.find(ZSTD_FRAME, start, stop)
            assert frame >= 0
            data[frame:stop] = b"\xff" * (stop - frame)
            damaged.add(chunk.path_in_schema)
    path.write_bytes(bytes(data))
    return sorted(damaged)


def test_the_joined_reader_checks_every_clock_before_it_decodes_any_other_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = _long_rth()
    late = dq.FIT_NS + 12 * 60 * dq.MINUTE
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "1")
    for name in ("TIER0_DATA_ROOT", "TIER0_MANIFEST_DIR"):
        monkeypatch.delenv(name, raising=False)

    def unreadable(
        name: str, patches: list[dict[str, Any]], seal: dict[str, Any]
    ) -> tuple[Path, Path, dict[str, Any]]:
        folder = tmp_path / name
        export, added, _ = _write_pair(folder, rows, patches)
        if seal:
            pl.read_parquet(export).with_columns(
                [pl.lit(v).alias(k) for k, v in seal.items()]
            ).write_parquet(export)
        damaged = [damage_pages(path, READABLE) for path in (export, added)]
        # Every exporter value, every outcome and every price is behind a damaged page.
        assert {"entry_price", "hit_1r", "mfe_r", "symbol", "session"} <= set(damaged[0])
        assert {"delayed_entry_price", "natr_daily_pit", "quality_tier"} <= set(damaged[1])
        assert not READABLE & {*damaged[0], *damaged[1]}
        return export, added, _receipt_for(export, added)

    same: list[dict[str, Any]] = [{}] * 16
    violations: dict[str, tuple[list[dict[str, Any]], dict[str, Any], str]] = {
        "feature-after-signal": (
            [{"feature_asof_ns": r["signal_bar_close_ns"] + 1} for r in rows],
            {},
            "feature_asof_ns after signal",
        ),
        "delayed-after-fit": (
            [{"delayed_entry_ns": late} for _ in rows],
            {},
            "inside FIT",
        ),
        "prior-exit-after-signal": (
            [{"prior_exit_ns": r["signal_bar_close_ns"]} for r in rows],
            {},
            "prior_exit_ns",
        ),
        "ok-without-feature-clock": (
            [{"feature_asof_ns": None} if i == 4 else {} for i in range(16)],
            {},
            "enriched row without its feature clock",
        ),
        "unscored-with-clock": (
            [{"enrichment_status": "NO_BARS"} if i == 4 else {} for i in range(16)],
            {},
            "skipped row carrying an enrichment clock",
        ),
        "unknown-status": (
            [{"enrichment_status": "OTHER"} if i == 4 else {} for i in range(16)],
            {},
            "enrichment status outside its vocabulary",
        ),
        "label-end-after-fit": (same, {"label_end_ns": dq.FIT_NS + 1}, "inside FIT"),
        "trade-date-after-fit": (same, {"trade_date": date(2026, 10, 2)}, "non-FIT Table-2 row"),
        "prewall-window": (same, {"window": "PREWALL"}, "non-FIT Table-2 row"),
    }
    for name, (patches, seal, message) in violations.items():
        export, added, receipt = unreadable(name, patches, seal)
        receipt_path = export.parent / "receipt.json"
        receipt_path.write_text(json.dumps(receipt))
        # The reader's own refusal, never a decompression or an I/O error.
        with pytest.raises(ValueError, match=message):
            read_joined(export, added, receipt=receipt)
        # The command line reads nothing of the enrichment before that either.
        argv = [
            "build",
            "--events-parquet",
            str(export),
            "--enrichment-parquet",
            str(added),
            "--receipt-json",
            str(receipt_path),
        ]
        monkeypatch.setattr("sys.argv", [*argv, "--output-dir", "/tmp/noesis-never-made"])  # noqa: S108
        with pytest.raises(ValueError, match=message):
            builder.main()

    # The control: the same damage with every clock valid. The clock pass succeeds and the
    # first query that needs a value fails on the damaged pages, so the damage is real.
    c_export, c_added, c_receipt = unreadable("valid-clocks", same, {})
    with pytest.raises(duckdb.Error) as broken:
        read_joined(c_export, c_added, receipt=c_receipt)
    assert not isinstance(broken.value, ValueError)
    # The same pair undamaged is read whole.
    w_export, w_added, w_receipt = _write_pair(tmp_path / "whole", rows)
    assert len(read_joined(w_export, w_added, receipt=w_receipt).rows) == 16


def test_a_row_whose_status_and_enrichment_values_disagree_is_refused(tmp_path: Path) -> None:
    rows = _long_rth()
    same: dict[str, Any] = {}
    clear_enrichment = dict.fromkeys(
        set(builder.ENRICHMENT_COLUMNS) - {"event_id", "enrichment_status"}
    )

    # Reviewer's Finding 2 probe: skipped row with no clocks, carrying a value column.
    for col, val in (
        ("delayed_entry_price", 100.5),
        ("natr_daily_pit", 0.02),
        ("quality_tier", dq.T1),
    ):
        patch = clear_enrichment | {"enrichment_status": "NO_BARS", col: val}
        patches = [patch if i == 11 else same for i in range(16)]
        export, added, receipt = _write_pair(tmp_path / f"skip-{col}", rows, patches)
        with pytest.raises(ValueError, match="1 skipped rows carrying a value"):
            read_joined(export, added, receipt=receipt)

    # A row the enrichment skipped carries neither a clock nor any value: counted and left out.
    unscored = clear_enrichment | {"enrichment_status": "NO_BARS"}
    export, added, receipt = _write_pair(
        tmp_path / "unscored", rows, [unscored if i == 11 else same for i in range(16)]
    )
    found = read_joined(export, added, receipt=receipt)
    assert len(found.rows) == 15 and found.left_out == {"NO_BARS": 1}
    assert found.guards["skipped_rows_carrying_a_value"] == 0

    # Retired and unexpected columns are refused at footer across both export and enrichment.
    for col in sorted(dq.ASSUMED_PATH_COLUMNS):
        e2, a2, _ = _write_pair(tmp_path / f"ret-enr-{col}", rows)
        pl.read_parquet(a2).with_columns(pl.lit(1).alias(col)).write_parquet(a2)
        with pytest.raises(ValueError, match="retired assumed-path columns"):
            read_joined(e2, a2, receipt=_receipt_for(e2, a2))
    e3, a3, _ = _write_pair(tmp_path / "extra-enr", rows)
    pl.read_parquet(a3).with_columns(pl.lit(1).alias("unlisted_col")).write_parquet(a3)
    with pytest.raises(ValueError, match="unexpected columns outside enrichment schema"):
        read_joined(e3, a3, receipt=_receipt_for(e3, a3))
    e4 = tmp_path / "extra-exp.parquet"
    pl.DataFrame(
        [{k: r[k] for k in EXPORTED} | SEAL | {"unlisted_col": 1} for r in rows]
    ).write_parquet(e4)
    with pytest.raises(ValueError, match="unexpected columns outside Table-2 export schema"):
        read_joined(e4)


def test_the_scored_files_are_the_ones_the_receipt_names(tmp_path: Path) -> None:
    rows = _long_rth()
    export, added, receipt = _write_pair(tmp_path / "first", rows)
    # Joined read without a receipt is refused before opening any file.
    with pytest.raises(ValueError, match="requires a verified enrichment receipt"):
        read_joined(export, added)
    # A receipt without an enrichment file is refused before opening any file.
    with pytest.raises(ValueError, match="names two files"):
        read_joined(export, receipt=receipt)
    # Malformed receipts (wrong schema_version, missing/non-string/non-hex digests) are refused.
    for bad in (
        receipt | {"schema_version": "tier0.table2-event-enrichment-receipt.v1"},
        {k: v for k, v in receipt.items() if k != "schema_version"},
        receipt | {"enrichment_parquet_sha256": "not-hex"},
        receipt | {"events_parquet_sha256": 123},
    ):
        with pytest.raises(ValueError, match="malformed enrichment receipt"):
            read_joined(export, added, receipt=bad)

    digests = read_joined(export, added, receipt=receipt).inputs_sha256
    assert digests == {
        "events_parquet_sha256": receipt["events_parquet_sha256"],
        "enrichment_parquet_sha256": receipt["enrichment_parquet_sha256"],
    }
    # Another generation of the export at the same path: same event ids, another price.
    moved = [r | {"entry_price": 101.0} for r in rows]
    _write_pair(tmp_path / "second", moved)[0].replace(export)
    with pytest.raises(ValueError, match="not the files the enrichment receipt names"):
        read_joined(export, added, receipt=receipt)
    # Tampered enrichment digest is refused before DESCRIBE.
    with pytest.raises(ValueError, match="not the files the enrichment receipt names"):
        read_joined(export, added, receipt=receipt | {"enrichment_parquet_sha256": "0" * 64})


def test_only_a_fully_eligible_cell_earns_leverage_and_a_non_finite_mean_is_refused() -> None:
    def earned(mean: float, *, triggered: int = 16, promoted: bool = False) -> dq.Leverage:
        return dq.calibrate_leverage(
            tier=dq.T3, session="RTH", triggered=triggered, mean_bps_2x=mean, promoted=promoted
        )

    # The reviewer's probe: 16 triggers, not promoted. NaN and +Inf each earned 0.2581x.
    for bad in (float("nan"), float("inf"), float("-inf")):
        for promoted in (False, True):
            with pytest.raises(ValueError, match="finite"):
                earned(bad, promoted=promoted)
    unproven = earned(172.52)
    assert (unproven.calibrated_multiple, unproven.basis) == ("0.0000", "NOT_SIX_GATE_PROMOTED")
    few = earned(172.52, triggered=dq.MIN_EVENTS - 1, promoted=True)
    assert (few.calibrated_multiple, few.basis) == ("0.0000", "SCARCE_EVENTS")
    losing = earned(-1.0, promoted=True)
    assert (losing.calibrated_multiple, losing.basis) == (
        "0.0000",
        "NO_POSITIVE_EDGE_AFTER_2X_COST",
    )
    full = earned(172.52, promoted=True)
    assert (full.calibrated_multiple, full.basis) == ("0.2581", "SIX_GATE_PROMOTED")
    # No basis other than full promotion may carry a multiple.
    for basis in ("NOT_SIX_GATE_PROMOTED", "SCARCE_EVENTS", "NO_POSITIVE_EDGE_AFTER_2X_COST"):
        with pytest.raises(ValidationError, match="without six-gate promotion"):
            dq.Leverage.model_validate(
                dict(ceiling="0.50", credibility_weight=0.5, calibrated_multiple="0.0001")
                | dict(basis=basis)
            )

    # One-sided evidence, the reviewer's second probe: sixteen decisions of one direction
    # alone have a positive mean after 2x cost and too few paths to be judged. They earn 0.
    for direction, move in (("LONG", 1.02), ("SHORT", 0.98)):
        rows = [
            r | {"exit_price": r["entry_price"] * move}
            for r in synthetic_events(16)
            if r["direction"] == direction and r["session"] == "RTH"
        ]
        score, _ = dq.build(rows, source="SYNTHETIC")
        cells = [c for c in score.cohorts if c.triggered]
        assert cells and sum(c.triggered for c in cells) == 16
        for cell in cells:
            assert {f.verdict for f in cell.falsification} == {"DISCARD_INSUFFICIENT_PATHS"}
            mean = cell.falsification[1].mean_bps
            assert mean is not None and mean > 0 and not cell.falsification[1].promoted
            assert cell.leverage.calibrated_multiple == "0.0000"
            assert cell.leverage.basis == "NOT_SIX_GATE_PROMOTED"


def test_a_known_loss_never_counts_as_a_preset_winner() -> None:
    missing = "UNCALIBRATED_MISSING_ENRICHED_EVIDENCE"

    def fitted(rows: list[dict[str, Any]]) -> dq.Preset:
        (preset,) = dq.build(rows, source="SYNTHETIC")[1].presets
        return preset

    # The reviewer's probe: sixteen losses, each carrying every calibration input.
    base = [r for r in synthetic_events(16) if r["direction"] == "LONG" and r["session"] == "RTH"]
    assert len(base) == 16 and all(r[col] is not None for r in base for col in dq.EVIDENCE)
    lost = fitted([r | {"hit_1r": False} for r in base])
    assert lost.status == missing and lost.calibration_metadata is None
    # Seven winners among the sixteen are short of evidence; eight calibrate, and count eight.
    assert fitted([r | {"hit_1r": i < 7} for i, r in enumerate(base)]).status == missing
    enough = fitted([r | {"hit_1r": i < 8} for i, r in enumerate(base)])
    assert enough.status == "CALIBRATED_SHADOW" and enough.calibration_metadata is not None
    assert enough.calibration_metadata.winners == 8
    # A REVERSAL row is judged on its own flag, `reversal_hit`.
    turns = [r for r in synthetic_events(16) if r["event_kind"] == "REVERSAL"][:16]
    assert len(turns) == 16 and len({(r["direction"], r["session"]) for r in turns}) == 1
    assert fitted([r | {"reversal_hit": False, "hit_1r": None} for r in turns]).status == missing
    won = fitted([r | {"reversal_hit": True, "hit_1r": None} for r in turns])
    assert won.calibration_metadata is not None and won.calibration_metadata.winners == 16


def test_the_l1_gate_replays_exactly_the_triggered_decisions() -> None:
    base = [r for r in synthetic_events(16) if r["direction"] == "LONG" and r["session"] == "RTH"]
    # A seventeenth decision in the same slice whose one-minute vote disagrees: no trigger.
    idle = base[0] | {"event_id": "LONG:RTH:idle", "mtf_1m": "SHORT"}
    rows = [*base, idle]
    events = [dq.Event.model_validate(r) for r in rows]
    assert [bool(dq.qualifies(e)) for e in events] == [True] * 16 + [False]
    feeds = {}
    for e in events:
        t = e.signal_bar_close_ns
        quotes = pl.DataFrame(
            {"t_ns": [t - 1_000_000, t + 10_000_000, e.label_end_ns]}
            | {"bp": [99.99] * 3, "ap": [100.01] * 3, "bs": [1.0] * 3, "as": [1.0] * 3}
        )
        trades = pl.DataFrame({"t_ns": [t + 20_000_000], "p": [99.99], "s": [20.0]})
        feeds[e.event_id] = (quotes, trades)
    for supplied in (feeds, {k: v for k, v in feeds.items() if k != idle["event_id"]}):
        (part,) = dq.build(rows, source="SYNTHETIC", l1_feeds=supplied)[0].slices
        assert (part.samples, part.triggered) == (17, 16)
        assert part.l1 is not None and part.l1.orders_evaluated == part.l1.passive_fills == 16
        # Sixteen of the seventeen ids were replayed and the nine conditions hold on them.
        # The gate is blocked all the same, for want of the shared eligibility check.
        for f in part.falsification:
            _blocked(f, "MET")
    # A triggered decision without its feed leaves no replay at all.
    short = {k: v for k, v in feeds.items() if k != base[3]["event_id"]}
    (part,) = dq.build(rows, source="SYNTHETIC", l1_feeds=short)[0].slices
    assert part.l1 is None
    for f in part.falsification:
        _blocked(f, "NO_L1_REPLAY")


def _long_rth(count: int = 16) -> list[dict[str, Any]]:
    rows = [
        r for r in synthetic_events(count) if r["direction"] == "LONG" and r["session"] == "RTH"
    ]
    assert len(rows) == count
    return rows


def _measured(found: list[dict[str, Any]]) -> dq.Metrics:
    return dq.metrics([dq.Event.model_validate(r) for r in found])


CONTROL = ("control_mean_bps_2x", "edge_vs_control_bps_2x", "edge_vs_control_hac_t")
PAIR_COUNTS = (
    "control_pairs", "control_at_exit", "control_after_exit", "control_without_managed_exit",
    "triggered_without_control", "control_refused",
)  # fmt: skip


def _pair_counts(m: dq.Metrics) -> tuple[int, ...]:
    return tuple(getattr(m, name) for name in PAIR_COUNTS)


def _headline(m: dq.Metrics) -> dq.Pairing:
    return dq.Pairing(pairs=m.control_pairs, **{name: getattr(m, name) for name in CONTROL})


def test_a_decision_without_its_control_is_counted_and_stays_in_every_other_number() -> None:
    rows = _long_rth()
    no_control = {"delayed_entry_ns": None, "delayed_entry_price": None}
    gap = [r | (no_control if i == 5 else {}) for i, r in enumerate(rows)]

    full, part, rest = _measured(rows), _measured(gap), _measured(rows[:5] + rows[6:])
    # The control numbers are those of the fifteen decisions that have a control.
    for name in CONTROL:
        assert getattr(part, name) == getattr(rest, name) is not None
        assert getattr(part, name) != getattr(full, name)
    assert _pair_counts(full) == (16, 0, 0, 0, 0, 0) and _pair_counts(part) == (15, 0, 0, 0, 1, 0)
    assert part.status == full.status == "CALIBRATED"
    # Every other number is still the sixteen's.
    for name in dq.Metrics.model_fields:
        if name not in (*CONTROL, *PAIR_COUNTS, "control_timing_sensitivity"):
            assert getattr(part, name) == getattr(full, name), name
    scored, holed = (dq.build(found, source="SYNTHETIC")[0] for found in (rows, gap))
    for a, b in zip(scored.cohorts, holed.cohorts, strict=True):
        assert (a.triggered, a.falsification, a.leverage) == (
            b.triggered,
            b.falsification,
            b.leverage,
        )
    assert sum(c.metrics.triggered_without_control for c in holed.cohorts) == 1
    # With no control at all there is no control number, and the count says why.
    none = _measured([r | no_control for r in rows])
    assert [getattr(none, name) for name in CONTROL] == [None] * 3
    assert _pair_counts(none) == (0, 0, 0, 0, 16, 0) and none.status != "CALIBRATED"


def test_a_late_entry_is_paired_only_when_it_is_strictly_before_the_managed_exit() -> None:
    rows = _long_rth()
    # As generated: the control enters at +2 minutes and the exit is stamped at +3 minutes.
    assert all(r["delayed_entry_ns"] + dq.MINUTE == r["exit_ns"] for r in rows)
    assert {dq.control_state(dq.Event.model_validate(r)) for r in rows} == {"EXECUTABLE"}

    def exit_at(row: dict[str, Any], minutes: int) -> dict[str, Any]:
        return row | {"exit_ns": row["signal_bar_close_ns"] + minutes * dq.MINUTE}

    # One decision exits at the control's own clock, one a minute before it. Prices are
    # untouched, so only the timestamps decide which pairs count.
    at, after = 3, 7
    moved = [
        exit_at(r, 2) if i == at else exit_at(r, 1) if i == after else r for i, r in enumerate(rows)
    ]
    states = [dq.control_state(dq.Event.model_validate(r)) for r in moved]
    assert states[at] == "AT_EXIT" and states[after] == "AFTER_EXIT"
    assert states.count("EXECUTABLE") == 14
    # A control one minute before the exit is executable; the exit instant itself is not.
    assert dq.control_state(dq.Event.model_validate(exit_at(rows[0], 3))) == "EXECUTABLE"
    assert dq.control_state(dq.Event.model_validate(exit_at(rows[0], 2))) == "AT_EXIT"
    assert dq.control_state(dq.Event.model_validate(exit_at(rows[0], 0))) == "AFTER_EXIT"

    found = _measured(moved)
    assert _pair_counts(found) == (14, 1, 1, 0, 0, 0)
    without = lambda *dropped: [r for i, r in enumerate(rows) if i not in dropped]  # noqa: E731
    # The headline is the fourteen executable pairs, and it differs from all sixteen.
    assert _headline(found) == _headline(_measured(without(at, after)))
    assert _headline(found) != _headline(_measured(rows))
    # The three specifications side by side: all pairs as before this rule, an exit at the
    # control's clock allowed, and the committed rule.
    spec = found.control_timing_sensitivity
    assert spec.all_pairs == _headline(_measured(rows)) and spec.all_pairs.pairs == 16
    assert spec.exit_at_or_after_control_entry == _headline(_measured(without(after)))
    assert spec.exit_at_or_after_control_entry.pairs == 15
    assert spec.exit_after_control_entry == _headline(found)
    # The mean of all sixteen, by hand, is what the all-pairs specification states.
    cost = 2 * float(dq.COST_BPS)
    early = [(r["exit_price"] / r["entry_price"] - 1) * 10_000 - cost for r in rows]
    late = [(r["exit_price"] / r["delayed_entry_price"] - 1) * 10_000 - cost for r in rows]
    assert spec.all_pairs.control_mean_bps_2x == pytest.approx(sum(late) / 16)
    assert spec.all_pairs.edge_vs_control_bps_2x == pytest.approx((sum(early) - sum(late)) / 16)
    # Nothing but the control numbers moves: the decision itself is scored either way.
    for name in dq.Metrics.model_fields:
        if name not in (*CONTROL, *PAIR_COUNTS, "control_timing_sensitivity"):
            assert getattr(found, name) == getattr(_measured(rows), name), name
    # A late entry is never priced on a pair the rule does not count as a control at all.
    gone = dq.Event.model_validate(rows[0] | {"delayed_entry_ns": None})
    assert dq.returns(gone, 2, delayed=True) is None and dq.returns(gone, 2) is not None


def test_a_control_needs_its_clock_and_its_price_or_the_pair_is_not_counted() -> None:
    rows = _long_rth()
    rest = _measured(rows[:5] + rows[6:])
    assert _pair_counts(rest) == (15, 0, 0, 0, 0, 0)
    # The reviewer's case, its mirror, and a clock inside the window at the wrong minute.
    broken = {
        "a price without its clock": {"delayed_entry_ns": None},
        "a clock without its price": {"delayed_entry_price": None},
        "a clock one minute early": {
            "delayed_entry_ns": rows[5]["signal_bar_close_ns"] + dq.MINUTE
        },
    }
    for name, patch in broken.items():
        odd = dq.Event.model_validate(rows[5] | patch)
        assert dq.control_state(odd) == "REFUSED", name
        assert dq.returns(odd, 2, delayed=True) is None, name
        found = _measured([r | (patch if i == 5 else {}) for i, r in enumerate(rows)])
        # The pair is not counted, it is not mistaken for a missing bar, and the other
        # fifteen still give a mean and a t statistic.
        assert _pair_counts(found) == (15, 0, 0, 0, 0, 1), name
        for number in CONTROL:
            assert getattr(found, number) == getattr(rest, number) is not None, (name, number)
        assert found.control_timing_sensitivity.all_pairs.pairs == 15, name
    # Half-exit (price without exit clock, or clock without price) is REFUSED.
    half_exit = dq.Event.model_validate(rows[5]).model_copy(update={"exit_ns": None})
    assert dq.control_state(half_exit) == "REFUSED"
    # Neither exit clock nor exit price on a historical row is NO_MANAGED_EXIT.
    no_exit = dq.Event.model_validate(rows[5]).model_copy(
        update={"exit_ns": None, "exit_price": None}
    )
    assert dq.control_state(no_exit) == "NO_MANAGED_EXIT"
    assert dq.returns(no_exit, 2, delayed=True) is None
    # No clock and no price is a decision without a control bar: counted, not refused.
    bare = dq.Event.model_validate(
        rows[5] | {"delayed_entry_ns": None, "delayed_entry_price": None}
    )
    assert dq.control_state(bare) == "NO_CONTROL_BAR"


def _feed(e: dq.Event, *, last_quote_ns: int | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Quotes and one trade on which a passive buy sent at the signal fills in full."""
    t = e.signal_bar_close_ns
    last = e.label_end_ns if last_quote_ns is None else last_quote_ns
    quotes = pl.DataFrame(
        {"t_ns": [t - 1_000_000, t + 10_000_000, last]}
        | {"bp": [99.99] * 3, "ap": [100.01] * 3, "bs": [1.0] * 3, "as": [1.0] * 3}
    )
    return quotes, pl.DataFrame({"t_ns": [t + 20_000_000], "p": [99.99], "s": [20.0]})


def _earning() -> tuple[list[dict[str, Any]], list[dq.Event]]:
    """Sixteen triggered LONG decisions with a positive mean after 2x cost.

    The one tier cell they fill has enough triggers and a positive edge, so the only basis
    left for its leverage is whether it was promoted.
    """
    rows = [r | {"exit_price": r["entry_price"] * 1.02} for r in _long_rth()]
    return rows, [dq.Event.model_validate(r) for r in rows]


def _unpromoted(cell: dq.Cohort) -> None:
    assert cell.triggered == 16
    mean = cell.falsification[1].mean_bps
    assert mean is not None and mean > 0
    assert (cell.leverage.basis, cell.leverage.calibrated_multiple) == (
        "NOT_SIX_GATE_PROMOTED",
        "0.0000",
    )


def test_a_feed_that_meets_all_nine_conditions_leaves_gate_1_closed_and_earns_nothing() -> None:
    rows, events = _earning()
    feeds = {e.event_id: _feed(e) for e in events}
    score, _ = dq.build(rows, source="SYNTHETIC", l1_feeds=feeds)
    (part,) = score.slices
    (cell,) = score.cohorts
    # The replay is complete: sixteen orders, sixteen full fills, a markout near +1 bps.
    assert part.l1 is not None and part.l1.side == "BUY"
    assert (part.l1.orders_evaluated, part.l1.passive_orders_submitted) == (16, 16)
    assert (part.l1.passive_fills, part.l1.partial_fills) == (16, 0)
    assert part.l1.markout_bps >= -20.0
    for f in part.falsification:
        _blocked(f, "MET")
    # A tier cell is never replayed against L1, with or without feeds.
    for f in cell.falsification:
        _blocked(f, "NO_L1_REPLAY")
    _unpromoted(cell)
    # The published document names the missing shared check apart from a missing replay.
    doc = score.model_dump(mode="json")
    answer = {"eligible": False, "reason": BLOCKED}
    assert [f["gate1"] for f in doc["slices"][0]["falsification"]] == [
        {"own_conditions": "MET", "shared_eligibility": answer}
    ] * 2
    assert [f["gate1"] for f in doc["cohorts"][0]["falsification"]] == [
        {"own_conditions": "NO_L1_REPLAY", "shared_eligibility": answer}
    ] * 2
    # The same record handed straight to the gate, and one that only claims the nine.
    claimed = dq.L1(
        side="BUY",
        orders_evaluated=16,
        passive_orders_submitted=16,
        passive_fills=16,
        partial_fills=0,
        markout_bps=1.0,
    )
    for record in (part.l1, claimed):
        for cost in (1, 2):
            _blocked(dq.falsification(events, record, cost), "MET")


def test_a_tape_that_ends_before_the_markout_horizon_leaves_gate_1_closed() -> None:
    from tier0_sota.research import evaluate_hftbacktest_queue_markout

    rows, events = _earning()
    # Quotes stop one second after the signal. The markout horizon asked for is the label
    # window, three minutes.
    second = 10**9
    short = {e.event_id: _feed(e, last_quote_ns=e.signal_bar_close_ns + second) for e in events}
    assert all(e.label_end_ns - e.signal_bar_close_ns == 3 * dq.MINUTE for e in events)
    # Straight to research, past this module's own tape check, with the full horizon asked
    # for. Whatever research reports for such a tape, the gate stays closed and the reason
    # is the missing shared check: this module does not judge the horizon itself.
    fills = [
        dq.research_l1_fill(
            evaluate_hftbacktest_queue_markout(
                *short[e.event_id],
                symbol=e.symbol,
                side="BUY",
                entry_ts_ns=e.signal_bar_close_ns,
                horizon_ns=e.label_end_ns - e.signal_bar_close_ns,
            )
        )
        for e in events
    ]
    marks = [mark for _, _, mark in fills if mark is not None]
    record = (
        dq.L1(
            side="BUY",
            orders_evaluated=len(events),
            passive_orders_submitted=sum(sent for sent, _, _ in fills),
            partial_fills=sum(partial for _, partial, _ in fills),
            passive_fills=len(marks),
            markout_bps=sum(marks) / len(marks),
        )
        if marks
        else None
    )
    for cost in (1, 2):
        f = dq.falsification(events, record, cost)
        assert not f.gates.hftbacktest_l1_markout and not f.promoted
        assert f.gate1.shared_eligibility.reason == BLOCKED
    # Through the build, this module's existing tape check refuses the feed: no replay.
    score, _ = dq.build(rows, source="SYNTHETIC", l1_feeds=short)
    (part,) = score.slices
    (cell,) = score.cohorts
    assert part.l1 is None
    for f in (*part.falsification, *cell.falsification):
        _blocked(f, "NO_L1_REPLAY")
    _unpromoted(cell)


def test_no_open_gate_1_and_no_promotion_can_be_validated_published_or_read_back(
    tmp_path: Path,
) -> None:
    rows, _ = _earning()
    score, _ = dq.build(rows, source="SYNTHETIC")
    doc = score.model_dump(mode="json")
    cell = doc["cohorts"][0]
    block = cell["falsification"][0]
    six = dict.fromkeys(block["gates"], True)
    assert len(six) == 6
    # A falsification block that says more than the shared check allows is not a document.
    for patch in (
        {"gates": six, "promoted": True},
        {"promoted": True},
        {"gates": block["gates"] | {"hftbacktest_l1_markout": True}},
    ):
        with pytest.raises(ValidationError):
            dq.Falsification.model_validate(block | patch)
    met = {"own_conditions": "MET", "shared_eligibility": block["gate1"]["shared_eligibility"]}
    eligible = {
        "own_conditions": "MET",
        "shared_eligibility": {"eligible": True, "reason": BLOCKED},
    }
    for gate1, message in ((met, "Gate 1"), (eligible, "eligible")):
        with pytest.raises(ValidationError, match=message):
            dq.Falsification.model_validate(
                block | {"gates": six, "promoted": True, "gate1": gate1}
            )
    # All six open but not promoted, or promoted without them, is refused as well.
    assert dq.Falsification.model_validate(block | {"gate1": met}).gate1.own_conditions == "MET"
    # A cell that claims the promoted basis, with or without a multiple, or without gates.
    earned = {"basis": "SIX_GATE_PROMOTED", "calibrated_multiple": "0.2581"}
    for patch in (
        {"leverage": cell["leverage"] | {"basis": "SIX_GATE_PROMOTED"}},
        {"leverage": cell["leverage"] | earned},
        {"leverage": cell["leverage"] | earned, "falsification": []},
        {"leverage": cell["leverage"] | earned, "falsification": cell["falsification"][:1]},
        {"leverage": cell["leverage"] | {"calibrated_multiple": "0.2581"}},
    ):
        with pytest.raises(ValidationError):
            dq.Cohort.model_validate(cell | patch)
    assert dq.Cohort.model_validate(cell) == score.cohorts[0]

    # publish: a scorecard altered in memory, past the constructors, is refused and no
    # file appears. The promoted leverage itself comes from the arithmetic's own function.
    promoted = dq.calibrate_leverage(
        tier=dq.T2, session="RTH", triggered=16, mean_bps_2x=172.52, promoted=True
    )
    assert (promoted.basis, promoted.calibrated_multiple) == ("SIX_GATE_PROMOTED", "1.0323")
    open_block = (
        score.cohorts[0]
        .falsification[0]
        .model_copy(update={"gates": dq.Gates.model_validate(six), "promoted": True})
    )
    for altered in (
        score.cohorts[0].model_copy(update={"leverage": promoted}),
        score.cohorts[0].model_copy(update={"falsification": [open_block, open_block]}),
    ):
        forged = score.model_copy(update={"cohorts": [altered]})
        with pytest.raises(ValidationError):
            dq.publish(tmp_path / "forged.json", forged, schema_dir=SCHEMAS)
        assert not (tmp_path / "forged.json").exists()

    # verify: a published scorecard edited by hand, its SHA-256 sidecar made to match.
    path = tmp_path / "scorecard.json"
    dq.publish(path, score, schema_dir=SCHEMAS)
    assert dq.verify(path, schema_dir=SCHEMAS, expected_schema=score.schema_version) == score
    for edit in (
        {"falsification": [block | {"gates": six, "promoted": True}] * 2},
        {"leverage": cell["leverage"] | earned},
    ):
        payload = json.dumps(doc | {"cohorts": [cell | edit]}).encode()
        path.write_bytes(payload)
        path.with_name(path.name + ".sha256").write_text(hashlib.sha256(payload).hexdigest())
        with pytest.raises(ValidationError):
            dq.verify(path, schema_dir=SCHEMAS, expected_schema=score.schema_version)


def test_nothing_but_a_change_of_code_at_the_seam_reopens_gate_1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows, events = _earning()
    feeds = {e.event_id: _feed(e) for e in events}
    (part,) = dq.build(rows, source="SYNTHETIC", l1_feeds=feeds)[0].slices
    for f in part.falsification:
        _blocked(f, "MET")

    # No input reaches the answer: the seam takes no argument and reads no name but its
    # own answer type, and that type holds one value.
    assert not inspect.signature(dq.shared_gate1_eligibility).parameters
    for name, value in (("eligible", False), ("reason", BLOCKED)):
        assert get_args(dq.SharedGate1Eligibility.model_fields[name].annotation) == (value,)
    for claim in ({"eligible": True, "reason": BLOCKED}, {"eligible": False, "reason": "OK"}):
        with pytest.raises(ValidationError):
            dq.SharedGate1Eligibility.model_validate(claim)
    published = dq.canonical_schema(dq.Scorecard.model_fields["schema_version"].default)
    answer = published["$defs"]["SharedGate1Eligibility"]["properties"]
    assert answer["eligible"]["const"] is False and answer["reason"]["const"] == BLOCKED
    tree = ast.parse(Path(dq.__file__).read_text())
    functions = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
    (seam,) = [n for n in tree.body if getattr(n, "name", "") == "shared_gate1_eligibility"]
    assert {n.id for n in ast.walk(seam) if isinstance(n, ast.Name)} == {"SharedGate1Eligibility"}
    branching = (ast.If, ast.IfExp, ast.Attribute, ast.Subscript, ast.Compare, ast.BoolOp)
    assert not [n for n in ast.walk(seam) if isinstance(n, branching)]

    # No parameter: the entry points take what they took before the block.
    for function, names in (
        (dq.build, ["rows", "source", "l1_feeds", "n_trials_total"]),
        (dq.falsification, ["rows", "l1", "cost", "n_trials_total"]),
        (dq.own_gate1_conditions, ["rows", "l1"]),
        (dq.replay_l1, ["rows", "feeds"]),
    ):
        assert list(inspect.signature(function).parameters) == names
    # No environment variable is read anywhere in the module.
    assert not [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute) and n.attr in {"environ", "getenv"}
    ]

    # One caller each: the seam is asked by `falsification` alone, and the promoted leverage
    # arithmetic is reached from `_cohort` alone, with the two blocks' own `promoted`.
    def callers(name: str) -> list[tuple[str, ast.Call]]:
        return [
            (function.name, node)
            for function in functions
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
        ]

    assert [function for function, _ in callers("shared_gate1_eligibility")] == ["falsification"]
    ((function, call),) = callers("calibrate_leverage")
    (flag,) = [k.value for k in call.keywords if k.arg == "promoted"]
    assert function == "_cohort"
    assert ast.unparse(flag) == "gates[0].promoted and gates[1].promoted"
    for folder in ("src", "scripts"):
        for file in (REPO / folder).rglob("*.py"):
            if file != Path(dq.__file__):
                assert "calibrate_leverage" not in file.read_text(), file

    # A seam patched to hand back an answer made past validation opens nothing: the answer
    # is validated again where it is recorded.
    forged = dq.SharedGate1Eligibility.model_construct(eligible=True, reason=BLOCKED)
    monkeypatch.setattr(dq, "shared_gate1_eligibility", lambda: forged)
    with pytest.raises(ValidationError):
        dq.build(rows, source="SYNTHETIC", l1_feeds=feeds)


def test_historical_rows_carry_no_managed_exit() -> None:
    # Exact partition of Event fields between historical inputs and assumed-path fields.
    assert set(dq.HISTORICAL_EVENT_FIELDS) | set(dq.ASSUMED_PATH_FIELDS) == set(
        dq.Event.model_fields
    )
    assert not (set(dq.HISTORICAL_EVENT_FIELDS) & set(dq.ASSUMED_PATH_FIELDS))

    clean = _clean_rows(_long_rth(48))
    score, presets = dq.build(clean, source="TABLE2")
    assert score.source == presets.source == "TABLE2"
    (part,) = score.slices
    (cell,) = score.cohorts
    assert part.metrics.status == dq.UNAVAILABLE
    assert part.metrics.control_without_managed_exit == 48
    assert part.metrics.control_pairs == 0
    for name in dq.FILL_DERIVED_METRICS:
        assert getattr(part.metrics, name) is None, name
    assert part.metrics.trigger_precision == pytest.approx(2 / 3)
    assert part.metrics.disarm_precision is None
    assert part.risk_monitoring.mode == "SHADOW_ONLY"
    for f in (*part.falsification, *cell.falsification):
        assert f.verdict == dq.UNAVAILABLE
        assert f.n_trades == 0 and f.mean_bps is None and not f.promoted
    assert (cell.leverage.basis, cell.leverage.calibrated_multiple) == (dq.UNAVAILABLE, "0.0000")
    assert all(p.status == dq.UNAVAILABLE and p.stage_kwargs is None for p in presets.presets)

    # Every assumed-path field is refused when source="TABLE2".
    for field in sorted(dq.ASSUMED_PATH_FIELDS):
        bad_row = clean[0] | {field: _long_rth()[0][field]}
        if bad_row[field] is None:
            bad_row[field] = 1
        with pytest.raises(
            ValueError, match="TABLE2 rows cannot carry|managed outcome without its exit clock"
        ):
            dq.build([bad_row, *clean[1:]], source="TABLE2")

    # Scorecard and Presets models refuse non-UNAVAILABLE fill-derived outputs on TABLE2.
    syn_score, syn_presets = dq.build(synthetic_events(), source="SYNTHETIC")
    with pytest.raises(ValidationError, match="TABLE2 metrics"):
        dq.Scorecard.model_validate(syn_score.model_dump(mode="json") | {"source": "TABLE2"})
    with pytest.raises(ValidationError, match="TABLE2 preset"):
        dq.Presets.model_validate(syn_presets.model_dump(mode="json") | {"source": "TABLE2"})

    # No assumed-path replay helper remains in the enrichment module.
    from tier0_sota import table2_event_enrichment as enrich

    assert not hasattr(enrich, "replay_exit")
    assert not hasattr(enrich, "_winner_noise")
    assert not (set(enrich.ENRICHMENT_SCHEMA) & set(dq.ASSUMED_PATH_COLUMNS))


def test_displayed_verdict_and_mixed_return_guards() -> None:
    rows = _long_rth()
    score, _ = dq.build(rows, source="SYNTHETIC")
    block = score.cohorts[0].falsification[0].model_dump(mode="json")
    five = {k: (k != "hftbacktest_l1_markout") for k in block["gates"]}
    # Research gates 2-6 all open while Gate 1 stays closed requires DISCARD_GATE1_CLOSED.
    valid = dq.Falsification.model_validate(
        block | {"gates": five, "promoted": False, "verdict": "DISCARD_GATE1_CLOSED"}
    )
    assert valid.verdict == "DISCARD_GATE1_CLOSED" and not valid.promoted
    # Stating PROMOTE while promoted=False is refused.
    with pytest.raises(ValidationError, match="verdict PROMOTE requires six-gate promoted=True"):
        dq.Falsification.model_validate(
            block | {"gates": five, "promoted": False, "verdict": "PROMOTE"}
        )
    # Stating DISCARD_GATE1_CLOSED when not all five research gates are open is refused.
    with pytest.raises(ValidationError, match="DISCARD_GATE1_CLOSED"):
        dq.Falsification.model_validate(block | {"verdict": "DISCARD_GATE1_CLOSED"})
    # Stating MANAGED_EXIT_UNAVAILABLE with non-zero trades or non-null stats is refused.
    with pytest.raises(ValidationError, match="MANAGED_EXIT_UNAVAILABLE"):
        dq.Falsification.model_validate(block | {"verdict": dq.UNAVAILABLE})

    # Finding 4 (D2): mixed exit availability raises inside falsification().
    events = [dq.Event.model_validate(r) for r in rows]
    mixed = [events[0].model_copy(update={"exit_ns": None, "exit_price": None}), *events[1:]]
    with pytest.raises(ValueError, match="triggered decisions carry no return"):
        dq.falsification(mixed, None, 1)


def test_the_reconciled_public_display_evidence_and_provenance() -> None:
    evidence_dir = REPO / "docs/evidence/prewall-early-entry"
    ev_path = evidence_dir / "evidence.json"
    sens_path = evidence_dir / "favorable_first_sensitivity.json"
    wall_path = evidence_dir / "data_wall_receipt.json"
    note_path = evidence_dir / "run-20261202.md"

    ev = json.loads(ev_path.read_text())
    sens = json.loads(sens_path.read_text())
    wall = json.loads(wall_path.read_text())
    note = note_path.read_text()

    assert hashlib.sha256(ev_path.read_bytes()).hexdigest() == (
        "69dadc9f3fe46c2557e71c048756a53675591f46db699602cdd24f5c0b6a02fd"
    )
    assert hashlib.sha256(sens_path.read_bytes()).hexdigest() == (
        "d5d201222cb275bdfa37fb94e57ade097ef3997a67c52a34c807ef53d6a392b5"
    )
    assert hashlib.sha256(wall_path.read_bytes()).hexdigest() == (
        "c5eb84125fb4b48185f4ac696a2dce429fbdcaaead4cc0c9836c3f12dd7d911b"
    )
    assert hashlib.sha256(note_path.read_bytes()).hexdigest() == (
        "45b726f13ac9dd1f4edc3b55a2ae8b4b043e9b26455865dd4115c20b119276a8"
    )

    assert wall["round4_provenance_annotation"]["format"] == "public_display_projection.v1"
    assert ev["public_display_projection"]["format"] == "public_display_projection.v1"
    assert sens["public_display_projection"]["format"] == "public_display_projection.v1"
    assert len(ev["receipt"]["code_files_sha256"]) == 20
    assert len(sens["receipt"]["code_files_sha256"]) == 20
    assert ev["promotion_eligible"] is False
    assert "withheld" in note.lower()

    # v2 schemas contrast with v1: no v1 schema files remain in schemas/.
    assert not list(SCHEMAS.glob("*decision_quality_scorecard.v1*"))
    assert not list(SCHEMAS.glob("*lossless_24x5_preset_calibration.v1*"))
    assert set(dq.SCHEMA_FILES) == {
        "tier0.decision-quality-scorecard.v2",
        "tier0.lossless-24x5-preset-calibration.v2",
    }
