from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from scripts.build_decision_quality_and_24x5_preset_manifest import (
    SCHEMAS,
    read_events,
    synthetic_events,
)

from tier0_sota import decision_quality_calibration as dq


@pytest.fixture(scope="module")
def manifests() -> tuple[dq.Scorecard, dq.Presets]:
    return dq.build(synthetic_events(), source="SYNTHETIC")


@pytest.mark.parametrize("bad", [dq.FIT_NS + 1, dq.FIT_NS + dq.MINUTE, "2026-10-02", True])
def test_cutoff_before_access(bad: object) -> None:
    class NoOutcome(dict[str, Any]):
        def __getitem__(self, key: str) -> Any:
            assert key in {"signal_bar_close_ns", "label_end_ns"}
            return super().__getitem__(key)

    assert dq.fit_ns(dq.FIT_NS) == dq.FIT_NS
    with pytest.raises(ValueError, match="inside FIT"):
        dq.build([NoOutcome(signal_bar_close_ns=dq.FIT_NS - 1, label_end_ns=bad)], source="TABLE2")


@pytest.mark.parametrize(
    "field,bad",
    [
        ("high", None),
        ("volume", float("nan")),
        ("open", float("inf")),
        ("high", 98.0),
        ("close", 0.0),
        ("volume", -1.0),
    ],
)
def test_bad_bars(field: str, bad: object) -> None:
    bar = dict(close_ns=dq.FIT_NS, open=100.0, high=102.0, low=99.0, close=101.0, volume=10.0)
    assert dq.natr_at_close([bar, bar], 1) == dq.natr_at_close([bar], 1)
    with pytest.raises(ValueError):
        dq.canonical_bars([bar | {field: bad}])
    with pytest.raises(ValueError, match="conflicting duplicate"):
        dq.canonical_bars([bar, bar | {"volume": 20.0}])


def test_metrics_direction_and_native_backbone(manifests: tuple[dq.Scorecard, dq.Presets]) -> None:
    score, presets = manifests
    assert len(score.slices) == len(presets.presets) == 8
    assert score.nautilus_pilot.installed_nautilus == "2.0.0rc9"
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
        assert m.disarm_precision == pytest.approx(0.6)
        assert m.stop_first_rate == pytest.approx(1 / 3)
        assert s.risk_monitoring.mode == "SHADOW_ONLY"
        assert s.risk_monitoring.threshold is not None
        assert s.risk_monitoring.reference_ucb is not None
        assert s.risk_monitoring.online_lcb is not None
        assert s.risk_monitoring.harmful_shift_detected is False
        for f in s.falsification:
            assert (f.cpcv_splits, f.cpcv_oos_paths, f.cpcv_min_samples) == (56, 21, 48)
            assert not f.promoted and not f.gates.hftbacktest_l1_markout
    assert {s.direction for s in score.slices if s.kind == "REVERSAL"} == {"LONG", "SHORT"}
    assert {s.direction for s in score.slices if s.kind == "REENTRY"} == {"LONG", "SHORT"}
    assert all(
        set(labels) == {"kind", "direction", "session", "cost_mult"}
        for _, labels, _ in dq.gauge_points(score)
    )


def test_weak_or_late_features_cannot_trigger() -> None:
    first, *rest = synthetic_events(1)
    assert dq.qualifies(dq.Event.model_validate(first)) is True
    for patch in (
        {"mtf_1h": "SHORT"},
        {"trf_session": "2026-09-28"},
        {"volume_buildup_ratio": 1.99},
    ):
        assert dq.qualifies(dq.Event.model_validate(first | patch)) is False
    for row in rest:
        if row["event_kind"] in {"REVERSAL", "REENTRY"}:
            assert dq.qualifies(dq.Event.model_validate(row | {"brk_idx": 12})) is False
            assert dq.qualifies(dq.Event.model_validate(row | {"cooldown_bars": 3})) is False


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
    assert dq.falsification(rows, actual, 1).gates.hftbacktest_l1_markout
    assert dq.replay_l1(rows, {}) is None
    first = rows[0].event_id
    q, t = feeds[first]
    for bad in (q.head(0), q.drop("bp"), q.with_columns(pl.lit(float("nan")).alias("bp"))):
        assert dq.replay_l1(rows, feeds | {first: (bad, t)}) is None
    assert dq.replay_l1(rows, {first: (q, t)}) is None
    for evidence in (
        None,
        actual.model_copy(update={"partial_fills": 1}),
        actual.model_copy(update={"markout_bps": float("nan")}),
    ):
        assert not dq.falsification(rows, evidence, 2).gates.hftbacktest_l1_markout


def test_real_stage_contract_and_selector(manifests: tuple[dq.Scorecard, dq.Presets]) -> None:
    from scripts.nautilus_mcp_server import stage_semi_auto_order_preset

    _, presets = manifests
    for p in presets.presets:
        top = p.stage_kwargs
        meta = p.calibration_metadata
        assert top is not None and meta is not None
        stage = stage_semi_auto_order_preset(**top.model_dump())
        assert (
            stage["ok"] and not stage["semi_auto_confirmed"] and not stage["live_execution_enabled"]
        )
        assert stage["order_type"] == ("STOP_MARKET" if p.session == "RTH" else "STOP_LIMIT")
        assert meta.outside_hours_extended_hours == (p.session != "RTH")
        assert "min_trailing_pct" not in top.preset.model_dump()
        assert meta.min_trailing_pct == "0.0070"
        real = presets.model_copy(update={"source": "TABLE2"})
        keys = dict(
            symbol=p.symbol,
            direction=p.direction,
            session=p.session,
            liq_cohort=p.liq_cohort,
            natr_pit="0.02",
            spread_bps="5",
            asof_ns=dq.FIT_NS,
        )
        assert dq.select_preset(real, **keys) is not None
        assert dq.select_preset(presets, **keys) is None
        assert dq.select_preset(real, **(keys | {"spread_bps": "100"})) is None
        assert dq.select_preset(real, **(keys | {"asof_ns": p.last_evidence_ns - 1})) is None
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
    base = {k: v for k, v in row.items() if dq.Event.model_fields[k].is_required()}
    seal = dict(
        trade_date=date(2026, 10, 1),
        window="FIT",
        wall_date=date(2026, 10, 15),
        fit_end_date=date(2026, 10, 1),
        label_truncated_at_wall=False,
    )
    path = tmp_path / "table2.parquet"
    pl.DataFrame([base | seal]).write_parquet(path)
    s, p = dq.build(read_events(path), source="TABLE2")
    assert s.slices[0].metrics.status == dq.MISSING
    assert s.slices[0].metrics.mfe_capture_ratio is None
    assert p.presets[0].stage_kwargs is None
    pl.DataFrame([row | seal]).write_parquet(path)
    assert (
        dq.build(read_events(path), source="TABLE2")[0].slices[0].metrics.edge_vs_control_bps_2x
        is not None
    )
    # Deliberately omit all outcomes so date rejection must beat projection validation.
    for patch in ({"trade_date": date(2026, 10, 2)}, {"label_end_ns": dq.FIT_NS + 1}):
        pl.DataFrame(
            [seal | {"signal_bar_close_ns": dq.FIT_NS - 1, "label_end_ns": dq.FIT_NS} | patch]
        ).write_parquet(path)
        with pytest.raises(ValueError, match="inside FIT|non-FIT Table-2"):
            read_events(path)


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


def test_cli_synthetic_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "scanner"))
    dest = tmp_path / "output"
    script = SCHEMAS.parent / "scripts/build_decision_quality_and_24x5_preset_manifest.py"
    result = subprocess.run(
        [sys.executable, str(script), "--synthetic-smoke", "--output-dir", str(dest)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.count("schema errors=0") == 2
    assert "holdout outcome reads=0 broker calls=0" in result.stdout


def test_mlflow_explicit_local_only(tmp_path: Path) -> None:
    assert dq.log_local_mlflow(tmp_path / "absent.json") is None
    with pytest.raises(ValueError, match="explicit local"):
        dq.log_local_mlflow(tmp_path / "absent.json", tracking_uri="http://127.0.0.1:5000")
