"""Comprehensive offline test suite for paper_jev_shadow_advisor.py (Wave 45 / ADR-0048).

Covers every safety lock, ADR-0048 provenance rule, Track-1/Track-2 isolation, CPCV PBO / DSR
promotion lock, causal PIT clock, exact Decimal calibration/Brier/ECE/entropy math, live PR #465
``evals.jev_decision_engine.HistoricalPriorShiftCalibrator`` duck-typed interoperability,
concurrent descriptor-pinned atomic JSONL persistence, secret scrubbing, ``python -O`` parity,
and regression tests for every P0/P1/P2 finding from OpenAI ``gpt-6.3-astra`` Round 1 review.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import Decimal as D
from pathlib import Path
from typing import Any, cast

import pytest
from evals import jev_decision_engine as jde

from tier0_sota import paper_jev_shadow_advisor as mod

ROOT = Path(__file__).resolve().parent.parent
RISK_SHA = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
T1, T2 = mod.TRACK_1_CATALYST_IGNITION, mod.TRACK_2_TECHNICAL_IGNITION
T_CAL = datetime(2026, 9, 15, 13, 30, tzinfo=UTC)
T_SIG = T_CAL + timedelta(minutes=5)
ENV = {"LIVE_EXECUTION_ENABLED": "false", "PAPER_ONLY": "true", "ORDER_ELIGIBLE": "false"}


def _pass_ev(track: mod.TrackId = T1) -> mod.StatisticalPromotionEvidence:
    return mod.StatisticalPromotionEvidence(track, D("0.22"), D("0.97"), 64, 30)


def test_risk_kernel_sha_and_adr0048_provenance() -> None:
    assert hashlib.sha256((ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest() == RISK_SHA
    assert mod.DESIGNATED_PAPER_LANE_ID == "paper_jev_shadow_v1"
    assert mod.OFFICIAL_JEV_UPSTREAM_ORG == "github.com/typesafe-ai"
    assert mod.ADR0048_OFFICIAL_REFERENCES == (
        "arXiv:2611.26716v1",
        "OpenReview:H4YwGrbqLN",
        "arXiv:2612.04322v1",
    )
    assert mod.validate_official_jev_source("https://github.com/typesafe-ai/jev.git") == (
        "github.com/typesafe-ai/jev"
    )
    for bad in (
        "http://github.com/typesafe-ai/jev",
        "github.com/jev-ai/proxy",
        "https://thejevai.com",
        "github.com/typesafe-ai/../evil",
    ):
        with pytest.raises(ValueError):
            mod.validate_official_jev_source(bad)


@pytest.mark.parametrize(
    "bad_lane",
    [
        "",
        "live",
        "paper_LIVE_v1",
        "funded_v1",
        "prod_v1",
        "real_v1",
        "mainnet_v1",
        "paper_v2",
        None,
    ],
)
def test_rejects_live_funded_and_undesignated_lanes(bad_lane: Any) -> None:
    with pytest.raises(ValueError):
        mod.validate_lane_id(bad_lane)
    with pytest.raises(ValueError):
        mod.PaperJevSignalInput("s", "NVDA", T1, T_SIG, D("0.8"), lane_id=bad_lane)
    with pytest.raises(ValueError):
        mod.PaperJevShadowAdvisor(
            track_id=T1,
            calibrator=mod.PlattCalibrator(),
            last_calibration_utc=T_CAL,
            lane_id=bad_lane,
            env=ENV,
        )


def test_rejects_paper_false_order_eligible_true_and_env_bypass_p0_2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for kw in (
        {"paper_only": False},
        {"order_eligible": True},
        {"live_execution_enabled": True},
        {"semi_auto_confirmed": True},
    ):
        with pytest.raises(ValueError):
            mod.PaperJevShadowAdvisor(
                track_id=T1,
                calibrator=mod.PlattCalibrator(),
                last_calibration_utc=T_CAL,
                env=ENV,
                **cast(Any, kw),
            )
    for bad_env in (
        {"LIVE_EXECUTION_ENABLED": "true"},
        {"PAPER_ONLY": "false"},
        {"ORDER_ELIGIBLE": "true"},
        {"SEMI_AUTO_CONFIRMED": "true"},
    ):
        with pytest.raises(ValueError):
            mod.verify_paper_lane_safety(env=bad_env)

    # Astra P0-2 regression: setting LIVE_EXECUTION_ENABLED=true in os.environ MUST NOT be
    # bypassable by passing env={} or env={"LIVE_EXECUTION_ENABLED": "false"}.
    adv_clean = mod.PaperJevShadowAdvisor(
        track_id=T1, calibrator=mod.PlattCalibrator(), last_calibration_utc=T_CAL, env=ENV
    )
    sig_clean = mod.PaperJevSignalInput("s1", "NVDA", T1, T_SIG, D("0.85"))
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "true")
    for override in (None, {}, ENV):
        with pytest.raises(ValueError, match="LIVE_EXECUTION_ENABLED"):
            mod.verify_paper_lane_safety(env=override)
        with pytest.raises(ValueError, match="LIVE_EXECUTION_ENABLED"):
            mod.PaperJevShadowAdvisor(
                track_id=T1,
                calibrator=mod.PlattCalibrator(),
                last_calibration_utc=T_CAL,
                env=override,
            )
        with pytest.raises(ValueError, match="LIVE_EXECUTION_ENABLED"):
            adv_clean.evaluate_signal(sig_clean, env=override)
    with pytest.raises(ValueError, match="LIVE_EXECUTION_ENABLED"):
        mod.PaperJevSignalInput("s2", "NVDA", T1, T_SIG, D("0.85"))


@pytest.mark.parametrize(
    "bad", [True, False, float("nan"), float("inf"), D("NaN"), D("Infinity"), "NaN", "1_0", None]
)
def test_rejects_bool_and_non_finite_numerics(bad: Any) -> None:
    with pytest.raises(ValueError):
        mod.to_exact_decimal(bad, field_name="x")
    with pytest.raises(ValueError):
        mod.compute_binary_entropy(bad)
    with pytest.raises(ValueError):
        mod.PlattCalibrator.from_temperature(bad)
    with pytest.raises(ValueError):
        mod.PaperJevSignalInput("s", "AAPL", T1, T_SIG, bad)


def test_promotion_lock_and_unforgeable_gate_p0_1() -> None:
    ev_pbo = mod.StatisticalPromotionEvidence(T1, D("0.50"), D("0.98"), 50)
    ev_dsr = mod.StatisticalPromotionEvidence(T2, D("0.15"), D("0.9499"), 50)
    ev_missing = mod.StatisticalPromotionEvidence(T1, None, None, 0)
    ev_ok = mod.StatisticalPromotionEvidence(T2, D("0.4999"), D("0.95"), 40, 30)

    r_pbo = mod.evaluate_paper_promotion_gate(ev_pbo)
    r_dsr = mod.evaluate_paper_promotion_gate(ev_dsr)
    r_ok = mod.evaluate_paper_promotion_gate(ev_ok)
    assert r_pbo.promotion_status == "PAPER_SHADOW_ONLY" and not r_pbo.order_eligible
    assert (
        r_dsr.promotion_status == "PAPER_SHADOW_ONLY" and "DSR_BELOW_0_95" in r_dsr.blocking_reasons
    )
    assert (
        r_ok.promotion_status == "PAPER_PROMOTION_ELIGIBLE"
        and r_ok.paper_only
        and not r_ok.order_eligible
    )

    # Astra P0-1 regression: forging PromotionGateResult with failing/missing evidence fails closed
    for bad_ev in (ev_pbo, ev_dsr, ev_missing):
        with pytest.raises(ValueError, match="disagrees with underlying statistical evidence"):
            mod.PromotionGateResult(bad_ev, bad_ev.track_id, "PAPER_PROMOTION_ELIGIBLE", True, ())
    # Cross-track evidence rejected by advisor
    with pytest.raises(ValueError, match="Cross-track"):
        mod.PaperJevShadowAdvisor(
            track_id=T1,
            calibrator=mod.PlattCalibrator(),
            last_calibration_utc=T_CAL,
            promotion_evidence=ev_ok,
            env=ENV,
        )


def test_causal_lookahead_and_track_isolation() -> None:
    called = False

    class _Spy:
        def calibrate(self, p: D) -> D:
            nonlocal called
            called = True
            return p

    adv = mod.PaperJevShadowAdvisor(
        track_id=T1,
        calibrator=_Spy(),
        last_calibration_utc=T_CAL,
        promotion_evidence=_pass_ev(T1),
        env=ENV,
    )
    for ts in (T_CAL, T_CAL - timedelta(seconds=1)):
        with pytest.raises(ValueError, match="Causal lookahead"):
            mod.enforce_causal_clock(ts, T_CAL)
        sig = mod.PaperJevSignalInput("s-pit", "NVDA", T1, ts, D("0.9"))
        dec = adv.evaluate_signal(sig, env=ENV)
        assert dec.action == "NO_TRADE" and not dec.causal_pit_valid and dec.calibrated_prob is None
        assert "CAUSAL_LOOKAHEAD_CLOCK_VIOLATION" in dec.abstention_reasons and not called
        # W77 ocr Fix 5: out-of-holdout lookahead can't be laundered via the holdout reason alone.
        with pytest.raises(ValueError, match="CAUSAL_LOOKAHEAD_CLOCK_VIOLATION"):
            dataclasses.replace(
                dec,
                abstention_reasons=("SEALED_HOLDOUT_WINDOW_VIOLATION",),
                receipt_sha256="",
            )
        with pytest.raises(ValueError, match="Causal lookahead"):
            adv.evaluate_signal(sig, strict_causal_raise=True, env=ENV)
    with pytest.raises(ValueError, match="timezone-aware"):
        mod.enforce_causal_clock(datetime(2026, 9, 15, 14, 0), T_CAL)
    with pytest.raises(ValueError, match="Causal lookahead"):
        adv.evaluate_calibration_window(
            [mod.CalibrationObservation("f", T1, T_CAL + timedelta(seconds=1), D("0.7"), True)]
        )
    o1 = mod.CalibrationObservation("o1", T1, T_CAL, D("0.8"), True)
    o2 = mod.CalibrationObservation("o2", T2, T_CAL, D("0.3"), False)
    with pytest.raises(ValueError, match="Cross-track blending"):
        mod.compute_calibration_metrics([o1, o2])
    with pytest.raises(ValueError, match="Cross-track"):
        adv.evaluate_signal(mod.PaperJevSignalInput("sx", "TSLA", T2, T_SIG, D("0.85")), env=ENV)


def test_exact_decimal_math_precision_p1_4_and_real_pr465_interop_p2_1() -> None:
    # Exact Decimal entropy, Brier, ECE
    assert mod.compute_binary_entropy(D("0")) == D("0")
    assert mod.compute_binary_entropy(D("0.5")) == D("1")
    h80 = mod.compute_binary_entropy(D("0.8"))
    assert h80 == mod.compute_binary_entropy(D("0.2")) and D("0.721928") < h80 < D("0.721929")
    obs = [
        mod.CalibrationObservation("b1", T1, T_CAL, D("0.2"), False),
        mod.CalibrationObservation("b2", T1, T_CAL, D("0.8"), True),
    ]
    rep = mod.compute_calibration_metrics(obs, num_bins=10, expected_track_id=T1)
    assert rep.brier_score == D("0.04") and rep.ece == D("0.2") and rep.mean_entropy_bits == h80

    # Built-in calibrators (prior shift, temperature, Platt extreme clamping, isotonic)
    assert mod.PlattCalibrator.from_prior_shift(D("0.38"), D("0.48")).calibrate(D("0.48")) == D(
        "0.38"
    )
    assert mod.PlattCalibrator.from_temperature(D("1")).calibrate(D("0.8")) == D("0.8")
    assert mod.PlattCalibrator(D("1000"), D("0")).calibrate(D("0.9")) == D("1")
    iso = mod.IsotonicCalibrator(((D("0"), D("0.05")), (D("0.5"), D("0.45")), (D("1"), D("0.95"))))
    assert iso.calibrate(D("0.25")) == D("0.25") and iso.calibrate(D("0.75")) == D("0.70")

    # Astra P1-4 regression: 35-digit Decimal serializes losslessly (no default-context rounding)
    hi_prec = D("0.12345678901234567890123456789012345")
    assert mod.format_exact_decimal(hi_prec) == "0.12345678901234567890123456789012345"
    assert mod.format_exact_decimal(D("0.500000000000000000000000000000")) == "0.5"
    assert mod.format_exact_decimal(D("-0.000")) == "0"

    # Astra P2-1: Exercise REAL PR #465 HistoricalPriorShiftCalibrator end-to-end
    w_start = datetime(2025, 1, 2, 14, 30, tzinfo=UTC)
    w_end = datetime(2025, 6, 30, 20, 0, tzinfo=UTC)
    hist_ev = jde.build_historical_base_rate_evidence(
        track="TRACK_1_TECH_MID_LARGE",
        window_start_utc=w_start,
        window_end_utc=w_end,
        n_observations=100,
        n_positives=38,
        dataset_sha256="a" * 64,
    )
    model_ev = jde.build_model_base_rate_evidence(
        track="TRACK_1_TECH_MID_LARGE",
        model_id="test-jev-tdm",
        window_start_utc=w_start,
        window_end_utc=w_end,
        unlabelled_raw_predictions=[D("0.48")] * 20,
    )
    real_cal = jde.HistoricalPriorShiftCalibrator(
        base_rate_evidence=hist_ev, model_base_rate_evidence=model_ev
    )
    assert isinstance(real_cal, mod.JevCalibratorProtocol)
    decision_ts = w_end + timedelta(days=2)
    shifted = mod.invoke_jev_calibrator(real_cal, D("0.48"), as_of_utc=decision_ts)
    assert abs(shifted - D("0.38")) < D("1e-12")
    adv_real = mod.PaperJevShadowAdvisor(
        track_id=T1,
        calibrator=real_cal,
        last_calibration_utc=w_end,
        promotion_evidence=_pass_ev(T1),
        min_confidence=D("0.30"),
        max_entropy_bits=D("1.0"),
        env=ENV,
    )
    dec_real = adv_real.evaluate_signal(
        mod.PaperJevSignalInput("real-pr465", "NVDA", T1, decision_ts, hi_prec), env=ENV
    )
    assert dec_real.to_receipt_dict()["raw_prob"] == "0.12345678901234567890123456789012345"

    # Malformed calibrator return rejection (float, bool, unshifted, out-of-range)
    for bad_ret in (
        0.75,
        True,
        None,
        D("1.1"),
        D("NaN"),
        {"calibrated_prob": D("0.7"), "prior_shifted": False},
        {"calibrated_prob": 0.7, "prior_shifted": True},
    ):
        bad_cal = type("_Bad", (), {"calibrate": lambda _s, _p, r=bad_ret: r})()
        with pytest.raises(ValueError):
            mod.invoke_jev_calibrator(bad_cal, D("0.70"))


def test_forged_decision_invariants_p1_3() -> None:
    adv = mod.PaperJevShadowAdvisor(
        track_id=T1,
        calibrator=mod.PlattCalibrator.from_temperature(D("1")),
        last_calibration_utc=T_CAL,
        min_confidence=D("0.75"),
        max_entropy_bits=D("0.82"),
        env=ENV,
    )
    d_ok = adv.evaluate_signal(mod.PaperJevSignalInput("s1", "NVDA", T1, T_SIG, D("0.85")), env=ENV)
    assert d_ok.action == "PAPER_SHADOW_SIGNAL" and d_ok.promotion_status == "PAPER_SHADOW_ONLY"

    # Astra P1-3 regressions: dataclasses.replace forgery attempts MUST fail closed before hashing
    with pytest.raises(ValueError, match="rejects bool"):
        dataclasses.replace(d_ok, raw_prob=cast(Any, True), receipt_sha256="")
    with pytest.raises(ValueError, match="trap_flag=True must abstain"):
        dataclasses.replace(d_ok, trap_flag=True, receipt_sha256="")
    with pytest.raises(ValueError, match="cannot_tell=True must abstain"):
        dataclasses.replace(d_ok, cannot_tell=True, receipt_sha256="")
    with pytest.raises(ValueError, match="disagree with StatisticalPromotionEvidence"):
        dataclasses.replace(
            d_ok,
            promotion_status="PAPER_PROMOTION_ELIGIBLE",
            promotion_blocking_reasons=(),
            receipt_sha256="",
        )
    with pytest.raises(ValueError, match="receipt_sha256 integrity mismatch"):
        dataclasses.replace(d_ok, receipt_sha256="0" * 64)


def test_concurrent_atomic_jsonl_symlink_defenses_p1_1_p1_2_and_secrets(tmp_path: Path) -> None:
    adv = mod.PaperJevShadowAdvisor(
        track_id=T1,
        calibrator=mod.PlattCalibrator.from_temperature(D("1")),
        last_calibration_utc=T_CAL,
        promotion_evidence=_pass_ev(T1),
        min_confidence=D("0.75"),
        max_entropy_bits=D("0.82"),
        env=ENV,
    )
    d_ok = adv.evaluate_signal(mod.PaperJevSignalInput("s0", "NVDA", T1, T_SIG, D("0.85")), env=ENV)
    d_trap = adv.evaluate_signal(
        mod.PaperJevSignalInput("s-trap", "NVDA", T1, T_SIG, D("0.92"), trap_flag=True), env=ENV
    )
    assert d_trap.action == "NO_TRADE" and d_trap.abstention_reasons == (
        "POST_INCENTIVE_CHASE_TRAP",
    )

    served = tmp_path / "manifests/live_whole_market_movers_manifest.json"
    served.parent.mkdir()
    served.write_text('{"entries":[]}')
    with pytest.raises(ValueError, match="receipt"):
        mod.write_shadow_decision_receipt(d_ok, served)
    alias = tmp_path / "alias/receipts/shadow.jsonl"
    alias.parent.mkdir(parents=True)
    alias.hardlink_to(served)
    with pytest.raises(ValueError, match="regular file"):
        mod.write_shadow_decision_receipt(d_ok, alias)
    assert served.read_text() == '{"entries":[]}'

    # Astra P1-1 regression: concurrent multi-threaded appends lose ZERO receipts
    log = tmp_path / "receipts/shadow.jsonl"
    decisions = [
        adv.evaluate_signal(
            mod.PaperJevSignalInput(f"sig-{i:02d}", "NVDA", T1, T_SIG, D("0.85")), env=ENV
        )
        for i in range(12)
    ]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda d: mod.write_shadow_decision_receipt(d, log), decisions))
    assert not list(log.parent.glob("*.tmp"))
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 12
    seen_ids = set()
    for ln in lines:
        rec = json.loads(ln)
        assert rec["paper_only"] is True and rec["order_eligible"] is False
        body = {k: v for k, v in rec.items() if k != "receipt_sha256"}
        assert rec["receipt_sha256"] == mod.compute_receipt_sha256(body)
        seen_ids.add(rec["signal_id"])
    assert seen_ids == {f"sig-{i:02d}" for i in range(12)}

    # Astra P1-2 regression: leaf, dangling leaf, lock, & ancestor symlinks rejected with 0 writes
    leaf_link = tmp_path / "leaf/receipts/shadow.jsonl"
    leaf_link.parent.mkdir(parents=True)
    leaf_link.symlink_to(log)
    with pytest.raises(ValueError, match="symlink"):
        mod.write_shadow_decision_receipt(d_ok, leaf_link)

    dangling_leaf = tmp_path / "dangling/receipts/shadow.jsonl"
    dangling_leaf.parent.mkdir(parents=True)
    dangling_leaf.symlink_to(tmp_path / "nonexistent_target.jsonl")
    with pytest.raises(ValueError, match="symlink"):
        mod.write_shadow_decision_receipt(d_ok, dangling_leaf)
    assert not (tmp_path / "nonexistent_target.jsonl").exists()

    lock_dir = tmp_path / "lock_attack/receipts"
    lock_dir.mkdir(parents=True)
    (lock_dir / ".shadow.jsonl.lock").symlink_to(log)
    with pytest.raises(ValueError, match="symlink"):
        mod.write_shadow_decision_receipt(d_ok, lock_dir / "shadow.jsonl")

    real_dir = tmp_path / "real_target"
    real_dir.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_dir)
    with pytest.raises(ValueError, match="symlink"):
        mod.write_shadow_decision_receipt(d_ok, sym_parent / "receipts/shadow.jsonl")
    assert not list(real_dir.iterdir())

    # Secret scrubbing fail-closed
    tok = "sk-" + "test" * 6
    with pytest.raises(ValueError, match="Secret-scrubbing"):
        mod.assert_no_secrets_in_receipt({"k": tok}, json.dumps({"k": tok}))
    sec_dec = adv.evaluate_signal(
        mod.PaperJevSignalInput("sig-" + "ghp_" + "A" * 24, "NVDA", T1, T_SIG, D("0.9")), env=ENV
    )
    with pytest.raises(ValueError, match="Secret-scrubbing"):
        mod.write_shadow_decision_receipt(sec_dec, tmp_path / "blocked.jsonl")
    assert not (tmp_path / "blocked.jsonl").exists()


def test_python_optimized_mode_full_guard_parity_p2_1() -> None:
    script = (
        "import dataclasses, os\n"
        "from datetime import UTC, datetime, timedelta\n"
        "from decimal import Decimal as D\n"
        "from tier0_sota import paper_jev_shadow_advisor as m\n"
        "t = datetime(2026, 9, 15, 13, 30, tzinfo=UTC)\n"
        "ts = t + timedelta(minutes=1)\n"
        "def must_fail(fn):\n"
        "    try:\n"
        "        fn()\n"
        "    except ValueError:\n"
        "        return\n"
        "    raise SystemExit(99)\n"
        "must_fail(lambda: m.validate_lane_id('live'))\n"
        "must_fail(lambda: m.to_exact_decimal(True, field_name='x'))\n"
        "must_fail(lambda: m.PaperJevSignalInput(\n"
        "    's','NVDA','H-W35-01',ts,D('0.8'),paper_only=False))\n"
        "must_fail(lambda: m.PaperJevSignalInput(\n"
        "    's','NVDA','H-W35-01',ts,D('0.8'),order_eligible=True))\n"
        "bad_ev = m.StatisticalPromotionEvidence('H-W35-01', D('0.50'), D('0.99'), 50)\n"
        "must_fail(lambda: m.PromotionGateResult(\n"
        "    bad_ev,'H-W35-01','PAPER_PROMOTION_ELIGIBLE',True,()))\n"
        "adv = m.PaperJevShadowAdvisor(\n"
        "    track_id='H-W35-01', calibrator=m.PlattCalibrator(), last_calibration_utc=t)\n"
        "d_ok = adv.evaluate_signal(m.PaperJevSignalInput('s1','NVDA','H-W35-01',ts,D('0.9')))\n"
        "must_fail(lambda: dataclasses.replace(d_ok, trap_flag=True, receipt_sha256=''))\n"
        "d_pit = adv.evaluate_signal(m.PaperJevSignalInput('s2','NVDA','H-W35-01',t,D('0.9')))\n"
        "if d_pit.action != 'NO_TRADE' or d_pit.order_eligible or not d_pit.paper_only:\n"
        "    raise SystemExit(12)\n"
        "sig3 = m.PaperJevSignalInput('s3','NVDA','H-W35-01',ts,D('0.9'))\n"
        "os.environ['LIVE_EXECUTION_ENABLED'] = 'true'\n"
        "must_fail(lambda: m.PaperJevSignalInput('s4','NVDA','H-W35-01',ts,D('0.9')))\n"
        "must_fail(lambda: adv.evaluate_signal(sig3, env={}))\n"
        "print('OPT_PARITY_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0 and "OPT_PARITY_OK" in proc.stdout, proc.stderr
