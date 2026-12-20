"""Publisher receipts, manifest safety and shared objective checks."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from tier0_sota import risk as _risk
from tier0_sota.live import alert_after_manifest as publisher
from tier0_sota.provenance import EXPECTED_RISK_SHA256
from tier0_sota.tv import post_alert_grader as pag
from tier0_sota.tv.publisher import build_subminute_alert_receipt


def test_integration_with_alert_after_manifest_and_subminute_receipts() -> None:
    """Only valid publisher receipts pass the delivery quarantine."""
    base_ts = datetime(2026, 9, 10, 14, 30, tzinfo=UTC)
    sub_receipts = []
    symbols = ("NVDA", "AMD", "AVGO", "TSLA")
    for idx, sym in enumerate(symbols):
        alert_ts = base_ts + timedelta(hours=idx)
        early_ts = alert_ts - timedelta(seconds=20)
        q_state = "ONE_SIDED_BID_ONLY" if sym == "TSLA" else "TWO_SIDED_VALID"
        sub_receipts.append(
            build_subminute_alert_receipt(
                symbol=sym,
                side="BUY",
                alert_type="BAD_QUOTE" if sym == "TSLA" else "EARLY_IGNITION",
                bar_timeframe="5s",
                bar_close_utc=early_ts,
                emitted_at_utc=early_ts + timedelta(seconds=2),
                session_bucket="RTH",
                rvol_at_time=3.2,
                quote_book_state=q_state,
            )
        )
    assert [r.symbol for r in sub_receipts if not r.fault_delivery_quarantined] == [
        "NVDA",
        "AMD",
        "AVGO",
    ]
    assert all(not r.order_eligible and not r.semi_auto_confirmed for r in sub_receipts)
    manifest = publisher.build_alert_after_performance_manifest(
        [], [], mode="prewall_pit", generated_at_utc=base_ts
    )
    assert manifest["schema_version"] == publisher.ALERT_AFTER_MANIFEST_SCHEMA
    assert not manifest["order_eligible"] and not manifest["live_execution_enabled"]
    assert not manifest["rows"]


def test_governance_safety_rule612_cap_and_risk_sha_immutability() -> None:
    entry = Decimal("0.8500")
    stop = _risk.compute_capped_stop_price(entry, "LONG", desired_stop=Decimal("0.7000"))
    assert (entry - stop) / entry <= _risk.MAX_STOP_LOSS_PCT
    assert stop >= Decimal("0.8330")
    assert hashlib.sha256(Path(_risk.__file__).read_bytes()).hexdigest() == EXPECTED_RISK_SHA256


def test_w48c_hardening_canonical_post_alert_grader_and_fail_closed_gates() -> None:
    assert pag.MIN_MATURE_ALERTS_PER_TRACK == 30
    assert pag.MIN_NYSE_SESSIONS_PER_TRACK == 20
    assert pag.MIN_COVERAGE_RATIO_PER_TRACK == 0.60
    assert pag.MAX_CPCV_PBO_EXCLUSIVE == 0.50
    assert pag.compute_monotonic_optuna_objective_bps(10.0, 0.6944) < 0.0
