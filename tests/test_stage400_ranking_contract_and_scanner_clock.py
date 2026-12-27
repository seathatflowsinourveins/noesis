"""Item 400 Stage 1: the shared ranking contract, the scanner's clock evidence and the speedups.

Offline throughout: generated bars and documents, no broker, no network, no data lake and no
calibration artifact. Three things are held here:

* ``tier0_sota.live.ranking_contract`` decides freshness, bar finality, calibration, symbol
  identity and eligibility fail-closed, with the exact names the publisher and reader pin;
* the scanner stamps real clock evidence only for an instant it read from the host clock
  itself, and nothing it already wrote changes;
* on ordinary market series the ranking path no longer compiles stumpy under Numba; a series
  on which the fast flag is not shown to equal stumpy's is still classified by stumpy. Each
  symbol's MTF features are built once and ranks are looked up once, with the same output.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import polars as pl
import pytest

from tier0_sota import discovery as disc
from tier0_sota.live import compounding_feedback as cf
from tier0_sota.live import ranking_contract as rc
from tier0_sota.live import scanner
from tier0_sota.live import stage_manifest as sm

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = Path(scanner.__file__).resolve().parents[2]
SCAN_DIGEST = "ab" * 32
OTHER_DIGEST = "cd" * 32
RECORD_SHA = "ef" * 32
BASE = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)
GENERATED_AT = BASE.isoformat()
SCAN_ID = rc.build_scan_id(GENERATED_AT, SCAN_DIGEST)
SECOND_US = 1_000_000
UNVERIFIED = rc.UNAVAILABLE_CLOCK_UNVERIFIED


def _at(seconds: float = 0.0, *, us: int = 0) -> datetime:
    return BASE + timedelta(seconds=seconds, microseconds=us)


# --------------------------------------------------------------------------------------
# Pinned names
# --------------------------------------------------------------------------------------


def test_pinned_constants_and_reason_names() -> None:
    assert rc.RANKING_CONTRACT_VERSION == "tier0.ranking-contract.v1"
    assert (rc.SOURCE_FRESHNESS_CEILING_SECONDS, rc.SOURCE_FRESHNESS_CEILING_US) == (
        180,
        180_000_000,
    )
    assert (rc.PUBLICATION_FRESHNESS_CEILING_SECONDS, rc.PUBLICATION_FRESHNESS_CEILING_US) == (
        60,
        60_000_000,
    )
    assert rc.MTF_TIMEFRAME_SLOTS == ("1m", "5m", "15m", "1h", "1D")
    assert rc.VALID_VOTES == (1, 0, -1)
    assert rc.VOTE_LABEL_TO_INT == {"LONG": 1, "NEUTRAL": 0, "SHORT": -1}
    assert rc.VOTE_INT_TO_LABEL == {1: "LONG", 0: "NEUTRAL", -1: "SHORT"}
    # Every reason constant is its own name: the publisher and the reader compare text.
    for name in (
        *("UNAVAILABLE_MISSING", "UNAVAILABLE_STALE", "UNAVAILABLE_INVALID"),
        *("UNAVAILABLE_DIGEST_MISMATCH", "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"),
        *("UNAVAILABLE_CLOCK_UNVERIFIED", "CALIBRATION_EVIDENCE_NOT_SUPPLIED"),
        *("CALIBRATION_EVIDENCE_INVALID", "NO_QUALIFYING_ENTRY_RULE"),
        *("SOURCE_BAR_CLOSE_NOT_PUBLISHED", "SOURCE_BAR_FORMING", "SOURCE_BAR_CLOSE_INVALID"),
        *("SOURCE_VOTE_MISSING", "SOURCE_BAR_FINALITY_NOT_ATTESTED"),
        *("SOURCE_PRIOR_SESSION_NOT_PUBLISHED", "SOURCE_PRIOR_CLOSE_FALLBACK_USED"),
        *("DEPENDS_ON_1M_UNAVAILABLE", "MALFORMED_SYMBOL_IDENTITY"),
    ):
        assert getattr(rc, name) == name
    assert not hasattr(rc, "CALIBRATION_EVIDENCE_UNAVAILABLE")
    assert set(rc.INTRADAY_BAR_REASONS) == {
        "SOURCE_BAR_CLOSE_NOT_PUBLISHED",
        "SOURCE_BAR_FORMING",
        "SOURCE_BAR_CLOSE_INVALID",
        "SOURCE_VOTE_MISSING",
        "SOURCE_BAR_FINALITY_NOT_ATTESTED",
    }
    assert set(rc.DAILY_BAR_REASONS) == {
        "SOURCE_PRIOR_SESSION_NOT_PUBLISHED",
        "SOURCE_PRIOR_CLOSE_FALLBACK_USED",
        "SOURCE_BAR_CLOSE_INVALID",
        "SOURCE_VOTE_MISSING",
        "DEPENDS_ON_1M_UNAVAILABLE",
    }
    assert rc.SOURCE_BAR_FINALITY_NOT_ATTESTED not in rc.DAILY_BAR_REASONS
    assert (rc.GRAND_MARKET_RANKING_SCHEMA, rc.WHOLE_MARKET_MOVERS_SCHEMA) == (
        scanner.GRAND_MARKET_RANKING_SCHEMA_VERSION,
        "tier0.whole-market-movers.v2",
    )
    assert scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME == "grand_market_ranking_manifest.json"
    risk_bytes = (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    assert hashlib.sha256(risk_bytes).hexdigest() == rc.RISK_KERNEL_SHA256
    assert rc.RISK_KERNEL_SHA256 == scanner.RISK_KERNEL_SHA256
    for name in rc.__all__:
        assert hasattr(rc, name), name


@pytest.mark.parametrize(
    ("disposition", "expected"),
    [
        ("ENTRY", "2068bf8d81612c0cde9923fc5a2f15cbd3337f8a6ebe9d4a270df61bc3c76c1f"),
        ("DIAGNOSTIC", "97d6cf2915b2be9233d25d687bbd54801a0f94d165ff4efcf7e52f265226e4f3"),
    ],
)
def test_tv_alert_event_id_matches_the_two_verified_vectors(
    disposition: str, expected: str
) -> None:
    event_id = rc.compute_tv_alert_event_id(
        alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
        symbol="SYNA",
        side="BUY",
        bar_timeframe="1m",
        bar_close_utc_ms=1799161200000,
        event_disposition=disposition,
    )
    assert event_id == expected
    parts = ("EARLY_EXTREME_VOL_BREAKPOINT", "SYNA", "BUY", "1m", "1799161200000", disposition)
    text = "|".join(("tier0.tv-alert-event.v1", *parts))
    assert event_id == hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.mark.parametrize(
    "override",
    [
        {"bar_close_utc_ms": -1},
        {"bar_close_utc_ms": True},
        {"bar_close_utc_ms": 1799161200000.0},
        {"bar_close_utc_ms": "1799161200000"},
        {"alert_type": " "},
        {"symbol": ""},
        {"side": None},
        {"bar_timeframe": "\t"},
        {"event_disposition": ""},
    ],
)
def test_tv_alert_event_id_rejects_a_bad_bar_time_or_a_blank_part(override: dict[str, Any]) -> None:
    parts: dict[str, Any] = {
        "alert_type": "EARLY_EXTREME_VOL_BREAKPOINT",
        "symbol": "SYNA",
        "side": "BUY",
        "bar_timeframe": "1m",
        "bar_close_utc_ms": 1799161200000,
        "event_disposition": "ENTRY",
    }
    with pytest.raises(ValueError):
        rc.compute_tv_alert_event_id(**{**parts, **override})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        *((1, 1), (0, 0), (-1, -1), ("LONG", 1), (" short ", -1), ("Neutral", 0)),
        *((True, None), (False, None), (2, None), (1.0, None), ("UP", None), (None, None)),
    ],
)
def test_votes_are_normalised_to_integers(raw: Any, expected: int | None) -> None:
    assert rc.normalize_vote(raw) == expected


# --------------------------------------------------------------------------------------
# Clock evidence capture
# --------------------------------------------------------------------------------------


def test_scan_capture_reads_the_real_host_clock_and_binds_the_scan() -> None:
    before_ns = time.time_ns()
    evidence = rc.capture_scan_clock_evidence(
        generated_at_utc=GENERATED_AT, scan_code_digest=SCAN_DIGEST
    )
    after_ns = time.time_ns()
    assert evidence["generated_at_utc"] == GENERATED_AT
    assert evidence["scan_code_digest"] == SCAN_DIGEST
    assert evidence["host_clock_read"] is True
    assert before_ns <= evidence["wall_ns"] <= after_ns
    wall = datetime.fromisoformat(evidence["wall_utc"])
    assert wall.utcoffset() == timedelta(0)
    # Six fractional digits and +00:00, also on a whole second.
    assert len(evidence["wall_utc"]) == 32 and evidence["wall_utc"].endswith("+00:00")
    assert (wall - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(microseconds=1) == (
        evidence["wall_ns"] // 1000
    )
    assert isinstance(evidence["monotonic_ns"], int) and evidence["monotonic_ns"] > 0
    assert isinstance(evidence["clock_resolution_us"], int) and evidence["clock_resolution_us"] >= 1
    boot_file = Path("/proc/sys/kernel/random/boot_id")
    if boot_file.is_file() and hasattr(time, "CLOCK_BOOTTIME"):
        boot_id = boot_file.read_text(encoding="ascii").strip()
        assert evidence["boot_id"] == boot_id
        assert evidence["timebase_id"] == f"linux-boottime:{boot_id}"
        now_boottime = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
        assert 0 < evidence["boottime_ns"] <= now_boottime
    else:
        assert evidence["timebase_id"] is None
    # No bound is ever claimed that was not supplied.
    assert evidence["relative_error_bound_us"] is None
    assert evidence["bound_provenance"] is None
    assert json.loads(json.dumps(evidence)) == evidence


def test_capture_without_a_host_read_is_deterministic_and_proves_nothing() -> None:
    first = rc.capture_scan_clock_evidence(
        generated_at_utc=GENERATED_AT, scan_code_digest=SCAN_DIGEST, read_host_clock=False
    )
    second = rc.capture_scan_clock_evidence(
        generated_at_utc=GENERATED_AT, scan_code_digest=SCAN_DIGEST, read_host_clock=False
    )
    assert first == second
    assert first["host_clock_read"] is False
    for key in ("wall_utc", "wall_ns", "boot_id", "boottime_ns", "monotonic_ns", "timebase_id"):
        assert first[key] is None, key
    observer = rc.capture_observer_clock_evidence(observer_id="reader")
    assert rc.evaluate_clock_freshness(first, observer)["verdict"] == UNVERIFIED


def test_timebase_needs_both_the_boot_identity_and_a_boot_time_reading() -> None:
    def _timebase(**readings: Any) -> Any:
        return rc.capture_observer_clock_evidence(
            wall_utc=GENERATED_AT, read_host_clock=False, **readings
        )["timebase_id"]

    assert _timebase(boot_id="boot-a", boottime_ns=5) == "linux-boottime:boot-a"
    assert _timebase(boot_id="boot-a") is None
    assert _timebase(boottime_ns=5) is None
    assert _timebase(boot_id="  ", boottime_ns=5) is None


def test_capture_refuses_a_scan_it_cannot_name() -> None:
    with pytest.raises(ValueError):
        rc.capture_scan_clock_evidence(generated_at_utc=GENERATED_AT, scan_code_digest="abc")
    with pytest.raises(ValueError):
        rc.capture_scan_clock_evidence(generated_at_utc="", scan_code_digest=SCAN_DIGEST)
    observer = rc.capture_observer_clock_evidence(observer_id="publisher", read_host_clock=False)
    assert observer["observer_id"] == "publisher"
    assert "generated_at_utc" not in observer and "scan_code_digest" not in observer
    # The typed primitives are frozen and strict.
    observation = rc.ClockObservation(
        wall_utc=None,
        wall_ns=None,
        boot_id=None,
        boottime_ns=None,
        monotonic_ns=None,
        clock_resolution_us=None,
        timebase_id=None,
    )
    assert dataclasses.is_dataclass(observation)
    field = "wall_utc"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(observation, field, GENERATED_AT)
    not_an_integer: dict[str, Any] = {"boottime_ns": "12"}
    with pytest.raises(ValueError):
        rc.capture_observer_clock_evidence(read_host_clock=False, **not_an_integer)


# --------------------------------------------------------------------------------------
# Freshness: one clock
# --------------------------------------------------------------------------------------


def _same_boot(
    age_us: int,
    *,
    label_gap_us: int = 0,
    wall_step_us: int = 0,
    resolution_us: int = 1,
    boot: str = "boot-a",
    observer_boot: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """A scan and an observer on one boot: ``age_us`` of boot time after the scan's capture."""
    produced = rc.capture_scan_clock_evidence(
        generated_at_utc=GENERATED_AT,
        scan_code_digest=SCAN_DIGEST,
        wall_utc=_at(us=label_gap_us).isoformat(),
        boot_id=boot,
        boottime_ns=10**12,
        monotonic_ns=10**12,
        clock_resolution_us=resolution_us,
        read_host_clock=False,
    )
    observed = rc.capture_observer_clock_evidence(
        observer_id="reader",
        wall_utc=_at(us=label_gap_us + age_us + wall_step_us).isoformat(),
        boot_id=observer_boot or boot,
        boottime_ns=10**12 + age_us * 1000,
        monotonic_ns=10**12 + age_us * 1000,
        clock_resolution_us=resolution_us,
        read_host_clock=False,
    )
    return produced, observed


FRESHNESS_KEYS = {
    *("available", "verdict", "reason", "unavailable_reason", "observed_age_us", "bound_us"),
    *("lower_bound_us", "upper_bound_us", "ceiling_us", "same_timebase", "bound_provenance"),
    *("produced_timebase_id", "observed_timebase_id", "local_clock_name", "offset_convention"),
    *("produced_wall_utc", "observed_wall_utc", "produced_local_us", "observed_local_us"),
    *("raw_age_us", "offset_mode", "offset_lo_us", "offset_hi_us", "offset_midpoint_us"),
    *("residual_radius_us", "drift_resolution_us", "includes_drift_and_resolution"),
    *("bound_evidence_kind", "bound_record_sha256", "bound_measured_at_utc"),
    *("bound_valid_for_seconds", "bound_valid_from_utc", "bound_valid_until_utc"),
}


def test_same_boot_age_is_the_boot_time_elapsed_with_the_resolution_as_its_bound() -> None:
    produced, observed = _same_boot(10 * SECOND_US, label_gap_us=100)
    result = rc.evaluate_clock_freshness(produced, observed)
    assert set(result) == FRESHNESS_KEYS
    assert result["available"] is True
    assert (result["verdict"], result["reason"], result["unavailable_reason"]) == (
        "AVAILABLE",
        None,
        None,
    )
    assert result["same_timebase"] is True
    assert result["offset_mode"] == "same_timebase"
    assert result["bound_provenance"] == rc.SAME_BOOT_BOUND_PROVENANCE
    assert (
        result["produced_timebase_id"] == result["observed_timebase_id"] == "linux-boottime:boot-a"
    )
    # Ten seconds of boot time plus the 100 us between the label and its capture; the bound
    # is both resolutions (1 us each) and that 100 us.
    assert result["observed_age_us"] == 10 * SECOND_US + 100
    assert result["bound_us"] == 102
    assert (result["lower_bound_us"], result["upper_bound_us"]) == (
        10 * SECOND_US - 2,
        10 * SECOND_US + 202,
    )
    assert result["ceiling_us"] == rc.SOURCE_FRESHNESS_CEILING_US
    assert result["local_clock_name"] == "wall_utc"
    assert result["offset_convention"] == "producer_wall_minus_reader_wall"
    assert result["produced_wall_utc"] == GENERATED_AT
    assert result["observed_local_us"] - result["produced_local_us"] == result["raw_age_us"]


@pytest.mark.parametrize(
    ("age_us", "ceiling_seconds", "verdict"),
    [
        # At the capture instant the 2 us bound reaches below zero: not yet proven.
        (0, 180, UNVERIFIED),
        (1, 180, UNVERIFIED),
        (2, 180, "AVAILABLE"),
        (179 * SECOND_US, 180, "AVAILABLE"),
        (180 * SECOND_US - 3, 180, "AVAILABLE"),
        # The 2 us bound reaches the ceiling: the edge is crossed, so the age is unproven.
        (180 * SECOND_US - 2, 180, UNVERIFIED),
        (180 * SECOND_US, 180, UNVERIFIED),
        (180 * SECOND_US + 1, 180, UNVERIFIED),
        (180 * SECOND_US + 2, 180, "UNAVAILABLE_STALE"),
        (400 * SECOND_US, 180, "UNAVAILABLE_STALE"),
        (59 * SECOND_US, 60, "AVAILABLE"),
        (60 * SECOND_US - 2, 60, UNVERIFIED),
        (60 * SECOND_US, 60, UNVERIFIED),
        (60 * SECOND_US + 2, 60, "UNAVAILABLE_STALE"),
    ],
)
def test_same_boot_verdicts_at_both_ceilings(
    age_us: int, ceiling_seconds: int, verdict: str
) -> None:
    produced, observed = _same_boot(age_us)
    result = rc.evaluate_clock_freshness(produced, observed, ceiling_seconds=ceiling_seconds)
    assert result["verdict"] == verdict
    assert result["available"] is (verdict == "AVAILABLE")
    assert (
        result["reason"]
        == result["unavailable_reason"]
        == (None if result["available"] else verdict)
    )
    lower, upper, ceiling = result["lower_bound_us"], result["upper_bound_us"], result["ceiling_us"]
    assert result["available"] is (lower >= 0 and upper < ceiling)
    age, bound = result["observed_age_us"], result["bound_us"]
    assert age - bound <= lower and upper <= age + bound


def test_a_boot_time_that_runs_backwards_is_invalid() -> None:
    produced, observed = _same_boot(5 * SECOND_US)
    observed["boottime_ns"] = produced["boottime_ns"] - 1
    result = rc.evaluate_clock_freshness(produced, observed)
    assert (result["verdict"], result["same_timebase"]) == ("UNAVAILABLE_INVALID", True)


def test_a_stepped_wall_clock_is_folded_into_the_bound_or_fails() -> None:
    # A 40 ms step: the boot-time age stands and the step widens the bound.
    produced, observed = _same_boot(10 * SECOND_US, wall_step_us=40_000)
    small = rc.evaluate_clock_freshness(produced, observed)
    assert small["verdict"] == "AVAILABLE"
    assert small["observed_age_us"] == 10 * SECOND_US
    assert small["bound_us"] == 2 + 40_000
    # A backward step is folded the same way.
    produced, observed = _same_boot(10 * SECOND_US, wall_step_us=-40_000)
    assert rc.evaluate_clock_freshness(produced, observed)["bound_us"] == 2 + 40_000
    # A step as large as the window leaves nothing proven.
    produced, observed = _same_boot(10 * SECOND_US, wall_step_us=200 * SECOND_US)
    large = rc.evaluate_clock_freshness(produced, observed)
    assert (large["verdict"], large["available"]) == (UNVERIFIED, False)


def test_a_label_that_is_not_the_capture_instant_never_reads_as_fresh() -> None:
    # The label is 50 days before the capture: the scan was produced now but says October.
    produced, observed = _same_boot(2 * SECOND_US, label_gap_us=50 * 86_400 * SECOND_US)
    stale = rc.evaluate_clock_freshness(produced, observed)
    assert stale["available"] is False and stale["verdict"] == UNVERIFIED
    assert stale["upper_bound_us"] > stale["ceiling_us"]
    # A label after its own capture is not a reading of this clock at all.
    produced, observed = _same_boot(2 * SECOND_US, label_gap_us=-1)
    assert rc.evaluate_clock_freshness(produced, observed)["verdict"] == UNVERIFIED
    # A 90 s gap doubles into the bound and reaches the 180 s ceiling.
    produced, observed = _same_boot(SECOND_US, label_gap_us=90 * SECOND_US)
    assert rc.evaluate_clock_freshness(produced, observed)["available"] is False


@pytest.mark.parametrize(
    "spoil",
    [
        lambda p, o: o.update(boot_id="boot-b", timebase_id="linux-boottime:boot-b"),
        lambda p, o: o.update(timebase_id="linux-boottime:boot-b"),
        lambda p, o: p.update(timebase_id=None),
        lambda p, o: p.update(boottime_ns=None),
        lambda p, o: o.update(boottime_ns=True),
        lambda p, o: p.update(boot_id=""),
        lambda p, o: p.update(clock_resolution_us=None),
        lambda p, o: o.update(clock_resolution_us=-1),
        lambda p, o: p.update(wall_utc=None, wall_ns=None),
        lambda p, o: p.update(relative_error_bound_us=-5),
    ],
    ids=[
        "mismatched-boot-id-and-timebase",
        "mismatched-timebase-id",
        "missing-timebase-id",
        "missing-boottime-ns",
        "boolean-boottime-ns",
        "blank-boot-id",
        "missing-clock-resolution-us",
        "negative-clock-resolution-us",
        "missing-wall-utc-and-wall-ns",
        "negative-relative-error-bound-us",
    ],
)
def test_one_clock_is_claimed_only_on_complete_matching_boot_evidence(
    spoil: Callable[[dict[str, Any], dict[str, Any]], None],
) -> None:
    produced, observed = _same_boot(10 * SECOND_US)
    assert rc.evaluate_clock_freshness(produced, observed)["verdict"] == "AVAILABLE"
    spoil(produced, observed)
    result = rc.evaluate_clock_freshness(produced, observed)
    assert (result["available"], result["verdict"]) == (False, UNVERIFIED)


def test_a_host_name_a_utc_spelling_or_a_sync_setting_proves_no_bound() -> None:
    produced = {
        "generated_at_utc": GENERATED_AT,
        "hostname": "noesis-wsl",
        "ntp_synchronized": True,
    }
    observed = {"wall_utc": _at(10).isoformat(), "hostname": "noesis-wsl", "timezone": "UTC"}
    assert rc.evaluate_clock_freshness(produced, observed)["verdict"] == UNVERIFIED
    for provenance in ("hostname", "UTC", "ntp synchronized", "chrony", "timedatectl", "", None):
        bounded = {
            "relative_error_bound_us": 500_000,
            "bound_provenance": provenance,
            "bound_measured_at_utc": _at(-30).isoformat(),
            "bound_valid_for_seconds": 600,
        }
        result = rc.evaluate_clock_freshness({**produced, **bounded}, {**observed, **bounded})
        assert result["verdict"] == UNVERIFIED, provenance


@pytest.mark.parametrize(
    ("produced", "observed", "verdict"),
    [
        (None, {"wall_utc": GENERATED_AT}, UNVERIFIED),
        ({"generated_at_utc": GENERATED_AT}, None, UNVERIFIED),
        ("not-a-mapping", {"wall_utc": GENERATED_AT}, UNVERIFIED),
        ({}, {"wall_utc": GENERATED_AT}, "UNAVAILABLE_MISSING"),
        ({"generated_at_utc": GENERATED_AT}, {}, "UNAVAILABLE_MISSING"),
        ({"generated_at_utc": "yesterday"}, {"wall_utc": GENERATED_AT}, "UNAVAILABLE_INVALID"),
        (
            {"generated_at_utc": "2026-12-03T15:00:00"},
            {"wall_utc": GENERATED_AT},
            "UNAVAILABLE_INVALID",
        ),
        (
            {"generated_at_utc": "2026-12-03T10:00:00-05:00"},
            {"wall_utc": GENERATED_AT},
            "UNAVAILABLE_INVALID",
        ),
        ({"generated_at_utc": GENERATED_AT}, {"wall_utc": 1764774000}, "UNAVAILABLE_INVALID"),
        (
            {"generated_at_utc": GENERATED_AT},
            {"wall_utc": GENERATED_AT, "wall_ns": 5},
            "UNAVAILABLE_INVALID",
        ),
    ],
)
def test_missing_and_malformed_stamps_keep_their_own_reasons(
    produced: Any, observed: Any, verdict: str
) -> None:
    result = rc.evaluate_clock_freshness(produced, observed)
    assert (result["available"], result["verdict"], result["reason"]) == (False, verdict, verdict)
    assert set(result) == FRESHNESS_KEYS


@pytest.mark.parametrize("ceiling", [0, -1, True, 180.0, "180", None])
def test_a_ceiling_that_is_not_a_positive_integer_is_refused(ceiling: Any) -> None:
    produced, observed = _same_boot(SECOND_US)
    with pytest.raises(ValueError):
        rc.evaluate_clock_freshness(produced, observed, ceiling_seconds=ceiling)


# --------------------------------------------------------------------------------------
# Freshness: two clocks
# --------------------------------------------------------------------------------------


def _endpoint(
    at: datetime, bound_us: int | None, *, label: bool = False, **over: Any
) -> dict[str, Any]:
    """One side of a cross-clock comparison with its own measured error bound."""
    clock: dict[str, Any] = {("generated_at_utc" if label else "wall_utc"): at.isoformat()}
    if bound_us is not None:
        clock.update(
            relative_error_bound_us=bound_us,
            bound_provenance="paired-reference-measurement",
            bound_measured_at_utc=(at - timedelta(seconds=30)).isoformat(),
            bound_valid_for_seconds=600,
        )
    clock.update(over)
    return clock


def _offset(kind: str = rc.BOUND_KIND_PAIRED_TWO_WAY_EXCHANGE, **over: Any) -> dict[str, Any]:
    evidence: dict[str, Any] = {
        "bound_evidence_kind": kind,
        "bound_provenance": "paired-two-way-exchange:producer<->reader",
        "bound_record_sha256": RECORD_SHA,
        "measurement_start_utc": _at(-60).isoformat(),
        "measurement_end_utc": _at(-59).isoformat(),
        "bound_valid_from_utc": _at(-60).isoformat(),
        "bound_valid_until_utc": _at(600).isoformat(),
        "bound_validity_clock": "reader_wall_utc",
        "includes_drift_and_resolution": True,
    }
    evidence.update(over)
    return evidence


@pytest.mark.parametrize(
    ("age_us", "produced_bound", "observed_bound", "verdict", "lower", "upper"),
    [
        # a = 0.1 s, d = 0.5 s: the lower bound is -0.4 s and availability is unproven.
        (100_000, 250_000, 250_000, UNVERIFIED, -400_000, 600_000),
        (10 * SECOND_US, 250_000, 250_000, "AVAILABLE", 9_500_000, 10_500_000),
        (500_000, 250_000, 250_000, "AVAILABLE", 0, SECOND_US),
        (-SECOND_US, 250_000, 250_000, "UNAVAILABLE_INVALID", -1_500_000, -500_000),
        (-500_000, 250_000, 250_000, UNVERIFIED, -SECOND_US, 0),
        (179_500_000 - 1, 250_000, 250_000, "AVAILABLE", 178_999_999, 179_999_999),
        # The upper bound equal to the ceiling is unavailable.
        (179_500_000, 250_000, 250_000, UNVERIFIED, 179_000_000, 180_000_000),
        (180_500_000, 250_000, 250_000, "UNAVAILABLE_STALE", 180_000_000, 181_000_000),
        (180_500_000 - 1, 250_000, 250_000, UNVERIFIED, 179_999_999, 180_999_999),
        (5 * SECOND_US, 0, 7, "AVAILABLE", 5 * SECOND_US - 7, 5 * SECOND_US + 7),
    ],
)
def test_two_clocks_sum_both_measured_bounds_around_the_raw_age(
    age_us: int, produced_bound: int, observed_bound: int, verdict: str, lower: int, upper: int
) -> None:
    produced = _endpoint(BASE, produced_bound, label=True)
    observed = _endpoint(_at(us=age_us), observed_bound)
    result = rc.evaluate_clock_freshness(produced, observed)
    assert result["verdict"] == verdict
    assert (result["lower_bound_us"], result["upper_bound_us"]) == (lower, upper)
    assert result["raw_age_us"] == result["observed_age_us"] == age_us
    assert result["bound_us"] == produced_bound + observed_bound
    assert result["offset_mode"] == "absolute_bound"
    assert result["same_timebase"] is False
    assert result["bound_provenance"] == "paired-reference-measurement"


@pytest.mark.parametrize(
    "spoil",
    [
        # only one side measured, a zero bound, and each way a bound can be unusable
        lambda p, o: p.pop("relative_error_bound_us"),
        lambda p, o: o.pop("relative_error_bound_us"),
        lambda p, o: (p.update(relative_error_bound_us=0), o.update(relative_error_bound_us=0)),
        lambda p, o: p.update(relative_error_bound_us=-1),
        lambda p, o: o.update(relative_error_bound_us=True),
        lambda p, o: o.update(relative_error_bound_us=2.5),
        lambda p, o: p.update(bound_provenance="one-way timestamp"),
        lambda p, o: p.pop("bound_measured_at_utc"),
        lambda p, o: o.update(bound_measured_at_utc="recently"),
        lambda p, o: o.pop("bound_valid_for_seconds"),
        lambda p, o: o.update(bound_valid_for_seconds=0),
        # expired at the observation, and measured only after the production
        lambda p, o: o.update(bound_valid_for_seconds=30),
        lambda p, o: p.update(bound_measured_at_utc=_at(1).isoformat()),
        lambda p, o: o.update(
            bound_valid_for_seconds=None, bound_expires_at_utc=_at(5).isoformat()
        ),
    ],
    ids=[
        "missing-produced-relative-error-bound",
        "missing-observed-relative-error-bound",
        "zero-relative-error-bound-both",
        "negative-produced-relative-error-bound",
        "boolean-observed-relative-error-bound",
        "float-observed-relative-error-bound",
        "untrusted-one-way-provenance",
        "missing-bound-measured-at-utc",
        "malformed-bound-measured-at-utc",
        "missing-bound-valid-for-seconds",
        "zero-bound-valid-for-seconds",
        "expired-at-observation-instant",
        "measured-after-production-instant",
        "expired-explicit-bound-expires-at-utc",
    ],
)
def test_a_cross_clock_bound_must_be_measured_and_hold_at_its_instant(
    spoil: Callable[[dict[str, Any], dict[str, Any]], Any],
) -> None:
    produced = _endpoint(BASE, 250_000, label=True)
    observed = _endpoint(_at(10), 250_000)
    assert rc.evaluate_clock_freshness(produced, observed)["verdict"] == "AVAILABLE"
    spoil(produced, observed)
    result = rc.evaluate_clock_freshness(produced, observed)
    assert (result["available"], result["verdict"]) == (False, UNVERIFIED)


def test_an_explicit_bound_needs_typed_measurement_evidence() -> None:
    produced = {"generated_at_utc": GENERATED_AT}
    observed = {"wall_utc": _at(10).isoformat()}
    bare = rc.evaluate_clock_freshness(
        produced,
        observed,
        explicit_relative_error_bound_us=500_000,
        bound_provenance="paired-exchange",
    )
    assert bare["verdict"] == UNVERIFIED
    symmetric = rc.evaluate_clock_freshness(
        produced,
        observed,
        explicit_relative_error_bound_us=500_000,
        offset_evidence=_offset(rc.BOUND_KIND_SYMMETRIC_MEASURED_BOUND),
    )
    assert symmetric["verdict"] == "AVAILABLE"
    assert symmetric["offset_mode"] == "absolute_bound"
    assert (symmetric["lower_bound_us"], symmetric["upper_bound_us"]) == (9_500_000, 10_500_000)
    assert symmetric["bound_evidence_kind"] == "SYMMETRIC_MEASURED_BOUND"
    assert symmetric["bound_record_sha256"] == RECORD_SHA
    assert symmetric["bound_valid_from_utc"] == _at(-60).isoformat()
    assert symmetric["bound_valid_until_utc"] == _at(600).isoformat()
    assert symmetric["bound_measured_at_utc"] == _at(-59).isoformat()
    assert symmetric["bound_valid_for_seconds"] == 660
    bad_bounds: tuple[Any, ...] = (-1, True, 0.5, "500000")
    for bad in bad_bounds:
        refused = rc.evaluate_clock_freshness(
            produced,
            observed,
            explicit_relative_error_bound_us=bad,
            offset_evidence=_offset(rc.BOUND_KIND_SYMMETRIC_MEASURED_BOUND),
        )
        assert refused["verdict"] == UNVERIFIED, bad
    # A zero bound across two clocks is not demonstrated comparability.
    zero = rc.evaluate_clock_freshness(
        produced,
        observed,
        explicit_relative_error_bound_us=0,
        offset_evidence=_offset(rc.BOUND_KIND_SYMMETRIC_MEASURED_BOUND),
    )
    assert zero["verdict"] == UNVERIFIED


@pytest.mark.parametrize(
    ("lo", "hi", "drift", "lower", "upper"),
    [
        # the producer's clock is 2 s to 3 s ahead of the reader's: the true age is older
        (2 * SECOND_US, 3 * SECOND_US, None, 12 * SECOND_US, 13 * SECOND_US),
        # the producer's clock is behind: the true age is younger
        (-3 * SECOND_US, -2 * SECOND_US, None, 7 * SECOND_US, 8 * SECOND_US),
        (-250_000, 400_000, None, 9_750_000, 10_400_000),
        # stated drift and resolution widen both ends outward
        (-250_000, 400_000, 1_500, 9_748_500, 10_401_500),
        (-250_001, 400_000, 0, 9_749_999, 10_400_000),
    ],
)
def test_signed_offset_interval_and_its_midpoint_radius_form(
    lo: int, hi: int, drift: int | None, lower: int, upper: int
) -> None:
    produced = {"generated_at_utc": GENERATED_AT}
    observed = {"wall_utc": _at(10).isoformat()}
    includes = drift is None
    interval = rc.evaluate_clock_freshness(
        produced,
        observed,
        offset_evidence=_offset(
            offset_lo_us=lo,
            offset_hi_us=hi,
            includes_drift_and_resolution=includes,
            drift_resolution_us=drift,
        ),
    )
    assert interval["verdict"] == "AVAILABLE"
    assert interval["offset_mode"] == "signed_offset_interval"
    assert (interval["offset_lo_us"], interval["offset_hi_us"]) == (lo, hi)
    assert interval["raw_age_us"] == 10 * SECOND_US
    assert (interval["lower_bound_us"], interval["upper_bound_us"]) == (lower, upper)
    assert interval["drift_resolution_us"] == (drift or 0)
    assert interval["includes_drift_and_resolution"] is includes
    age, bound = interval["observed_age_us"], interval["bound_us"]
    assert age == (lower + upper) // 2
    assert bound == max(age - lower, upper - age)
    assert age - bound <= lower and upper <= age + bound
    if (hi - lo) % 2 == 0:
        mid = rc.evaluate_clock_freshness(
            produced,
            observed,
            offset_evidence=rc.ClockOffsetEvidence(
                **_offset(
                    offset_midpoint_us=(lo + hi) // 2,
                    residual_radius_us=(hi - lo) // 2,
                    includes_drift_and_resolution=includes,
                    drift_resolution_us=drift,
                )
            ),
        )
        assert mid["offset_mode"] == "corrected_midpoint_radius"
        for key in ("lower_bound_us", "upper_bound_us", "observed_age_us", "bound_us", "verdict"):
            assert mid[key] == interval[key], key
        assert (mid["offset_midpoint_us"], mid["residual_radius_us"]) == (
            (lo + hi) // 2,
            (hi - lo) // 2,
        )


def test_bounds_are_rounded_outward_from_nanoseconds() -> None:
    # 0.9 us of raw age with a zero-centred 0.5 us... expressed in whole us offsets: the wall
    # readings differ by 900 ns, so the interval [-1 us + 900 ns, 0 us + 900 ns] must round to
    # [-1, 1], never to [0, 1].
    base_ns = (BASE - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(microseconds=1) * 1000
    produced = {"wall_utc": GENERATED_AT, "wall_ns": base_ns + 50}
    observed = {"wall_utc": GENERATED_AT, "wall_ns": base_ns + 950}
    result = rc.evaluate_clock_freshness(
        produced, observed, offset_evidence=_offset(offset_lo_us=-1, offset_hi_us=0)
    )
    assert (result["lower_bound_us"], result["upper_bound_us"]) == (-1, 1)
    assert result["verdict"] == UNVERIFIED
    assert result["raw_age_us"] == 0
    # The reverse order is a raw difference of -900 ns: floor and ceiling again move outward.
    result = rc.evaluate_clock_freshness(
        observed, produced, offset_evidence=_offset(offset_lo_us=0, offset_hi_us=1)
    )
    assert (result["lower_bound_us"], result["upper_bound_us"]) == (-1, 1)
    assert result["raw_age_us"] == -1


@pytest.mark.parametrize(
    "over",
    [
        {"bound_evidence_kind": rc.BOUND_KIND_ONE_WAY_TIMESTAMP},
        {"bound_evidence_kind": "GUESSED"},
        {"bound_evidence_kind": None},
        {"bound_evidence_kind": rc.BOUND_KIND_SAME_BOOT_BOOTTIME},
        {"bound_provenance": "one-way timestamp from the producer"},
        {"bound_provenance": "hostname"},
        {"bound_provenance": ""},
        {"bound_record_sha256": None},
        {"bound_record_sha256": "abc"},
        {"measurement_start_utc": None},
        {"measurement_end_utc": "later"},
        {
            "measurement_start_utc": _at(-10).isoformat(),
            "measurement_end_utc": _at(-20).isoformat(),
        },
        {"bound_valid_from_utc": None},
        {"bound_valid_until_utc": "soon"},
        {"bound_validity_clock": " "},
        # the span must contain both instants: the production at BASE and the read at +10 s
        {"bound_valid_from_utc": _at(1).isoformat()},
        {"bound_valid_until_utc": _at(9).isoformat()},
        {"includes_drift_and_resolution": None},
        {"includes_drift_and_resolution": "yes"},
        {"includes_drift_and_resolution": True, "drift_resolution_us": 5},
        {"includes_drift_and_resolution": False},
        {"includes_drift_and_resolution": False, "drift_resolution_us": -1},
        {"includes_drift_and_resolution": False, "drift_resolution_us": True},
        {"offset_lo_us": 5, "offset_hi_us": 4},
        {"offset_lo_us": 0, "offset_hi_us": None},
        {"offset_lo_us": 0.5, "offset_hi_us": 1},
        {
            "offset_lo_us": None,
            "offset_hi_us": None,
            "offset_midpoint_us": 0,
            "residual_radius_us": -1,
        },
        {"offset_midpoint_us": 0, "residual_radius_us": 1},
        # a zero-width offset is an exact relation nobody measured
        {"offset_lo_us": 7, "offset_hi_us": 7},
    ],
)
def test_offset_evidence_that_proves_nothing_fails_closed(over: dict[str, Any]) -> None:
    produced = {"generated_at_utc": GENERATED_AT}
    observed = {"wall_utc": _at(10).isoformat()}
    good = _offset(offset_lo_us=-250_000, offset_hi_us=250_000)
    assert (
        rc.evaluate_clock_freshness(produced, observed, offset_evidence=good)["verdict"]
        == "AVAILABLE"
    )
    result = rc.evaluate_clock_freshness(produced, observed, offset_evidence={**good, **over})
    assert (result["available"], result["verdict"]) == (False, UNVERIFIED)
    not_evidence: Any = "paired"
    unreadable = rc.evaluate_clock_freshness(produced, observed, offset_evidence=not_evidence)
    assert unreadable["verdict"] == UNVERIFIED


def test_the_validity_span_is_judged_on_the_two_instants_never_on_the_time_of_evaluation() -> None:
    # The span ended in 2026; evaluating it now, long after, gives the verdict it always had.
    produced = {"generated_at_utc": GENERATED_AT}
    observed = {"wall_utc": _at(10).isoformat()}
    evidence = _offset(
        offset_lo_us=-1000, offset_hi_us=1000, bound_valid_until_utc=_at(10).isoformat()
    )
    assert datetime.now(UTC) > _at(600)
    first = rc.evaluate_clock_freshness(produced, observed, offset_evidence=evidence)
    assert first["verdict"] == "AVAILABLE"
    assert rc.evaluate_clock_freshness(produced, observed, offset_evidence=evidence) == first


def _stepped_read(wall_step_us: int, *, tolerance_us: int = 1_000) -> dict[str, Any]:
    """A read 60.5 s after publication whose reader wall clock stepped since the exchange."""
    true_age_us = 60_500_000
    publication = {
        "wall_utc": GENERATED_AT,
        "boot_id": "publisher-boot",
        "boottime_ns": 5 * 10**12,
        "clock_resolution_us": 1,
    }
    reader = {
        # What the reader's wall clock shows at the read, and its boot time at that moment.
        "wall_utc": _at(us=true_age_us + wall_step_us).isoformat(),
        "boot_id": "reader-boot",
        "boottime_ns": 9 * 10**12 + (30 * SECOND_US + true_age_us) * 1000,
        "clock_resolution_us": 1,
    }
    evidence = _offset(
        offset_lo_us=-50_000,
        offset_hi_us=50_000,
        # The offset was measured 30 s before publication, when both clocks agreed.
        observer_exchange_wall_utc=_at(-30).isoformat(),
        observer_exchange_boottime_ns=9 * 10**12,
        observer_exchange_boot_id="reader-boot",
        producer_exchange_wall_utc=_at(-30).isoformat(),
        producer_exchange_boottime_ns=5 * 10**12 - 30 * SECOND_US * 1000,
        producer_exchange_boot_id="publisher-boot",
        continuity_tolerance_us=tolerance_us,
    )
    return rc.evaluate_clock_freshness(
        publication,
        reader,
        ceiling_seconds=rc.PUBLICATION_FRESHNESS_CEILING_SECONDS,
        offset_evidence=evidence,
    )


def test_a_two_second_backward_wall_step_cannot_hide_a_stale_read() -> None:
    # Without a step the 60.5 s read is proven expired.
    honest = _stepped_read(0)
    assert honest["verdict"] == "UNAVAILABLE_STALE"
    assert honest["raw_age_us"] == 60_500_000
    # The reader's wall clock stepped back 2 s: the raw age reads 58.5 s, under the ceiling.
    stepped = _stepped_read(-2 * SECOND_US)
    assert stepped["raw_age_us"] == 58_500_000
    assert (stepped["available"], stepped["verdict"]) == (False, UNVERIFIED)
    # A divergence inside the tolerance is not a step.
    assert _stepped_read(-900)["verdict"] == "UNAVAILABLE_STALE"
    assert _stepped_read(-1_100)["verdict"] == UNVERIFIED
    assert _stepped_read(2 * SECOND_US)["verdict"] == UNVERIFIED
    # A wide tolerance cannot hide a 2 s step on a 60.5 s read: the discrepancy widens the interval.
    wide = _stepped_read(-2 * SECOND_US, tolerance_us=2 * SECOND_US)
    assert wide["verdict"] == UNVERIFIED
    assert wide["available"] is False
    assert wide["lower_bound_us"] <= 60_500_000 <= wide["upper_bound_us"]


def test_sub_tolerance_wall_discrepancy_is_folded_into_both_freshness_edges() -> None:
    """P1 #1: sub-tolerance steps on either side widen the interval so true age stays enclosed."""

    def _anchored(
        true_age_us: int,
        ceiling: int,
        *,
        producer_step_ns: int = 0,
        observer_step_ns: int = 0,
        tolerance_us: int = 1_000,
        symmetric: bool = False,
    ) -> dict[str, Any]:
        base_ns = (BASE - datetime(1970, 1, 1, tzinfo=UTC)) // timedelta(microseconds=1) * 1000
        p_wall_ns = base_ns + producer_step_ns
        o_wall_ns = base_ns + true_age_us * 1000 + observer_step_ns
        p_wall_dt = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=p_wall_ns // 1000)
        o_wall_dt = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=o_wall_ns // 1000)
        produced = {
            "wall_utc": p_wall_dt.isoformat(),
            "wall_ns": p_wall_ns,
            "boot_id": "publisher-boot",
            "boottime_ns": 5 * 10**12,
            "clock_resolution_us": 1,
        }
        observed = {
            "wall_utc": o_wall_dt.isoformat(),
            "wall_ns": o_wall_ns,
            "boot_id": "reader-boot",
            "boottime_ns": 9 * 10**12 + (30 * SECOND_US + true_age_us) * 1000,
            "clock_resolution_us": 1,
        }
        exchange_kw: dict[str, Any] = {
            "observer_exchange_wall_utc": _at(-30).isoformat(),
            "observer_exchange_boottime_ns": 9 * 10**12,
            "observer_exchange_boot_id": "reader-boot",
            "producer_exchange_wall_utc": _at(-30).isoformat(),
            "producer_exchange_boottime_ns": 5 * 10**12 - 30 * SECOND_US * 1000,
            "producer_exchange_boot_id": "publisher-boot",
            "continuity_tolerance_us": tolerance_us,
        }
        if symmetric:
            return rc.evaluate_clock_freshness(
                produced,
                observed,
                ceiling_seconds=ceiling,
                explicit_relative_error_bound_us=10,
                offset_evidence=_offset(rc.BOUND_KIND_SYMMETRIC_MEASURED_BOUND, **exchange_kw),
            )
        return rc.evaluate_clock_freshness(
            produced,
            observed,
            ceiling_seconds=ceiling,
            offset_evidence=_offset(offset_lo_us=-10, offset_hi_us=10, **exchange_kw),
        )

    # Positive controls with zero step incur zero extra widening at both 60 s and 180 s edges.
    for true_age, ceiling in ((59_999_980, 60), (179_999_980, 180)):
        clean = _anchored(true_age, ceiling)
        assert clean["verdict"] == "AVAILABLE"
        assert (clean["lower_bound_us"], clean["upper_bound_us"]) == (
            true_age - 10,
            true_age + 10,
        )
    # Expired (60 s + 123 us) and boundary-straddling (180 s - 1 us) reads can never certify
    # AVAILABLE under sub-tolerance movements at either or both endpoints.
    for true_age, ceiling in ((60_000_123, 60), (179_999_999, 180)):
        for p_step_us, o_step_us in (
            (0, 0),
            (0, -900),
            (0, 900),
            (900, 0),
            (-900, 0),
            (500, -500),
            (-500, 500),
        ):
            for symmetric in (False, True):
                res = _anchored(
                    true_age,
                    ceiling,
                    producer_step_ns=p_step_us * 1000,
                    observer_step_ns=o_step_us * 1000,
                    symmetric=symmetric,
                )
                assert res["available"] is False, (true_age, p_step_us, o_step_us, symmetric)
                assert res["verdict"] != "AVAILABLE"
                assert res["lower_bound_us"] <= true_age <= res["upper_bound_us"]
    # Sub-microsecond discrepancy rounds outward conservatively to whole microseconds.
    sub_us = _anchored(59_999_980, 60, observer_step_ns=-400)
    assert sub_us["verdict"] == "AVAILABLE"
    assert sub_us["lower_bound_us"] <= 59_999_980 <= sub_us["upper_bound_us"]
    assert sub_us["upper_bound_us"] - sub_us["lower_bound_us"] >= 22


def test_offset_validity_span_is_enforced_on_declared_timebase_over_projected_intervals() -> None:
    """P1 #2: validity span covers both instants on the named timebase over full offset bounds."""
    produced = _endpoint(_at(), None, label=True)
    observed = _endpoint(_at(10), None)
    # Mac witness: producer-minus-reader offset ~+2 s places producer at ~-2 s on reader clock.
    offset_variants: tuple[dict[str, Any], ...] = (
        {"offset_lo_us": 1_999_999, "offset_hi_us": 2_000_001},
        {"offset_midpoint_us": 2_000_000, "residual_radius_us": 1},
    )
    for kw in offset_variants:
        for clock_name in ("reader_wall_utc", "observer_wall_utc"):
            covered = rc.evaluate_clock_freshness(
                produced,
                observed,
                offset_evidence=_offset(
                    bound_validity_clock=clock_name,
                    bound_valid_from_utc=_at(-3).isoformat(),
                    **kw,
                ),
            )
            assert covered["verdict"] == "AVAILABLE"
            assert (covered["lower_bound_us"], covered["upper_bound_us"]) == (
                11_999_999,
                12_000_001,
            )
            excluded = rc.evaluate_clock_freshness(
                produced,
                observed,
                offset_evidence=_offset(
                    bound_validity_clock=clock_name,
                    bound_valid_from_utc=_at(-1).isoformat(),
                    **kw,
                ),
            )
            assert (excluded["available"], excluded["verdict"]) == (False, UNVERIFIED)
    # On producer_wall_utc, reader instant projects to [10 + 1.999999, 10 + 2.000001] s.
    prod_ok = rc.evaluate_clock_freshness(
        produced,
        observed,
        offset_evidence=_offset(
            bound_validity_clock="producer_wall_utc",
            bound_valid_from_utc=_at(-1).isoformat(),
            bound_valid_until_utc=_at(13).isoformat(),
            offset_lo_us=1_999_999,
            offset_hi_us=2_000_001,
        ),
    )
    assert prod_ok["verdict"] == "AVAILABLE"
    prod_expired = rc.evaluate_clock_freshness(
        produced,
        observed,
        offset_evidence=_offset(
            bound_validity_clock="producer_wall_utc",
            bound_valid_from_utc=_at(-1).isoformat(),
            bound_valid_until_utc=_at(11).isoformat(),
            offset_lo_us=1_999_999,
            offset_hi_us=2_000_001,
        ),
    )
    assert prod_expired["verdict"] == UNVERIFIED
    # Negative offset: producer behind reader by 5 s projects producer to +15 s on reader clock.
    p_late = _endpoint(_at(10), None, label=True)
    o_late = _endpoint(_at(12), None)
    neg_expired = rc.evaluate_clock_freshness(
        p_late,
        o_late,
        offset_evidence=_offset(
            bound_validity_clock="reader_wall_utc",
            bound_valid_from_utc=_at(0).isoformat(),
            bound_valid_until_utc=_at(14).isoformat(),
            offset_lo_us=-5_000_001,
            offset_hi_us=-4_999_999,
        ),
    )
    assert neg_expired["verdict"] == UNVERIFIED
    # Drift margin extending projected producer instant past valid_from fails closed.
    drift_excluded = rc.evaluate_clock_freshness(
        produced,
        observed,
        offset_evidence=_offset(
            bound_validity_clock="reader_wall_utc",
            bound_valid_from_utc=_at(-2.5).isoformat(),
            offset_lo_us=1_999_999,
            offset_hi_us=2_000_001,
            includes_drift_and_resolution=False,
            drift_resolution_us=600_000,
        ),
    )
    assert drift_excluded["verdict"] == UNVERIFIED
    # Unsupported or unknown validity timebases fail closed.
    for bad_clock in ("utc", "wall_utc", "monotonic", "READER_WALL_UTC", " reader_wall_utc ", []):
        bad = rc.evaluate_clock_freshness(
            produced,
            observed,
            offset_evidence=_offset(
                bound_validity_clock=bad_clock,
                offset_lo_us=-1_000,
                offset_hi_us=1_000,
            ),
        )
        assert (bad["available"], bad["verdict"]) == (False, UNVERIFIED), bad_clock
        assert set(bad) == FRESHNESS_KEYS


def test_malformed_clock_evidence_returns_unverified_without_raising() -> None:
    """P2: JSON-representable malformed kinds and extreme durations never raise exceptions."""
    produced = _endpoint(_at(), None, label=True)
    observed = _endpoint(_at(10), None)
    for bad_kind in ([], {}, 123, True):
        res = rc.evaluate_clock_freshness(
            produced, observed, offset_evidence=_offset(bound_evidence_kind=bad_kind)
        )
        assert (res["available"], res["verdict"]) == (False, UNVERIFIED)
        assert set(res) == FRESHNESS_KEYS
    for huge_seconds in (10**12, 10**100):
        res_p = rc.evaluate_clock_freshness(
            _endpoint(_at(), 250_000, label=True, bound_valid_for_seconds=huge_seconds),
            _endpoint(_at(10), 250_000),
        )
        assert (res_p["available"], res_p["verdict"]) == (False, UNVERIFIED)
        assert set(res_p) == FRESHNESS_KEYS
        res_o = rc.evaluate_clock_freshness(
            _endpoint(_at(), 250_000, label=True),
            _endpoint(_at(10), 250_000, bound_valid_for_seconds=huge_seconds),
        )
        assert (res_o["available"], res_o["verdict"]) == (False, UNVERIFIED)
        assert set(res_o) == FRESHNESS_KEYS


@pytest.mark.parametrize(
    "over",
    [
        {"observer_exchange_boot_id": "another-boot"},
        {"observer_exchange_boottime_ns": None},
        {"observer_exchange_wall_utc": "then"},
        {"producer_exchange_boot_id": None},
        {"continuity_tolerance_us": None},
        {"continuity_tolerance_us": -1},
    ],
)
def test_an_exchange_point_that_cannot_be_checked_fails_closed(over: dict[str, Any]) -> None:
    publication = {"wall_utc": GENERATED_AT, "boot_id": "publisher-boot", "boottime_ns": 5 * 10**12}
    reader = {
        "wall_utc": _at(20).isoformat(),
        "boot_id": "reader-boot",
        "boottime_ns": 9 * 10**12 + 50 * SECOND_US * 1000,
    }
    evidence = _offset(
        offset_lo_us=-50_000,
        offset_hi_us=50_000,
        observer_exchange_wall_utc=_at(-30).isoformat(),
        observer_exchange_boottime_ns=9 * 10**12,
        observer_exchange_boot_id="reader-boot",
        producer_exchange_wall_utc=_at(-30).isoformat(),
        producer_exchange_boottime_ns=5 * 10**12 - 30 * SECOND_US * 1000,
        producer_exchange_boot_id="publisher-boot",
        continuity_tolerance_us=1_000,
    )
    assert (
        rc.evaluate_clock_freshness(publication, reader, offset_evidence=evidence)["verdict"]
        == "AVAILABLE"
    )
    result = rc.evaluate_clock_freshness(publication, reader, offset_evidence={**evidence, **over})
    assert result["verdict"] == UNVERIFIED
    # A side without boot evidence cannot be checked against an exchange point either.
    bare_reader = {"wall_utc": _at(20).isoformat()}
    assert (
        rc.evaluate_clock_freshness(publication, bare_reader, offset_evidence=evidence)["verdict"]
        == UNVERIFIED
    )


# --------------------------------------------------------------------------------------
# Two stages: source at publication, publication at read
# --------------------------------------------------------------------------------------


def _three_clocks(source_age_us: int, publication_age_us: int) -> tuple[dict[str, Any], ...]:
    """Scan, publisher and reader on one boot, with the given true ages between them."""
    boottime = 10**12

    def _clock(offset_us: int) -> dict[str, Any]:
        return {
            "wall_utc": _at(us=offset_us).isoformat(),
            "boot_id": "boot-a",
            "boottime_ns": boottime + offset_us * 1000,
            "clock_resolution_us": 1,
            "timebase_id": "linux-boottime:boot-a",
        }

    source = {"generated_at_utc": GENERATED_AT, "scan_code_digest": SCAN_DIGEST, **_clock(0)}
    return source, _clock(source_age_us), _clock(source_age_us + publication_age_us)


def test_170_seconds_of_source_age_and_20_of_publication_age_both_pass_and_report_190() -> None:
    source, publication, reader = _three_clocks(170 * SECOND_US, 20 * SECOND_US)
    result = rc.evaluate_two_stage_freshness(
        source_clock=source, publication_clock=publication, reader_clock=reader
    )
    assert set(result) == {
        *("source_freshness", "publication_freshness", "both_available"),
        *("content_age_lower_us", "content_age_upper_us", "content_age_midpoint_us"),
    }
    assert result["both_available"] is True
    src, pub = result["source_freshness"], result["publication_freshness"]
    assert (src["verdict"], src["ceiling_us"], src["observed_age_us"]) == (
        "AVAILABLE",
        180_000_000,
        170 * SECOND_US,
    )
    assert (pub["verdict"], pub["ceiling_us"], pub["observed_age_us"]) == (
        "AVAILABLE",
        60_000_000,
        20 * SECOND_US,
    )
    # One publication instant is the end of the first interval and the start of the second.
    assert src["observed_wall_utc"] == pub["produced_wall_utc"] == publication["wall_utc"]
    assert src["observed_local_us"] == pub["produced_local_us"]
    # The content age is 190 s: reported, above either ceiling, and deciding nothing.
    assert result["content_age_midpoint_us"] == 190 * SECOND_US
    assert result["content_age_lower_us"] == src["lower_bound_us"] + pub["lower_bound_us"]
    assert result["content_age_upper_us"] == src["upper_bound_us"] + pub["upper_bound_us"]
    assert (result["content_age_lower_us"], result["content_age_upper_us"]) == (
        190 * SECOND_US - 4,
        190 * SECOND_US + 4,
    )


@pytest.mark.parametrize(
    ("source_age_s", "publication_age_s", "source_verdict", "publication_verdict"),
    [
        # a stale source under a fresh publication stamp: the source stage fails on its own
        (180.5, 5, "UNAVAILABLE_STALE", "AVAILABLE"),
        (400, 1, "UNAVAILABLE_STALE", "AVAILABLE"),
        (180, 5, UNVERIFIED, "AVAILABLE"),
        (10, 60.5, "AVAILABLE", "UNAVAILABLE_STALE"),
        (10, 60, "AVAILABLE", UNVERIFIED),
        (200, 90, "UNAVAILABLE_STALE", "UNAVAILABLE_STALE"),
    ],
)
def test_a_stale_stage_fails_alone_and_the_two_clocks_stay_distinct(
    source_age_s: float, publication_age_s: float, source_verdict: str, publication_verdict: str
) -> None:
    source, publication, reader = _three_clocks(
        int(source_age_s * SECOND_US), int(publication_age_s * SECOND_US)
    )
    result = rc.evaluate_two_stage_freshness(
        source_clock=source, publication_clock=publication, reader_clock=reader
    )
    assert result["source_freshness"]["verdict"] == source_verdict
    assert result["publication_freshness"]["verdict"] == publication_verdict
    assert result["both_available"] is False
    assert result["source_freshness"]["ceiling_us"] == 180_000_000
    assert result["publication_freshness"]["ceiling_us"] == 60_000_000


def test_two_stage_freshness_without_clock_evidence_is_unverified_and_reports_no_content_age() -> (
    None
):
    source, publication, reader = _three_clocks(10 * SECOND_US, 5 * SECOND_US)
    missing_one: tuple[dict[str, Any], ...] = (
        {"source_clock": None, "publication_clock": publication, "reader_clock": reader},
        {"source_clock": source, "publication_clock": None, "reader_clock": reader},
        {"source_clock": source, "publication_clock": publication, "reader_clock": None},
    )
    for kwargs in missing_one:
        result = rc.evaluate_two_stage_freshness(**kwargs)
        assert result["both_available"] is False
        assert UNVERIFIED in (
            result["source_freshness"]["verdict"],
            result["publication_freshness"]["verdict"],
        )
        assert result["content_age_lower_us"] is None
        assert result["content_age_upper_us"] is None
        assert result["content_age_midpoint_us"] is None
    # Across hosts each stage takes its own measured offset evidence.
    cross = rc.evaluate_two_stage_freshness(
        source_clock={"generated_at_utc": GENERATED_AT},
        publication_clock={"wall_utc": _at(170).isoformat()},
        reader_clock={"wall_utc": _at(190).isoformat()},
        source_offset_evidence=_offset(offset_lo_us=-1000, offset_hi_us=1000),
        publication_explicit_bound_us=2000,
        publication_offset_evidence=_offset(rc.BOUND_KIND_SYMMETRIC_MEASURED_BOUND),
    )
    assert cross["both_available"] is True
    assert (cross["content_age_lower_us"], cross["content_age_upper_us"]) == (
        190 * SECOND_US - 3000,
        190 * SECOND_US + 3000,
    )
    assert cross["content_age_midpoint_us"] == 190 * SECOND_US


# --------------------------------------------------------------------------------------
# Attributable closed bars
# --------------------------------------------------------------------------------------

CLOSES = {
    "1m": "2026-12-03T15:00:00+00:00",
    "5m": "2026-12-03T15:00:00+00:00",
    "15m": "2026-12-03T15:00:00+00:00",
    "1h": "2026-12-03T15:00:00+00:00",
}
PRIOR_CLOSE = "2026-12-03T01:00:00+00:00"  # 20:00 ET extended close of the 2 December session
INTRADAY_KEYS = {
    *("interval", "vote", "source_vote", "bar_state", "bar_complete", "bar_close_utc"),
    *(
        "source_bar_close_utc",
        "source_ref",
        "finality_attested",
        "reason",
        "diagnostic_raw_timestamp",
    ),
}
DAILY_KEYS = {
    *("prior_bar_state", "prior_session_date", "prior_close_utc", "current_bar_state"),
    *("current_session_date", "vote", "source_vote", "source_ref", "reason"),
}
INVENTORY_KEYS = {
    *("substantiated_count", "aligned_intervals_count", "direction", "total_intervals"),
    *("inventory_complete", "unaccounted_slots", "mega_trend_unanimous"),
    *("can_emit_unanimity_entry", "four_of_five_observed", "four_of_five_actionable", "slots"),
}


def _closed(
    interval: str,
    vote: Any = 1,
    *,
    symbol: str = "NVDA",
    scan_id: str | None = SCAN_ID,
    close: str | None = None,
    finality_source: str = "exchange_consolidated_final_bar",
    **over: Any,
) -> dict[str, Any]:
    """A slot a producer attests as final for this symbol, interval, close and scan."""
    bar_close = close or CLOSES[interval]
    slot: dict[str, Any] = {
        "interval": interval,
        "bar_state": "CLOSED",
        "bar_complete": True,
        "bar_close_utc": bar_close,
        "vote": vote,
        "source_ref": f"sip:bars:{symbol}:{interval}:{bar_close}",
        "producer_finality": {
            "attested": True,
            "finality_source": finality_source,
            "symbol": symbol,
            "interval": interval,
            "bar_close_utc": bar_close,
            "scan_id": scan_id,
        },
    }
    slot.update(over)
    return slot


def _daily(
    vote: Any = 1, *, symbol: str = "NVDA", scan_id: str | None = SCAN_ID, **over: Any
) -> dict[str, Any]:
    slot: dict[str, Any] = {
        "interval": "1D",
        "vote": vote,
        "prior_bar_state": "CLOSED",
        "prior_session_date": "2026-12-02",
        "prior_close_utc": PRIOR_CLOSE,
        "current_bar_state": "PENDING",
        "current_session_date": "2026-12-03",
        "current_session_1m_bar_close_utc": CLOSES["1m"],
        "source_ref": f"sip:daily:{symbol}:2026-12-02",
        "producer_finality": {
            "attested": True,
            "finality_source": "exchange_session_close",
            "symbol": symbol,
            "interval": "1D",
            "prior_close_utc": PRIOR_CLOSE,
            "scan_id": scan_id,
        },
    }
    slot.update(over)
    return slot


def _five(votes: tuple[Any, ...] = (1, 1, 1, 1, 1), *, symbol: str = "NVDA") -> dict[str, Any]:
    slots: dict[str, Any] = {
        interval: _closed(interval, vote, symbol=symbol)
        for interval, vote in zip(rc.INTRADAY_TIMEFRAME_SLOTS, votes[:4], strict=True)
    }
    slots["1D"] = _daily(votes[4], symbol=symbol)
    return slots


def _decide(slot: Any, interval: str = "1m", **over: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "expected_symbol": "NVDA",
        "expected_interval": interval,
        "expected_scan_id": SCAN_ID,
        "as_of_utc": GENERATED_AT,
    }
    kwargs.update(over)
    return rc.evaluate_bar_finality(slot, **kwargs)


def _inventory(slots: Any, **over: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"symbol": "NVDA", "scan_id": SCAN_ID, "as_of_utc": GENERATED_AT}
    kwargs.update(over)
    return rc.evaluate_mtf_bar_inventory(slots, **kwargs)


def test_an_attested_closed_bar_is_counted_with_an_integer_vote() -> None:
    for raw, vote in (("LONG", 1), (1, 1), ("SHORT", -1), (-1, -1), ("NEUTRAL", 0), (0, 0)):
        result = _decide(_closed("5m", raw), "5m")
        assert set(result) == INTRADAY_KEYS
        assert result == {
            "interval": "5m",
            "vote": vote,
            "source_vote": vote,
            "bar_state": "CLOSED",
            "bar_complete": True,
            "bar_close_utc": CLOSES["5m"],
            "source_bar_close_utc": None,
            "source_ref": f"sip:bars:NVDA:5m:{CLOSES['5m']}",
            "finality_attested": True,
            "reason": None,
            "diagnostic_raw_timestamp": None,
        }
    # A Z spelling is the same instant and is emitted in the canonical form.
    zulu = _closed("1h", 1, close="2026-12-03T15:00:00Z")
    assert _decide(zulu, "1h")["bar_close_utc"] == "2026-12-03T15:00:00+00:00"


def test_a_live_minute_timestamp_without_finality_is_observed_only() -> None:
    """Item 478 case 036: a valid observed 1m time, no producer finality."""
    observed = {"interval": "1m", "source_bar_close_utc": CLOSES["1m"], "source_vote": 1}
    result = _decide(observed)
    assert result == {
        "interval": "1m",
        "vote": None,
        "source_vote": 1,
        "bar_state": "UNAVAILABLE",
        "bar_complete": False,
        "bar_close_utc": None,
        "source_bar_close_utc": CLOSES["1m"],
        "source_ref": None,
        "finality_attested": False,
        "reason": "SOURCE_BAR_FINALITY_NOT_ATTESTED",
        "diagnostic_raw_timestamp": None,
    }
    inventory = rc.build_unattested_scanner_bar_inventory(
        symbol="NVDA",
        observed_1m_close_utc=CLOSES["1m"],
        observed_1m_vote="LONG",
        scan_id=SCAN_ID,
        as_of_utc=GENERATED_AT,
    )
    assert set(inventory) == INVENTORY_KEYS
    assert inventory["slots"]["1m"] == result
    assert inventory["inventory_complete"] is True
    assert inventory["substantiated_count"] == 0
    assert (inventory["aligned_intervals_count"], inventory["direction"]) == (None, None)
    assert inventory["mega_trend_unanimous"] is False
    assert inventory["can_emit_unanimity_entry"] is False
    assert inventory["four_of_five_observed"] is False
    for interval in ("5m", "15m", "1h"):
        assert inventory["slots"][interval]["reason"] == "SOURCE_BAR_CLOSE_NOT_PUBLISHED"
        assert inventory["slots"][interval]["bar_state"] == "UNAVAILABLE"
    assert inventory["slots"]["1D"]["reason"] == "DEPENDS_ON_1M_UNAVAILABLE"


@pytest.mark.parametrize(
    "spoil",
    [
        # probe H04: the label says CLOSED, nothing attributable stands behind it
        lambda s: s.pop("producer_finality"),
        lambda s: s["producer_finality"].update(finality_source="self_asserted"),
        lambda s: s["producer_finality"].update(finality_source="floored_quote"),
        lambda s: s["producer_finality"].update(finality_source="Floored Quote"),
        lambda s: s["producer_finality"].update(finality_source="relabelled"),
        lambda s: s["producer_finality"].update(finality_source="unattested"),
        lambda s: s["producer_finality"].update(finality_source=""),
        lambda s: s["producer_finality"].pop("finality_source"),
        lambda s: s["producer_finality"].update(attested="true"),
        lambda s: s["producer_finality"].update(attested=False),
        # the join: symbol, interval, close and scan must be the slot's own
        lambda s: s["producer_finality"].update(symbol="AMD"),
        lambda s: s["producer_finality"].update(interval="1m"),
        lambda s: s["producer_finality"].update(bar_close_utc="2026-12-03T14:55:00+00:00"),
        lambda s: s["producer_finality"].update(
            scan_id=rc.build_scan_id(GENERATED_AT, OTHER_DIGEST)
        ),
        lambda s: s["producer_finality"].pop("scan_id"),
        lambda s: s.update(bar_complete=False),
        lambda s: s.update(bar_complete=1),
        lambda s: s.update(bar_state="UNAVAILABLE"),
        lambda s: s.pop("bar_state"),
        lambda s: s.pop("source_ref"),
        lambda s: s.update(source_ref=" "),
        lambda s: s.update(source_ref="x" * 129),
    ],
    ids=[
        "missing-producer-finality",
        "finality-source-self-asserted",
        "finality-source-floored-quote",
        "finality-source-floored-quote-titlecase",
        "finality-source-relabelled",
        "finality-source-unattested",
        "finality-source-empty",
        "missing-finality-source",
        "attested-string-true",
        "attested-false",
        "join-mismatched-symbol",
        "join-mismatched-interval",
        "join-mismatched-bar-close-utc",
        "join-mismatched-scan-id",
        "join-missing-scan-id",
        "bar-complete-false",
        "bar-complete-int-one",
        "bar-state-unavailable",
        "missing-bar-state",
        "missing-source-ref",
        "blank-source-ref",
        "overlong-source-ref",
    ],
)
def test_a_relabelled_self_asserted_or_unjoined_bar_is_not_counted(
    spoil: Callable[[dict[str, Any]], Any],
) -> None:
    slot = _closed("5m", 1)
    assert _decide(copy.deepcopy(slot), "5m")["vote"] == 1
    spoil(slot)
    result = _decide(slot, "5m")
    assert result["reason"] == "SOURCE_BAR_FINALITY_NOT_ATTESTED"
    assert result["bar_state"] == "UNAVAILABLE"
    assert result["bar_complete"] is False and result["finality_attested"] is False
    assert (result["vote"], result["bar_close_utc"], result["source_ref"]) == (None, None, None)
    # The observation stays attributable: its time and vote, never counted.
    assert result["source_bar_close_utc"] == CLOSES["5m"]
    assert result["source_vote"] == 1


def test_none_defaults_never_skip_a_check() -> None:
    slot = _closed("5m", 1)
    assert (
        _decide(slot, "5m", expected_scan_id=None)["reason"] == "SOURCE_BAR_FINALITY_NOT_ATTESTED"
    )
    assert (
        rc.evaluate_bar_finality(slot, expected_symbol="NVDA", expected_interval="5m")["vote"]
        is None
    )
    # Without an as-of instant no close can be shown not to lie in the future.
    no_as_of = _decide(slot, "5m", as_of_utc=None)
    assert (no_as_of["reason"], no_as_of["vote"]) == ("SOURCE_BAR_CLOSE_INVALID", None)
    assert _decide(slot, "5m", as_of_utc="now")["reason"] == "SOURCE_BAR_CLOSE_INVALID"
    assert _inventory(_five(), scan_id=None)["substantiated_count"] == 0
    assert _inventory(_five(), as_of_utc=None)["substantiated_count"] == 0
    with pytest.raises(ValueError):
        _decide(_daily(), "1D")
    with pytest.raises(ValueError):
        _decide(slot, "2m")


@pytest.mark.parametrize(
    ("interval", "raw"),
    [
        ("1m", "not-a-time"),
        ("1m", "2026-12-03T15:00:00"),
        ("1m", "2026-12-03T10:00:00-05:00"),
        ("1m", " 2026-12-03T15:00:00+00:00"),
        ("1m", "2026-13-03T15:00:00+00:00"),
        ("1m", 1764774000),
        # off the interval's grid
        ("1m", "2026-12-03T14:59:30+00:00"),
        ("1m", "2026-12-03T14:59:00.500000+00:00"),
        ("5m", "2026-12-03T14:57:00+00:00"),
        ("15m", "2026-12-03T14:50:00+00:00"),
        ("1h", "2026-12-03T14:30:00+00:00"),
        # after the decision instant
        ("1m", "2026-12-03T15:01:00+00:00"),
        ("1h", "2026-12-03T16:00:00+00:00"),
    ],
)
def test_a_malformed_off_grid_or_future_close_is_kept_only_as_a_raw_diagnostic(
    interval: str, raw: Any
) -> None:
    for slot in (
        _closed(interval, 1, close=raw if isinstance(raw, str) else None, bar_close_utc=raw),
        {"interval": interval, "source_bar_close_utc": raw, "source_vote": 1},
    ):
        result = _decide(slot, interval)
        assert result["reason"] == "SOURCE_BAR_CLOSE_INVALID"
        assert result["bar_state"] == "UNAVAILABLE" and result["bar_complete"] is False
        assert result["bar_close_utc"] is None and result["source_bar_close_utc"] is None
        assert result["vote"] is None and result["source_vote"] is None
        assert result["diagnostic_raw_timestamp"] == (raw if isinstance(raw, str) else repr(raw))


def test_forming_unpublished_and_voteless_bars_carry_their_own_reason() -> None:
    forming = _decide(
        {"interval": "1m", "bar_state": "FORMING", "bar_close_utc": CLOSES["1m"], "vote": 1}
    )
    assert (forming["bar_state"], forming["reason"]) == ("FORMING", "SOURCE_BAR_FORMING")
    assert forming["bar_complete"] is False
    assert (forming["bar_close_utc"], forming["source_bar_close_utc"], forming["vote"]) == (
        None,
        None,
        None,
    )
    for absent in (None, {}, {"interval": "1m"}, {"interval": "1m", "vote": 1}, "CLOSED"):
        unpublished = _decide(absent)
        assert unpublished["reason"] == "SOURCE_BAR_CLOSE_NOT_PUBLISHED", absent
        assert unpublished["bar_state"] == "UNAVAILABLE" and unpublished["bar_complete"] is False
        assert (unpublished["bar_close_utc"], unpublished["source_bar_close_utc"]) == (None, None)
        assert unpublished["vote"] is None
    for missing in (None, "UP", 2, True):
        voteless = _decide(_closed("15m", missing), "15m")
        assert (voteless["bar_state"], voteless["reason"]) == ("CLOSED", "SOURCE_VOTE_MISSING")
        assert voteless["bar_complete"] is True and voteless["finality_attested"] is True
        assert voteless["bar_close_utc"] == CLOSES["15m"]
        assert (voteless["vote"], voteless["source_vote"]) == (None, None)
    # A counted close and an observed close that disagree are not one bar.
    torn = _closed("5m", 1, source_bar_close_utc="2026-12-03T14:55:00+00:00")
    assert _decide(torn, "5m")["reason"] == "SOURCE_BAR_CLOSE_INVALID"
    mislabelled = {**_closed("5m", 1), "interval": "1m"}
    assert _decide(mislabelled, "5m")["reason"] == "SOURCE_BAR_CLOSE_INVALID"


def test_the_daily_slot_returns_only_daily_fields_and_stands_on_the_minute() -> None:
    minute = _decide(_closed("1m", 1))
    daily = rc.evaluate_daily_bar_finality(
        _daily(1),
        expected_symbol="NVDA",
        expected_scan_id=SCAN_ID,
        as_of_utc=GENERATED_AT,
        one_minute_slot=minute,
    )
    assert set(daily) == DAILY_KEYS
    assert daily == {
        "prior_bar_state": "CLOSED",
        "prior_session_date": "2026-12-02",
        "prior_close_utc": PRIOR_CLOSE,
        "current_bar_state": "PENDING",
        "current_session_date": "2026-12-03",
        "vote": 1,
        "source_vote": 1,
        "source_ref": "sip:daily:NVDA:2026-12-02",
        "reason": None,
    }
    # Without a substantiated 1m vote the reason is the dependence, whatever else is true.
    unattested_minute = _decide({"source_bar_close_utc": CLOSES["1m"], "source_vote": 1})
    for one_minute in (None, unattested_minute, _decide(_closed("1m", None)), {}):
        for slot in (_daily(1), _daily(1, prior_close_utc="garbage"), None, {}):
            dependent = rc.evaluate_daily_bar_finality(
                slot,
                expected_symbol="NVDA",
                expected_scan_id=SCAN_ID,
                as_of_utc=GENERATED_AT,
                one_minute_slot=one_minute,
            )
            assert set(dependent) == DAILY_KEYS
            assert (dependent["reason"], dependent["vote"]) == ("DEPENDS_ON_1M_UNAVAILABLE", None)
    # The known prior day is carried even though the vote is not.
    carried = rc.evaluate_daily_bar_finality(
        _daily(1), expected_symbol="NVDA", expected_scan_id=SCAN_ID, as_of_utc=GENERATED_AT
    )
    assert (
        carried["prior_bar_state"],
        carried["prior_session_date"],
        carried["prior_close_utc"],
    ) == (
        "CLOSED",
        "2026-12-02",
        PRIOR_CLOSE,
    )


@pytest.mark.parametrize(
    ("spoil", "reason", "prior_state"),
    [
        (
            lambda s: s.pop("prior_session_date"),
            "SOURCE_PRIOR_SESSION_NOT_PUBLISHED",
            "UNAVAILABLE",
        ),
        (lambda s: s.pop("prior_close_utc"), "SOURCE_PRIOR_SESSION_NOT_PUBLISHED", "UNAVAILABLE"),
        (lambda s: s.pop("producer_finality"), "SOURCE_PRIOR_SESSION_NOT_PUBLISHED", "UNAVAILABLE"),
        (
            lambda s: s.update(prior_bar_state="UNAVAILABLE"),
            "SOURCE_PRIOR_SESSION_NOT_PUBLISHED",
            "UNAVAILABLE",
        ),
        (
            lambda s: s["producer_finality"].update(finality_source="self_asserted"),
            "SOURCE_PRIOR_SESSION_NOT_PUBLISHED",
            "UNAVAILABLE",
        ),
        (
            lambda s: s["producer_finality"].update(scan_id="another-scan"),
            "SOURCE_PRIOR_SESSION_NOT_PUBLISHED",
            "UNAVAILABLE",
        ),
        (
            lambda s: s.update(prior_session_date="2026-12-2"),
            "SOURCE_BAR_CLOSE_INVALID",
            "UNAVAILABLE",
        ),
        (
            lambda s: s.update(prior_close_utc="2026-12-03T01:00:00"),
            "SOURCE_BAR_CLOSE_INVALID",
            "UNAVAILABLE",
        ),
        # a close after the decision instant, and a close that is not that session's
        (
            lambda s: s.update(prior_close_utc="2026-12-03T21:00:00+00:00"),
            "SOURCE_BAR_CLOSE_INVALID",
            "UNAVAILABLE",
        ),
        (
            lambda s: s.update(prior_session_date="2026-11-28"),
            "SOURCE_BAR_CLOSE_INVALID",
            "UNAVAILABLE",
        ),
        (
            lambda s: s.update(current_session_date="2026-12-02"),
            "SOURCE_BAR_CLOSE_INVALID",
            "UNAVAILABLE",
        ),
        (
            lambda s: s.update(prior_close_fallback_used=True),
            "SOURCE_PRIOR_CLOSE_FALLBACK_USED",
            "CLOSED",
        ),
        (lambda s: s.update(vote=None), "SOURCE_VOTE_MISSING", "CLOSED"),
        (lambda s: s.update(vote="UP"), "SOURCE_VOTE_MISSING", "CLOSED"),
        # a daily vote that does not stand on the attested 1m bar
        (lambda s: s.pop("current_session_1m_bar_close_utc"), "SOURCE_VOTE_MISSING", "CLOSED"),
        (
            lambda s: s.update(current_session_1m_bar_close_utc="2026-12-03T14:59:00+00:00"),
            "SOURCE_VOTE_MISSING",
            "CLOSED",
        ),
    ],
    ids=[
        "missing-prior-session-date",
        "missing-prior-close-utc",
        "missing-daily-producer-finality",
        "prior-bar-state-unavailable",
        "daily-finality-source-self-asserted",
        "finality-mismatched-scan-id",
        "malformed-prior-session-date",
        "naive-prior-close-utc",
        "prior-close-after-decision-instant",
        "prior-session-date-mismatch",
        "current-session-date-mismatch",
        "prior-close-fallback-used",
        "vote-none",
        "vote-invalid-string",
        "missing-current-session-1m-close",
        "mismatched-current-session-1m-close",
    ],
)
def test_daily_reasons_come_only_from_the_five_daily_reasons(
    spoil: Callable[[dict[str, Any]], Any], reason: str, prior_state: str
) -> None:
    slot = _daily(1)
    spoil(slot)
    daily = rc.evaluate_daily_bar_finality(
        slot,
        expected_symbol="NVDA",
        expected_scan_id=SCAN_ID,
        as_of_utc=GENERATED_AT,
        one_minute_slot=_decide(_closed("1m", 1)),
    )
    assert set(daily) == DAILY_KEYS
    assert (daily["reason"], daily["vote"], daily["prior_bar_state"]) == (reason, None, prior_state)
    assert daily["reason"] in rc.DAILY_BAR_REASONS
    if prior_state == "UNAVAILABLE":
        assert (daily["prior_session_date"], daily["prior_close_utc"], daily["source_ref"]) == (
            None,
            None,
            None,
        )
    # Nested prior-session evidence is read the same way as flat fields.
    nested = _daily(1)
    nested["prior_session_evidence"] = {
        key: nested.pop(key) for key in ("prior_session_date", "prior_close_utc", "prior_bar_state")
    }
    accepted = rc.evaluate_daily_bar_finality(
        nested,
        expected_symbol="NVDA",
        expected_scan_id=SCAN_ID,
        as_of_utc=GENERATED_AT,
        one_minute_slot=_decide(_closed("1m", 1)),
    )
    assert (accepted["vote"], accepted["reason"]) == (1, None)


def _not_published(interval: str) -> dict[str, Any]:
    """The source's own statement that it publishes no counted bar for this slot."""
    if interval == "1D":
        return {
            "interval": "1D",
            "prior_bar_state": "UNAVAILABLE",
            "current_bar_state": "UNAVAILABLE",
            "reason": "DEPENDS_ON_1M_UNAVAILABLE",
        }
    return {
        "interval": interval,
        "bar_state": "UNAVAILABLE",
        "reason": "SOURCE_BAR_CLOSE_NOT_PUBLISHED",
    }


def _observed_minute() -> dict[str, Any]:
    return {
        "interval": "1m",
        "bar_state": "UNAVAILABLE",
        "source_bar_close_utc": CLOSES["1m"],
        "source_vote": 1,
    }


def _case_036() -> dict[str, Any]:
    """An observed, unattested 1m bar and a stated reason on each of the other four slots."""
    return {
        "1m": _observed_minute(),
        **{interval: _not_published(interval) for interval in ("5m", "15m", "1h", "1D")},
    }


def _assert_incomplete(inventory: dict[str, Any], unaccounted: list[str]) -> None:
    assert set(inventory) == INVENTORY_KEYS
    assert inventory["inventory_complete"] is False
    assert inventory["unaccounted_slots"] == unaccounted
    assert inventory["substantiated_count"] is None
    assert inventory["aligned_intervals_count"] is None
    assert inventory["direction"] is None
    assert inventory["mega_trend_unanimous"] is False
    assert inventory["can_emit_unanimity_entry"] is False
    assert inventory["four_of_five_observed"] is False
    assert inventory["four_of_five_actionable"] is False
    assert inventory["total_intervals"] == 5
    assert set(inventory["slots"]) == set(rc.MTF_TIMEFRAME_SLOTS)
    assert json.loads(json.dumps(inventory)) == inventory


def test_a_complete_inventory_counts_zero_for_an_unattested_minute() -> None:
    """Case 036 with all five slots accounted for: complete, and nothing substantiated."""
    inventory = _inventory(_case_036())
    assert set(inventory) == INVENTORY_KEYS
    assert inventory["inventory_complete"] is True
    assert inventory["unaccounted_slots"] == []
    assert inventory["substantiated_count"] == 0
    assert (inventory["aligned_intervals_count"], inventory["direction"]) == (None, None)
    assert inventory["can_emit_unanimity_entry"] is False
    minute = inventory["slots"]["1m"]
    assert (minute["reason"], minute["vote"]) == ("SOURCE_BAR_FINALITY_NOT_ATTESTED", None)
    assert (minute["source_bar_close_utc"], minute["source_vote"]) == (CLOSES["1m"], 1)
    for interval in ("5m", "15m", "1h"):
        assert inventory["slots"][interval]["reason"] == "SOURCE_BAR_CLOSE_NOT_PUBLISHED"
    assert inventory["slots"]["1D"]["reason"] == "DEPENDS_ON_1M_UNAVAILABLE"
    # The scanner's own builder states the same accounting and generates no bare record.
    built = rc.build_unattested_scanner_bar_inventory(
        symbol="NVDA",
        observed_1m_close_utc=CLOSES["1m"],
        observed_1m_vote=1,
        scan_id=SCAN_ID,
        as_of_utc=GENERATED_AT,
    )
    assert built == inventory
    # With nothing observed at all the scanner still says so for every slot.
    unobserved = rc.build_unattested_scanner_bar_inventory(
        symbol="NVDA", scan_id=SCAN_ID, as_of_utc=GENERATED_AT
    )
    assert (unobserved["inventory_complete"], unobserved["substantiated_count"]) == (True, 0)
    assert unobserved["slots"]["1m"]["reason"] == "SOURCE_BAR_CLOSE_NOT_PUBLISHED"


def test_each_timeframe_is_decided_on_its_own_evidence() -> None:
    """Probe H01: an attested 5m bar next to an unattested 1m bar counts one."""
    slots = {**_case_036(), "5m": _closed("5m", 1)}
    inventory = _inventory(slots)
    assert set(inventory) == INVENTORY_KEYS
    assert inventory["inventory_complete"] is True
    assert inventory["unaccounted_slots"] == []
    assert inventory["substantiated_count"] == 1
    assert inventory["total_intervals"] == 5
    assert inventory["slots"]["5m"]["vote"] == 1
    assert inventory["slots"]["1m"]["reason"] == "SOURCE_BAR_FINALITY_NOT_ATTESTED"
    assert inventory["slots"]["1D"]["reason"] == "DEPENDS_ON_1M_UNAVAILABLE"
    assert (inventory["aligned_intervals_count"], inventory["direction"]) == (None, None)
    assert (
        inventory["mega_trend_unanimous"] is False and inventory["four_of_five_observed"] is False
    )
    # Forwarded through the scanner's builder, the attested slot keeps its vote.
    forwarded = rc.build_unattested_scanner_bar_inventory(
        symbol="NVDA",
        observed_1m_close_utc=CLOSES["1m"],
        observed_1m_vote=1,
        attested_slots={"5m": _closed("5m", 1)},
        scan_id=SCAN_ID,
        as_of_utc=GENERATED_AT,
    )
    assert forwarded == inventory
    assert (forwarded["inventory_complete"], forwarded["substantiated_count"]) == (True, 1)
    assert forwarded["slots"]["1m"]["source_bar_close_utc"] == CLOSES["1m"]


@pytest.mark.parametrize("missing", ["1m", "5m", "15m", "1h", "1D"])
def test_a_missing_slot_makes_the_inventory_incomplete_with_null_counts(missing: str) -> None:
    """A slot the source said nothing about is not a slot with zero votes."""
    slots = {**_case_036(), "5m": _closed("5m", 1)}
    complete = _inventory(slots)
    slots.pop(missing)
    inventory = _inventory(slots)
    _assert_incomplete(inventory, [missing])
    # Every slot that was supplied is decided and reported exactly as before.
    for interval in rc.MTF_TIMEFRAME_SLOTS:
        if interval != missing:
            assert inventory["slots"][interval] == complete["slots"][interval], interval
    if missing != "5m":
        assert inventory["slots"]["5m"]["vote"] == 1
    # The absent slot claims no bar, no vote and no attestation.
    absent = inventory["slots"][missing]
    assert absent["vote"] is None and absent["source_ref"] is None
    if missing != "1D":
        assert absent["finality_attested"] is False and absent["bar_close_utc"] is None
    # Five attested agreeing slots with one removed are not four of five either.
    four = _five()
    four.pop(missing)
    _assert_incomplete(_inventory(four), [missing])
    for value in (None, "CLOSED", 5, ["CLOSED"]):
        _assert_incomplete(_inventory({**_five(), missing: value}), [missing])


@pytest.mark.parametrize(
    "placeholder",
    [
        {},
        {"interval": "15m"},
        {"interval": "15m", "placeholder": True},
        {"interval": "15m", "vote": 1},
        {"interval": "15m", "bar_state": "PENDING"},
        {"interval": "15m", "reason": "DEPENDS_ON_1M_UNAVAILABLE"},
        {"interval": "15m", "producer_finality": {}},
        {"interval": "15m", "aligned_intervals_count": 5, "mtf_alignment_score": 100.0},
        # Marked as generated, whatever else it claims.
        {
            "placeholder": True,
            "bar_state": "UNAVAILABLE",
            "reason": "SOURCE_BAR_CLOSE_NOT_PUBLISHED",
        },
        {"placeholder": 1, "bar_state": "UNAVAILABLE"},
        {"placeholder": "true", "source_bar_close_utc": "2026-12-03T15:00:00+00:00"},
    ],
)
def test_a_bare_or_generated_placeholder_is_not_source_accounting(
    placeholder: dict[str, Any],
) -> None:
    inventory = _inventory({**_case_036(), "15m": placeholder})
    _assert_incomplete(inventory, ["15m"])
    assert inventory["slots"]["15m"]["reason"] == "SOURCE_BAR_CLOSE_NOT_PUBLISHED"
    assert inventory["slots"]["15m"]["bar_state"] == "UNAVAILABLE"
    assert inventory["slots"]["1m"]["source_bar_close_utc"] == CLOSES["1m"]
    # A fully attested record marked as a placeholder is decided as an absent slot.
    generated = {**_closed("15m", 1), "placeholder": True}
    assert _decide(generated, "15m")["vote"] == 1
    marked = _inventory({**_five(), "15m": generated})
    _assert_incomplete(marked, ["15m"])
    assert marked["slots"]["15m"]["vote"] is None
    assert marked["slots"]["15m"]["finality_attested"] is False
    assert marked["slots"]["5m"]["vote"] == 1
    # A marker that is explicitly off does not hide real accounting.
    assert _inventory({**_five(), "15m": {**_closed("15m", 1), "placeholder": False}})[
        "mega_trend_unanimous"
    ]
    # The daily slot is held to the same rule, and the builder forwards a bare record as given.
    for bare in ({}, {"interval": "1D"}, {"interval": "1D", "placeholder": True}):
        _assert_incomplete(_inventory({**_case_036(), "1D": bare}), ["1D"])
    built = rc.build_unattested_scanner_bar_inventory(
        symbol="NVDA",
        observed_1m_close_utc=CLOSES["1m"],
        observed_1m_vote=1,
        attested_slots={"15m": placeholder},
        scan_id=SCAN_ID,
        as_of_utc=GENERATED_AT,
    )
    _assert_incomplete(built, ["15m"])


@pytest.mark.parametrize(
    (
        "votes",
        "substantiated",
        "aligned",
        "direction",
        "unanimous",
        "four_of_five",
        "four_of_five_actionable",
    ),
    [
        ((1, 1, 1, 1, 1), 5, 5, 1, True, False, True),
        ((-1, -1, -1, -1, -1), 5, 5, -1, True, False, True),
        (("LONG", "LONG", "LONG", "LONG", "LONG"), 5, 5, 1, True, False, True),
        # four agree, 1D dissents or is neutral: observed, not actionable (1D unaligned)
        ((1, 1, 1, 1, -1), 5, 4, 1, False, True, False),
        ((1, 1, 1, 1, 0), 5, 4, 1, False, True, False),
        # four agree with 1D aligned: causal STRONG_4_OF_5_MEGA_TREND actionable, not 5/5 unanimous
        ((1, 0, 1, 1, 1), 5, 4, 1, False, True, True),
        ((-1, 0, -1, -1, -1), 5, 4, -1, False, True, True),
        ((1, 1, 1, -1, -1), 5, 3, 0, False, False, False),
        ((1, 1, 0, 0, -1), 5, 2, 0, False, False, False),
        # a substantiated neutral vote counts as substantiated and never as aligned
        ((0, 0, 0, 0, 0), 5, 0, 0, False, False, False),
        # four substantiated agreeing votes with 1D aligned qualify as causal 4/5 actionable,
        # never 5/5 unanimous; when 1D is missing or substantiated < 4, fail closed False
        ((1, 1, 1, None, 1), 4, None, None, False, False, True),
        ((1, 1, 1, 1, None), 4, None, None, False, False, False),
        ((1, 1, None, None, 1), 3, None, None, False, False, False),
    ],
)
def test_unanimity_needs_five_substantiated_agreeing_votes(
    votes: tuple[Any, ...],
    substantiated: int,
    aligned: int | None,
    direction: int | None,
    unanimous: bool,
    four_of_five: bool,
    four_of_five_actionable: bool,
) -> None:
    inventory = _inventory(_five(votes))
    assert set(inventory) == INVENTORY_KEYS
    assert inventory["substantiated_count"] == substantiated
    assert inventory["aligned_intervals_count"] == aligned
    assert inventory["direction"] == direction
    assert inventory["mega_trend_unanimous"] is unanimous
    assert inventory["can_emit_unanimity_entry"] is unanimous
    assert inventory["four_of_five_observed"] is four_of_five
    assert inventory["four_of_five_actionable"] is four_of_five_actionable
    assert inventory["inventory_complete"] is True
    assert set(inventory["slots"]) == set(rc.MTF_TIMEFRAME_SLOTS)
    for interval in rc.INTRADAY_TIMEFRAME_SLOTS:
        assert inventory["slots"][interval]["vote"] in (1, 0, -1, None)
    assert json.loads(json.dumps(inventory)) == inventory


def test_a_missing_inventory_and_a_score_are_never_votes() -> None:
    for slots in (None, {}, "five"):
        _assert_incomplete(_inventory(slots), list(rc.MTF_TIMEFRAME_SLOTS))
    only_minute = _inventory({"1m": _closed("1m", 1)})
    _assert_incomplete(only_minute, ["5m", "15m", "1h", "1D"])
    # The one supplied slot keeps its own decided vote; the inventory still counts nothing.
    assert only_minute["slots"]["1m"]["vote"] == 1
    # A row that only states a count or a score accounts for no slot at all.
    score_only = {
        interval: {"interval": interval, "aligned_intervals_count": 5, "mtf_alignment_score": 100.0}
        for interval in rc.MTF_TIMEFRAME_SLOTS
    }
    _assert_incomplete(_inventory(score_only), list(rc.MTF_TIMEFRAME_SLOTS))
    # One slot attested for another symbol is not this symbol's evidence.
    foreign = _five()
    foreign["15m"] = _closed("15m", 1, symbol="AMD")
    mixed = _inventory(foreign)
    assert mixed["substantiated_count"] == 4 and mixed["can_emit_unanimity_entry"] is False


# --------------------------------------------------------------------------------------
# Calibration pin
# --------------------------------------------------------------------------------------

COHORT_CELLS = (
    ("IGNITION", "PRE_MARKET"),
    ("IGNITION", "RTH"),
    ("RECONCILE", "RTH"),
    ("REVERSAL", "RTH"),
    ("REVERSAL", "AFTER_HOURS"),
)
QUALITY_TIERS = ("TIER_1", "TIER_2", "TIER_3")
SIDE_KEYS = {
    *("status", "reason", "evidence_id", "evidence_sha256"),
    *("data_cutoff_date", "qualified_count", "cohort_count"),
}
CALIBRATION_KEYS = {
    *("status", "reason", "evidence_matches_pin", "observed_sha256", "diagnostic"),
    *("sides", "qualified_by_side", "abstain_by_side"),
}


def _pin(*, long_qualified: int = 0, short_qualified: int = 0, drop: int = 0) -> dict[str, Any]:
    """A synthetic calibration artifact: 15 distinct cohorts per side, as the decision counts."""
    cohorts: list[dict[str, Any]] = []
    for side, qualified in (("LONG", long_qualified), ("SHORT", short_qualified)):
        cells = [(kind, session, tier) for kind, session in COHORT_CELLS for tier in QUALITY_TIERS]
        for idx, (kind, session, tier) in enumerate(cells[: len(cells) - drop]):
            cohorts.append(
                {
                    "direction": side,
                    "kind": kind,
                    "session": session,
                    "quality_tier": tier,
                    "qualified": idx < qualified,
                }
            )
    return {
        "schema_version": "tier0.calibration-pin.synthetic.v1",
        "evidence_id": "synthetic/fit-2026-10-01",
        "data_cutoff_date": "2026-10-01",
        "fit_end_exclusive_utc": "2026-10-02T00:00:00+00:00",
        "cohorts": cohorts,
    }


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _cohort_ids(payload: Mapping[str, Any]) -> dict[str, list[str]]:
    ids: dict[str, list[str]] = {"LONG": [], "SHORT": []}
    for cohort in payload["cohorts"]:
        ids[cohort["direction"]].append(
            "|".join(cohort[key] for key in ("direction", "kind", "session", "quality_tier"))
        )
    return ids


def _assert_abstains(result: dict[str, Any], reason: str, matches: bool | None) -> None:
    assert set(result) == CALIBRATION_KEYS
    assert (result["status"], result["reason"], result["evidence_matches_pin"]) == (
        "UNAVAILABLE",
        reason,
        matches,
    )
    for side in ("LONG", "SHORT"):
        assert result["sides"][side] == {
            "status": "UNAVAILABLE",
            "reason": reason,
            "evidence_id": None,
            "evidence_sha256": None,
            "data_cutoff_date": None,
            "qualified_count": None,
            "cohort_count": None,
        }
        assert "evidence_matches_pin" not in result["sides"][side]
    assert result["qualified_by_side"] == {"LONG": False, "SHORT": False}
    assert result["abstain_by_side"] == {"LONG": True, "SHORT": True}
    assert json.loads(json.dumps(result)) == result


def test_absent_calibration_evidence_is_not_supplied_and_both_sides_abstain() -> None:
    _assert_abstains(rc.evaluate_calibration_pin(None), "CALIBRATION_EVIDENCE_NOT_SUPPLIED", None)
    _assert_abstains(
        rc.evaluate_calibration_pin(as_of_utc=GENERATED_AT),
        "CALIBRATION_EVIDENCE_NOT_SUPPLIED",
        None,
    )
    # Evidence without the pin to hold it to leaves the match unknown.
    unpinned = rc.evaluate_calibration_pin(_pin(), as_of_utc=GENERATED_AT)
    _assert_abstains(unpinned, "CALIBRATION_EVIDENCE_NOT_SUPPLIED", None)
    assert unpinned["diagnostic"] == "PIN_NOT_SUPPLIED"
    malformed_pin = rc.evaluate_calibration_pin(
        _pin(), expected_sha256="abc", as_of_utc=GENERATED_AT
    )
    _assert_abstains(malformed_pin, "CALIBRATION_EVIDENCE_INVALID", None)


def test_a_digest_that_differs_from_the_pin_is_invalid_with_no_counts() -> None:
    """Case 034: unequal digest, ``evidence_matches_pin`` False, counts null."""
    payload = _pin()
    by_payload = rc.evaluate_calibration_pin(
        payload, expected_sha256=OTHER_DIGEST, as_of_utc=GENERATED_AT
    )
    _assert_abstains(by_payload, "CALIBRATION_EVIDENCE_INVALID", False)
    assert by_payload["observed_sha256"] == _sha(payload)
    raw = _canonical(payload) + b"\n"
    by_bytes = rc.evaluate_calibration_pin(
        raw_bytes=raw, expected_sha256=_sha(payload), as_of_utc=GENERATED_AT
    )
    _assert_abstains(by_bytes, "CALIBRATION_EVIDENCE_INVALID", False)
    assert by_bytes["observed_sha256"] == hashlib.sha256(raw).hexdigest()


def test_matching_bytes_with_an_incomplete_cohort_set_prove_the_bytes_only() -> None:
    """C04: the digest matches, the per-side denominators do not."""
    for payload in (_pin(drop=1), _pin(drop=5), {**_pin(), "cohorts": _pin()["cohorts"][:15]}):
        result = rc.evaluate_calibration_pin(
            payload, expected_sha256=_sha(payload), as_of_utc=GENERATED_AT
        )
        _assert_abstains(result, "CALIBRATION_EVIDENCE_INVALID", True)
        assert result["diagnostic"] == "COHORT_SET_INCOMPLETE"
    # Thirty cells that collapse when the quality tier is dropped are not thirty cohorts.
    collapsed = _pin()
    for cohort in collapsed["cohorts"]:
        cohort["quality_tier"] = "TIER_1"
    result = rc.evaluate_calibration_pin(
        collapsed, expected_sha256=_sha(collapsed), as_of_utc=GENERATED_AT
    )
    _assert_abstains(result, "CALIBRATION_EVIDENCE_INVALID", True)
    assert result["diagnostic"] == "COHORT_DUPLICATE_OR_UNNAMED"


def test_a_complete_matching_pin_derives_each_side() -> None:
    payload = _pin()
    result = rc.evaluate_calibration_pin(
        payload, expected_sha256=_sha(payload), as_of_utc=GENERATED_AT
    )
    assert set(result) == CALIBRATION_KEYS
    assert (result["status"], result["reason"], result["evidence_matches_pin"]) == (
        "AVAILABLE",
        None,
        True,
    )
    for side in ("LONG", "SHORT"):
        assert set(result["sides"][side]) == SIDE_KEYS
        assert result["sides"][side] == {
            "status": "NOT_QUALIFIED",
            "reason": "NO_QUALIFYING_ENTRY_RULE",
            "evidence_id": "synthetic/fit-2026-10-01",
            "evidence_sha256": _sha(payload),
            "data_cutoff_date": "2026-10-01",
            "qualified_count": 0,
            "cohort_count": 15,
        }
    assert result["qualified_by_side"] == {"LONG": False, "SHORT": False}
    assert result["abstain_by_side"] == {"LONG": True, "SHORT": True}

    one_sided = _pin(long_qualified=2)
    raw = _canonical(one_sided)
    inputs: tuple[dict[str, Any], ...] = (
        {"pin_payload": one_sided},
        {"raw_bytes": raw},
        {"pin_payload": one_sided, "raw_bytes": raw},
    )
    for kwargs in inputs:
        derived = rc.evaluate_calibration_pin(
            expected_sha256=hashlib.sha256(raw).hexdigest(),
            expected_cohort_ids_by_side=_cohort_ids(one_sided),
            as_of_utc=GENERATED_AT,
            **kwargs,
        )
        assert derived["status"] == "AVAILABLE"
        assert derived["sides"]["LONG"]["status"] == "QUALIFIED"
        assert derived["sides"]["LONG"]["reason"] is None
        assert (
            derived["sides"]["LONG"]["qualified_count"],
            derived["sides"]["LONG"]["cohort_count"],
        ) == (2, 15)
        assert derived["sides"]["SHORT"]["status"] == "NOT_QUALIFIED"
        assert derived["qualified_by_side"] == {"LONG": True, "SHORT": False}
        assert derived["abstain_by_side"] == {"LONG": False, "SHORT": True}


@pytest.mark.parametrize(
    ("mutate", "kwargs", "diagnostic"),
    [
        (lambda p: p.pop("evidence_id"), {}, "SCHEMA_INVALID"),
        (lambda p: p.update(evidence_id="has space"), {}, "SCHEMA_INVALID"),
        (lambda p: p.pop("schema_version"), {}, "SCHEMA_INVALID"),
        (lambda p: p.update(data_cutoff_date="2026-10-01T00:00:00+00:00"), {}, "SCHEMA_INVALID"),
        (lambda p: p.update(fit_end_exclusive_utc="2026-10-02"), {}, "SCHEMA_INVALID"),
        (lambda p: p.pop("cohorts"), {}, "COHORTS_MISSING"),
        (lambda p: p["cohorts"][0].update(qualified="yes"), {}, "COHORT_MALFORMED"),
        (lambda p: p["cohorts"][0].update(direction="BOTH"), {}, "COHORT_MALFORMED"),
        (lambda p: p["cohorts"][3].pop("session"), {}, "COHORT_MALFORMED"),
        # point in time: a fit that ends after the decision, a last data date on the cutoff
        (
            lambda p: None,
            {"as_of_utc": "2026-10-01T23:59:59+00:00"},
            "POINT_IN_TIME_NOT_APPLICABLE",
        ),
        (lambda p: None, {"as_of_utc": None}, "POINT_IN_TIME_NOT_APPLICABLE"),
        (lambda p: None, {"as_of_utc": "today"}, "POINT_IN_TIME_NOT_APPLICABLE"),
        (lambda p: p.update(data_cutoff_date="2026-10-02"), {}, "POINT_IN_TIME_NOT_APPLICABLE"),
        (lambda p: None, {"expected_cohorts_per_side": 10}, "COHORT_SET_INCOMPLETE"),
        (
            lambda p: None,
            {"expected_cohort_ids_by_side": {"LONG": ["a"], "SHORT": ["b"]}},
            "COHORT_IDENTITIES_MISMATCH",
        ),
        (
            lambda p: None,
            {"expected_cohort_ids_by_side": {"LONG": "LONG"}},
            "COHORT_IDENTITIES_MISMATCH",
        ),
    ],
    ids=[
        "missing-evidence-id",
        "evidence-id-with-space",
        "missing-schema-version",
        "data-cutoff-date-with-time",
        "fit-end-exclusive-without-time",
        "missing-cohorts",
        "cohort-qualified-string",
        "cohort-direction-both",
        "cohort-missing-session",
        "as-of-before-fit-end",
        "as-of-none",
        "as-of-invalid-string",
        "data-cutoff-on-fit-end",
        "expected-cohorts-per-side-incomplete",
        "expected-cohort-ids-mismatch",
        "expected-cohort-ids-non-list",
    ],
)
def test_matching_bytes_that_are_not_applicable_evidence_stay_unavailable(
    mutate: Callable[[dict[str, Any]], Any], kwargs: dict[str, Any], diagnostic: str
) -> None:
    payload = _pin(long_qualified=3)
    mutate(payload)
    call: dict[str, Any] = {"expected_sha256": _sha(payload), "as_of_utc": GENERATED_AT, **kwargs}
    result = rc.evaluate_calibration_pin(payload, **call)
    _assert_abstains(result, "CALIBRATION_EVIDENCE_INVALID", True)
    assert result["diagnostic"] == diagnostic


def test_calibration_inputs_that_are_not_the_pinned_bytes() -> None:
    payload = _pin()
    raw = _canonical(payload)
    other = _pin(long_qualified=5)
    swapped = rc.evaluate_calibration_pin(
        other,
        raw_bytes=raw,
        expected_sha256=hashlib.sha256(raw).hexdigest(),
        as_of_utc=GENERATED_AT,
    )
    _assert_abstains(swapped, "CALIBRATION_EVIDENCE_INVALID", True)
    assert swapped["diagnostic"] == "PAYLOAD_IS_NOT_THE_PINNED_BYTES"
    not_json = b"\x00\xffnot json"
    garbage = rc.evaluate_calibration_pin(
        raw_bytes=not_json,
        expected_sha256=hashlib.sha256(not_json).hexdigest(),
        as_of_utc=GENERATED_AT,
    )
    _assert_abstains(garbage, "CALIBRATION_EVIDENCE_INVALID", True)
    not_payloads: tuple[Any, ...] = ([], "payload", 5)
    for bad in not_payloads:
        _assert_abstains(
            rc.evaluate_calibration_pin(bad, expected_sha256=_sha(payload), as_of_utc=GENERATED_AT),
            "CALIBRATION_EVIDENCE_INVALID",
            None,
        )
    nan_payload = {**payload, "weight": float("nan")}
    _assert_abstains(
        rc.evaluate_calibration_pin(
            nan_payload, expected_sha256=OTHER_DIGEST, as_of_utc=GENERATED_AT
        ),
        "CALIBRATION_EVIDENCE_INVALID",
        None,
    )


# --------------------------------------------------------------------------------------
# Symbol identity and the release digest
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "canonical", "named"),
    [
        ({"symbol": "NVDA"}, "NVDA", ("NVDA",)),
        ({"id": " nvda "}, "NVDA", ("NVDA",)),
        ({"symbol": "nvda", "id": "NVDA"}, "NVDA", ("NVDA",)),
        ({"symbol": "NVDA", "id": "AMD"}, None, ("AMD", "NVDA")),
        ({"symbol": "NVDA", "id": ""}, None, ("NVDA",)),
        ({"symbol": None, "id": "AMD"}, None, ("AMD",)),
        ({"symbol": 7, "id": "AMD"}, None, ("AMD",)),
        ({"symbol": " ", "id": " "}, None, ()),
        ({"last_price": 4.2}, None, ()),
        ({}, None, ()),
        ("NVDA", None, ()),
    ],
)
def test_one_canonical_symbol_or_every_symbol_the_row_names(
    row: Any, canonical: str | None, named: tuple[str, ...]
) -> None:
    identity = rc.resolve_canonical_symbol_identity(row)
    assert isinstance(identity, rc.SymbolIdentityResult)
    assert dataclasses.is_dataclass(identity)
    assert (identity.canonical_symbol, identity.named_symbols) == (canonical, named)
    assert identity.malformed_reason == (None if canonical else "MALFORMED_SYMBOL_IDENTITY")
    field = "canonical_symbol"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(identity, field, "X")


def _write_release(root: Path) -> str:
    """A frozen release directory with a valid ``RELEASE_MANIFEST.sha256``; returns its digest."""
    package = root / "src" / "tier0_sota"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VERSION = 1\n", encoding="utf-8")
    (package / "engine.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    files = sorted(
        (path for path in (root / "src").rglob("*") if path.is_file()),
        key=lambda path: os.fsencode(path.relative_to(root).as_posix()),
    )
    body = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root).as_posix()}"
        for path in files
    ]
    digest = hashlib.sha256(("\n".join(body) + "\n").encode("utf-8")).hexdigest()
    lines = ["# tier0-live-release v1", f"# files_sha256={digest}", *body]
    (root / sm.RELEASE_MANIFEST_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return digest


def test_the_publisher_digest_is_verified_against_the_release_on_disk(tmp_path: Path) -> None:
    assert rc.verify_release_code_digest() == (sm.resolve_running_code_digest(), None)
    release = tmp_path / "20261203T150000Z-abcdef012345"
    digest = _write_release(release)
    assert rc.verify_release_code_digest(release_dir=release) == (digest, None)
    assert sm.is_valid_sha256_hex(digest)
    # One changed source byte, a missing receipt and a missing directory all fail closed.
    (release / "src" / "tier0_sota" / "engine.py").write_text(
        "def run():\n    return 2\n", encoding="utf-8"
    )
    failed = (None, "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH")
    assert rc.verify_release_code_digest(release_dir=release) == failed
    (release / sm.RELEASE_MANIFEST_FILENAME).unlink()
    assert rc.verify_release_code_digest(release_dir=release) == failed
    assert rc.verify_release_code_digest(release_dir=tmp_path / "absent") == failed


# --------------------------------------------------------------------------------------
# The shared gate over a real ranking
# --------------------------------------------------------------------------------------

RANKED = ("NVDA", "AMD", "MSFT", "AAPL", "META", "TSM")
DISARMED = ("EZGO", "BKYI", "CETX")
QUARANTINED = ("ATNF",)


def _leader(symbol: str) -> dict[str, Any]:
    """A liquid, aligned leader that the real builder ranks."""
    return {
        "symbol": symbol,
        "exchange": "NASDAQ",
        "last_price": 142.50,
        "daily_change_pct": 4.2,
        "dollar_vol": 450_000_000.0,
        "spread_bps": 3.2,
        "tod_rvol": 3.8,
        "bar_vol_ratio": 4.6,
        "vol_zscore": 3.9,
        "vol_buildup_ratio": 2.6,
        "hidden_volume_ratio": 2.4,
        "darkpool_trf_ratio": 0.48,
        "vwap_dist_pct": 1.4,
        "natr_pct": 0.015,
        "technical_alignment_score": 88.0,
        "first_hint_uv_ignition": True,
        "is_flagship_liquid": True,
        "mtf_summary": {
            "mtf_alignment_score": 92.0,
            "intervals_aligned_long": 5,
            "intervals_aligned_short": 0,
            "intervals_available_count": 5,
            "per_interval_votes": {"1m": 1, "5m": 1, "15m": 1, "1h": 1, "1D": 1},
        },
        "early_detection": {"bar_close_utc": CLOSES["1m"]},
        "historical_context": {
            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
            "n_ignition_events": 35,
            "n_reconcile_events": 12,
            "ignition_1r_hit_rate": 0.62,
            "ignition_stop_survival_rate": 0.84,
            "reconcile_reversal_hit_rate": 0.72,
        },
    }


def _junk(symbol: str, idx: int) -> dict[str, Any]:
    """A mover that one of the builder's hard gates disarms."""
    row: dict[str, Any] = {
        "symbol": symbol,
        "exchange": "NASDAQ",
        "last_price": 24.0,
        "daily_change_pct": 9.0,
        "dollar_vol": 30_000_000.0,
        "spread_bps": 9.0,
        "tod_rvol": 3.0,
    }
    row.update(({"last_price": 1.2}, {"spread_bps": 44.0}, {"dollar_vol": 600_000.0})[idx % 3])
    return row


def _scan_evidence(generated_at: str = GENERATED_AT, digest: str = SCAN_DIGEST) -> dict[str, Any]:
    """Synthetic same-boot clock evidence of a scan captured 2 ms after its label."""
    return rc.capture_scan_clock_evidence(
        generated_at_utc=generated_at,
        scan_code_digest=digest,
        wall_utc=(datetime.fromisoformat(generated_at) + timedelta(milliseconds=2)).isoformat(),
        boot_id="boot-a",
        boottime_ns=10**12,
        monotonic_ns=10**12,
        clock_resolution_us=1,
        read_host_clock=False,
    )


def _reader(age_seconds: float = 30.0) -> dict[str, Any]:
    return rc.capture_observer_clock_evidence(
        observer_id="publisher",
        wall_utc=_at(age_seconds, us=2_000).isoformat(),
        boot_id="boot-a",
        boottime_ns=10**12 + int(age_seconds * SECOND_US) * 1000,
        monotonic_ns=10**12 + int(age_seconds * SECOND_US) * 1000,
        clock_resolution_us=1,
        read_host_clock=False,
    )


def _build(tmp_path: Path, candidates: list[dict[str, Any]], **over: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "snap_meta": {
            sym: {"symbol": sym, "last_price": 0.8, "dollar_vol": 100_000.0, "spread_bps": 80.0}
            for sym in QUARANTINED
        },
        "market_indicator_mtf_sync": {"mtf_sync_state": "STRONG_LONG"},
        "macro_regime": 1,
        "active_session": "RTH",
        "universe_scanned": 12_007,
        "generated_at_utc": GENERATED_AT,
        "calibration_study_path": tmp_path / "no_calibration_study.json",
        "manifest_dir": None,
        "top_n": 15,
        "scan_code_digest": SCAN_DIGEST,
        "scan_clock_evidence": _scan_evidence(),
    }
    kwargs.update(over)
    return scanner.build_grand_market_ranking(candidates, **kwargs)


def _movers(
    ranking: Mapping[str, Any], entries: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    stamp = {sm.SCAN_CODE_DIGEST_FIELD: ranking[sm.SCAN_CODE_DIGEST_FIELD]}
    rows = (
        entries
        if entries is not None
        else [
            {"symbol": sym, "extreme_mover_eligible": True, **stamp} for sym in (*RANKED, *DISARMED)
        ]
    )
    return {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": ranking["generated_at_utc"],
        **stamp,
        "scan_clock_evidence": copy.deepcopy(ranking["scan_clock_evidence"]),
        "market_data_feed": "sip",
        "market_data_budgeter": {"max_rpm": 1000, "requests_last_minute": 12},
        "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
        "full_market_sweep_summary": {"universe_scanned": 12_007},
        "full_market_top_movers": [{"symbol": sym, **stamp} for sym in DISARMED],
        "early_stage_ignition_movers": [],
        "grand_market_ranking": copy.deepcopy(dict(ranking)),
        "entries": rows,
    }


@pytest.fixture(scope="module")
def scan(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """One real ranking over leaders, hard-gated movers and a quarantined symbol."""
    root = tmp_path_factory.mktemp("stage400")
    candidates = [
        *(_leader(sym) for sym in RANKED),
        *(_junk(sym, idx) for idx, sym in enumerate(DISARMED)),
    ]
    ranking = _build(root, candidates)
    return {"ranking": ranking, "movers": _movers(ranking), "root": root}


def _gate(scan: Mapping[str, Any], **over: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "ranking_doc": scan["ranking"],
        "movers_doc": scan["movers"],
        "expected_code_digest": SCAN_DIGEST,
        "observed_clock": _reader(),
    }
    kwargs.update(over)
    return rc.evaluate_shared_ranking_gate(**kwargs)


GATE_KEYS = {
    *("ranking_contract_version", "source_unavailable_reason", "ranking_status"),
    *("scan_pair_result", "freshness_result", "publisher_code_digest", "acquisition_evidence"),
    *("calibration", "disarmed_symbols_union", "disarmed_symbols", "rows", "counts"),
}
ROW_KEYS = {
    *("symbol", "eligible", "extreme_mover_eligible", "disarmed", "disarm_reasons"),
    *("unavailable_reason", "forced_ineligible", "mtf_inventory", "four_of_five_observed"),
    *("mega_trend_unanimous", "entry_authorized_by_side"),
}


def test_an_available_source_projects_every_symbol_with_the_complete_disarm_union(
    scan: dict[str, Any],
) -> None:
    gate = _gate(scan)
    assert set(gate) == GATE_KEYS
    assert gate["ranking_contract_version"] == rc.RANKING_CONTRACT_VERSION
    assert gate["source_unavailable_reason"] is None
    assert gate["ranking_status"] == "CURRENT"
    assert gate["publisher_code_digest"] == SCAN_DIGEST
    fresh = gate["freshness_result"]
    assert (fresh["verdict"], fresh["same_timebase"], fresh["ceiling_us"]) == (
        "AVAILABLE",
        True,
        180_000_000,
    )
    assert fresh["observed_age_us"] == 30 * SECOND_US + 2_000
    pair = gate["scan_pair_result"]
    assert (pair["matches"], pair["reason"], pair["movers_matches_ranking"]) == (True, None, True)
    assert (pair["standalone_matches_embedded"], pair["standalone_mismatch_reason"]) == (None, None)
    assert (pair["scan_code_digest"], pair["generated_at_utc"]) == (SCAN_DIGEST, GENERATED_AT)

    union = gate["disarmed_symbols_union"]
    assert isinstance(union, frozenset)
    assert union == {*DISARMED, *QUARANTINED}
    assert gate["disarmed_symbols"] == sorted(union)
    assert union >= set(scan["ranking"]["disarmed_symbols"])
    rows = {row["symbol"]: row for row in gate["rows"]}
    assert list(rows) == sorted({*RANKED, *DISARMED, *QUARANTINED})
    for sym, row in rows.items():
        assert set(row) == ROW_KEYS
        assert row["unavailable_reason"] is None
        assert row["disarmed"] is (sym in union)
        assert row["eligible"] is (sym in RANKED)
        assert isinstance(row["extreme_mover_eligible"], bool)
        assert isinstance(row["disarm_reasons"], list)
        # Today's inventory is observed only: no vote, no tier, no entry. A symbol the
        # ranking has no row for has no accounted inventory at all.
        ranked_row = sym in (*RANKED, *DISARMED)
        assert row["mtf_inventory"]["inventory_complete"] is ranked_row
        assert row["mtf_inventory"]["substantiated_count"] == (0 if ranked_row else None)
        assert row["entry_authorized_by_side"] == {"LONG": False, "SHORT": False}
    assert rows["ATNF"]["mtf_inventory"]["unaccounted_slots"] == list(rc.MTF_TIMEFRAME_SLOTS)
    assert rows["NVDA"]["mtf_inventory"]["slots"]["1m"]["source_bar_close_utc"] == CLOSES["1m"]
    assert rows["NVDA"]["mtf_inventory"]["slots"]["1m"]["source_vote"] == 1
    assert rows["EZGO"]["disarm_reasons"] and all(
        isinstance(r, str) for r in rows["EZGO"]["disarm_reasons"]
    )
    assert gate["counts"] == {"total": 10, "eligible": 6, "disarmed": 4}
    # Absent calibration never changes eligibility; it only withholds entries.
    assert gate["calibration"]["reason"] == "CALIBRATION_EVIDENCE_NOT_SUPPLIED"
    assert gate["acquisition_evidence"] == {
        "market_data_feed": "sip",
        "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"],
        "market_data_budgeter": {"max_rpm": 1000, "requests_last_minute": 12},
        "universe_scanned": 12_007,
        "generated_at_utc": GENERATED_AT,
        "scan_code_digest": SCAN_DIGEST,
        "entitled_source_present": True,
    }


def _unavailable_cases() -> list[Any]:
    def _ranking(
        mutate: Callable[[dict[str, Any]], Any],
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def _apply(scan: dict[str, Any]) -> dict[str, Any]:
            ranking = copy.deepcopy(scan["ranking"])
            mutate(ranking)
            movers = copy.deepcopy(scan["movers"])
            movers["grand_market_ranking"] = copy.deepcopy(ranking)
            # One scan stamps one evidence record on both documents.
            movers.pop("scan_clock_evidence", None)
            if "scan_clock_evidence" in ranking:
                movers["scan_clock_evidence"] = copy.deepcopy(ranking["scan_clock_evidence"])
            return {"ranking_doc": ranking, "movers_doc": movers}

        return _apply

    def _movers_only(
        mutate: Callable[[dict[str, Any]], Any],
    ) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def _apply(scan: dict[str, Any]) -> dict[str, Any]:
            movers = copy.deepcopy(scan["movers"])
            mutate(movers)
            return {"movers_doc": movers}

        return _apply

    def _restamp(doc: dict[str, Any]) -> None:
        doc[sm.SCAN_CODE_DIGEST_FIELD] = OTHER_DIGEST
        doc["scan_clock_evidence"][sm.SCAN_CODE_DIGEST_FIELD] = OTHER_DIGEST

    cases: list[tuple[str, Callable[[dict[str, Any]], dict[str, Any]], str]] = [
        # (a) legacy, malformed or missing contract fields
        ("ranking_absent", lambda s: {"ranking_doc": None}, "UNAVAILABLE_MISSING"),
        ("ranking_not_a_mapping", lambda s: {"ranking_doc": ["rows"]}, "UNAVAILABLE_MISSING"),
        (
            "generated_at_missing",
            _ranking(lambda r: r.pop("generated_at_utc")),
            "UNAVAILABLE_MISSING",
        ),
        (
            "generated_at_malformed",
            _ranking(lambda r: r.update(generated_at_utc="2026-12-03 3pm")),
            "UNAVAILABLE_INVALID",
        ),
        (
            "schema_other",
            _ranking(lambda r: r.update(schema_version="tier0.grand-market-ranking.v0")),
            "UNAVAILABLE_INVALID",
        ),
        ("paper_only_false", _ranking(lambda r: r.update(paper_only=False)), "UNAVAILABLE_INVALID"),
        (
            "live_execution_true",
            _ranking(lambda r: r.update(live_execution_enabled=True)),
            "UNAVAILABLE_INVALID",
        ),
        (
            "risk_kernel_other",
            _ranking(lambda r: r.update(risk_kernel_sha256=OTHER_DIGEST)),
            "UNAVAILABLE_INVALID",
        ),
        (
            "disarmed_symbols_not_a_list",
            _ranking(lambda r: r.update(disarmed_symbols="EZGO")),
            "UNAVAILABLE_INVALID",
        ),
        (
            "disarmed_symbol_blank",
            _ranking(lambda r: r["disarmed_symbols"].append(" ")),
            "UNAVAILABLE_INVALID",
        ),
        (
            "top_candidates_missing",
            _ranking(lambda r: r.pop("top_candidates")),
            "UNAVAILABLE_INVALID",
        ),
        ("tracks_not_a_mapping", _ranking(lambda r: r.update(tracks=[])), "UNAVAILABLE_INVALID"),
        (
            "universe_negative",
            _ranking(lambda r: r.update(universe_scanned=-1)),
            "UNAVAILABLE_INVALID",
        ),
        (
            "movers_schema_other",
            _movers_only(lambda m: m.update(schema_version="tier0.whole-market-movers.v1")),
            "UNAVAILABLE_INVALID",
        ),
        (
            "movers_rows_not_a_list",
            _movers_only(lambda m: m.update(entries={"NVDA": {}})),
            "UNAVAILABLE_INVALID",
        ),
        ("movers_not_a_mapping", lambda s: {"movers_doc": ["rows"]}, "UNAVAILABLE_INVALID"),
        # (b) absent receipt, absent clock or bound evidence
        (
            "legacy_ranking_without_clock_evidence",
            _ranking(lambda r: r.pop("scan_clock_evidence")),
            UNVERIFIED,
        ),
        (
            "clock_evidence_not_a_mapping",
            _ranking(lambda r: r.update(scan_clock_evidence="boot-a")),
            UNVERIFIED,
        ),
        (
            "clock_evidence_of_another_scan",
            _ranking(
                lambda r: r["scan_clock_evidence"].update(generated_at_utc=_at(-45).isoformat())
            ),
            UNVERIFIED,
        ),
        (
            "clock_evidence_of_another_release",
            _ranking(lambda r: r["scan_clock_evidence"].update(scan_code_digest=OTHER_DIGEST)),
            UNVERIFIED,
        ),
        (
            "clock_evidence_without_readings",
            _ranking(
                lambda r: r.update(
                    scan_clock_evidence=rc.capture_scan_clock_evidence(
                        generated_at_utc=GENERATED_AT,
                        scan_code_digest=SCAN_DIGEST,
                        read_host_clock=False,
                    )
                )
            ),
            UNVERIFIED,
        ),
        ("observer_clock_absent", lambda s: {"observed_clock": None}, UNVERIFIED),
        (
            "observer_clock_other_boot",
            lambda s: {
                "observed_clock": {
                    **_reader(),
                    "boot_id": "boot-b",
                    "timebase_id": "linux-boottime:boot-b",
                }
            },
            UNVERIFIED,
        ),
        (
            "observer_wall_missing",
            lambda s: {"observed_clock": {"boot_id": "boot-a"}},
            "UNAVAILABLE_MISSING",
        ),
        # (c) mismatched digest, identity or generation
        (
            "ranking_digest_missing",
            _ranking(lambda r: r.pop(sm.SCAN_CODE_DIGEST_FIELD)),
            "UNAVAILABLE_DIGEST_MISMATCH",
        ),
        (
            "ranking_digest_malformed",
            _ranking(lambda r: r.update(scan_code_digest="AB" * 32)),
            "UNAVAILABLE_DIGEST_MISMATCH",
        ),
        (
            "movers_digest_differs",
            _movers_only(lambda m: m.update(scan_code_digest=OTHER_DIGEST)),
            "UNAVAILABLE_DIGEST_MISMATCH",
        ),
        (
            "movers_digest_missing",
            _movers_only(lambda m: m.pop(sm.SCAN_CODE_DIGEST_FIELD)),
            "UNAVAILABLE_DIGEST_MISMATCH",
        ),
        (
            "movers_instant_differs",
            _movers_only(lambda m: m.update(generated_at_utc=_at(-45).isoformat())),
            "UNAVAILABLE_INVALID",
        ),
        (
            "movers_instant_malformed",
            _movers_only(lambda m: m.update(generated_at_utc=None)),
            "UNAVAILABLE_INVALID",
        ),
        (
            "movers_clock_evidence_differs",
            _movers_only(lambda m: m["scan_clock_evidence"].update(boottime_ns=1)),
            "UNAVAILABLE_INVALID",
        ),
        (
            "publisher_runs_another_release",
            lambda s: {"expected_code_digest": OTHER_DIGEST},
            "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH",
        ),
        (
            "publisher_digest_malformed",
            lambda s: {"expected_code_digest": "abc"},
            "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH",
        ),
        (
            "publisher_digest_empty",
            lambda s: {"expected_code_digest": ""},
            "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH",
        ),
        # None never skips the check: the running code is not the fixture's release.
        (
            "publisher_digest_computed",
            lambda s: {"expected_code_digest": None},
            "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH",
        ),
        ("scan_of_another_release", _ranking(_restamp), "UNAVAILABLE_DIGEST_MISMATCH"),
        # (d) proven stale, proven future and unproven ages
        ("source_stale", lambda s: {"observed_clock": _reader(181.0)}, "UNAVAILABLE_STALE"),
        ("source_at_the_ceiling", lambda s: {"observed_clock": _reader(180.0)}, UNVERIFIED),
        (
            "observer_before_the_scan",
            lambda s: {"observed_clock": {**_reader(), "boottime_ns": 10**12 - 1}},
            "UNAVAILABLE_INVALID",
        ),
        (
            "stale_at_a_tighter_ceiling",
            lambda s: {"source_ceiling_seconds": 20},
            "UNAVAILABLE_STALE",
        ),
    ]
    return [pytest.param(build, reason, id=name) for name, build, reason in cases]


@pytest.mark.parametrize(("build", "reason"), _unavailable_cases())
def test_an_unavailable_source_has_one_exact_reason_and_no_eligible_row(
    scan: dict[str, Any], build: Callable[[dict[str, Any]], dict[str, Any]], reason: str
) -> None:
    gate = _gate(scan, **build(scan))
    assert gate["source_unavailable_reason"] == reason
    assert gate["ranking_status"] == reason
    assert gate["counts"]["eligible"] == 0
    assert set(gate) == GATE_KEYS
    for row in gate["rows"]:
        assert row["eligible"] is False
        assert row["unavailable_reason"] == reason
        assert row["entry_authorized_by_side"] == {"LONG": False, "SHORT": False}
    assert "publisher_code_digest" in gate


def test_none_publisher_digest_is_computed_from_the_running_release(
    scan: dict[str, Any], tmp_path: Path
) -> None:
    running = sm.resolve_running_code_digest()
    ranking = _build(
        tmp_path,
        [_leader("NVDA")],
        scan_code_digest=running,
        scan_clock_evidence=_scan_evidence(digest=running),
    )
    movers = _movers(ranking, [{"symbol": "NVDA", "extreme_mover_eligible": True}])
    gate = rc.evaluate_shared_ranking_gate(
        ranking_doc=ranking, movers_doc=movers, observed_clock=_reader()
    )
    assert gate["publisher_code_digest"] == running
    assert (gate["source_unavailable_reason"], gate["counts"]["eligible"]) == (None, 1)
    # A frozen release directory is verified instead when one is named.
    release = tmp_path / "20261203T150000Z-abcdef012345"
    release_digest = _write_release(release)
    other = rc.evaluate_shared_ranking_gate(
        ranking_doc=ranking, movers_doc=movers, observed_clock=_reader(), release_dir=release
    )
    assert other["publisher_code_digest"] == release_digest
    assert other["source_unavailable_reason"] == "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"
    unreadable = rc.evaluate_shared_ranking_gate(
        ranking_doc=ranking,
        movers_doc=movers,
        observed_clock=_reader(),
        release_dir=tmp_path / "absent",
    )
    assert unreadable["publisher_code_digest"] is None
    assert unreadable["source_unavailable_reason"] == "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"
    assert unreadable["counts"]["eligible"] == 0


def test_the_standalone_ranking_must_be_the_embedded_one(scan: dict[str, Any]) -> None:
    embedded = scan["movers"]["grand_market_ranking"]
    same = _gate(scan, ranking_doc=embedded, standalone_ranking_doc=copy.deepcopy(scan["ranking"]))
    assert same["source_unavailable_reason"] is None
    assert same["scan_pair_result"]["standalone_matches_embedded"] is True
    assert same["scan_pair_result"]["standalone_mismatch_reason"] is None
    assert same["counts"]["eligible"] == 6

    def _standalone(mutate: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
        other = copy.deepcopy(scan["ranking"])
        mutate(other)
        return _gate(scan, ranking_doc=embedded, standalone_ranking_doc=other)

    for mutate, reason in (
        (lambda r: r.update(scan_code_digest=OTHER_DIGEST), "UNAVAILABLE_DIGEST_MISMATCH"),
        (lambda r: r.pop(sm.SCAN_CODE_DIGEST_FIELD), "UNAVAILABLE_DIGEST_MISMATCH"),
        (lambda r: r.update(generated_at_utc=_at(-45).isoformat()), "UNAVAILABLE_INVALID"),
        (lambda r: r["top_candidates"].pop(), "UNAVAILABLE_INVALID"),
        (lambda r: r["disarmed_symbols"].remove("EZGO"), "UNAVAILABLE_INVALID"),
        (lambda r: r["summary"].update(disarmed_count=0), "UNAVAILABLE_INVALID"),
    ):
        gate = _standalone(mutate)
        assert gate["scan_pair_result"]["standalone_matches_embedded"] is False
        assert gate["scan_pair_result"]["standalone_mismatch_reason"] == reason
        assert gate["source_unavailable_reason"] == gate["ranking_status"] == reason
        assert gate["counts"]["eligible"] == 0
        assert all(row["eligible"] is False for row in gate["rows"])
    not_a_doc = _gate(scan, ranking_doc=embedded, standalone_ranking_doc=["rows"])
    assert not_a_doc["source_unavailable_reason"] == "UNAVAILABLE_INVALID"


def test_standalone_pair_enforces_type_sensitive_json_identity_and_both_structures(
    tmp_path: Path,
) -> None:
    """P1 #3: JSON bool vs number never compares equal, and both ranking docs are validated."""
    pin = _pin(long_qualified=1)
    pk = {
        "calibration_raw_bytes": _canonical(pin),
        "calibration_expected_sha256": _sha(pin),
        "calibration_expected_cohort_ids_by_side": _cohort_ids(pin),
    }
    entry_scan = _entry_scan(tmp_path, (1, 1, 1, 1, 1))
    embedded = entry_scan["movers"]["grand_market_ranking"]
    identical = _gate(
        entry_scan,
        ranking_doc=embedded,
        standalone_ranking_doc=copy.deepcopy(entry_scan["ranking"]),
        **pk,
    )
    assert identical["ranking_status"] == "CURRENT"
    assert identical["scan_pair_result"]["standalone_matches_embedded"] is True
    nvda_ok = next(row for row in identical["rows"] if row["symbol"] == "NVDA")
    assert nvda_ok["eligible"] is True
    assert nvda_ok["entry_authorized_by_side"] == {"LONG": True, "SHORT": False}

    # Mac witness: paper_only=1 (JSON number) vs True (JSON bool) plus other bool/number swaps.
    for mutate in (
        lambda doc: doc.update(paper_only=1),
        lambda doc: doc.update(paper_only=1.0),
        lambda doc: doc.update(live_execution_enabled=0),
        lambda doc: doc.update(live_execution_enabled=0.0),
        lambda doc: doc["top_candidates"][0].update(first_hint_uv_ignition=1),
    ):
        other = copy.deepcopy(entry_scan["ranking"])
        mutate(other)
        gate = _gate(entry_scan, ranking_doc=embedded, standalone_ranking_doc=other, **pk)
        assert gate["scan_pair_result"]["standalone_matches_embedded"] is False
        assert gate["scan_pair_result"]["standalone_mismatch_reason"] == "UNAVAILABLE_INVALID"
        assert gate["source_unavailable_reason"] == "UNAVAILABLE_INVALID"
        assert gate["counts"]["eligible"] == 0
        for row in gate["rows"]:
            assert row["eligible"] is False
            assert row["entry_authorized_by_side"] == {"LONG": False, "SHORT": False}

    # Both documents structurally invalid with matching JSON values still fail closed.
    bad_both = copy.deepcopy(entry_scan["ranking"])
    bad_both["paper_only"] = 1
    both_gate = _gate(
        entry_scan, ranking_doc=bad_both, standalone_ranking_doc=copy.deepcopy(bad_both), **pk
    )
    assert both_gate["scan_pair_result"]["standalone_matches_embedded"] is False
    assert both_gate["source_unavailable_reason"] == "UNAVAILABLE_INVALID"

    # Digest mismatch still outranks structural / type mismatch on standalone.
    wrong_digest = copy.deepcopy(entry_scan["ranking"])
    wrong_digest["scan_code_digest"] = OTHER_DIGEST
    wrong_digest["paper_only"] = 1
    digest_gate = _gate(entry_scan, ranking_doc=embedded, standalone_ranking_doc=wrong_digest, **pk)
    assert digest_gate["scan_pair_result"]["standalone_matches_embedded"] is False
    assert (
        digest_gate["scan_pair_result"]["standalone_mismatch_reason"]
        == "UNAVAILABLE_DIGEST_MISMATCH"
    )
    assert digest_gate["source_unavailable_reason"] == "UNAVAILABLE_DIGEST_MISMATCH"


def test_a_genuine_zero_member_publication_is_accepted(tmp_path: Path) -> None:
    """Nothing ranked and nothing eligible is a valid, current publication."""
    for candidates in ([], [_junk(sym, idx) for idx, sym in enumerate(DISARMED)]):
        ranking = _build(tmp_path, candidates, snap_meta=None)
        assert ranking["top_candidates"] == []
        movers = _movers(
            ranking,
            [{"symbol": row["symbol"], "extreme_mover_eligible": True} for row in candidates],
        )
        movers["full_market_top_movers"] = []
        gate = rc.evaluate_shared_ranking_gate(
            ranking_doc=movers["grand_market_ranking"],
            movers_doc=movers,
            standalone_ranking_doc=ranking,
            expected_code_digest=SCAN_DIGEST,
            observed_clock=_reader(170.0),
        )
        assert gate["source_unavailable_reason"] is None
        assert gate["ranking_status"] == "CURRENT"
        assert gate["counts"]["eligible"] == 0
        assert gate["counts"]["total"] == gate["counts"]["disarmed"] == len(candidates)
        assert gate["scan_pair_result"]["standalone_matches_embedded"] is True
        assert gate["freshness_result"]["verdict"] == "AVAILABLE"
        # The publication is read 20 s later by a reader with its own clock stamp.
        two_stage = rc.evaluate_two_stage_freshness(
            source_clock=ranking["scan_clock_evidence"],
            publication_clock=_reader(170.0),
            reader_clock=_reader(190.0),
        )
        assert two_stage["both_available"] is True
        assert two_stage["content_age_midpoint_us"] == 190 * SECOND_US + 2_000


def test_malformed_rows_close_every_symbol_they_name_and_nothing_else(scan: dict[str, Any]) -> None:
    movers = copy.deepcopy(scan["movers"])
    stamp = {sm.SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}
    movers["full_market_top_movers"].extend(
        [
            {"symbol": "NVDA", "id": "AMD", "last_price": 4.0, **stamp},
            {"symbol": "", "id": "MSFT", **stamp},
            {"symbol": None, **stamp},
            {"last_price": 3.0, **stamp},
            {"symbol": "AAPL", "id": "aapl", **stamp},
        ]
    )
    gate = _gate(scan, movers_doc=movers)
    assert gate["source_unavailable_reason"] is None
    assert gate["disarmed_symbols_union"] == {*DISARMED, *QUARANTINED, "NVDA", "AMD", "MSFT"}
    rows = {row["symbol"]: row for row in gate["rows"]}
    for sym in ("NVDA", "AMD", "MSFT"):
        assert (rows[sym]["disarmed"], rows[sym]["eligible"]) == (True, False)
        assert "MALFORMED_SYMBOL_IDENTITY" in rows[sym]["disarm_reasons"]
    # Unrelated valid rows keep their own disposition.
    for sym in ("AAPL", "META", "TSM"):
        assert (rows[sym]["disarmed"], rows[sym]["eligible"]) == (False, True)
    assert gate["counts"] == {"total": 10, "eligible": 3, "disarmed": 7}


def test_the_disarm_union_takes_every_reason_flag_and_membership(scan: dict[str, Any]) -> None:
    movers = copy.deepcopy(scan["movers"])
    stamp = {sm.SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}
    movers["early_stage_ignition_movers"] = [
        {"symbol": "amd", "disarm_reasons": ["COMPOUNDING_BLEED_QUARANTINE"], **stamp},
        {"symbol": "MSFT", "disarm_reasons": "WIDE_SPREAD_NOISE(44bps), LATE_CHASE", **stamp},
        {"symbol": "AAPL", "disarmed": True, **stamp},
        {"symbol": "META", "disarm_reasons": [], "disarmed": False, **stamp},
        {"symbol": "ZNEW", "disarm_reasons": ["ILLIQUID_DOLLAR_VOL($0.10M)"], **stamp},
    ]
    gate = _gate(scan, movers_doc=movers)
    rows = {row["symbol"]: row for row in gate["rows"]}
    assert gate["disarmed_symbols_union"] == {
        *DISARMED,
        *QUARANTINED,
        "AMD",
        "MSFT",
        "AAPL",
        "ZNEW",
    }
    assert rows["AMD"]["disarm_reasons"] == ["COMPOUNDING_BLEED_QUARANTINE"]
    assert rows["MSFT"]["disarm_reasons"] == ["WIDE_SPREAD_NOISE(44bps)", "LATE_CHASE"]
    assert (rows["AAPL"]["disarmed"], rows["AAPL"]["disarm_reasons"]) == (True, [])
    assert (rows["META"]["disarmed"], rows["META"]["eligible"]) == (False, True)
    assert (rows["ZNEW"]["disarmed"], rows["ZNEW"]["eligible"]) == (True, False)
    assert all(not row["eligible"] for row in gate["rows"] if row["disarmed"])


@pytest.mark.parametrize(
    ("flag", "eligible"),
    [(True, True), (False, False), (1, False), ("true", False), ("True", False), (None, False)],
)
def test_only_a_literal_true_source_flag_makes_a_row_eligible(
    scan: dict[str, Any], flag: Any, eligible: bool
) -> None:
    stamp = {sm.SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}
    movers = _movers(scan["ranking"], [{"symbol": "NVDA", "extreme_mover_eligible": flag, **stamp}])
    rows = {row["symbol"]: row for row in _gate(scan, movers_doc=movers)["rows"]}
    assert rows["NVDA"]["eligible"] is eligible
    assert rows["NVDA"]["extreme_mover_eligible"] is eligible
    # A ranking row never states eligibility: rank alone makes nothing eligible.
    assert rows["AMD"]["eligible"] is False and rows["AMD"]["disarmed"] is False
    missing = _movers(scan["ranking"], [{"symbol": "NVDA", **stamp}])
    assert _gate(scan, movers_doc=missing)["counts"]["eligible"] == 0


def test_an_occurrence_can_force_a_symbol_ineligible(scan: dict[str, Any]) -> None:
    stamp = {sm.SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}
    for veto in (
        {"extreme_mover_eligible": False},
        {sm.SCAN_CODE_DIGEST_FIELD: OTHER_DIGEST},
        {sm.SCAN_CODE_DIGEST_FIELD: None},
        {"generated_at_utc": _at(-45).isoformat()},
        {"generated_at_utc": "then"},
    ):
        for order in (0, 1):
            pair = [{"symbol": "NVDA", **stamp}, {"symbol": "NVDA", **stamp, **veto}]
            movers = _movers(
                scan["ranking"], [{"symbol": "NVDA", "extreme_mover_eligible": True, **stamp}]
            )
            movers["full_market_top_movers"] = pair if order else pair[::-1]
            rows = {row["symbol"]: row for row in _gate(scan, movers_doc=movers)["rows"]}
            assert rows["NVDA"]["forced_ineligible"] is True, (veto, order)
            assert rows["NVDA"]["eligible"] is False
            assert rows["NVDA"]["unavailable_reason"] is None
    same_instant = {"generated_at_utc": "2026-12-03T15:00:00Z"}
    movers = _movers(
        scan["ranking"],
        [{"symbol": "NVDA", "extreme_mover_eligible": True, **stamp, **same_instant}],
    )
    rows = {row["symbol"]: row for row in _gate(scan, movers_doc=movers)["rows"]}
    assert (rows["NVDA"]["forced_ineligible"], rows["NVDA"]["eligible"]) == (False, True)


def _entry_scan(tmp_path: Path, votes: tuple[Any, ...], *, symbol: str = "NVDA") -> dict[str, Any]:
    leader = _leader(symbol)
    leader["mtf_bar_slots"] = _five(votes, symbol=symbol)
    ranking = _build(tmp_path, [leader, _leader("AMD")], snap_meta=None)
    stamp = {sm.SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}
    movers = _movers(
        ranking,
        [{"symbol": sym, "extreme_mover_eligible": True, **stamp} for sym in (symbol, "AMD")],
    )
    movers["full_market_top_movers"] = []
    return {"ranking": ranking, "movers": movers}


def test_an_entry_needs_five_agreeing_closed_votes_and_a_qualified_side(tmp_path: Path) -> None:
    """The positive synthetic unanimity control and each thing that withholds it."""
    qualified = _pin(long_qualified=1, short_qualified=1)
    pin = {"calibration_pin": qualified, "calibration_expected_sha256": _sha(qualified)}

    def _nvda(scan: dict[str, Any], **over: Any) -> dict[str, Any]:
        gate = _gate(scan, **over)
        return next(row for row in gate["rows"] if row["symbol"] == "NVDA")

    unanimous = _entry_scan(tmp_path, (1, 1, 1, 1, 1))
    # The producer's own slot records travel with the row, and the scanner counts them.
    entry = next(row for row in unanimous["ranking"]["top_candidates"] if row["symbol"] == "NVDA")
    assert entry["mtf_bar_inventory"]["substantiated_count"] == 5
    assert entry["mtf_bar_inventory"]["mega_trend_unanimous"] is True
    assert "mtf_bar_slots" in entry
    row = _nvda(unanimous, **pin)
    assert (row["eligible"], row["disarmed"], row["mega_trend_unanimous"]) == (True, False, True)
    assert row["mtf_inventory"]["direction"] == 1
    assert row["entry_authorized_by_side"] == {"LONG": True, "SHORT": False}
    short = _nvda(_entry_scan(tmp_path, (-1, -1, -1, -1, -1)), **pin)
    assert short["entry_authorized_by_side"] == {"LONG": False, "SHORT": True}
    # AMD carries no slot evidence: eligible, and never authorised.
    amd = next(r for r in _gate(unanimous, **pin)["rows"] if r["symbol"] == "AMD")
    assert (amd["eligible"], amd["entry_authorized_by_side"]) == (
        True,
        {"LONG": False, "SHORT": False},
    )

    none = {"LONG": False, "SHORT": False}
    # calibration: absent, wrong digest, unqualified, qualified on the other side only
    assert _nvda(unanimous)["entry_authorized_by_side"] == none
    assert (
        _nvda(unanimous, calibration_pin=qualified, calibration_expected_sha256=OTHER_DIGEST)[
            "entry_authorized_by_side"
        ]
        == none
    )
    unqualified = _pin()
    assert (
        _nvda(
            unanimous, calibration_pin=unqualified, calibration_expected_sha256=_sha(unqualified)
        )["entry_authorized_by_side"]
        == none
    )
    short_only = _pin(short_qualified=3)
    assert (
        _nvda(unanimous, calibration_pin=short_only, calibration_expected_sha256=_sha(short_only))[
            "entry_authorized_by_side"
        ]
        == none
    )
    # Calibration never touches eligibility.
    assert _nvda(unanimous)["eligible"] is True
    # four of five, a mixed set and a score-only row
    four = _nvda(_entry_scan(tmp_path, (1, 1, 1, 1, -1)), **pin)
    assert (four["four_of_five_observed"], four["mega_trend_unanimous"]) == (True, False)
    assert four["mtf_inventory"]["four_of_five_actionable"] is False
    assert four["entry_authorized_by_side"] == none
    assert (
        _nvda(_entry_scan(tmp_path, (1, 1, 1, None, 1)), **pin)["entry_authorized_by_side"] == none
    )
    # the source, the symbol and the flag
    assert (
        _nvda(unanimous, observed_clock=_reader(181.0), **pin)["entry_authorized_by_side"] == none
    )
    assert (
        _nvda(unanimous, expected_code_digest=OTHER_DIGEST, **pin)["entry_authorized_by_side"]
        == none
    )
    disarmed = copy.deepcopy(unanimous)
    disarmed["movers"]["early_stage_ignition_movers"] = [
        {"symbol": "NVDA", "disarm_reasons": ["LATE_CHASE"]}
    ]
    assert _nvda(disarmed, **pin)["entry_authorized_by_side"] == none
    unflagged = copy.deepcopy(unanimous)
    unflagged["movers"]["entries"][0]["extreme_mover_eligible"] = False
    assert _nvda(unflagged, **pin)["entry_authorized_by_side"] == none
    # probe H04 end to end: the same slots relabelled by the scanner itself
    relabelled = _leader("NVDA")
    relabelled["mtf_bar_slots"] = _five()
    for slot in relabelled["mtf_bar_slots"].values():
        slot["producer_finality"]["finality_source"] = "self_asserted"
    ranking = _build(tmp_path, [relabelled], snap_meta=None)
    movers = _movers(ranking, [{"symbol": "NVDA", "extreme_mover_eligible": True}])
    h04 = _nvda({"ranking": ranking, "movers": movers}, **pin)
    assert h04["mtf_inventory"]["substantiated_count"] == 0
    assert (h04["eligible"], h04["entry_authorized_by_side"]) == (True, none)
    # slots attested for another scan do not join this one
    replayed = copy.deepcopy(unanimous)
    for doc in (
        replayed["ranking"],
        replayed["movers"],
        replayed["movers"]["grand_market_ranking"],
    ):
        doc["generated_at_utc"] = _at(60).isoformat()
        doc["scan_clock_evidence"] = _scan_evidence(_at(60).isoformat())
    later = _nvda(replayed, observed_clock=_reader(90.0), **pin)
    assert later["unavailable_reason"] is None
    assert later["mtf_inventory"]["substantiated_count"] == 0
    assert later["entry_authorized_by_side"] == none


@pytest.mark.parametrize(
    "spoil",
    [
        lambda m: m.update(feed_sources=[]),
        lambda m: m.pop("feed_sources"),
        lambda m: m.update(feed_sources="alpaca_sip"),
        lambda m: m.update(feed_sources=["alpaca_sip", "tv_watchlist"]),
        lambda m: m.update(feed_sources=["alpaca_sip", "tradingview_watchlist"]),
        lambda m: m.update(feed_sources=["yahoo_chart"]),
        lambda m: m.update(market_data_feed=None),
        lambda m: m.pop("market_data_feed"),
        lambda m: m.update(market_data_feed=""),
        lambda m: m.update(market_data_feed="tradingview"),
        lambda m: m.update(market_data_feed="unknown_feed"),
    ],
    ids=[
        "empty-feed-sources",
        "missing-feed-sources",
        "scalar-feed-sources",
        "feed-sources-with-tv-watchlist",
        "feed-sources-with-tradingview-watchlist",
        "feed-sources-yahoo-chart",
        "market-data-feed-none",
        "missing-market-data-feed",
        "blank-market-data-feed",
        "market-data-feed-tradingview",
        "market-data-feed-unknown",
    ],
)
def test_an_entry_needs_an_entitled_acquisition_source(
    tmp_path: Path, spoil: Callable[[dict[str, Any]], Any]
) -> None:
    """Five agreeing closed votes and a qualified side authorise nothing on unentitled data."""
    qualified = _pin(long_qualified=1, short_qualified=1)
    pin = {"calibration_pin": qualified, "calibration_expected_sha256": _sha(qualified)}
    none = {"LONG": False, "SHORT": False}
    entitled = _entry_scan(tmp_path, (1, 1, 1, 1, 1))
    baseline = _gate(entitled, **pin)
    assert baseline["acquisition_evidence"]["entitled_source_present"] is True
    base_rows = {row["symbol"]: row for row in baseline["rows"]}
    assert base_rows["NVDA"]["entry_authorized_by_side"] == {"LONG": True, "SHORT": False}

    unentitled = copy.deepcopy(entitled)
    spoil(unentitled["movers"])
    gate = _gate(unentitled, **pin)
    assert gate["acquisition_evidence"]["entitled_source_present"] is False
    # The source itself is still available and current: only the entry is withheld.
    assert gate["source_unavailable_reason"] is None
    assert gate["ranking_status"] == "CURRENT"
    assert gate["calibration"]["qualified_by_side"] == {"LONG": True, "SHORT": True}
    rows = {row["symbol"]: row for row in gate["rows"]}
    assert rows["NVDA"]["mega_trend_unanimous"] is True
    assert rows["NVDA"]["mtf_inventory"]["substantiated_count"] == 5
    for sym, row in rows.items():
        assert row["entry_authorized_by_side"] == none, sym
        # Everything the display decides is exactly what it is with an entitled source.
        for key in ROW_KEYS - {"entry_authorized_by_side"}:
            assert row[key] == base_rows[sym][key], (sym, key)
    assert rows["NVDA"]["eligible"] is True and rows["AMD"]["eligible"] is True
    assert gate["counts"] == baseline["counts"] == {"total": 2, "eligible": 2, "disarmed": 0}
    assert gate["disarmed_symbols"] == baseline["disarmed_symbols"]
    # The short side is held to the same rule.
    short = _entry_scan(tmp_path, (-1, -1, -1, -1, -1))
    short_rows = {row["symbol"]: row for row in _gate(short, **pin)["rows"]}
    assert short_rows["NVDA"]["entry_authorized_by_side"] == {"LONG": False, "SHORT": True}
    spoil(short["movers"])
    for row in _gate(short, **pin)["rows"]:
        assert row["entry_authorized_by_side"] == none


def test_no_movers_document_means_no_acquisition_and_no_entry(tmp_path: Path) -> None:
    qualified = _pin(long_qualified=1, short_qualified=1)
    pin = {"calibration_pin": qualified, "calibration_expected_sha256": _sha(qualified)}
    scan_docs = _entry_scan(tmp_path, (1, 1, 1, 1, 1))
    gate = _gate(scan_docs, movers_doc=None, **pin)
    assert gate["source_unavailable_reason"] is None
    assert gate["acquisition_evidence"]["entitled_source_present"] is False
    rows = {row["symbol"]: row for row in gate["rows"]}
    assert rows["NVDA"]["mega_trend_unanimous"] is True
    assert rows["NVDA"]["entry_authorized_by_side"] == {"LONG": False, "SHORT": False}
    # Without the movers document nothing states the raw flag either.
    assert rows["NVDA"]["eligible"] is False


def test_an_incomplete_inventory_changes_no_eligibility_and_authorises_nothing(
    tmp_path: Path,
) -> None:
    """Null counts withhold the tier and the entry; the display eligibility is untouched."""
    qualified = _pin(long_qualified=1, short_qualified=1)
    pin = {"calibration_pin": qualified, "calibration_expected_sha256": _sha(qualified)}
    none = {"LONG": False, "SHORT": False}
    stamp = {sm.SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}

    def _rows(nvda_slots: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        leader = _leader("NVDA")
        leader["mtf_bar_slots"] = nvda_slots
        ranking = _build(tmp_path, [leader, _leader("AMD")], snap_meta=None)
        # ZNEW is named by the movers document only: the ranking has no row for it.
        movers = _movers(
            ranking,
            [
                {"symbol": sym, "extreme_mover_eligible": True, **stamp}
                for sym in ("NVDA", "AMD", "ZNEW")
            ],
        )
        movers["full_market_top_movers"] = []
        gate = _gate({"ranking": ranking, "movers": movers}, **pin)
        assert gate["source_unavailable_reason"] is None
        return ranking, {row["symbol"]: row for row in gate["rows"]} | {"counts": gate["counts"]}

    complete_ranking, complete = _rows(_five())
    assert complete["NVDA"]["entry_authorized_by_side"] == {"LONG": True, "SHORT": False}
    for nvda_slots, unaccounted in (
        ({**_five(), "15m": {"interval": "15m", "placeholder": True}}, ["15m"]),
        ({**_five(), "15m": {"interval": "15m"}}, ["15m"]),
        ({**_five(), "1h": {}, "1D": {"interval": "1D"}}, ["1h", "1D"]),
    ):
        ranking, rows = _rows(nvda_slots)
        entry = next(row for row in ranking["top_candidates"] if row["symbol"] == "NVDA")
        # The scanner stamps what it was given: the forwarded bare record is not replaced.
        _assert_incomplete(entry["mtf_bar_inventory"], unaccounted)
        _assert_incomplete(rows["NVDA"]["mtf_inventory"], unaccounted)
        assert rows["NVDA"]["mtf_inventory"] == entry["mtf_bar_inventory"]
        assert rows["NVDA"]["mtf_inventory"]["slots"]["5m"]["vote"] == 1
        assert rows["NVDA"]["entry_authorized_by_side"] == none
        assert rows["NVDA"]["mega_trend_unanimous"] is False
        assert rows["NVDA"]["four_of_five_observed"] is False
        # Everything the display decides is exactly what it is with a complete inventory.
        for sym in ("NVDA", "AMD", "ZNEW"):
            for key in ("eligible", "extreme_mover_eligible", "disarmed", "disarm_reasons"):
                assert rows[sym][key] == complete[sym][key], (sym, key)
            assert rows[sym]["unavailable_reason"] is None
            assert rows[sym]["forced_ineligible"] is False
            assert rows[sym]["eligible"] is True
        assert rows["counts"] == complete["counts"] == {"total": 3, "eligible": 3, "disarmed": 0}
        assert rows["AMD"] == complete["AMD"]
        # The other candidate's ranking entry is the same row with or without the gap.
        for key in ("top_candidates", "disarmed_candidates"):
            assert [row for row in ranking[key] if row["symbol"] != "NVDA"] == [
                row for row in complete_ranking[key] if row["symbol"] != "NVDA"
            ]
    # A symbol the ranking has no row for is eligible on the five conditions and has no
    # accounted inventory: the gate generates none for it.
    assert complete["AMD"]["mtf_inventory"]["inventory_complete"] is True
    assert complete["AMD"]["mtf_inventory"]["substantiated_count"] == 0
    _assert_incomplete(complete["ZNEW"]["mtf_inventory"], list(rc.MTF_TIMEFRAME_SLOTS))
    assert complete["ZNEW"]["entry_authorized_by_side"] == none
    # A producer that supplies some slots leaves the rest to the scanner's own accounting.
    partial_ranking, partial = _rows({"5m": _closed("5m", 1)})
    assert partial["NVDA"]["mtf_inventory"]["inventory_complete"] is True
    assert partial["NVDA"]["mtf_inventory"]["substantiated_count"] == 1
    assert partial["NVDA"]["entry_authorized_by_side"] == none
    entry = next(row for row in partial_ranking["top_candidates"] if row["symbol"] == "NVDA")
    assert partial["NVDA"]["mtf_inventory"] == entry["mtf_bar_inventory"]


def test_the_gate_reads_a_stamped_inventory_without_generating_accounting(tmp_path: Path) -> None:
    """A row's stamped slots count as the scanner's accounting only when they state it."""
    stamp = {sm.SCAN_CODE_DIGEST_FIELD: SCAN_DIGEST}

    def _nvda(mutate: Callable[[dict[str, Any]], Any], leader: dict[str, Any]) -> dict[str, Any]:
        ranking = _build(tmp_path, [leader, _leader("AMD")], snap_meta=None)
        for key in ("top_candidates", "disarmed_candidates"):
            for row in ranking[key]:
                if row["symbol"] == "NVDA":
                    mutate(row)
        movers = _movers(
            ranking,
            [{"symbol": sym, "extreme_mover_eligible": True, **stamp} for sym in ("NVDA", "AMD")],
        )
        movers["full_market_top_movers"] = []
        gate = _gate({"ranking": ranking, "movers": movers})
        assert gate["source_unavailable_reason"] is None
        rows = {row["symbol"]: row for row in gate["rows"]}
        assert rows["AMD"]["mtf_inventory"]["inventory_complete"] is True
        assert rows["NVDA"]["eligible"] is True
        return rows["NVDA"]["mtf_inventory"]

    def _slots(row: dict[str, Any]) -> dict[str, Any]:
        return row["mtf_bar_inventory"]["slots"]

    untouched = _nvda(lambda row: None, _leader("NVDA"))
    assert (untouched["inventory_complete"], untouched["substantiated_count"]) == (True, 0)
    # A stamped record that is bare, a placeholder or not a record is no accounting.
    for bare in ({}, {"interval": "15m"}, {"interval": "15m", "placeholder": True}, None, "CLOSED"):
        _assert_incomplete(
            _nvda(lambda row, bare=bare: _slots(row).update({"15m": bare}), _leader("NVDA")),
            ["15m"],
        )
    _assert_incomplete(_nvda(lambda row: _slots(row).pop("1D"), _leader("NVDA")), ["1D"])
    _assert_incomplete(
        _nvda(lambda row: _slots(row).update({"1D": {"interval": "1D"}}), _leader("NVDA")), ["1D"]
    )
    _assert_incomplete(
        _nvda(lambda row: row.pop("mtf_bar_inventory"), _leader("NVDA")),
        list(rc.MTF_TIMEFRAME_SLOTS),
    )
    _assert_incomplete(
        _nvda(lambda row: row.update(mtf_bar_inventory={"slots": "five"}), _leader("NVDA")),
        list(rc.MTF_TIMEFRAME_SLOTS),
    )
    # A slot the scanner itself listed as unaccounted for stays so, whatever its record says.
    _assert_incomplete(
        _nvda(
            lambda row: row["mtf_bar_inventory"].update(unaccounted_slots=["1h", 7]),
            _leader("NVDA"),
        ),
        ["1h"],
    )
    # A stamped vote is never trusted: a slot stamped as a counted bar without its forwarded
    # record is read as an observation only.
    counted = dict(_decide(_closed("5m", 1), "5m"))
    assert counted["vote"] == 1
    relabelled = _nvda(lambda row: _slots(row).update({"5m": counted}), _leader("NVDA"))
    assert (relabelled["inventory_complete"], relabelled["substantiated_count"]) == (True, 0)
    assert relabelled["slots"]["5m"]["vote"] is None
    assert relabelled["slots"]["5m"]["reason"] == "SOURCE_BAR_FINALITY_NOT_ATTESTED"
    assert relabelled["slots"]["5m"]["source_bar_close_utc"] == CLOSES["5m"]
    # A malformed observed minute reads the same in the gate as in the scanner's stamp.
    off_grid = _leader("NVDA")
    off_grid["early_detection"] = {"bar_close_utc": "2026-12-03T14:59:30+00:00"}
    stamped: dict[str, Any] = {}
    from_gate = _nvda(lambda row: stamped.update(copy.deepcopy(row["mtf_bar_inventory"])), off_grid)
    assert from_gate == stamped
    assert from_gate["slots"]["1m"]["reason"] == "SOURCE_BAR_CLOSE_INVALID"
    assert from_gate["slots"]["1m"]["diagnostic_raw_timestamp"] == "2026-12-03T14:59:30+00:00"
    assert (from_gate["inventory_complete"], from_gate["substantiated_count"]) == (True, 0)


@pytest.mark.parametrize(
    ("feed", "sources", "entitled"),
    [
        ("sip", ["alpaca_sip", "finra_trf_exchange_d"], True),
        ("boats", ["alpaca_boats"], True),
        ("SIP", ["alpaca_sip", "alpaca_opra_options", "ibkr_paper_4002"], True),
        (
            "sip",
            [
                "alpaca_sip",
                "finra_trf_exchange_d",
                "alpaca_opra_options",
                "alpaca_news_fiscal_ai",
                "alpaca_corporate_actions",
            ],
            True,
        ),
        ("overnight", ["alpaca_boats", "finra_trf_exchange_d"], True),
        ("iex", ["alpaca_iex"], True),
        ("delayed_sip", ["alpaca_delayed_sip"], True),
        ("sip", [], False),
        ("sip", None, False),
        ("", ["alpaca_sip"], False),
        (None, ["alpaca_sip"], False),
        ("tradingview", ["alpaca_sip"], False),
        ("sip", ["alpaca_sip", "tradingview_watchlist"], False),
        ("sip", ["tv_watchlist"], False),
        ("sip", ["alpaca_sip", ""], False),
        ("sip", ["yahoo_chart"], False),
        ("sip", "alpaca_sip", False),
        # P1 #4: supplemental-only, unknown broker-prefixed, and feed-mismatched sources fail.
        ("sip", ["alpaca_opra_options"], False),
        ("sip", ["alpaca_news_fiscal_ai"], False),
        ("sip", ["alpaca_corporate_actions"], False),
        ("sip", ["finra_trf_exchange_d"], False),
        ("sip", ["ibkr_paper_4002"], False),
        ("sip", ["alpaca_yahoo_chart"], False),
        ("sip", ["alpaca_sip", "alpaca_yahoo_chart"], False),
        ("sip", ["alpaca_boats"], False),
        ("boats", ["alpaca_sip"], False),
    ],
)
def test_acquisition_evidence_names_the_feed_and_whether_it_is_entitled(
    scan: dict[str, Any], feed: Any, sources: Any, entitled: bool
) -> None:
    movers = copy.deepcopy(scan["movers"])
    movers.update(market_data_feed=feed, feed_sources=sources)
    gate = _gate(scan, movers_doc=movers)
    acquisition = gate["acquisition_evidence"]
    assert acquisition["entitled_source_present"] is entitled
    assert (acquisition["market_data_feed"], acquisition["feed_sources"]) == (feed, sources)
    # Reported, and deciding nothing here.
    assert gate["source_unavailable_reason"] is None
    without_movers = _gate(scan, movers_doc=None)
    assert without_movers["acquisition_evidence"]["entitled_source_present"] is False
    assert without_movers["source_unavailable_reason"] is None
    assert without_movers["counts"]["eligible"] == 0


@pytest.mark.parametrize(
    ("feed", "sources", "entitled", "authorized_long"),
    [
        ("sip", ["alpaca_sip", "finra_trf_exchange_d", "alpaca_opra_options"], True, True),
        ("boats", ["alpaca_boats", "finra_trf_exchange_d"], True, True),
        ("sip", ["alpaca_opra_options"], False, False),
        ("sip", ["alpaca_news_fiscal_ai"], False, False),
        ("sip", ["alpaca_yahoo_chart"], False, False),
        ("sip", ["alpaca_sip", "alpaca_yahoo_chart"], False, False),
        ("sip", ["alpaca_boats"], False, False),
        ("sip", [], False, False),
        ("sip", ["alpaca_sip", "tradingview_watchlist"], False, False),
    ],
)
def test_equity_bar_source_compatibility_gates_entry_without_changing_eligibility(
    tmp_path: Path, feed: str, sources: list[str], entitled: bool, authorized_long: bool
) -> None:
    """P1 #4: supplemental or unknown broker-prefixed sources never authorize equity entries."""
    pin = _pin(long_qualified=1)
    pk = {
        "calibration_raw_bytes": _canonical(pin),
        "calibration_expected_sha256": _sha(pin),
        "calibration_expected_cohort_ids_by_side": _cohort_ids(pin),
    }
    entry_scan = _entry_scan(tmp_path, (1, 1, 1, 1, 1))
    entry_scan["movers"].update(market_data_feed=feed, feed_sources=sources)
    gate = _gate(entry_scan, **pk)
    assert gate["source_unavailable_reason"] is None
    assert gate["ranking_status"] == "CURRENT"
    assert gate["acquisition_evidence"]["entitled_source_present"] is entitled
    assert gate["acquisition_evidence"]["feed_sources"] == sources
    nvda = next(row for row in gate["rows"] if row["symbol"] == "NVDA")
    assert nvda["eligible"] is True
    assert nvda["entry_authorized_by_side"] == {"LONG": authorized_long, "SHORT": False}


# --------------------------------------------------------------------------------------
# Scanner wiring
# --------------------------------------------------------------------------------------


def _later_reader(observer_id: str) -> dict[str, Any]:
    """This host's clock a quarter second later.

    One capture reads the wall clock and then the boot clock. A scheduling gap between those
    two reads widens the proven bound by its length, so a reader that follows within
    microseconds can be left unproven; real readers follow seconds later.
    """
    time.sleep(0.25)
    return rc.capture_observer_clock_evidence(observer_id=observer_id)


def test_the_ranking_document_carries_the_contract_fields_and_stays_json(
    scan: dict[str, Any], tmp_path: Path
) -> None:
    ranking = scan["ranking"]
    assert ranking["schema_version"] == "tier0.grand-market-ranking.v1"
    assert ranking["ranking_contract_version"] == "tier0.ranking-contract.v1"
    assert ranking["generated_at_utc"] == GENERATED_AT
    assert ranking["scan_clock_evidence"] == _scan_evidence()
    gate = ranking["calibration_gate"]
    assert (gate["status"], gate["reason"], gate["evidence_matches_pin"]) == (
        "UNAVAILABLE",
        "CALIBRATION_EVIDENCE_NOT_SUPPLIED",
        None,
    )
    assert gate["abstain_by_side"] == {"LONG": True, "SHORT": True}
    entries = [*ranking["top_candidates"], *ranking["disarmed_candidates"]]
    assert {row["symbol"] for row in entries} == {*RANKED, *DISARMED}
    for row in entries:
        inventory = row["mtf_bar_inventory"]
        assert set(inventory) == INVENTORY_KEYS
        assert inventory["inventory_complete"] is True
        assert inventory["substantiated_count"] == 0
        assert "mtf_bar_slots" not in row
        # What the scanner already published is untouched by the new key.
        assert "mtf_mega_trend" in row and "list_memberships" in row and "disarm_reasons" in row
    nvda = next(row for row in ranking["top_candidates"] if row["symbol"] == "NVDA")
    minute = nvda["mtf_bar_inventory"]["slots"]["1m"]
    assert (minute["reason"], minute["vote"], minute["bar_close_utc"]) == (
        "SOURCE_BAR_FINALITY_NOT_ATTESTED",
        None,
        None,
    )
    assert (minute["source_bar_close_utc"], minute["source_vote"]) == (CLOSES["1m"], 1)
    # The scanner's own score-derived tier still says unanimous; the inventory does not.
    assert nvda["mtf_mega_trend"]["mega_trend_tier"] == "UNANIMOUS_5_OF_5_MEGA_TREND"
    assert nvda["mtf_bar_inventory"]["mega_trend_unanimous"] is False

    out_file = tmp_path / "manifests" / scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME
    written = _build(tmp_path, [_leader(sym) for sym in RANKED], output_path=out_file)
    assert json.loads(out_file.read_text(encoding="utf-8")) == written
    assert json.loads(json.dumps(ranking)) == ranking


def test_a_supplied_instant_gets_deterministic_evidence_and_an_own_instant_gets_real_readings(
    tmp_path: Path,
) -> None:
    candidates = [_leader(sym) for sym in RANKED]
    first = _build(tmp_path, candidates, scan_clock_evidence=None)
    second = _build(tmp_path, candidates, scan_clock_evidence=None)
    assert first == second
    evidence = first["scan_clock_evidence"]
    assert (evidence["generated_at_utc"], evidence["scan_code_digest"]) == (
        GENERATED_AT,
        SCAN_DIGEST,
    )
    assert evidence["host_clock_read"] is False and evidence["timebase_id"] is None
    assert evidence == rc.capture_scan_clock_evidence(
        generated_at_utc=GENERATED_AT, scan_code_digest=SCAN_DIGEST, read_host_clock=False
    )
    reader = rc.capture_observer_clock_evidence(observer_id="reader")
    supplied = rc.evaluate_shared_ranking_gate(
        ranking_doc=first, expected_code_digest=SCAN_DIGEST, observed_clock=reader
    )
    assert supplied["source_unavailable_reason"] == UNVERIFIED

    # The builder reads the instant itself: the document, the evidence and the bars' as-of
    # share one timestamp, and the evidence carries this host's readings.
    own = _build(tmp_path, candidates, generated_at_utc=None, scan_clock_evidence=None)
    own_evidence = own["scan_clock_evidence"]
    assert own_evidence["generated_at_utc"] == own["generated_at_utc"]
    assert own_evidence["host_clock_read"] is True
    assert datetime.fromisoformat(own["generated_at_utc"]).utcoffset() == timedelta(0)
    assert own_evidence["wall_utc"] >= own["generated_at_utc"][:19]
    if own_evidence["timebase_id"] is None:
        pytest.skip("this host exposes no boot identity or CLOCK_BOOTTIME")
    gate = rc.evaluate_shared_ranking_gate(
        ranking_doc=own,
        expected_code_digest=SCAN_DIGEST,
        observed_clock=_later_reader("reader"),
    )
    assert gate["source_unavailable_reason"] is None
    fresh = gate["freshness_result"]
    assert (fresh["verdict"], fresh["same_timebase"]) == ("AVAILABLE", True)
    assert 0 <= fresh["lower_bound_us"] <= fresh["upper_bound_us"] < fresh["ceiling_us"]
    assert fresh["observed_age_us"] >= 250_000
    # Evidence handed in is stamped as given, on a copy.
    handed = _scan_evidence()
    assert _build(tmp_path, candidates, scan_clock_evidence=handed)["scan_clock_evidence"] == handed


def test_a_500_symbol_ranking_still_loads_the_feedback_policy_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_dir = tmp_path / "manifests"
    manifest_dir.mkdir()
    cf.atomic_write_json(
        manifest_dir / cf.COMPOUNDING_FEEDBACK_MANIFEST_FILENAME,
        {"schema_version": cf.COMPOUNDING_FEEDBACK_SCHEMA, "symbol_rules": {}},
    )
    loads = {"status": 0}
    real_status = cf._load_compounding_feedback_policy_status

    def _status(directory: Path | None) -> Any:
        loads["status"] += directory is not None
        return real_status(directory)

    monkeypatch.setattr(cf, "_load_compounding_feedback_policy_status", _status)
    candidates = [_leader(f"SY{idx:03d}") for idx in range(500)]
    ranking = _build(tmp_path, candidates, snap_meta=None, manifest_dir=manifest_dir, top_n=25)
    assert ranking["summary"]["total_candidates"] == 500
    assert loads["status"] == 1
    assert all("mtf_bar_inventory" in row for row in ranking["top_candidates"])


def _offline_scanner(tmp_path: Path, now_utc: datetime) -> scanner.ExtremeMoverScanner:
    """``ExtremeMoverScanner`` over generated bars and snapshots: no broker, no network."""
    from zoneinfo import ZoneInfo

    midnight = datetime.combine(
        scanner._session_day(now_utc), datetime.min.time(), ZoneInfo("America/New_York")
    )
    prior = scanner.previous_xnys_trading_day(midnight.date())
    # Twenty bars: enough for the scan to produce entries.
    count = 20
    bars_start = now_utc.replace(second=0, microsecond=0) - timedelta(minutes=count)
    bars = [
        SimpleNamespace(
            timestamp=bars_start + timedelta(minutes=i),
            open=115.0 + i * 0.08,
            high=115.2 + i * 0.08,
            low=114.9 + i * 0.08,
            close=115.1 + i * 0.08,
            volume=20_000.0 * (4.0 if i == count - 1 else 1.0),
        )
        for i in range(count)
    ]

    def _snap(px: float, prev: float, volume: float) -> SimpleNamespace:
        return SimpleNamespace(
            latest_trade=SimpleNamespace(timestamp=now_utc, price=px),
            latest_quote=SimpleNamespace(
                timestamp=now_utc, bid_price=px - 0.02, ask_price=px + 0.02
            ),
            daily_bar=SimpleNamespace(
                timestamp=midnight,
                open=prev,
                high=px + 0.2,
                low=px - 0.2,
                close=px,
                volume=volume,
                vwap=px,
            ),
            previous_daily_bar=SimpleNamespace(
                close=prev,
                volume=volume * 0.4,
                timestamp=datetime.combine(prior, midnight.timetz()),
            ),
        )

    snaps = {
        "SPY": _snap(580.0, 579.0, 12_000_000.0),
        "QQQ": _snap(500.0, 499.0, 10_000_000.0),
        "SOXX": _snap(230.0, 229.0, 2_000_000.0),
        "RSP": _snap(175.0, 174.8, 1_500_000.0),
        "CBRS": _snap(117.0, 112.0, 4_000_000.0),
    }

    class _Screener:
        def get_market_movers(self, _req: Any) -> SimpleNamespace:
            gainer = SimpleNamespace(symbol="CBRS", price=117.0, percent_change=4.46)
            return SimpleNamespace(gainers=[gainer], losers=[])

        def get_most_actives(self, _req: Any) -> SimpleNamespace:
            active = SimpleNamespace(symbol="CBRS", volume=4_000_000.0, trade_count=5000)
            return SimpleNamespace(most_actives=[active])

    class _Data:
        def get_stock_snapshot(self, req: Any) -> dict[str, Any]:
            return {s: snaps[s] for s in req.symbol_or_symbols if s in snaps}

        def get_stock_bars(self, req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={s: bars for s in req.symbol_or_symbols if s in snaps})

        def get_stock_trades(self, _req: Any) -> SimpleNamespace:
            return SimpleNamespace(data={})

    class _Trading:
        def _asset(self, symbol: str) -> SimpleNamespace:
            return SimpleNamespace(
                symbol=symbol,
                status="active",
                tradable=True,
                asset_class="us_equity",
                exchange=SimpleNamespace(value="NASDAQ"),
                shortable=True,
                easy_to_borrow=True,
            )

        def get_all_assets(self, _req: Any) -> list[SimpleNamespace]:
            return [self._asset(s) for s in snaps]

        def get_asset(self, symbol: str) -> SimpleNamespace:
            return self._asset(str(symbol).upper())

    return scanner.ExtremeMoverScanner(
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


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scanner, "_load_persymbol_mtf_playback_lookup", lambda _d=None, **_kw: {})
    monkeypatch.setattr(scanner, "load_historical_edge_bridge", lambda **_kw: ({}, {}))


@pytest.mark.usefixtures("offline")
def test_a_scan_at_an_injected_instant_stamps_evidence_that_proves_no_age(tmp_path: Path) -> None:
    now_utc = datetime(2026, 12, 1, 14, 35, tzinfo=UTC)
    out_file = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    sc = _offline_scanner(tmp_path, now_utc)
    doc = sc.scan(top_k=10, output_path=out_file, now_utc=now_utc)
    again = sc.scan(top_k=10, output_path=out_file, now_utc=now_utc)
    movers = json.loads(out_file.read_text(encoding="utf-8"))
    ranking = json.loads(
        (out_file.parent / scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME).read_text("utf-8")
    )
    assert movers["schema_version"] == "tier0.whole-market-movers.v2"
    assert movers["grand_market_ranking"] == ranking
    evidence = movers["scan_clock_evidence"]
    assert evidence == ranking["scan_clock_evidence"] == doc["scan_clock_evidence"]
    assert (evidence["generated_at_utc"], evidence["scan_code_digest"]) == (
        now_utc.isoformat(),
        movers[sm.SCAN_CODE_DIGEST_FIELD],
    )
    assert evidence["host_clock_read"] is False and evidence["timebase_id"] is None
    # Two scans of one injected instant are one document, as before.
    assert again["scan_clock_evidence"] == evidence
    assert again["grand_market_ranking"] == doc["grand_market_ranking"]
    assert ranking["ranking_contract_version"] == rc.RANKING_CONTRACT_VERSION
    assert ranking["calibration_gate"]["reason"] == "CALIBRATION_EVIDENCE_NOT_SUPPLIED"
    for row in (*ranking["top_candidates"], *ranking["disarmed_candidates"]):
        inv = row["mtf_bar_inventory"]
        assert inv["inventory_complete"] is True
        # Closed historical REST 1m bars are attested (1m/5m/15m/1D at 14:35 UTC; 1h unclosed).
        assert inv["substantiated_count"] == 4
        assert inv["slots"]["1m"]["finality_attested"] is True
        assert inv["slots"]["1m"]["bar_state"] == rc.BAR_STATE_CLOSED
        assert (
            row["mtf_bar_slots"]["1m"]["producer_finality"]["finality_source"]
            == scanner.HISTORICAL_CLOSED_1M_FINALITY_SOURCE
        )
    gate = rc.evaluate_shared_ranking_gate(
        ranking_doc=movers["grand_market_ranking"],
        movers_doc=movers,
        standalone_ranking_doc=ranking,
        expected_code_digest=movers[sm.SCAN_CODE_DIGEST_FIELD],
        observed_clock=rc.capture_observer_clock_evidence(observer_id="reader"),
    )
    assert gate["scan_pair_result"]["matches"] is True
    assert gate["source_unavailable_reason"] == UNVERIFIED
    assert gate["counts"]["eligible"] == 0
    assert gate["acquisition_evidence"]["entitled_source_present"] is True


@pytest.mark.usefixtures("offline")
def test_a_scan_that_reads_its_own_clock_passes_the_shared_gate(tmp_path: Path) -> None:
    if not Path("/proc/sys/kernel/random/boot_id").is_file() or not hasattr(time, "CLOCK_BOOTTIME"):
        pytest.skip("this host exposes no boot identity or CLOCK_BOOTTIME")
    out_file = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    before = datetime.now(UTC)
    sc = _offline_scanner(tmp_path, before)
    doc = sc.scan(top_k=10, output_path=out_file)
    movers = json.loads(out_file.read_text(encoding="utf-8"))
    ranking = json.loads(
        (out_file.parent / scanner.DEFAULT_GRAND_MARKET_RANKING_FILENAME).read_text("utf-8")
    )
    evidence = movers["scan_clock_evidence"]
    assert evidence == ranking["scan_clock_evidence"] == doc["scan_clock_evidence"]
    assert evidence["host_clock_read"] is True
    assert evidence["generated_at_utc"] == movers["generated_at_utc"] == ranking["generated_at_utc"]
    assert (
        evidence["scan_code_digest"]
        == movers[sm.SCAN_CODE_DIGEST_FIELD]
        == sm.resolve_running_code_digest()
    )
    assert evidence["timebase_id"] == f"linux-boottime:{evidence['boot_id']}"
    generated = datetime.fromisoformat(movers["generated_at_utc"])
    assert before <= generated <= datetime.now(UTC)
    assert generated <= datetime.fromisoformat(evidence["wall_utc"])

    reader = _later_reader("reader")
    # The publisher's digest is computed from the running code, which is what the scan ran.
    gate = rc.evaluate_shared_ranking_gate(
        ranking_doc=movers["grand_market_ranking"],
        movers_doc=movers,
        standalone_ranking_doc=ranking,
        observed_clock=reader,
    )
    assert gate["source_unavailable_reason"] is None
    assert gate["ranking_status"] == "CURRENT"
    assert gate["publisher_code_digest"] == evidence["scan_code_digest"]
    assert gate["scan_pair_result"]["standalone_matches_embedded"] is True
    fresh = gate["freshness_result"]
    assert (fresh["verdict"], fresh["same_timebase"], fresh["offset_mode"]) == (
        "AVAILABLE",
        True,
        "same_timebase",
    )
    assert fresh["produced_timebase_id"] == fresh["observed_timebase_id"] == evidence["timebase_id"]
    assert (
        0
        <= fresh["lower_bound_us"]
        <= fresh["observed_age_us"]
        <= fresh["upper_bound_us"]
        < fresh["ceiling_us"]
    )
    symbols = {row["symbol"] for row in gate["rows"]}
    assert "CBRS" in symbols
    ranked_symbols = {
        row["symbol"] for row in (*ranking["top_candidates"], *ranking["disarmed_candidates"])
    }
    assert "CBRS" in ranked_symbols
    for row in gate["rows"]:
        assert row["unavailable_reason"] is None
        ranked_row = row["symbol"] in ranked_symbols
        assert row["mtf_inventory"]["inventory_complete"] is ranked_row
        if ranked_row:
            # 20 attested closed 1m bars substantiate 1m/5m/(15m)/1D depending on host minute,
            # never 5/5 (1h requires 60 closed 1m bars), and entry stays unauthorized without pin.
            assert 1 <= row["mtf_inventory"]["substantiated_count"] <= 4
            assert row["mtf_inventory"]["slots"]["1m"]["finality_attested"] is True
        else:
            assert row["mtf_inventory"]["substantiated_count"] is None
        assert row["entry_authorized_by_side"] == {"LONG": False, "SHORT": False}
    # The same real pair read through the two stages: publication now, a read right after.
    two_stage = rc.evaluate_two_stage_freshness(
        source_clock=evidence,
        publication_clock=reader,
        reader_clock=_later_reader("tv-reader"),
    )
    assert two_stage["both_available"] is True
    assert two_stage["content_age_lower_us"] >= 250_000


# --------------------------------------------------------------------------------------
# Ranking speedups: the left matrix profile without stumpy
# --------------------------------------------------------------------------------------


def _returns(closes: Any) -> np.ndarray:
    arr = np.asarray(closes, dtype=float)
    return np.diff(np.log(np.maximum(arr, 1e-6)), prepend=np.log(max(arr[0], 1e-6)))


def _series(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "random":
        return _returns(np.round(50.0 * np.exp(np.cumsum(rng.normal(0, 0.002, n))), 2))
    if kind == "spike":
        steps = rng.normal(0, 0.001, n)
        steps[-2] += 0.03 * rng.choice([-1, 1])
        return _returns(np.round(30.0 * np.exp(np.cumsum(steps)), 2))
    if kind == "flat":
        px = np.full(n, 25.0)
        px[int(rng.integers(1, n)) :] += 0.01 * int(rng.integers(1, 4))
        return _returns(px)
    if kind == "ticky":
        ticks = rng.choice([-0.01, 0.0, 0.0, 0.0, 0.01], size=n)
        return _returns(np.round(4.0 + np.cumsum(ticks), 2).clip(0.5))
    if kind == "monotonic":
        return _returns(np.round(10.0 + 0.01 * np.arange(n) * int(rng.integers(1, 5)), 2))
    raise ValueError(kind)


def _discord_window(n: int) -> tuple[int, int]:
    warmup_n = min(max(12, n // 2), n - 4)
    return warmup_n, max(4, min(8, warmup_n // 3))


def _flag_from_profile(left_p: np.ndarray, n: int) -> tuple[bool, float, list[float]]:
    """The scanner's discord flag from a whole-series left profile: (flag, threshold, margins)."""
    warmup_n, win_m = _discord_window(n)
    warm = left_p[: warmup_n - win_m + 1]
    finite = warm[np.isfinite(warm)]
    threshold = float(np.quantile(finite, 0.75)) if finite.size else float("inf")
    margins = [float(left_p[idx - win_m + 1]) - threshold for idx in range(max(warmup_n, n - 3), n)]
    return any(math.isfinite(m) and m > 0.0 for m in margins), threshold, margins


@pytest.fixture(scope="module")
def stumpy_oracle() -> Callable[[np.ndarray, int, int], np.ndarray]:
    """``stumpy.stumpi(..., egress=False)`` 1.14.1 as the scanner used it (compiles once, ~30 s)."""
    stumpy = pytest.importorskip("stumpy")

    def _left_profile(series: np.ndarray, window: int, warmup_n: int) -> np.ndarray:
        stream = stumpy.stumpi(series[:warmup_n], m=window, egress=False)
        for value in series[warmup_n:]:
            stream.update(float(value))
        return np.asarray(stream.left_P_, dtype=float)

    return _left_profile


def test_left_profile_matches_the_stumpy_oracle_on_market_like_series(
    stumpy_oracle: Callable[[np.ndarray, int, int], np.ndarray],
) -> None:
    # stumpy's own values carry float cancellation noise that grows as windows flatten:
    # measured here at most 8e-15 on random and spiked returns, 7e-8 on tick-quantised
    # prices and 2e-5 on an exactly linear price ramp. Each shape is held to a tolerance far
    # above its measured noise, and flags are compared where the oracle's own margin to its
    # threshold is above that noise.
    value_atol = {"random": 1e-9, "spike": 1e-9, "flat": 1e-4, "ticky": 1e-4, "monotonic": 1e-2}
    margin_floor = {"random": 1e-5, "spike": 1e-5, "flat": 1e-5, "ticky": 1e-5, "monotonic": 1e-2}
    rng = np.random.default_rng(20261204)
    compared = 0
    decided = dict.fromkeys(value_atol, 0)
    for kind in value_atol:
        for n in (24, 25, 31, 40, 64, 97, 180, 239):
            series = _series(kind, n, rng)
            if float(np.std(series)) <= 1e-12:
                continue
            warmup_n, win_m = _discord_window(n)
            oracle = stumpy_oracle(series, win_m, warmup_n)
            ours = disc._znorm_left_matrix_profile(series, win_m)
            assert ours.shape == oracle.shape == (n - win_m + 1,)
            np.testing.assert_array_equal(np.isfinite(ours), np.isfinite(oracle))
            both = np.isfinite(ours)
            np.testing.assert_allclose(ours[both], oracle[both], rtol=0.0, atol=value_atol[kind])
            compared += 1
            flag, _, _ = _flag_from_profile(ours, n)
            oracle_flag, _, margins = _flag_from_profile(oracle, n)
            if all(abs(m) > margin_floor[kind] for m in margins if math.isfinite(m)):
                assert flag is oracle_flag, (kind, n, margins)
                decided[kind] += 1
            # The shipped flag, which hands a near tie or a near-constant window back to
            # stumpy, equals stumpy's on every series of this battery.
            assert disc._left_profile_discord_flag(series, warmup_n, win_m) is oracle_flag, (
                kind,
                n,
            )
    assert compared == 40
    # Every random and spiked series is decided, with a margin of about half a unit.
    assert decided["random"] == decided["spike"] == 8
    assert decided["ticky"] >= 4


def test_left_profile_conventions_match_the_oracle(
    stumpy_oracle: Callable[[np.ndarray, int, int], np.ndarray],
) -> None:
    rng = np.random.default_rng(7)
    window = 8
    excl = math.ceil(window / 4)
    noise = rng.normal(0, 1.0, 60)

    # Exclusion zone: no left neighbour up to i == excl, exactly j == 0 at i == excl + 1.
    ours = disc._znorm_left_matrix_profile(noise, window)
    oracle = stumpy_oracle(noise, window, 30)
    assert np.all(np.isinf(ours[: excl + 1])) and np.all(np.isinf(oracle[: excl + 1]))
    assert np.all(np.isfinite(ours[excl + 1 :]))
    subs = np.lib.stride_tricks.sliding_window_view(noise, window)
    znorm = (subs - subs.mean(axis=1, keepdims=True)) / subs.std(axis=1, keepdims=True)
    only_first = float(np.linalg.norm(znorm[excl + 1] - znorm[0]))
    assert ours[excl + 1] == pytest.approx(only_first, abs=1e-12)
    assert oracle[excl + 1] == pytest.approx(only_first, abs=1e-9)
    np.testing.assert_allclose(ours[excl + 1 :], oracle[excl + 1 :], rtol=0.0, atol=1e-9)
    # The warm-up split does not matter: the left profile is causal.
    for warm in (20, 30, 45):
        np.testing.assert_allclose(
            stumpy_oracle(noise, window, warm)[excl + 1 :], ours[excl + 1 :], rtol=0.0, atol=1e-9
        )

    # Exactly constant windows: 0 from each other, sqrt(m) from any other window.
    stepped = np.concatenate([np.zeros(20), rng.normal(0, 1.0, 20), np.zeros(20)])
    ours = disc._znorm_left_matrix_profile(stepped, window)
    oracle = stumpy_oracle(stepped, window, 30)
    np.testing.assert_allclose(ours[excl + 1 :], oracle[excl + 1 :], rtol=0.0, atol=1e-9)
    assert ours[excl + 1] == 0.0 and ours[12] == 0.0
    assert ours[45] == 0.0  # a constant window again, long after the first ones
    assert np.isclose(ours[13 + 3], math.sqrt(window)) or ours[13 + 3] < math.sqrt(window)
    first_varying = disc._znorm_left_matrix_profile(
        np.concatenate([np.zeros(20), [1.0, 2.0]]), window
    )
    assert first_varying[-1] == pytest.approx(math.sqrt(window))

    # Near-constant windows that are not exactly constant: the 1e-14 denominator floor puts
    # them at about sqrt(2 m) from each other, as in stumpy; never 0 and never sqrt(m).
    near_constant = _returns(20.0 * np.exp(0.001 * np.arange(60)))
    ours = disc._znorm_left_matrix_profile(near_constant, window)
    oracle = stumpy_oracle(near_constant, window, 30)
    # From the first streamed window on; the warm-up windows come from stumpy's batch pass.
    tail = slice(30, None)
    spread = np.ptp(np.lib.stride_tricks.sliding_window_view(near_constant, window)[tail], axis=1)
    assert 0.0 < float(spread.max()) < 1e-12
    assert np.allclose(ours[tail], math.sqrt(2 * window), atol=5e-2)
    assert np.allclose(oracle[tail], math.sqrt(2 * window), atol=5e-2)

    # A window with NaN or Inf is at infinite distance from everything, on both sides.
    for bad in (np.nan, np.inf, -np.inf):
        holed = noise.copy()
        holed[25] = bad
        ours = disc._znorm_left_matrix_profile(holed, window)
        oracle = stumpy_oracle(holed, window, 40)
        np.testing.assert_array_equal(np.isfinite(ours), np.isfinite(oracle))
        assert np.all(np.isinf(ours[25 - window + 1 : 26]))
        both = np.isfinite(ours)
        np.testing.assert_allclose(ours[both], oracle[both], rtol=0.0, atol=1e-9)


def test_the_discord_flag_keeps_the_strict_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    def _flag(closes: np.ndarray) -> tuple[bool, float, list[float]]:
        series = _returns(closes)
        left_p = disc._znorm_left_matrix_profile(series, _discord_window(series.size)[1])
        return _flag_from_profile(left_p, series.size)

    # A perfectly periodic price path: every window has an identical earlier one, every
    # distance is exactly 0, the threshold is 0 and equal is not above.
    periodic = np.tile([10.0, 10.1, 10.0, 9.9], 16)
    flag, threshold, margins = _flag(periodic)
    assert (flag, threshold) == (False, 0.0)
    assert margins == [0.0, 0.0, 0.0]
    # One late shock that no earlier window resembles is strictly above.
    shocked = periodic.copy()
    shocked[-2] *= 1.08
    flag, threshold, margins = _flag(shocked)
    assert flag is True and threshold == 0.0 and max(margins) > 0.5
    # Through the scanner's entry point neither path is decided by the fast flag: both have a
    # tail window that ties with the threshold, so both are handed to stumpy and its answer
    # is returned as it is.
    handed: list[int] = []
    for closes in (periodic, shocked):
        for answer in (True, False):

            def _stumpy(
                rets: np.ndarray, _warmup_n: int, _win_m: int, answer: bool = answer
            ) -> bool:
                handed.append(int(rets.size))
                return answer

            monkeypatch.setattr(disc, "_stumpy_streaming_discord_flag", _stumpy)
            frame = pl.DataFrame(
                {"c": closes, "o": closes, "h": closes, "l": closes, "v": np.full(64, 1e4)}
            ).with_columns(
                pl.int_range(pl.len(), dtype=pl.Int64).alias("t_close_ns") * 60_000_000_000
            )
            indicators = disc._compute_upstream_reversal_indicators(frame, natr_fallback=0.01)
            assert indicators["stumpy_anomaly"] is answer
    assert handed == [64, 64, 64, 64]
    # Exactly at the threshold is not above it: only a strict excess flags.
    profile = np.array(
        [np.inf, np.inf, np.inf, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] + [1.0] * 12
    )
    assert _flag_from_profile(profile, 27)[0] is False
    above = profile.copy()
    above[-1] = np.nextafter(1.0, 2.0)
    assert _flag_from_profile(above, 27)[0] is True


# A price that rises exactly three cents a minute for 28 minutes: series id 1968 of the
# 2,400-series battery, one of the 102 whose pure-SciPy flag at commit 25f8c0af differed from
# stumpy's (SHA-256 of its float64 returns on the recording host: 728b53e1789cb106...).
FIXTURE_CLOSES = np.round(10.0 + 0.03 * np.arange(28), 2)


def _tail_and_threshold(series: np.ndarray) -> tuple[list[float], float, int, int]:
    """The fast path's tail distances and warm-up threshold: (tail, threshold, warm-up, window)."""
    n = int(series.size)
    warmup_n, win_m = _discord_window(n)
    left_p = disc._znorm_left_matrix_profile(series, win_m)
    warm = left_p[: warmup_n - win_m + 1]
    finite = warm[np.isfinite(warm)]
    threshold = float(np.quantile(finite, 0.75)) if finite.size else float("inf")
    tail = [float(left_p[idx - win_m + 1]) for idx in range(max(warmup_n, n - 3), n)]
    return tail, threshold, warmup_n, win_m


@pytest.fixture
def no_stumpy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if a test that feeds ordinary market bars is handed to stumpy."""

    def _refuse(*_args: Any, **_kwargs: Any) -> bool:
        raise AssertionError("an ordinary market series was handed to stumpy")

    monkeypatch.setattr(disc, "_stumpy_streaming_discord_flag", _refuse)


def test_the_guard_marks_near_ties_and_near_constant_windows() -> None:
    assert (disc._LEFT_MP_NEAR_TIE_ATOL, disc._LEFT_MP_NEAR_CONSTANT_SD) == (1e-3, 1e-7)
    unproved = disc._left_mp_equivalence_unproved
    window = 8
    root = math.sqrt(window)
    ordinary = np.random.default_rng(5).normal(0, 0.002, 60)
    # Clear margins on ordinary returns are decided on the fast path.
    assert unproved(ordinary, window, [2.0, 2.5, 3.0], 1.0) is False
    assert unproved(ordinary, window, [0.2, 0.5, 3.0], 1.0) is False
    # A tail distance within 1e-3 of the threshold, on either side of it, is not.
    for near in (1.0, 1.0 + 9e-4, 1.0 - 9e-4, 1.0 + 1e-9):
        assert unproved(ordinary, window, [2.0, near, 3.0], 1.0) is True, near
    for clear in (1.0 + 2e-3, 1.0 - 2e-3):
        assert unproved(ordinary, window, [2.0, clear, 3.0], 1.0) is False, clear
    # Identical non-constant shapes tie at zero: stumpy's value there is float noise.
    assert unproved(ordinary, window, [0.0, 0.0, 0.0], 0.0) is True
    # No finite neighbour, or no finite threshold, is no tie.
    assert unproved(ordinary, window, [math.inf, math.inf, math.inf], 1.0) is False
    assert unproved(ordinary, window, [2.0, 2.5, 3.0], math.inf) is False

    # A tail window that is exactly constant and at distance 0 needs no hand-back: stumpy
    # sets that distance to 0 by rule, and 0 is never above a threshold of distances.
    quiet = ordinary.copy()
    quiet[-12:] = 0.0
    assert unproved(quiet, window, [0.0, 0.0, 0.0], 0.0) is False
    assert unproved(quiet, window, [0.0, 0.0, 0.0], 5e-4) is False
    # The same constant tail at sqrt(m), and a non-constant tail window at 0, are handed back.
    assert unproved(quiet, window, [root, root, root], root) is True
    partly = ordinary.copy()
    partly[-9:] = 0.0  # the last two windows are constant, the one before them is not
    assert unproved(partly, window, [0.0, 0.0, 0.0], 0.0) is True
    assert unproved(partly, window, [2.0, 0.0, 0.0], 0.0) is False

    # A window that is not exactly constant yet flatter than 1e-7, anywhere in the series.
    drifting = ordinary.copy()
    drifting[10:18] = 1e-3 + 1e-9 * np.arange(8)
    assert unproved(drifting, window, [2.0, 2.5, 3.0], 1.0) is True
    # An exactly constant window is not near-constant.
    stalled = ordinary.copy()
    stalled[10:18] = 1e-3
    assert unproved(stalled, window, [2.0, 2.5, 3.0], 1.0) is False


def test_an_ordinary_series_never_reaches_stumpy_and_a_marked_one_takes_its_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int, int]] = []
    answers: list[bool] = []

    def _stumpy(rets: np.ndarray, warmup_n: int, win_m: int) -> bool:
        calls.append((int(rets.size), warmup_n, win_m))
        return answers.pop(0)

    monkeypatch.setattr(disc, "_stumpy_streaming_discord_flag", _stumpy)
    rng = np.random.default_rng(20261204)
    for kind in ("random", "spike"):
        for n in (40, 97, 180, 239):
            series = _series(kind, n, rng)
            tail, threshold, warmup_n, win_m = _tail_and_threshold(series)
            assert disc._left_mp_equivalence_unproved(series, win_m, tail, threshold) is False
            assert min(abs(v - threshold) for v in tail) > 1e-2, (kind, n)
            flag = disc._left_profile_discord_flag(series, warmup_n, win_m)
            assert flag is any(v > threshold for v in tail)
    assert calls == []
    # A marked series is classified by stumpy, whatever stumpy says.
    rets = _returns(FIXTURE_CLOSES)
    answers.extend([True, False])
    assert disc._left_profile_discord_flag(rets, 14, 4) is True
    assert disc._left_profile_discord_flag(rets, 14, 4) is False
    assert calls == [(28, 14, 4), (28, 14, 4)]


def test_a_preserved_near_tie_series_takes_the_flag_of_stumpy(
    stumpy_oracle: Callable[[np.ndarray, int, int], np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The preserved fixture: the shipped flag on it is stumpy's, not the fast path's.

    Battery series id 1968, as recorded on the host that ran the battery (AMD Zen 3, stumpy
    1.14.1, numba 0.68.1): the pure-SciPy flag of commit 25f8c0af is False (every tail value
    3.1e-6 to 3.4e-6 under the threshold), the ``stumpy.stumpi(..., egress=False)`` flag is
    True (tail margins -1.47e-6, +5.97e-7, +5.37e-7). stumpy's side is float cancellation
    noise and can come out the other way on another CPU. What holds on every host is asserted
    here: the fast path marks the series, and the shipped flag is stumpy's.
    """
    rets = _returns(FIXTURE_CLOSES)
    tail, threshold, warmup_n, win_m = _tail_and_threshold(rets)
    assert (int(rets.size), warmup_n, win_m) == (28, 14, 4)
    # The pure-SciPy classification of 25f8c0af: just under the threshold, so False.
    assert any(v > threshold for v in tail) is False
    assert all(-1e-5 < v - threshold < 0.0 for v in tail)
    # The fast path knows it cannot settle this one: a near tie, with no near-constant window.
    assert disc._left_mp_equivalence_unproved(rets, win_m, tail, threshold) is True
    spread = np.lib.stride_tricks.sliding_window_view(rets, win_m).std(axis=1)
    assert float(spread.min()) > disc._LEFT_MP_NEAR_CONSTANT_SD
    # stumpy's own margins are at noise level, and the shipped flag is stumpy's flag.
    oracle_flag, _, oracle_margins = _flag_from_profile(stumpy_oracle(rets, win_m, warmup_n), 28)
    assert max(abs(margin) for margin in oracle_margins) < 1e-4
    assert disc._left_profile_discord_flag(rets, warmup_n, win_m) is oracle_flag

    # The same series through the reversal evaluator the ranking calls.
    frame = pl.DataFrame(
        [
            {
                "symbol": "FIX",
                "t_ns": int((PREWALL_START + timedelta(minutes=i)).timestamp() * 1_000_000_000),
                "o": float(close),
                "h": float(close),
                "l": float(close),
                "c": float(close),
                "v": 10_000.0,
            }
            for i, close in enumerate(FIXTURE_CLOSES)
        ]
    )
    shipped = disc.evaluate_causal_decisive_reversal_state(frame, symbol="FIX")
    assert shipped["stumpy_anomaly"] is oracle_flag
    # Why the flag matters: it alone moves the proximity score by three points and decides
    # whether a structural break is reported for this series.
    states: dict[bool, dict[str, Any]] = {}
    for forced in (False, True):
        monkeypatch.setattr(
            disc, "_stumpy_streaming_discord_flag", lambda *_a, forced=forced: forced
        )
        states[forced] = disc.evaluate_causal_decisive_reversal_state(frame, symbol="FIX")
        assert states[forced]["stumpy_anomaly"] is forced
    assert (states[False]["structural_break_any"], states[True]["structural_break_any"]) == (
        False,
        True,
    )
    assert (
        states[False]["reversal_proximity_score"],
        states[True]["reversal_proximity_score"],
    ) == (34.0, 37.0)
    differing = {key for key in states[True] if states[True][key] != states[False][key]}
    assert {"stumpy_anomaly", "structural_break_any", "reversal_proximity_score"} <= differing
    assert shipped == states[oracle_flag]


def test_chunked_left_profile_is_the_dense_one_and_the_oracle(
    stumpy_oracle: Callable[[np.ndarray, int, int], np.ndarray],
) -> None:
    assert disc.MAX_DENSE_LEFT_MP_SUBSEQUENCES == 2048
    rng = np.random.default_rng(11)
    window = 8
    series = _returns(np.round(40.0 * np.exp(np.cumsum(rng.normal(0, 0.002, 900))), 2))
    series[300:330] = 0.0  # constant windows inside the series
    dense = disc._znorm_left_matrix_profile(series, window)
    # Forcing the row and column blocks gives the same minima to the last bit.
    for limit in (1, 64, 300, 892):
        chunked = disc._znorm_left_matrix_profile(series, window, max_dense_subsequences=limit)
        np.testing.assert_array_equal(chunked, dense)
    oracle = stumpy_oracle(series, window, 450)
    np.testing.assert_array_equal(np.isfinite(dense), np.isfinite(oracle))
    both = np.isfinite(dense)
    np.testing.assert_allclose(dense[both], oracle[both], rtol=0.0, atol=1e-7)
    # Above the dense limit the default path is the chunked one.
    long_series = rng.normal(0, 1.0, disc.MAX_DENSE_LEFT_MP_SUBSEQUENCES + 600)
    by_default = disc._znorm_left_matrix_profile(long_series, window)
    forced_dense = disc._znorm_left_matrix_profile(
        long_series, window, max_dense_subsequences=10**6
    )
    np.testing.assert_array_equal(by_default, forced_dense)
    with pytest.raises(ValueError):
        disc._znorm_left_matrix_profile(np.zeros(4), 8)
    with pytest.raises(ValueError):
        disc._znorm_left_matrix_profile(np.zeros(20), 0)


_ALLOWED_COLD_NUMBA_ROOTS: frozenset[str] = frozenset({"ml4t", "skchange", "numba"})
_FORBIDDEN_NUMBA_ROOTS: frozenset[str] = frozenset({"stumpy", "tier0_sota"})


def _child(
    code: str,
    tmp_path: Path,
    *,
    numba_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run ``code`` in a fresh interpreter with an explicit isolated ``NUMBA_CACHE_DIR``."""
    cache_dir = numba_cache_dir if numba_cache_dir is not None else tmp_path / "numba_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "PYTHONPATH",
            "TIER0_MANIFEST_DIR",
            "TIER0_MARKET_DATA_ROOT",
            "NUMBA_CACHE_DIR",
        }
    }
    env.update(
        PYTHONPATH=str(SRC_DIR),
        TIER0_DATA_ROOT=str(tmp_path / "data"),
        NUMBA_CACHE_DIR=str(cache_dir),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        POLARS_MAX_THREADS="1",
        NUMBA_NUM_THREADS="1",
    )
    proc = subprocess.run(
        [sys.executable, "-P", "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    report = json.loads(proc.stdout.strip().splitlines()[-1])
    assert (
        Path(report["discovery_file"]).resolve()
        == (SRC_DIR / "tier0_sota" / "discovery.py").resolve()
    )
    return report


_CHILD_PRELUDE = """
import json, sys, time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
import polars as pl
from tier0_sota import discovery as disc
"""

_CHILD_NUMBA_LISTENER = """
numba_loaded_before = "numba" in sys.modules
compile_events = []
from numba.core import event as numba_event

class _Compiles(numba_event.Listener):
    def on_start(self, event):
        data = event.data if isinstance(event.data, dict) else {}
        dispatcher = data.get("dispatcher")
        py_func = getattr(dispatcher, "py_func", None)
        module = (
            getattr(py_func, "__module__", None)
            or getattr(dispatcher, "__module__", None)
            or ""
        )
        qualname = (
            getattr(py_func, "__qualname__", None)
            or getattr(py_func, "__name__", None)
            or getattr(dispatcher, "__qualname__", None)
            or getattr(dispatcher, "__name__", None)
            or ""
        )
        compile_events.append({
            "module": str(module),
            "qualname": str(qualname),
            "raw": str(event.data),
        })

    def on_end(self, event):
        pass

numba_event.register("numba:compile", _Compiles())
"""

_REVERSAL_CHILD_CODE = (
    _CHILD_PRELUDE
    + _CHILD_NUMBA_LISTENER
    + """
import random
start = datetime(2026, 10, 1, 14, 0, tzinfo=UTC)
noise = random.Random(7)
rows = [
    {"symbol": "ZZZ", "t_ns": int((start + timedelta(minutes=i)).timestamp() * 1e9),
     "o": 50 + i * 0.05, "h": 50.2 + i * 0.05, "l": 49.9 + i * 0.05,
     "c": round(50.1 + i * 0.05 + (0.4 if i % 7 == 0 else 0.0) + noise.gauss(0.0, 0.03), 2),
     "v": 10000.0 + 50 * i}
    for i in range(60)
]
started = time.perf_counter()
state = disc.evaluate_causal_decisive_reversal_state(pl.DataFrame(rows), symbol="ZZZ")
elapsed = time.perf_counter() - started
print(json.dumps({
    "discovery_file": disc.__file__,
    "numba_loaded_before": numba_loaded_before,
    "numba_compiles": len(compile_events),
    "numba_compile_events": compile_events,
    "stumpy_loaded": "stumpy" in sys.modules,
    "stumpy_modules": sorted(name for name in sys.modules if name.split(".")[0] == "stumpy"),
    "anomaly_is_bool": isinstance(state["stumpy_anomaly"], bool),
    "stage": state["reversal_stage"],
    "state": state,
    "elapsed": elapsed,
}))
"""
)


def _assert_warm_zero_compiles(warm: Mapping[str, Any]) -> None:
    """Fail closed if a shared-cache fresh process compiles anything or loads stumpy."""
    assert warm["numba_loaded_before"] is False
    assert warm["stumpy_loaded"] is False and warm["stumpy_modules"] == []
    events = warm.get("numba_compile_events", [])
    assert isinstance(events, list)
    assert warm["numba_compiles"] == 0, (
        f"expected 0 Numba compilations on warm cache, got {warm['numba_compiles']}: {events[:5]}"
    )
    assert events == []


def _assert_cold_and_warm_numba_controls(
    cold: Mapping[str, Any],
    warm: Mapping[str, Any],
    *,
    allowed_cold_roots: frozenset[str] = _ALLOWED_COLD_NUMBA_ROOTS,
) -> None:
    """Verify cold-cache compile provenance (zero stumpy/tier0_sota) and warm zero-compile."""
    assert cold["numba_loaded_before"] is False
    assert cold["stumpy_loaded"] is False and cold["stumpy_modules"] == []
    compile_events = cold["numba_compile_events"]
    assert isinstance(compile_events, list)
    assert cold["numba_compiles"] == len(compile_events)
    assert cold["numba_compiles"] > 0, "cold empty NUMBA_CACHE_DIR must record upstream compiles"
    for event in compile_events:
        module = str(event.get("module") or "").strip()
        qualname = str(event.get("qualname") or "").strip()
        raw = str(event.get("raw") or "")
        root = module.split(".", 1)[0] if module else ""
        assert root, f"missing compile-event module provenance: {event!r}"
        assert root not in _FORBIDDEN_NUMBA_ROOTS, (
            f"forbidden Numba compile root {root!r}: {module}.{qualname}"
        )
        assert root in allowed_cold_roots, (
            f"unexpected cold Numba compile root {root!r} "
            f"(allowed={sorted(allowed_cold_roots)}): {module}.{qualname}"
        )
        combined = f"{module} {qualname} {raw}".lower()
        for forbidden in _FORBIDDEN_NUMBA_ROOTS:
            assert forbidden not in combined, (
                f"forbidden provenance token {forbidden!r} in compile event: {event!r}"
            )
    _assert_warm_zero_compiles(warm)


def test_a_fresh_process_never_imports_stumpy_for_the_reversal_state(tmp_path: Path) -> None:
    cache_dir = tmp_path / "numba_cache"
    cold = _child(_REVERSAL_CHILD_CODE, tmp_path, numba_cache_dir=cache_dir)
    assert any(cache_dir.rglob("*")), "cold run must populate isolated NUMBA_CACHE_DIR"
    warm = _child(_REVERSAL_CHILD_CODE, tmp_path, numba_cache_dir=cache_dir)
    # Cold empty cache may compile only pinned cacheable upstream ml4t/skchange/numba kernels
    # (never stumpy or tier0_sota); a second fresh process sharing that cache compiles nothing
    # and yields the exact same reversal state.
    _assert_cold_and_warm_numba_controls(cold, warm)
    assert cold["anomaly_is_bool"] is True and warm["anomaly_is_bool"] is True
    assert cold["stage"] in {"NONE", "APPROACHING_REVERSAL_POINT", "AT_DECISIVE_REVERSAL"}
    assert warm["state"] == cold["state"]


def test_a_fresh_process_ranks_a_universe_with_bars_without_stumpy(tmp_path: Path) -> None:
    """The cold- and warm-process shape of the live ranking at reduced size."""
    code = (
        _CHILD_PRELUDE
        + """
from tier0_sota.live import scanner
"""
        + _CHILD_NUMBA_LISTENER
        + """
now = datetime(2026, 12, 3, 17, 30, tzinfo=UTC)
n_snap, n_bar_syms, n_bars = 1200, 12, 180

import random

def bars(i):
    px, out, noise = 8.0 + i * 6.5, [], random.Random(400 + i)
    for k in range(n_bars):
        shock = (0.006 if k > n_bars - 6 else 0.0) * (i % 3 == 0)
        close = px * (1.0 + (0.0009 if i % 2 else -0.0007) + shock + noise.gauss(0.0, 0.0012))
        out.append(SimpleNamespace(timestamp=now - timedelta(minutes=n_bars - k), open=round(px, 4),
            high=round(max(px, close) * 1.0006, 4), low=round(min(px, close) * 0.9994, 4),
            close=round(close, 4), volume=20000.0 * (4.0 if k > n_bars - 4 else 1.0)))
        px = close
    return out

bars_map = {f"B{i:05d}": bars(i) for i in range(n_bar_syms)}
candidates = [{"symbol": sym, "exchange": "NASDAQ", "last_price": seq[-1].close,
    "daily_change_pct": round((seq[-1].close / seq[0].open - 1.0) * 100.0, 3),
    "dollar_vol": 450e6, "spread_bps": 3.2, "tod_rvol": 3.8, "bar_vol_ratio": 4.6,
    "vol_zscore": 3.9, "vol_buildup_ratio": 2.6, "natr_pct": 0.015}
    for sym, seq in bars_map.items()]
snap_meta = {f"B{i:05d}": {"symbol": f"B{i:05d}", "last_price": round(0.4 + (i % 211) * 1.37, 2),
    "dollar_vol": float((i % 17) * 1_250_000.0), "spread_bps": float(2 + (i % 53))}
    for i in range(n_snap)}
started = time.perf_counter()
doc = scanner.build_grand_market_ranking(candidates, snap_meta=snap_meta, bars_map=bars_map,
    market_indicator_mtf_sync={"mtf_sync_state": "STRONG_LONG"}, macro_regime=1,
    active_session="RTH", universe_scanned=n_snap, generated_at_utc=now.isoformat(),
    scan_code_digest="cd" * 32)
elapsed = time.perf_counter() - started
rows = [*doc["top_candidates"], *doc["disarmed_candidates"]]
print(json.dumps({
    "discovery_file": disc.__file__,
    "numba_loaded_before": numba_loaded_before,
    "numba_compiles": len(compile_events),
    "numba_compile_events": compile_events,
    "stumpy_loaded": "stumpy" in sys.modules,
    "stumpy_modules": sorted(name for name in sys.modules if name.split(".")[0] == "stumpy"),
    "total_candidates": doc["summary"]["total_candidates"],
    "summary": doc["summary"],
    "with_bars": sorted(row["symbol"] for row in rows if row["symbol"] in bars_map),
    "observed_minutes": sorted({row["mtf_bar_inventory"]["slots"]["1m"]["source_bar_close_utc"]
                                for row in rows if row["symbol"] in bars_map}),
    "contract": doc["ranking_contract_version"],
    "top_rows": [
        [
            row["symbol"],
            row["grand_rank"],
            row["grand_rank_score"],
            row["reversal_convergence"]["reversal_stage"],
        ]
        for row in doc["top_candidates"]
    ],
    "disarmed_rows": [
        [
            row["symbol"],
            row["reversal_convergence"]["reversal_stage"],
            row["disarm_reasons"],
        ]
        for row in doc["disarmed_candidates"]
    ],
    "disarmed_symbols": doc["disarmed_symbols"],
    "elapsed": elapsed,
}))
"""
    )
    cache_dir = tmp_path / "numba_cache"
    cold = _child(code, tmp_path, numba_cache_dir=cache_dir)
    assert any(cache_dir.rglob("*")), "cold ranking run must populate isolated NUMBA_CACHE_DIR"
    warm = _child(code, tmp_path, numba_cache_dir=cache_dir)
    _assert_cold_and_warm_numba_controls(cold, warm)
    assert cold["total_candidates"] == 1200
    assert len(cold["with_bars"]) == 12
    # The last 1m bar started at 17:29, so its observed close is the scan instant.
    assert cold["observed_minutes"] == ["2026-12-03T17:30:00+00:00"]
    assert cold["contract"] == rc.RANKING_CONTRACT_VERSION
    assert warm["total_candidates"] == cold["total_candidates"]
    assert warm["summary"] == cold["summary"]
    assert warm["with_bars"] == cold["with_bars"]
    assert warm["observed_minutes"] == cold["observed_minutes"]
    assert warm["contract"] == cold["contract"]
    assert warm["top_rows"] == cold["top_rows"]
    assert warm["disarmed_rows"] == cold["disarmed_rows"]
    assert warm["disarmed_symbols"] == cold["disarmed_symbols"]


def test_repeated_numba_compilation_fails_warm_control(tmp_path: Path) -> None:
    """Negative control: repeated compilation or forbidden provenance fails closed."""
    clean_cold: dict[str, Any] = {
        "numba_loaded_before": False,
        "stumpy_loaded": False,
        "stumpy_modules": [],
        "numba_compiles": 1,
        "numba_compile_events": [
            {
                "module": "ml4t.engineer.features.momentum.rsi",
                "qualname": "_rsi_run",
                "raw": "{'dispatcher': CPUDispatcher(<function _rsi_run>)}",
            }
        ],
    }
    clean_warm: dict[str, Any] = {
        "numba_loaded_before": False,
        "stumpy_loaded": False,
        "stumpy_modules": [],
        "numba_compiles": 0,
        "numba_compile_events": [],
    }
    _assert_cold_and_warm_numba_controls(clean_cold, clean_warm)

    # Synthetic non-zero compile count on the warm verifier must fail.
    bad_warm = {
        **clean_warm,
        "numba_compiles": 1,
        "numba_compile_events": clean_cold["numba_compile_events"],
    }
    with pytest.raises(AssertionError, match="expected 0 Numba compilations on warm cache"):
        _assert_warm_zero_compiles(bad_warm)
    with pytest.raises(AssertionError, match="expected 0 Numba compilations on warm cache"):
        _assert_cold_and_warm_numba_controls(clean_cold, bad_warm)

    # Forbidden or missing cold compile provenance must fail closed.
    for bad_event in (
        {"module": "stumpy.core", "qualname": "_stumpi", "raw": "stumpy"},
        {"module": "tier0_sota.discovery", "qualname": "_fn", "raw": "tier0_sota"},
        {"module": "numba.core", "qualname": "wrapper", "raw": "stumpy.stumpi"},
        {"module": "", "qualname": "_unknown", "raw": "missing module"},
        {"module": "unexpected_pkg.mod", "qualname": "_fn", "raw": "unexpected"},
    ):
        bad_cold = {**clean_cold, "numba_compile_events": [bad_event]}
        with pytest.raises(AssertionError):
            _assert_cold_and_warm_numba_controls(bad_cold, clean_warm)

    # Real fresh child against an explicitly empty NUMBA_CACHE_DIR compiles again and fails
    # the warm zero-compile control.
    emptied_cache = tmp_path / "re_emptied_numba_cache"
    recompiled = _child(_REVERSAL_CHILD_CODE, tmp_path, numba_cache_dir=emptied_cache)
    assert recompiled["numba_compiles"] > 0
    with pytest.raises(AssertionError, match="expected 0 Numba compilations on warm cache"):
        _assert_warm_zero_compiles(recompiled)


# --------------------------------------------------------------------------------------
# Ranking speedups: one MTF feature build per symbol, one rank lookup, one version lookup
# --------------------------------------------------------------------------------------


def _bar_frame(
    symbol: str, *, start: datetime, count: int = 60, drift: float = 0.05
) -> pl.DataFrame:
    # Ordinary market bars: a drift, a bump every seventh bar and seeded price noise.
    noise = np.random.default_rng(400).normal(0.0, 0.03, count)
    rows = [
        {
            "symbol": symbol,
            "t_ns": int((start + timedelta(minutes=i)).timestamp() * 1_000_000_000),
            "o": 50.0 + i * drift,
            "h": 50.2 + i * drift + (0.6 if i == count - 2 else 0.0),
            "l": 49.9 + i * drift,
            "c": round(50.1 + i * drift + (0.4 if i % 7 == 0 else 0.0) + float(noise[i]), 2),
            "v": 10_000.0 + 50.0 * i * (5.0 if i >= count - 3 else 1.0),
        }
        for i in range(count)
    ]
    return pl.DataFrame(rows)


PREWALL_START = datetime(2026, 10, 1, 14, 0, tzinfo=UTC)
POSTWALL_START = datetime(2026, 12, 3, 15, 0, tzinfo=UTC)


@pytest.mark.usefixtures("no_stumpy")
@pytest.mark.parametrize(
    ("start", "kwargs"),
    [
        (PREWALL_START, {}),
        (PREWALL_START, {"fail_closed_postwall": False, "observational_only": True}),
        (POSTWALL_START, {"fail_closed_postwall": False, "observational_only": True}),
    ],
)
def test_precomputed_features_give_exactly_the_results_of_the_bars(
    start: datetime, kwargs: dict[str, Any]
) -> None:
    for drift in (0.05, -0.04, 0.0):
        frame = _bar_frame("ZZZ", start=start, drift=drift)
        feat = disc.build_causal_mtf_playback_features(frame, symbol="ZZZ", **kwargs)
        assert feat.height == frame.height
        reversal = disc.evaluate_causal_decisive_reversal_state(frame, symbol="ZZZ", **kwargs)
        assert (
            disc.evaluate_causal_decisive_reversal_state(
                frame, symbol="ZZZ", precomputed_feat=feat, **kwargs
            )
            == reversal
        )
        mega = disc.evaluate_causal_mtf_mega_trend(frame, symbol="ZZZ", **kwargs)
        assert (
            disc.evaluate_causal_mtf_mega_trend(
                frame, symbol="ZZZ", precomputed_feat=feat, **kwargs
            )
            == mega
        )
        # With the features given, the bars are not read again.
        empty = frame.clear()
        assert (
            disc.evaluate_causal_mtf_mega_trend(
                empty, symbol="ZZZ", precomputed_feat=feat, **kwargs
            )
            == mega
        )
        assert "stumpy_anomaly" in reversal and "intervals_available_count" in reversal


@pytest.mark.usefixtures("no_stumpy")
def test_precomputed_features_are_held_to_the_symbol_and_the_pre_wall_boundary() -> None:
    prewall = _bar_frame("ZZZ", start=PREWALL_START)
    feat = disc.build_causal_mtf_playback_features(prewall, symbol="ZZZ")
    with pytest.raises(ValueError, match="not built for symbol"):
        disc.evaluate_causal_mtf_mega_trend(prewall, symbol="AAA", precomputed_feat=feat)
    with pytest.raises(ValueError, match="build_causal_mtf_playback_features"):
        disc.evaluate_causal_decisive_reversal_state(
            prewall, symbol="ZZZ", precomputed_feat=prewall
        )
    with pytest.raises(ValueError, match="build_causal_mtf_playback_features"):
        disc.evaluate_causal_mtf_mega_trend(prewall, symbol="ZZZ", precomputed_feat=feat.clear())
    with pytest.raises(disc.PreWallViolationError):
        disc.evaluate_causal_mtf_mega_trend(
            prewall, symbol="ZZZ", precomputed_feat=feat, fail_closed_postwall=False
        )
    # Features built as observational post-wall never pass for a fail-closed pre-wall call.
    postwall = _bar_frame("ZZZ", start=POSTWALL_START)
    observational = disc.build_causal_mtf_playback_features(
        postwall, symbol="ZZZ", fail_closed_postwall=False, observational_only=True
    )
    for evaluate in (
        disc.evaluate_causal_decisive_reversal_state,
        disc.evaluate_causal_mtf_mega_trend,
    ):
        with pytest.raises(disc.PreWallViolationError):
            evaluate(postwall, symbol="ZZZ")
        with pytest.raises(disc.PreWallViolationError):
            evaluate(postwall, symbol="ZZZ", precomputed_feat=observational)


def _bar_objects(symbol_idx: int, now: datetime, count: int = 60) -> list[SimpleNamespace]:
    px = 20.0 + symbol_idx * 7.0
    out: list[SimpleNamespace] = []
    noise = np.random.default_rng(400 + symbol_idx).normal(0.0, 0.0015, count)
    for k in range(count):
        drift = (0.0011, -0.0009, 0.0004, -0.0013, 0.0)[symbol_idx % 5]
        shock = 0.012 * (1 if symbol_idx % 2 else -1) if k >= count - 3 else 0.0
        close = px * (1.0 + drift + shock + float(noise[k]))
        out.append(
            SimpleNamespace(
                timestamp=now - timedelta(minutes=count - k),
                open=round(px, 4),
                high=round(max(px, close) * 1.0008, 4),
                low=round(min(px, close) * 0.9992, 4),
                close=round(close, 4),
                volume=15_000.0 * (5.0 if k >= count - 3 else 1.0),
            )
        )
        px = close
    return out


def _bar_ranking(
    tmp_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[SimpleNamespace]], dict[str, Any]]:
    now = BASE
    bars_map = {f"BAR{i:02d}": _bar_objects(i, now) for i in range(10)}
    candidates = []
    for idx, (sym, seq) in enumerate(bars_map.items()):
        row = _leader(sym)
        row.pop("mtf_summary")
        row.pop("early_detection")
        row["last_price"] = seq[-1].close
        row["daily_change_pct"] = round((seq[-1].close / seq[0].open - 1.0) * 100.0, 3)
        row["dollar_vol"] = (450e6, 60e6, 30e6)[idx % 3]
        candidates.append(row)
    kwargs = {"snap_meta": None, "bars_map": bars_map, "top_n": 25}
    return candidates, bars_map, kwargs


@pytest.mark.usefixtures("no_stumpy")
def test_shared_features_and_one_rank_lookup_leave_the_ranking_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidates, bars_map, kwargs = _bar_ranking(tmp_path)
    builds: list[str] = []
    real_build = disc.build_causal_mtf_playback_features

    def _counting_build(frame: pl.DataFrame, **kw: Any) -> pl.DataFrame:
        builds.append(str(kw["symbol"]))
        return real_build(frame, **kw)

    monkeypatch.setattr(disc, "build_causal_mtf_playback_features", _counting_build)
    shared = _build(tmp_path, candidates, **kwargs)
    # One conversion and one feature build per symbol, whatever the side does afterwards.
    assert sorted(builds) == sorted(bars_map)
    assert {
        row["symbol"] for row in (*shared["top_candidates"], *shared["disarmed_candidates"])
    } == set(bars_map)
    sides = {
        row["symbol"]: row["side"]
        for row in (*shared["top_candidates"], *shared["disarmed_candidates"])
    }
    assert set(sides.values()) == {"BUY", "SELL"}

    # The same ranking with every consumer building its own features, as before the change.
    builds.clear()
    real_once = scanner._causal_mtf_features_once
    monkeypatch.setattr(
        scanner, "_causal_mtf_features_once", lambda sym, seq, _cache: real_once(sym, seq, None)
    )
    unshared = _build(tmp_path, candidates, **kwargs)
    assert len(builds) > len(bars_map)
    assert unshared == shared
    assert json.dumps(unshared, sort_keys=True) == json.dumps(shared, sort_keys=True)

    # Every list states the rank the symbol has in the full ranking.
    rank_of = {
        row["symbol"]: row["grand_rank"] for rows in shared["tracks"].values() for row in rows
    }
    assert sorted(rank_of.values()) == list(range(1, len(rank_of) + 1))
    for key in ("top_candidates", "landscape_extreme_movers", "lossless_high_liq_mid_large_caps"):
        for row in shared[key]:
            assert row["grand_rank"] == rank_of[row["symbol"]], (key, row["symbol"])
    assert shared["landscape_extreme_movers"] or shared["lossless_high_liq_mid_large_caps"]
    # The observed 1m close comes from the last bar when the row carries none.
    for row in (*shared["top_candidates"], *shared["disarmed_candidates"]):
        minute = row["mtf_bar_inventory"]["slots"]["1m"]
        assert minute["source_bar_close_utc"] == GENERATED_AT
        assert minute["reason"] == "SOURCE_BAR_FINALITY_NOT_ATTESTED"


@pytest.mark.usefixtures("no_stumpy")
def test_bars_that_cannot_be_used_fall_back_exactly_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    candidates, bars_map, kwargs = _bar_ranking(tmp_path)

    def _refuse(_frame: pl.DataFrame, **_kw: Any) -> pl.DataFrame:
        raise ValueError("bars refused")

    with monkeypatch.context() as patch:
        patch.setattr(disc, "build_causal_mtf_playback_features", _refuse)
        refused = _build(tmp_path, candidates, **kwargs)
    without_bars = _build(tmp_path, candidates, **{**kwargs, "bars_map": None})
    for doc in (refused, without_bars):
        for row in (*doc["top_candidates"], *doc["disarmed_candidates"]):
            row.pop("volume_breakpoint")
            row.pop("mtf_bar_inventory")
    for key in ("top_candidates", "disarmed_candidates"):
        assert [
            (r["symbol"], r["reversal_convergence"], r["mtf_mega_trend"]) for r in refused[key]
        ] == [
            (r["symbol"], r["reversal_convergence"], r["mtf_mega_trend"]) for r in without_bars[key]
        ]
    # Too few bars are no bars: nothing is built and nothing fails.
    short = {sym: seq[:3] for sym, seq in bars_map.items()}
    assert (
        _build(tmp_path, candidates, **{**kwargs, "bars_map": short})["summary"]["total_candidates"]
        == 10
    )


def test_the_skchange_version_is_resolved_once_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata as metadata

    calls: list[str] = []
    real_version = metadata.version

    def _version(name: str) -> str:
        calls.append(name)
        return real_version(name)

    monkeypatch.setattr(metadata, "version", _version)
    disc._skchange_version.cache_clear()
    try:
        rng = np.random.default_rng(3)
        versions = {
            disc.detect_skchange_regime_anomalies(rng.normal(0, 0.01, 40))["skchange_version"]
            for _ in range(5)
        }
        versions.add(disc.detect_skchange_regime_anomalies(np.zeros(4))["skchange_version"])
    finally:
        disc._skchange_version.cache_clear()
    assert calls == ["skchange"]
    assert versions == {real_version("skchange")}


def _iter_public(module: Any) -> Iterator[str]:
    yield from (name for name in module.__all__ if not name.startswith("_"))


def test_the_speedup_names_are_exported() -> None:
    names = set(_iter_public(disc))
    assert {"build_causal_mtf_playback_features", "MAX_DENSE_LEFT_MP_SUBSEQUENCES"} <= names
    assert {"evaluate_causal_decisive_reversal_state", "evaluate_causal_mtf_mega_trend"} <= names
