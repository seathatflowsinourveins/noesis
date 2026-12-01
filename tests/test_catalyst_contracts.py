"""Unit and property tests for ADR-0043 typed catalyst & incentive domain contracts."""

from __future__ import annotations

import copy
import hashlib
import os
import pathlib
import pickle
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from types import MappingProxyType
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from tier0_sota import catalysts as cat
from tier0_sota import risk as rk

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

PREWALL_NS = cat.MAX_PREWALL_NS - 3_600_000_000_000  # 2026-10-15T22:59:59.999999999Z
POSTWALL_NS = cat.MAX_PREWALL_NS + 1  # 2026-10-16T00:00:00.000000000Z


def _make_citation(**overrides: object) -> cat.UpstreamCitationV1:
    base: dict[str, object] = {
        "citation_id": "cit-edgar-001",
        "source_name": "SEC EDGAR Filings",
        "source_repo_or_api": "dgunning/edgartools",
        "source_url": "https://www.sec.gov/edgar/searchedgar/companysearch",
        "spdx_license": "MIT",
        "pinned_ref_or_version": "6.4.0",
        "retrieved_at_utc": datetime(2026, 10, 15, 14, 0, 0, tzinfo=UTC),
    }
    base.update(overrides)
    return cat.UpstreamCitationV1.model_validate(base)


def _make_event(**overrides: object) -> cat.CatalystEventV1:
    citation = overrides.pop("citation", None)
    if citation is None:
        citation = _make_citation()
    base: dict[str, object] = {
        "event_id": "ev-ipo-001",
        "symbol": "ACME",
        "sector": "Technology",
        "category": cat.CatalystCategory.IPO_SCHEDULE,
        "sub_type": "S-1_EFFECT_DEBUT",
        "title": "ACME Corp IPO Debut Window",
        "scheduled_date_utc": datetime(2026, 10, 20, 13, 30, 0, tzinfo=UTC),
        "known_at_ns": PREWALL_NS - 600_000_000_000,
        "event_window_start_utc": datetime(2026, 10, 20, 13, 30, 0, tzinfo=UTC),
        "event_window_end_utc": datetime(2026, 10, 20, 20, 0, 0, tzinfo=UTC),
        "direction": cat.CatalystDirection.LONG,
        "impact_score": Decimal("78.50"),
        "binary_risk_flag": False,
        "metadata": {"form": "424B4", "lockup_days": 180},
        "citation": citation,
    }
    base.update(overrides)
    return cat.CatalystEventV1.model_validate(base)


def _make_factor(**overrides: object) -> cat.PrePlannedCatalystFactorV1:
    base: dict[str, object] = {
        "symbol": "NVDA",
        "as_of_ns": PREWALL_NS,
        "known_at_ns": PREWALL_NS - 600_000_000_000,
        "prewall_enforced": True,
        "long_incentive_score": Decimal("82.00"),
        "short_incentive_score": Decimal("12.00"),
        "net_directional_bias": Decimal("0.70"),
        "auto_leverage_multiplier_cap": Decimal("1.50"),
        "binary_event_haircut": Decimal("0.10"),
        "event_blackout_active": False,
        "trailing_tightness_mult": Decimal("1.10"),
        "archetype_hint": "CONVICTION_LEVERAGED_ENTRY",
        "active_event_ids": ("ev-ipo-001",),
        "citation_ids": ("cit-edgar-001",),
    }
    base.update(overrides)
    return cat.PrePlannedCatalystFactorV1.model_validate(base)


def _make_peer_record(**overrides: object) -> cat.PeerResolutionRecordV1:
    base: dict[str, object] = {
        "peer_name": "wave12-adr0039-openbb-mcp",
        "ecosystem_repo": "noesis",
        "adr_or_ref": "ADR-0039",
        "resolution_status": "ALIGNED",
        "citation_ids": ("cit-edgar-001",),
        "resolved_at_utc": datetime(2026, 10, 15, 16, 0, 0, tzinfo=UTC),
        "checksum_or_commit": "96e7bf5",
        "notes": "Allocated ADR-0043 cleanly without ADR-0039 collision.",
    }
    base.update(overrides)
    return cat.PeerResolutionRecordV1.model_validate(base)


def test_risk_kernel_sha256_untouched() -> None:
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    assert digest == EXPECTED_RISK_SHA256
    assert Decimal("0.0200") == rk.MAX_STOP_LOSS_PCT


def test_catalysts_module_imports_zero_llm_or_http() -> None:
    import ast

    source_path = REPO_ROOT / "src" / "tier0_sota" / "catalysts.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    banned_roots = {
        "dspy",
        "inspect_ai",
        "mcp",
        "requests",
        "httpx",
        "aiohttp",
        "urllib",
        "http",
        "socket",
        "websockets",
        "lightgbm",
        "catboost",
        "mlflow",
        "anthropic",
        "openai",
        "skfolio",
        "shap",
        "stumpy",
        "optuna",
    }
    direct_imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                direct_imports.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            direct_imports.add(node.module.split(".", 1)[0])
    assert not (direct_imports & banned_roots), (
        f"Forbidden direct imports in catalysts.py: {sorted(direct_imports & banned_roots)}"
    )

    probe = """
import sys
import tier0_sota.catalysts
forbidden = {
    "dspy",
    "inspect_ai",
    "mcp",
    "requests",
    "httpx",
    "aiohttp",
    "urllib.request",
    "http.client",
    "socket",
    "websockets",
    "lightgbm",
    "catboost",
    "mlflow",
    "anthropic",
    "openai",
    "skfolio",
    "shap",
    "stumpy",
    "optuna",
}
loaded = sorted(m for m in forbidden if m in sys.modules)
assert not loaded, f"Forbidden modules loaded on import: {loaded}"
"""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_enums_match_expected_members() -> None:
    assert [m.value for m in cat.CatalystCategory] == [
        "IPO_SCHEDULE",
        "SEC_FILING",
        "FDA_CATALYST",
        "MACRO_INCENTIVE",
        "NON_MARKET_INCENTIVE",
        "EARNINGS_PEAD",
    ]
    assert [m.value for m in cat.CatalystDirection] == [
        "LONG",
        "SHORT",
        "NEUTRAL",
        "TWO_SIDED_VOL",
    ]


def test_extra_forbid_and_frozen_immutability_across_all_models() -> None:
    citation = _make_citation()
    event = _make_event(citation=citation)
    schedule = cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=(event,))
    factor = _make_factor()
    peer = _make_peer_record()

    with pytest.raises(ValidationError):
        cat.UpstreamCitationV1.model_validate({**citation.model_dump(), "unexpected": 1})
    with pytest.raises(ValidationError):
        cat.CatalystEventV1.model_validate({**event.model_dump(), "unexpected": 1})
    with pytest.raises(ValidationError):
        cat.CatalystScheduleV1.model_validate({**schedule.model_dump(), "unexpected": 1})
    with pytest.raises(ValidationError):
        cat.PrePlannedCatalystFactorV1.model_validate({**factor.model_dump(), "unexpected": 1})
    with pytest.raises(ValidationError):
        cat.PeerResolutionRecordV1.model_validate({**peer.model_dump(), "unexpected": 1})

    mutations: tuple[tuple[object, str, object], ...] = (
        (citation, "source_name", "mutated"),
        (event, "title", "mutated"),
        (schedule, "prewall_enforced", False),
        (factor, "symbol", "SPY"),
        (peer, "peer_name", "mutated"),
    )
    for model_obj, attr_name, bad_val in mutations:
        with pytest.raises(ValidationError):
            setattr(model_obj, attr_name, bad_val)


def test_upstream_citation_validation() -> None:
    est = timezone(timedelta(hours=-4))
    cit = _make_citation(retrieved_at_utc=datetime(2026, 10, 15, 10, 0, 0, tzinfo=est))
    assert cit.retrieved_at_utc.tzinfo == UTC
    assert cit.retrieved_at_utc.hour == 14

    for bad_url in ("ftp://example.com/file", "", "not-a-url", "javascript:alert(1)"):
        with pytest.raises(ValidationError):
            _make_citation(source_url=bad_url)

    with pytest.raises(ValidationError):
        _make_citation(retrieved_at_utc=datetime(2026, 10, 15, 14, 0, 0))

    with pytest.raises(ValidationError):
        _make_citation(citation_id="   ")

    for bad_license in ("BSL-1.1", "ELv2", "NOASSERTION", "PROPRIETARY-SAAS"):
        with pytest.raises(ValidationError, match="Disallowed SPDX license"):
            _make_citation(spdx_license=bad_license)


def test_catalyst_event_validation() -> None:
    macro_ev = _make_event(
        event_id="ev-macro-fomc",
        symbol=None,
        sector="Macro",
        category=cat.CatalystCategory.MACRO_INCENTIVE,
        sub_type="FOMC_RATE_DECISION",
    )
    assert macro_ev.symbol is None

    lower_sym = _make_event(symbol=" nvda ")
    assert lower_sym.symbol == "NVDA"

    for bad_symbol in ("", "   ", "123INVALID", "TOOLONGTICKER"):
        with pytest.raises(ValidationError):
            _make_event(symbol=bad_symbol)

    with pytest.raises(ValidationError, match="event_window_end_utc"):
        _make_event(
            event_window_start_utc=datetime(2026, 10, 20, 15, 0, 0, tzinfo=UTC),
            event_window_end_utc=datetime(2026, 10, 20, 14, 0, 0, tzinfo=UTC),
        )

    for bad_score in (
        Decimal("-0.01"),
        Decimal("100.01"),
        Decimal("NaN"),
        Decimal("Infinity"),
        True,
    ):
        with pytest.raises(ValidationError):
            _make_event(impact_score=bad_score)


def test_pit_lookahead_rejected_in_schedule_and_factor() -> None:
    future_known_ev = _make_event(known_at_ns=PREWALL_NS + 1)
    with pytest.raises(ValidationError, match="PIT lookahead violation"):
        cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=(future_known_ev,))

    with pytest.raises(ValidationError, match="PIT lookahead violation"):
        _make_factor(as_of_ns=PREWALL_NS, known_at_ns=PREWALL_NS + 1)

    with pytest.raises(ValueError, match="PIT lookahead violation"):
        cat.assert_catalyst_pit_safe(
            known_at_ns=PREWALL_NS + 1,
            as_of_ns=PREWALL_NS,
            prewall_enforced=True,
        )


def test_future_scheduled_date_allowed_when_known_pit_safe() -> None:
    as_of_dt = datetime.fromtimestamp(PREWALL_NS / 1_000_000_000, tz=UTC)
    future_pdufa = as_of_dt + timedelta(days=30)
    ev = _make_event(
        event_id="ev-fda-pdufa-001",
        symbol="MRNA",
        sector="Biotechnology",
        category=cat.CatalystCategory.FDA_CATALYST,
        sub_type="PDUFA_ACTION_DATE",
        scheduled_date_utc=future_pdufa,
        event_window_start_utc=future_pdufa,
        event_window_end_utc=future_pdufa + timedelta(hours=8),
        known_at_ns=PREWALL_NS - 1_000_000_000,
    )
    sched = cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=(ev,))
    assert sched.events[0].scheduled_date_utc > as_of_dt
    assert sched.category_counts == {"FDA_CATALYST": 1}


def test_prewall_enforced_true_rejects_postwall_and_false_allows_shadow_replay() -> None:
    # Exact boundary MAX_PREWALL_NS passes with prewall_enforced=True
    ev_at_wall = _make_event(known_at_ns=cat.MAX_PREWALL_NS)
    sched_at_wall = cat.CatalystScheduleV1(
        as_of_ns=cat.MAX_PREWALL_NS,
        prewall_enforced=True,
        events=(ev_at_wall,),
    )
    assert sched_at_wall.as_of_ns == cat.MAX_PREWALL_NS

    factor_at_wall = _make_factor(
        as_of_ns=cat.MAX_PREWALL_NS,
        known_at_ns=cat.MAX_PREWALL_NS,
        prewall_enforced=True,
    )
    assert factor_at_wall.as_of_ns == cat.MAX_PREWALL_NS

    # Post-wall (MAX_PREWALL_NS + 1) fails closed when prewall_enforced=True
    with pytest.raises(ValidationError, match="Post-wall"):
        cat.CatalystScheduleV1(
            as_of_ns=POSTWALL_NS,
            prewall_enforced=True,
            events=(ev_at_wall,),
        )
    with pytest.raises(ValidationError, match="Post-wall"):
        _make_factor(as_of_ns=POSTWALL_NS, known_at_ns=PREWALL_NS, prewall_enforced=True)
    with pytest.raises(cat.PreWallViolationError, match="Post-wall"):
        cat.assert_catalyst_pit_safe(
            known_at_ns=PREWALL_NS,
            as_of_ns=POSTWALL_NS,
            prewall_enforced=True,
        )

    # Shadow replay (prewall_enforced=False) allows post-wall if known_at_ns <= as_of_ns
    postwall_ev = _make_event(known_at_ns=POSTWALL_NS)
    shadow_sched = cat.CatalystScheduleV1(
        as_of_ns=POSTWALL_NS,
        prewall_enforced=False,
        events=(postwall_ev,),
    )
    assert shadow_sched.prewall_enforced is False

    shadow_factor = _make_factor(
        as_of_ns=POSTWALL_NS,
        known_at_ns=POSTWALL_NS,
        prewall_enforced=False,
    )
    assert shadow_factor.as_of_ns == POSTWALL_NS

    # PIT lookahead STILL fails closed even when prewall_enforced=False
    with pytest.raises(ValidationError, match="PIT lookahead violation"):
        _make_factor(
            as_of_ns=POSTWALL_NS,
            known_at_ns=POSTWALL_NS + 1,
            prewall_enforced=False,
        )


def test_schedule_category_counts_and_citation_consistency() -> None:
    cit1 = _make_citation(citation_id="cit-1")
    cit2 = _make_citation(citation_id="cit-2", source_name="FDA openFDA")
    ev1 = _make_event(
        event_id="ev-1",
        category=cat.CatalystCategory.IPO_SCHEDULE,
        citation=cit1,
    )
    ev2 = _make_event(
        event_id="ev-2",
        category=cat.CatalystCategory.FDA_CATALYST,
        citation=cit2,
    )

    sched = cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=(ev1, ev2))
    assert sched.category_counts == {"IPO_SCHEDULE": 1, "FDA_CATALYST": 1}
    assert {c.citation_id for c in sched.citations} == {"cit-1", "cit-2"}

    # Round-trip JSON losslessly
    round_trip = cat.CatalystScheduleV1.model_validate_json(sched.model_dump_json())
    assert round_trip == sched

    # Tampered category_counts rejected
    with pytest.raises(ValidationError, match="category_counts mismatch"):
        cat.CatalystScheduleV1(
            as_of_ns=PREWALL_NS,
            events=(ev1,),
            citations=(cit1,),
            category_counts={"IPO_SCHEDULE": 2},
        )
    with pytest.raises(ValidationError, match="Invalid category_counts key"):
        cat.CatalystScheduleV1(
            as_of_ns=PREWALL_NS,
            events=(ev1,),
            citations=(cit1,),
            category_counts={"UNKNOWN_CAT": 1},
        )

    # Missing citation_id in explicit citations rejected
    with pytest.raises(ValidationError, match="missing citation_id"):
        cat.CatalystScheduleV1(
            as_of_ns=PREWALL_NS,
            events=(ev1, ev2),
            citations=(cit1,),
            category_counts={"IPO_SCHEDULE": 1, "FDA_CATALYST": 1},
        )

    # Duplicate event_id rejected
    with pytest.raises(ValidationError, match="Duplicate event_id"):
        cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=(ev1, ev1))


def test_preplanned_factor_provenance_and_peer_resolution() -> None:
    with pytest.raises(ValidationError, match="citation_ids"):
        _make_factor(active_event_ids=("ev-1",), citation_ids=())

    with pytest.raises(ValidationError):
        _make_peer_record(citation_ids=())

    peer = _make_peer_record()
    round_trip = cat.PeerResolutionRecordV1.model_validate_json(peer.model_dump_json())
    assert round_trip == peer


@given(
    long_score=st.decimals(
        min_value=0, max_value=100, places=2, allow_nan=False, allow_infinity=False
    ),
    short_score=st.decimals(
        min_value=0, max_value=100, places=2, allow_nan=False, allow_infinity=False
    ),
    bias=st.decimals(min_value=-1, max_value=1, places=4, allow_nan=False, allow_infinity=False),
    lev_cap=st.decimals(
        min_value="0.25", max_value="2.00", places=2, allow_nan=False, allow_infinity=False
    ),
    haircut=st.decimals(min_value=0, max_value=1, places=4, allow_nan=False, allow_infinity=False),
    trail_mult=st.decimals(
        min_value="0.50", max_value="1.50", places=2, allow_nan=False, allow_infinity=False
    ),
    delta_ns=st.integers(min_value=0, max_value=10_000_000_000),
    prewall_enforced=st.booleans(),
)
@settings(max_examples=100)
def test_hypothesis_preplanned_factor_bounds_and_pit(
    long_score: Decimal,
    short_score: Decimal,
    bias: Decimal,
    lev_cap: Decimal,
    haircut: Decimal,
    trail_mult: Decimal,
    delta_ns: int,
    prewall_enforced: bool,
) -> None:
    as_of_ns = PREWALL_NS if prewall_enforced else POSTWALL_NS + 1_000_000_000
    known_at_ns = as_of_ns - delta_ns
    factor = _make_factor(
        as_of_ns=as_of_ns,
        known_at_ns=known_at_ns,
        prewall_enforced=prewall_enforced,
        long_incentive_score=long_score,
        short_incentive_score=short_score,
        net_directional_bias=bias,
        auto_leverage_multiplier_cap=lev_cap,
        binary_event_haircut=haircut,
        trailing_tightness_mult=trail_mult,
    )
    assert factor == cat.PrePlannedCatalystFactorV1.model_validate_json(factor.model_dump_json())

    # Lookahead must always raise ValidationError
    with pytest.raises(ValidationError):
        _make_factor(
            as_of_ns=as_of_ns,
            known_at_ns=as_of_ns + 1,
            prewall_enforced=prewall_enforced,
        )

    # Out-of-bounds leverage cap must always raise ValidationError
    with pytest.raises(ValidationError):
        _make_factor(
            as_of_ns=as_of_ns,
            known_at_ns=known_at_ns,
            prewall_enforced=prewall_enforced,
            auto_leverage_multiplier_cap=Decimal("2.01"),
        )


@given(categories=st.lists(st.sampled_from(list(cat.CatalystCategory)), min_size=0, max_size=25))
@settings(max_examples=100)
def test_hypothesis_catalyst_schedule_category_counts_invariant(
    categories: list[cat.CatalystCategory],
) -> None:
    events = tuple(
        _make_event(
            event_id=f"ev-hyp-{idx}",
            category=category,
            symbol=None if "INCENTIVE" in category.value else "NVDA",
        )
        for idx, category in enumerate(categories)
    )
    sched = cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=events)
    assert sum(sched.category_counts.values()) == len(events)
    for category in set(categories):
        expected = sum(1 for c in categories if c == category)
        assert sched.category_counts[category.value] == expected


def test_mapping_proxy_post_construction_immutability_and_roundtrip() -> None:
    cit = _make_citation()
    ev = _make_event(citation=cit, metadata={"form": "424B4", "lockup_days": 180})
    sched = cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=(ev,))

    assert isinstance(ev.metadata, MappingProxyType)
    assert isinstance(sched.category_counts, MappingProxyType)
    assert ev.metadata["form"] == "424B4"
    assert "lockup_days" in ev.metadata
    assert list(ev.metadata.items()) == [("form", "424B4"), ("lockup_days", 180)]
    assert dict(ev.metadata) == {"form": "424B4", "lockup_days": 180}
    assert sched.category_counts["IPO_SCHEDULE"] == 1
    assert dict(sched.category_counts) == {"IPO_SCHEDULE": 1}

    mutable_meta: Any = ev.metadata
    with pytest.raises(TypeError):
        mutable_meta["x"] = 1
    mutable_counts: Any = sched.category_counts
    with pytest.raises(TypeError):
        mutable_counts["IPO_SCHEDULE"] = 777

    assert cat.CatalystEventV1.model_validate_json(ev.model_dump_json()) == ev
    assert cat.CatalystScheduleV1.model_validate_json(sched.model_dump_json()) == sched
    assert cat.CatalystScheduleV1.model_validate(sched.model_dump()) == sched


def test_strict_int_and_bool_guards_on_timestamps_and_pit_safe() -> None:
    bad_timestamps: tuple[object, ...] = (
        float(PREWALL_NS),
        str(PREWALL_NS),
        Decimal(PREWALL_NS),
        True,
        False,
    )
    for bad_ts in bad_timestamps:
        with pytest.raises(ValidationError):
            _make_event(known_at_ns=bad_ts)
        with pytest.raises(ValidationError):
            cat.CatalystScheduleV1.model_validate({"as_of_ns": bad_ts})
        with pytest.raises(ValidationError):
            _make_factor(as_of_ns=bad_ts)
        with pytest.raises(ValidationError):
            _make_factor(known_at_ns=bad_ts)

    for bad_prewall in (None, 0, "false"):
        with pytest.raises(ValidationError):
            cat.CatalystScheduleV1.model_validate(
                {"as_of_ns": PREWALL_NS, "prewall_enforced": bad_prewall}
            )
        with pytest.raises(ValidationError):
            _make_factor(prewall_enforced=bad_prewall)

    pit_safe_any: Any = cat.assert_catalyst_pit_safe
    with pytest.raises(TypeError):
        pit_safe_any(known_at_ns=1.5, as_of_ns=PREWALL_NS, prewall_enforced=True)
    with pytest.raises(TypeError):
        pit_safe_any(known_at_ns=PREWALL_NS, as_of_ns=float(PREWALL_NS), prewall_enforced=True)
    with pytest.raises(TypeError):
        pit_safe_any(known_at_ns=True, as_of_ns=PREWALL_NS, prewall_enforced=True)
    with pytest.raises(TypeError):
        pit_safe_any(known_at_ns=PREWALL_NS, as_of_ns=POSTWALL_NS, prewall_enforced=None)
    with pytest.raises(TypeError):
        pit_safe_any(known_at_ns=PREWALL_NS, as_of_ns=POSTWALL_NS, prewall_enforced=0)


def test_category_counts_rejects_bool_float_and_non_mapping_before_coercion() -> None:
    cit = _make_citation()
    ev = _make_event(citation=cit)

    for bad_counts in (
        {"IPO_SCHEDULE": True},
        {"IPO_SCHEDULE": 1.0},
        {"IPO_SCHEDULE": "1"},
        {"IPO_SCHEDULE": -1},
        {123: 1},
        [("IPO_SCHEDULE", 1)],
    ):
        with pytest.raises(ValidationError):
            cat.CatalystScheduleV1.model_validate(
                {
                    "as_of_ns": PREWALL_NS,
                    "events": (ev,),
                    "citations": (cit,),
                    "category_counts": bad_counts,
                }
            )

    with pytest.raises(ValidationError):
        cat.CatalystScheduleV1(
            as_of_ns=PREWALL_NS,
            events=(),
            citations=(),
            category_counts={"IPO_SCHEDULE": False},
        )


def test_metadata_rejects_non_finite_floats_and_roundtrips_finite_types() -> None:
    for bad_metadata in (
        {"nan": float("nan")},
        {"inf": float("inf")},
        {"ninf": float("-inf")},
        {"   ": 1},
        {1: "bad_key"},
        "not-a-mapping",
    ):
        with pytest.raises(ValidationError):
            _make_event(metadata=bad_metadata)

    ev = _make_event(metadata={"s": "424B4", "i": 180, "f": 1.5, "b": True})
    rt = cat.CatalystEventV1.model_validate_json(ev.model_dump_json())
    assert rt == ev
    assert type(rt.metadata["s"]) is str
    assert type(rt.metadata["i"]) is int
    assert type(rt.metadata["f"]) is float
    assert type(rt.metadata["b"]) is bool


def test_source_url_and_compound_spdx_firewall_hardening() -> None:
    for bad_url in (
        "https://user:pass@example.com/path",
        "https://user@example.com/path",
        "https://example.com/\x00foo",
        "https://example.com/\nfoo",
        "https://example.com/foo bar",
        "https://ab",
        "https://a.",
        "https://.example.com",
        "https://a..b.com",
        "https://",
        "https:///path",
        "https://example.com:99999/path",
        "https://example.com:/path",
    ):
        with pytest.raises(ValidationError):
            _make_citation(source_url=bad_url)

    for good_url in (
        "https://www.sec.gov/edgar/searchedgar/companysearch",
        "http://localhost:8010/adr",
        "http://127.0.0.1:9000/api",
        "https://[::1]:8080/health",
    ):
        assert _make_citation(source_url=good_url).source_url == good_url

    for bad_license in (
        "BSL-1.1 OR MIT",
        "MIT AND (Apache-2.0 OR BSL-1.1)",
        "MIT OR ELv2",
        "Semgrep-Rules-v1.0-Non-OSI",
        "Modified-MIT-Non-OSI OR MIT",
    ):
        with pytest.raises(ValidationError, match="Disallowed SPDX license"):
            _make_citation(spdx_license=bad_license)

    for good_license in (
        "MIT",
        "GPL-3.0-only",
        "MIT OR Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "BSD-3-Clause",
    ):
        assert _make_citation(spdx_license=good_license).spdx_license == good_license


def test_mapping_proxy_model_copy_deepcopy_and_pickle() -> None:
    cit = _make_citation()
    ev = _make_event(citation=cit, metadata={"form": "424B4", "lockup_days": 180})
    sched = cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=(ev,))

    ev_deep_copy = ev.model_copy(deep=True)
    sched_deep_copy = sched.model_copy(deep=True)
    assert ev_deep_copy == ev
    assert sched_deep_copy == sched
    assert isinstance(ev_deep_copy.metadata, MappingProxyType)
    assert isinstance(sched_deep_copy.category_counts, MappingProxyType)
    assert isinstance(sched_deep_copy.events[0].metadata, MappingProxyType)

    raw_update = {"x": 1}
    ev_updated = ev.model_copy(update={"metadata": raw_update})
    raw_update["x"] = 999
    assert isinstance(ev_updated.metadata, MappingProxyType)
    assert dict(ev_updated.metadata) == {"x": 1}
    mutable_upd: Any = ev_updated.metadata
    with pytest.raises(TypeError):
        mutable_upd["y"] = 2

    ev_deep_updated = ev.model_copy(deep=True, update={"metadata": {"x": 2}})
    assert isinstance(ev_deep_updated.metadata, MappingProxyType)
    assert dict(ev_deep_updated.metadata) == {"x": 2}

    sched_updated = sched.model_copy(update={"as_of_ns": PREWALL_NS + 100})
    assert sched_updated.as_of_ns == PREWALL_NS + 100
    assert isinstance(sched_updated.category_counts, MappingProxyType)
    assert dict(sched_updated.category_counts) == {"IPO_SCHEDULE": 1}

    with pytest.raises(ValidationError):
        ev.model_copy(update={"metadata": {"nan": float("nan")}})
    with pytest.raises(ValidationError):
        sched.model_copy(update={"category_counts": {"IPO_SCHEDULE": 99}})

    ev_deepcopy = copy.deepcopy(ev)
    sched_deepcopy = copy.deepcopy(sched)
    assert ev_deepcopy == ev
    assert sched_deepcopy == sched
    assert isinstance(ev_deepcopy.metadata, MappingProxyType)
    assert isinstance(sched_deepcopy.category_counts, MappingProxyType)
    assert isinstance(sched_deepcopy.events[0].metadata, MappingProxyType)

    ev_unpickled = pickle.loads(pickle.dumps(ev))  # noqa: S301
    sched_unpickled = pickle.loads(pickle.dumps(sched))  # noqa: S301
    assert ev_unpickled == ev
    assert sched_unpickled == sched
    assert isinstance(ev_unpickled.metadata, MappingProxyType)
    assert isinstance(sched_unpickled.category_counts, MappingProxyType)
    assert isinstance(sched_unpickled.events[0].metadata, MappingProxyType)
    mutable_unpickled_meta: Any = ev_unpickled.metadata
    with pytest.raises(TypeError):
        mutable_unpickled_meta["tamper"] = 1
    mutable_unpickled_counts: Any = sched_unpickled.category_counts
    with pytest.raises(TypeError):
        mutable_unpickled_counts["IPO_SCHEDULE"] = 99


def test_http_url_ipv6_port_and_tld_hardening() -> None:
    for bad_url in (
        "https://[foo:bar]/path",
        "https://[:::]/path",
        "https://[1:2:3:4:5:6:7:8:9]/path",
        "https://[::ffff:999.999.999.999]/path",
        "https://[::1%25eth0]/path",
        "https://[fe80::1%eth0]/path",
        "https://example.com:080/x",
        "https://[::1]:080/x",
        "https://example.com:0/x",
        "https://example.com:\u0668\u0660/x",
        "https://example.1a/x",
        "https://example.a-b/x",
        "https://example.xn--/x",
        "https://example.xn---/x",
    ):
        with pytest.raises(ValidationError):
            _make_citation(source_url=bad_url)

    for good_url in (
        "https://[::1]/path",
        "https://[2001:db8::1]/path",
        "https://[::ffff:192.0.2.128]/path",
        "https://example.xn--p1ai/x",
        "https://example.xn--vermgensberatung-pwb/x",
    ):
        assert _make_citation(source_url=good_url).source_url == good_url


def test_spdx_license_delimiters_and_upstream_map_firewall() -> None:
    for bad_license in (
        "MIT/BSL-1.1",
        "MIT,BSL-1.1",
        "MIT+BSL-1.1",
        "MIT;BSL-1.1",
        "MIT|BSL-1.1",
        "MIT&BSL-1.1",
        '"BSL-1.1"',
        "BSL-1.1-only",
        "BSL-1.1-or-later",
        "BUSL-1.1",
        "Elastic-2.0",
        "Proprietary",
        "LicenseRef-BSL-1.1",
        "custom",
        "Platform-ToU-Deprecated",
    ):
        with pytest.raises(ValidationError, match="Disallowed SPDX license"):
            _make_citation(spdx_license=bad_license)

    for good_license in (
        "MIT",
        "GPL-3.0-only",
        "Apache-2.0 WITH LLVM-exception",
        "BSD-3-Clause",
        "ISC",
    ):
        assert _make_citation(spdx_license=good_license).spdx_license == good_license


def test_validated_model_copy_across_all_five_contracts() -> None:
    cit = _make_citation()
    ev = _make_event(citation=cit)
    sched = cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=(ev,))
    factor = _make_factor()
    peer = _make_peer_record()

    # deep=True succeeds and preserves equality across all 5 contracts
    assert cit.model_copy(deep=True) == cit
    assert ev.model_copy(deep=True) == ev
    assert sched.model_copy(deep=True) == sched
    assert factor.model_copy(deep=True) == factor
    assert peer.model_copy(deep=True) == peer

    # Valid updates succeed and enforce normalization/validation
    assert cit.model_copy(update={"spdx_license": "ISC"}).spdx_license == "ISC"
    assert ev.model_copy(update={"symbol": " aapl "}).symbol == "AAPL"
    assert sched.model_copy(update={"as_of_ns": PREWALL_NS + 10}).as_of_ns == PREWALL_NS + 10
    assert factor.model_copy(
        update={"auto_leverage_multiplier_cap": Decimal("1.75")}
    ).auto_leverage_multiplier_cap == Decimal("1.75")
    assert peer.model_copy(update={"resolution_status": "PINNED"}).resolution_status == "PINNED"

    # Non-Mapping update rejected cleanly
    bad_update: Any = "not-a-mapping"
    for model_obj in (cit, ev, sched, factor, peer):
        with pytest.raises(TypeError, match="Mapping"):
            model_obj.model_copy(update=bad_update)

    # Validation invariants enforced on UpstreamCitationV1, CatalystEventV1, CatalystScheduleV1
    with pytest.raises(ValidationError, match="Disallowed SPDX license"):
        cit.model_copy(update={"spdx_license": "BSL-1.1"})
    with pytest.raises(ValidationError):
        cit.model_copy(update={"source_url": "javascript:alert(1)"})
    with pytest.raises(ValidationError):
        ev.model_copy(update={"known_at_ns": -5})
    with pytest.raises(ValidationError, match="Post-wall"):
        sched.model_copy(update={"as_of_ns": POSTWALL_NS})

    # Validation invariants enforced on PrePlannedCatalystFactorV1
    with pytest.raises(ValidationError, match="Post-wall"):
        factor.model_copy(update={"as_of_ns": POSTWALL_NS})
    with pytest.raises(ValidationError, match="PIT lookahead violation"):
        factor.model_copy(update={"known_at_ns": factor.as_of_ns + 1})
    with pytest.raises(ValidationError):
        factor.model_copy(update={"auto_leverage_multiplier_cap": Decimal("99.00")})

    # Validation invariants enforced on PeerResolutionRecordV1
    with pytest.raises(ValidationError):
        peer.model_copy(update={"citation_ids": ()})


def test_schedule_model_copy_events_recomputes_derived_fields() -> None:
    cit1 = _make_citation(citation_id="cit-1")
    cit2 = _make_citation(citation_id="cit-2", source_name="FDA openFDA")
    ev1 = _make_event(
        event_id="ev-1",
        category=cat.CatalystCategory.IPO_SCHEDULE,
        citation=cit1,
    )
    ev2 = _make_event(
        event_id="ev-2",
        category=cat.CatalystCategory.FDA_CATALYST,
        citation=cit2,
    )
    sched = cat.CatalystScheduleV1(as_of_ns=PREWALL_NS, events=(ev1, ev2))

    # Filtering down to ev1 recomputes category_counts and deduplicated citations cleanly
    filtered = sched.model_copy(update={"events": (ev1,)})
    assert dict(filtered.category_counts) == {"IPO_SCHEDULE": 1}
    assert filtered.citations == (cit1,)
    assert isinstance(filtered.category_counts, MappingProxyType)

    # Clearing events to empty tuple recomputes empty counts and citations
    cleared = sched.model_copy(update={"events": ()})
    assert dict(cleared.category_counts) == {}
    assert cleared.citations == ()
    assert isinstance(cleared.category_counts, MappingProxyType)

    # deep=True with updated events also recomputes cleanly
    filtered_deep = sched.model_copy(deep=True, update={"events": (ev2,)})
    assert dict(filtered_deep.category_counts) == {"FDA_CATALYST": 1}
    assert filtered_deep.citations == (cit2,)

    # Explicit mismatched category_counts or citations still fail closed
    with pytest.raises(ValidationError, match="category_counts mismatch"):
        sched.model_copy(update={"events": (ev1,), "category_counts": {"IPO_SCHEDULE": 99}})
    with pytest.raises(ValidationError, match="missing citation_id"):
        sched.model_copy(update={"events": (ev1, ev2), "citations": (cit1,)})
