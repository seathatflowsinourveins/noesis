"""Live tier model tests: venue order intents, tier grants and fail-closed live venues."""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import itertools
import json
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import wait as futures_wait
from datetime import UTC, datetime, timedelta, tzinfo
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, get_args
from unittest import mock
from uuid import uuid4

import duckdb
import pytest
from alpaca.common.enums import BaseURL
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, OrderStatus, OrderType, TimeInForce
from alpaca.trading.requests import (
    GetOrderByIdRequest,
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopLimitOrderRequest,
    StopOrderRequest,
    TrailingStopOrderRequest,
)
from hypothesis import HealthCheck, event, example, given, settings
from hypothesis import strategies as st
from tests.alpaca_sim import (
    MOVER_ADMISSION_EVIDENCE,
    MUTATING,
    SIM_SESSIONS,
    FaultInjectingAlpacaSim,
)

from tier0_sota import risk
from tier0_sota.engine import (
    EXECUTION_VENUE_PROFILES,
    FORBIDDEN_LIVE_IBKR_PORTS,
    LIVE_TIERED_VENUE_ID,
    LIVE_VENUE_INTENT_GRANTS,
    REENTRY_MAX_ATTEMPTS_PER_SESSION,
    REGIME_FLIP_MIN_GENERATIONS,
    REGIME_FLIP_MIN_SECONDS,
    VenueOrderIntent,
    build_ibkr_paper_connection_spec,
    build_venue_order_handle_spec,
    compute_non_noise_min_trail_spec,
    inspect_venue_capability,
    validate_venue_order_capability,
)
from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf
from tier0_sota.tv.bridge import PresetOrigin

# No test in this module may see a live-looking key in the environment or open an off-host socket.
pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_INTENTS: tuple[VenueOrderIntent, ...] = get_args(VenueOrderIntent)
_TIERED_INTENTS = ("READ_ONLY", "PROTECTIVE", "OWNER_LINEAGE_ENTRY", "OPERATOR_CONFIRMED_ENTRY")
_FLAG_COMBOS = tuple(itertools.product((False, True), repeat=2))
_PAPER_VENUES = tuple(v for v, p in EXECUTION_VENUE_PROFILES.items() if p.environment == "PAPER")
_LIVE_VENUES = tuple(v for v, p in EXECUTION_VENUE_PROFILES.items() if p.environment == "LIVE")
_STILL_REFUSED_LIVE_VENUES = ("IBKR_LIVE_3000", "ALPACA_LIVE_ELITE_SMART_ROUTER")
_LIVE_IBKR_PORTS = (4001, 7496, 8796, 8798)
_IBKR_PAPER_SPEC = "build_ibkr_paper_connection_spec"
_HARD_REFUSED_REASON = "LIVE execution hard-refused (live_execution_enabled=False)"
_NO_LIVE_TIERS = {
    "tier1_protective": False,
    "tier2_operator_confirmed": False,
    "tier3_autonomous_default": False,
}
_ADDED_KEYS = ("authorized_intents", "live_tiers")
_LEGACY_CAPABILITY_KEYS = (
    "venue_id",
    "broker",
    "environment",
    "routing_tier",
    "max_rpm",
    "max_rps",
    "live_execution_enabled",
    "supports_extended_overnight_24x5",
    "allowed",
    "capability_ok",
    "executable_now",
    "reasons",
    "exit_reserve_rpm",
    "active_entry_rpm",
)
_LEGACY_HANDLE_SPEC_KEYS = (
    "schema_version",
    "venue_profile",
    "broker",
    "environment",
    "routing_tier",
    "max_rpm",
    "max_rps",
    "entry_modify_rpm_budget",
    "exit_reserve_rpm",
    "min_exit_reserve_fraction",
    "max_concurrent_trailed_positions",
    "trailing_modify_cadence_secs",
    "session",
    "trailing_schedule",
    "session_order_mode",
    "limit_collar_bps",
    "initial_max_loss_pct",
    "max_notional_scale",
    "outside_rth",
    "supports_native_trailing",
    "supports_extended_overnight_24x5",
    "supports_dma",
    "supports_twap",
    "supports_vwap",
    "order_flow_classification",
    "reg_nms_covered",
    "nautilus_submit_rate",
    "nautilus_modify_rate",
    "paper_only",
    "live_execution_enabled",
    "executable_now",
)


def _assert_refused(venue_id: str, **kwargs: Any) -> None:
    """A refusal is the pre-tier-model PermissionError text, quoting the caller's venue id."""
    with pytest.raises(PermissionError) as exc:
        validate_venue_order_capability(venue_id, **kwargs)
    assert str(exc.value) == f"Refused live profile {venue_id!r}: live_execution_enabled=False"


def test_venue_intent_matrix_default_refuses_and_tiers_grant() -> None:
    # Constants: five intents, one tiered venue, tiers 1-2 as its only standing grants.
    assert get_args(VenueOrderIntent) == (*_TIERED_INTENTS, "AUTONOMOUS_ENTRY")
    assert LIVE_TIERED_VENUE_ID == "ALPACA_LIVE_PRO_LINE_1000"
    assert dict(LIVE_VENUE_INTENT_GRANTS) == {LIVE_TIERED_VENUE_ID: frozenset(_TIERED_INTENTS)}
    assert all("AUTONOMOUS_ENTRY" not in granted for granted in LIVE_VENUE_INTENT_GRANTS.values())
    grants_any: Any = LIVE_VENUE_INTENT_GRANTS
    for venue_id in (LIVE_TIERED_VENUE_ID, "IBKR_LIVE_3000"):
        with pytest.raises(TypeError):
            grants_any[venue_id] = frozenset(_INTENTS)
    assert REENTRY_MAX_ATTEMPTS_PER_SESSION == 3
    assert (REGIME_FLIP_MIN_GENERATIONS, REGIME_FLIP_MIN_SECONDS) == (3, 180)
    trail = compute_non_noise_min_trail_spec(
        symbol="AAPL", entry_price="100.00", side="LONG", session="RTH", natr_pct="0.03"
    )
    lifted = trail["rapid_reentry_policy"]["reentry_max_attempts_per_session"]
    assert lifted == REENTRY_MAX_ATTEMPTS_PER_SESSION
    assert all(p.live_execution_enabled is False for p in EXECUTION_VENUE_PROFILES.values())
    tiered = EXECUTION_VENUE_PROFILES[LIVE_TIERED_VENUE_ID]
    assert tiered.environment == "LIVE"
    assert set(_LIVE_VENUES) == {LIVE_TIERED_VENUE_ID, *_STILL_REFUSED_LIVE_VENUES}

    # Default refuses: an intent-less call is AUTONOMOUS_ENTRY without opt-in or merit, so every
    # LIVE venue refuses it with the existing text. One flag alone never unlocks tier 3.
    for venue_id in _LIVE_VENUES:
        _assert_refused(venue_id)
        _assert_refused(venue_id, intent="AUTONOMOUS_ENTRY")
        for one_flag in ({"autonomous_opt_in": True}, {"leg_merit": True}):
            _assert_refused(venue_id, **one_flag)
            _assert_refused(venue_id, intent="AUTONOMOUS_ENTRY", **one_flag)
    _assert_refused(" alpaca_live_pro_line_1000 ")

    # Tiers grant: the four standing intents return the registry profile on the tiered venue,
    # whatever the tier-3 flags say, and the profile itself stays live_execution_enabled=False.
    for intent in _TIERED_INTENTS:
        for opt_in, merit in _FLAG_COMBOS:
            got = validate_venue_order_capability(
                LIVE_TIERED_VENUE_ID, intent=intent, autonomous_opt_in=opt_in, leg_merit=merit
            )
            assert got is tiered and got.live_execution_enabled is False
    normalised = validate_venue_order_capability(" alpaca_live_pro_line_1000 ", intent="PROTECTIVE")
    assert normalised is tiered

    # Tier 3: AUTONOMOUS_ENTRY needs the owner opt-in AND the leg's merit, both literally True.
    explicit = validate_venue_order_capability(
        LIVE_TIERED_VENUE_ID, intent="AUTONOMOUS_ENTRY", autonomous_opt_in=True, leg_merit=True
    )
    implicit = validate_venue_order_capability(
        LIVE_TIERED_VENUE_ID, autonomous_opt_in=True, leg_merit=True
    )
    assert explicit is tiered and implicit is tiered
    assert tiered.live_execution_enabled is False
    for truthy in (1, "true", "false", [True], object()):
        _assert_refused(LIVE_TIERED_VENUE_ID, autonomous_opt_in=truthy, leg_merit=True)
        _assert_refused(LIVE_TIERED_VENUE_ID, autonomous_opt_in=True, leg_merit=truthy)

    # An intent outside the five is never granted on LIVE, even with both tier-3 flags set.
    for bogus in ("", "protective", "PROTECTIVE ", "ENTRY", None, 1, ["PROTECTIVE"]):
        _assert_refused(LIVE_TIERED_VENUE_ID, intent=bogus)
        _assert_refused(LIVE_TIERED_VENUE_ID, intent=bogus, autonomous_opt_in=True, leg_merit=True)

    # A granted intent does not skip the capability check (ValueError first, as before).
    with pytest.raises(ValueError, match="algo=DMA unsupported on ALPACA_PRO_LINE_HELD"):
        validate_venue_order_capability(LIVE_TIERED_VENUE_ID, intent="PROTECTIVE", algo="DMA")
    with pytest.raises(ValueError, match=r"requested_rpm=1001 outside \(0, 1000\]"):
        validate_venue_order_capability(
            LIVE_TIERED_VENUE_ID, intent="PROTECTIVE", requested_rpm=1001
        )
    with pytest.raises(ValueError, match="24/5 overnight session unsupported"):
        validate_venue_order_capability(
            LIVE_TIERED_VENUE_ID,
            intent="AUTONOMOUS_ENTRY",
            autonomous_opt_in=True,
            leg_merit=True,
            require_24x5_overnight=True,
        )
    in_budget = validate_venue_order_capability(
        LIVE_TIERED_VENUE_ID, intent="PROTECTIVE", requested_rpm=1000
    )
    assert in_budget is tiered
    with pytest.raises(ValueError, match="Unknown execution venue profile"):
        validate_venue_order_capability("UNKNOWN_VENUE", intent="PROTECTIVE")

    # PAPER: as before the tier model, for every intent and flag combination.
    assert len(_PAPER_VENUES) == 3
    for venue_id in _PAPER_VENUES:
        prof = validate_venue_order_capability(venue_id)
        assert prof is EXECUTION_VENUE_PROFILES[venue_id]
        for intent in _INTENTS:
            for opt_in, merit in _FLAG_COMBOS:
                got = validate_venue_order_capability(
                    venue_id, intent=intent, autonomous_opt_in=opt_in, leg_merit=merit
                )
                assert got is prof
    with pytest.raises(ValueError, match="algo=DMA unsupported on ALPACA_PAPER_STANDARD"):
        validate_venue_order_capability("ALPACA_PAPER_200", intent="PROTECTIVE", algo="DMA")

    # Inspection and order-handle documents: every existing key, value and reason string stays;
    # the two additive keys come last and describe what validate() accepts with both flags False.
    for venue_id, prof in EXECUTION_VENUE_PROFILES.items():
        is_paper = prof.environment == "PAPER"
        is_tiered = venue_id == LIVE_TIERED_VENUE_ID
        expected_intents = (
            sorted(_INTENTS)
            if is_paper
            else sorted(LIVE_VENUE_INTENT_GRANTS.get(venue_id, frozenset()))
        )
        expected_tiers = {
            "tier1_protective": is_tiered,
            "tier2_operator_confirmed": is_tiered,
            "tier3_autonomous_default": False,
        }
        cap = inspect_venue_capability(venue_id)
        spec = build_venue_order_handle_spec(venue_id, "RTH", "baseline")
        assert tuple(cap) == _LEGACY_CAPABILITY_KEYS + _ADDED_KEYS
        assert tuple(spec) == _LEGACY_HANDLE_SPEC_KEYS + _ADDED_KEYS
        assert cap["capability_ok"] is True
        assert cap["allowed"] is is_paper and cap["executable_now"] is is_paper
        expected_reason = (
            "LIVE Tier 3 autonomous entry refused "
            "(live_execution_enabled=False; Tiers 1-2 granted via ADR-0029)"
            if is_tiered
            else _HARD_REFUSED_REASON
        )
        assert cap["reasons"] == ([] if is_paper else [expected_reason])
        assert cap["live_execution_enabled"] is False
        assert spec["paper_only"] is is_paper and spec["executable_now"] is is_paper
        assert spec["live_execution_enabled"] is False
        for doc in (cap, spec):
            assert doc["authorized_intents"] == expected_intents
            assert doc["live_tiers"] == expected_tiers
            assert all(type(flag) is bool for flag in doc["live_tiers"].values())
            assert json.loads(json.dumps(doc)) == doc
        for intent in _INTENTS:
            intent_cap = inspect_venue_capability(venue_id, intent=intent)
            if intent in cap["authorized_intents"]:
                assert validate_venue_order_capability(venue_id, intent=intent) is prof
                assert intent_cap["allowed"] is True and intent_cap["executable_now"] is True
                assert intent_cap["reasons"] == []
            else:
                _assert_refused(venue_id, intent=intent)
                assert intent_cap["allowed"] is False and intent_cap["executable_now"] is False

        # Each call returns fresh containers: a caller mutating one cannot widen the next.
        for doc in (cap, spec):
            doc["authorized_intents"].append("AUTONOMOUS_ENTRY")
            doc["live_tiers"]["tier3_autonomous_default"] = True
        for fresh in (inspect_venue_capability(venue_id), build_venue_order_handle_spec(venue_id)):
            assert fresh["authorized_intents"] == expected_intents
            assert fresh["live_tiers"] == expected_tiers

    tiered_cap = inspect_venue_capability(LIVE_TIERED_VENUE_ID)
    assert tiered_cap["authorized_intents"] == sorted(_TIERED_INTENTS)
    assert (tiered_cap["max_rpm"], tiered_cap["active_entry_rpm"]) == (1000, 900)
    assert tiered_cap["exit_reserve_rpm"] == 100
    # Tier 3 inspect alignment: granted iff autonomous_opt_in=True AND leg_merit=True.
    t3_cap = inspect_venue_capability(
        LIVE_TIERED_VENUE_ID,
        intent="AUTONOMOUS_ENTRY",
        autonomous_opt_in=True,
        leg_merit=True,
    )
    assert t3_cap["allowed"] is True and t3_cap["executable_now"] is True
    assert t3_cap["reasons"] == []
    # Call-specific capability findings do not change the venue-level intent view.
    dma_cap = inspect_venue_capability(LIVE_TIERED_VENUE_ID, algo="DMA")
    assert dma_cap["capability_ok"] is False and dma_cap["allowed"] is False
    assert dma_cap["reasons"] == [
        "algo=DMA unsupported on ALPACA_PRO_LINE_HELD",
        "LIVE Tier 3 autonomous entry refused "
        "(live_execution_enabled=False; Tiers 1-2 granted via ADR-0029)",
    ]
    assert dma_cap["authorized_intents"] == tiered_cap["authorized_intents"]
    assert dma_cap["live_tiers"] == tiered_cap["live_tiers"]


@pytest.mark.parametrize(
    ("target", "kwargs"),
    [
        *(
            pytest.param(
                venue_id,
                {"intent": intent, "autonomous_opt_in": opt_in, "leg_merit": merit},
                id=f"{venue_id}-{intent}-optin{int(opt_in)}-merit{int(merit)}",
            )
            for venue_id in _STILL_REFUSED_LIVE_VENUES
            for intent in _INTENTS
            for opt_in, merit in _FLAG_COMBOS
        ),
        *(
            pytest.param(_IBKR_PAPER_SPEC, {"port": port}, id=f"ibkr-paper-spec-live-port-{port}")
            for port in _LIVE_IBKR_PORTS
        ),
    ],
)
def test_only_alpaca_live_pro_line_is_unlockable(target: str, kwargs: dict[str, Any]) -> None:
    # The parametrised names are the whole refused surface, cross-checked against the registry.
    registry_refused = {v for v in _LIVE_VENUES if v != LIVE_TIERED_VENUE_ID}
    assert registry_refused == set(_STILL_REFUSED_LIVE_VENUES)
    assert set(LIVE_VENUE_INTENT_GRANTS) == {LIVE_TIERED_VENUE_ID}
    assert frozenset(_LIVE_IBKR_PORTS) == FORBIDDEN_LIVE_IBKR_PORTS
    assert len(FORBIDDEN_LIVE_IBKR_PORTS) == 4

    if target == _IBKR_PAPER_SPEC:
        port = kwargs["port"]
        with pytest.raises(ValueError, match=f"Refused IBKR port {port};"):
            build_ibkr_paper_connection_spec(port=port)
        with pytest.raises(ValueError, match=f"Refused IBKR port {port};"):
            build_ibkr_paper_connection_spec(host="127.0.0.1", port=port, client_id=7)
        for paper_port in (4002, 7497):
            paper_spec = build_ibkr_paper_connection_spec(port=paper_port)
            assert paper_spec["port"] == paper_port and paper_spec["paper_only"] is True
            assert paper_spec["live_execution_enabled"] is False
        return

    # A still-refused LIVE venue refuses this intent and flag combination, also without an
    # explicit intent and also when the request stays inside the venue's capability envelope.
    flags = {k: v for k, v in kwargs.items() if k != "intent"}
    assert target not in LIVE_VENUE_INTENT_GRANTS
    _assert_refused(target, **kwargs)
    _assert_refused(target, **flags)
    _assert_refused(target, requested_rpm=1, **kwargs)
    cap = inspect_venue_capability(target)
    spec = build_venue_order_handle_spec(target)
    assert cap["allowed"] is False and cap["executable_now"] is False
    assert cap["reasons"] == [_HARD_REFUSED_REASON]
    assert spec["executable_now"] is False and spec["paper_only"] is False
    for doc in (cap, spec):
        assert doc["live_execution_enabled"] is False
        assert doc["authorized_intents"] == []
        assert doc["live_tiers"] == _NO_LIVE_TIERS

    # The same request on the tiered venue is the only one that can return, and only by its tier.
    tiered = EXECUTION_VENUE_PROFILES[LIVE_TIERED_VENUE_ID]
    tier3 = flags["autonomous_opt_in"] and flags["leg_merit"]
    if kwargs["intent"] in LIVE_VENUE_INTENT_GRANTS[LIVE_TIERED_VENUE_ID] or tier3:
        assert validate_venue_order_capability(LIVE_TIERED_VENUE_ID, **kwargs) is tiered
    else:
        _assert_refused(LIVE_TIERED_VENUE_ID, **kwargs)


# ------------------------------------------------------------ live lane and broker choke point

_LIVE_ACCOUNT = "ALPACA_LIVE1"
_PAPER_ONLY_REFUSAL = "Refused non-paper execution; paper_only=True required."
# Obviously fake credentials with the real prefix convention. They never enter the environment.
_FAKE_LIVE_KEY_ID = "AK" + "LANETEST" * 2 + "99"
_FAKE_PAPER_KEY_ID = "PK" + _FAKE_LIVE_KEY_ID[2:]
_FAKE_KEY_VALUE = "lane-test-" * 4
_LIVE_CREDENTIAL_NAMES = ("ALPACA_LIVE_API_KEY", "ALPACA_LIVE_SECRET_KEY")
_LANE_SESSIONS = ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT")
_ENTRY_INTENTS = ("OWNER_LINEAGE_ENTRY", "OPERATOR_CONFIRMED_ENTRY", "AUTONOMOUS_ENTRY")
_BROKER_MUTATIONS = frozenset(
    {
        "submit_order",
        "replace_order_by_id",
        "cancel_order_by_id",
        "cancel_orders",
        "close_position",
        "close_all_positions",
    }
)
_CHOKE_POINT_METHODS = frozenset(
    {"broker_submit", "broker_replace", "broker_cancel", "broker_flatten"}
)
_TIER_LEDGER_COLUMNS = {
    "entry_authority": "VARCHAR",
    "lineage_root_id": "VARCHAR",
    "lineage_parent_id": "VARCHAR",
    "lineage_depth": "INTEGER",
    "entry_qty": "DECIMAL(18,6)",
    "close_cause": "VARCHAR",
    "macro_regime": "INTEGER",
    "adoption_anchor_price": "DECIMAL(18,6)",
}
_TIER_LEDGER_SELECT = (
    "SELECT entry_authority, lineage_root_id, lineage_parent_id, lineage_depth, entry_qty, "
    "close_cause, macro_regime, adoption_anchor_price FROM paper_entry_decisions "
    "WHERE client_order_id = ?"
)
_PROPERTY = settings(
    max_examples=80,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _live_sim(**kwargs: Any) -> FaultInjectingAlpacaSim:
    return FaultInjectingAlpacaSim(paper=False, **kwargs)


def _live_lane(directory: Path, client: Any = None, **overrides: Any) -> pf.AlpacaPaperLane:
    kwargs: dict[str, Any] = {"paper_only": False, "venue_profile": LIVE_TIERED_VENUE_ID}
    kwargs.update(overrides)
    broker = _live_sim() if client is None else client
    return pf.AlpacaPaperLane(_LIVE_ACCOUNT, directory, broker, pf.CrossLaneSymbolLock(), **kwargs)


def _paper_lane(directory: Path, client: Any = None, **overrides: Any) -> pf.AlpacaPaperLane:
    broker = FaultInjectingAlpacaSim() if client is None else client
    return pf.AlpacaPaperLane(
        "ALPACA_PA1", directory, broker, pf.CrossLaneSymbolLock(), **overrides
    )


def _assert_paper_only_refusal(build: Callable[[], object]) -> PermissionError:
    """The refusal is the pre-tier-model text of the lane, whatever the reason behind it."""
    with pytest.raises(PermissionError) as refusal:
        build()
    assert str(refusal.value) == _PAPER_ONLY_REFUSAL
    return refusal.value


def _sell_stop(symbol: str, qty: int, stop_price: float) -> StopOrderRequest:
    return StopOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.SELL,
        time_in_force=TimeInForce.GTC,
        stop_price=stop_price,
    )


def _budget_slots_used(lane: pf.AlpacaPaperLane) -> int:
    return len(lane.rate_budget._timestamps)


def _saturate_entry_budget(lane: pf.AlpacaPaperLane, now_s: float) -> None:
    budget = lane.rate_budget
    for _ in range(budget.max_rpm - budget.exit_reserve_rpm):
        assert budget.try_consume(now_s, is_exit=False) is True
    assert budget.try_consume(now_s, is_exit=False) is False


def _tier_ledger_row(lane: pf.AlpacaPaperLane, client_order_id: str) -> tuple[Any, ...] | None:
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        return db.execute(_TIER_LEDGER_SELECT, [client_order_id]).fetchone()


def test_live_lane_construction_discriminator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Profiles: one live lane account, disjoint from the paper lanes, sized by risk.py's own
    # keyword defaults. A profile above a default is refused at import and at construction.
    sizing = inspect.signature(risk.size_position_by_risk).parameters
    assert set(pf.ALPACA_LIVE_LANE_PROFILES) == {_LIVE_ACCOUNT}
    assert set(pf.ALPACA_LANE_PROFILES) == {"ALPACA_PA1", "ALPACA_PA2", "ALPACA_PA3"}
    profile = pf.ALPACA_LIVE_LANE_PROFILES[_LIVE_ACCOUNT]
    assert profile["lane_id"] == "LV1_LOSSLESS_TRAIL"
    for name in ("risk_per_trade_pct", "max_notional_pct"):
        assert type(profile[name]) is Decimal and profile[name] == sizing[name].default
        with monkeypatch.context() as patched:
            patched.setitem(profile, name, sizing[name].default + Decimal("0.0001"))
            with pytest.raises(ValueError, match=f"{name}=.* outside"):
                pf._assert_live_lane_profiles_within_risk_defaults()
            cause = _assert_paper_only_refusal(lambda: _live_lane(tmp_path / "wide")).__cause__
            assert isinstance(cause, ValueError)
    pf._assert_live_lane_profiles_within_risk_defaults()

    # A live lane: live lane account + paper_only=False + the tiered venue + a live client.
    sim = _live_sim()
    lane = _live_lane(tmp_path, sim, venue_profile=" alpaca_live_pro_line_1000 ")
    assert lane.environment == "LIVE" and lane.paper_only is False
    assert lane.live_execution_enabled is False and lane.equity_verified_at is None
    assert lane.venue_profile == LIVE_TIERED_VENUE_ID and lane.trading_client is sim
    assert lane.profile is profile and lane.breaker.allow_entry() is True
    assert (lane.rate_budget.max_rpm, lane.rate_budget.exit_reserve_rpm) == (1000, 100)
    lane.assert_integrity()
    spec = lane.order_handle_spec()
    assert spec["venue_profile"] == LIVE_TIERED_VENUE_ID and spec["account"] == _LIVE_ACCOUNT
    assert spec["lane_id"] == "LV1_LOSSLESS_TRAIL" and spec["executable_now"] is False
    assert spec["effective_entry_modify_rpm_budget"] == 900
    status = lane.write_status(equity=50_000.0, session="RTH", open_positions_count=0)
    assert status["schema_version"] == "tier0.alpaca-live-lane.v1"
    assert status["paper_only"] is False and status["live_execution_enabled"] is False
    assert status["endpoint"] == BaseURL.TRADING_LIVE.value != pf.PAPER_ALPACA_ENDPOINT
    assert json.loads(lane.status_path.read_text("utf-8"))["account_alias"] == _LIVE_ACCOUNT
    assert sim.call_log == []  # building, checking and describing a lane never calls the broker

    # live_execution_enabled keeps one meaning on a live lane: the owner's tier-3 opt-in.
    opted_in = _live_lane(tmp_path / "opt-in", live_execution_enabled=True)
    assert opted_in.live_execution_enabled is True
    assert opted_in.write_status()["live_execution_enabled"] is True
    for not_a_bool in (1, "true", None):
        _assert_paper_only_refusal(
            lambda flag=not_a_bool: _live_lane(tmp_path, live_execution_enabled=flag)
        )

    # Every other combination is refused with the existing text.
    paper_sim = FaultInjectingAlpacaSim()
    cause = _assert_paper_only_refusal(lambda: _live_lane(tmp_path, paper_sim)).__cause__
    assert isinstance(cause, PermissionError) and "non-live trading client" in str(cause)
    for wrong_venue in ("", "ALPACA_PAPER_1000", "IBKR_PAPER_4002", *_STILL_REFUSED_LIVE_VENUES):
        _assert_paper_only_refusal(lambda vp=wrong_venue: _live_lane(tmp_path, venue_profile=vp))
    for not_a_live_client in (
        SimpleNamespace(),
        SimpleNamespace(_sandbox=False),
        pf._K4MockPaperAlpacaClient(account=_LIVE_ACCOUNT),
    ):
        _assert_paper_only_refusal(lambda c=not_a_live_client: _live_lane(tmp_path, c))
    for not_a_live_account in (*pf.ALPACA_LANE_PROFILES, "ALPACA_LIVE2", pf.IBKR_PAPER_ACCOUNT):
        for client in (_live_sim(), paper_sim):
            _assert_paper_only_refusal(
                lambda a=not_a_live_account, c=client: pf.AlpacaPaperLane(
                    a,
                    tmp_path,
                    c,
                    pf.CrossLaneSymbolLock(),
                    paper_only=False,
                    venue_profile=LIVE_TIERED_VENUE_ID,
                )
            )
    with pytest.raises(ValueError, match=r"requested_rpm=1001 outside \(0, 1000\]"):
        _live_lane(tmp_path, rate_budget=risk.ProtectiveExitRateBudget(1001))
    assert (
        _live_lane(tmp_path, rate_budget=risk.ProtectiveExitRateBudget(600)).rate_budget.max_rpm
        == 600
    )

    # The paper path is today's: a live lane account is no paper lane, and a paper lane refuses
    # a live client, the tier-3 flag and the tiered venue.
    for client in (paper_sim, _live_sim()):
        with pytest.raises(ValueError, match="Unsupported Alpaca Paper lane"):
            pf.AlpacaPaperLane(_LIVE_ACCOUNT, tmp_path, client, pf.CrossLaneSymbolLock())
    with pytest.raises(PermissionError, match="non-paper trading client"):
        _paper_lane(tmp_path, _live_sim())
    _assert_paper_only_refusal(lambda: _paper_lane(tmp_path, live_execution_enabled=True))
    with pytest.raises(PermissionError, match="live_execution_enabled=False"):
        _paper_lane(tmp_path, venue_profile=LIVE_TIERED_VENUE_ID)

    # The live client check is positive: alpaca-py's own live endpoint, no override, a live key
    # id. A refusal never quotes a credential.
    pf._assert_live_trading_client(sim)
    pf._assert_live_trading_client(TradingClient(_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE, paper=False))
    live_url = str(BaseURL.TRADING_LIVE.value)
    live_shape: dict[str, Any] = {"_sandbox": False, "_base_url": BaseURL.TRADING_LIVE}
    for refused in (
        paper_sim,
        TradingClient(_FAKE_PAPER_KEY_ID, _FAKE_KEY_VALUE, paper=True),
        TradingClient(_FAKE_PAPER_KEY_ID, _FAKE_KEY_VALUE, paper=False),
        TradingClient(_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE, paper=True, url_override=live_url),
        TradingClient(
            _FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE, paper=False, url_override="http://127.0.0.1:9"
        ),
        SimpleNamespace(**live_shape),
        SimpleNamespace(**live_shape, _api_key=_FAKE_LIVE_KEY_ID, paper=True),
        SimpleNamespace(**live_shape, _api_key=_FAKE_LIVE_KEY_ID, url_override="http://x.test"),
        SimpleNamespace(_sandbox=False, _api_key=_FAKE_LIVE_KEY_ID),
    ):
        with pytest.raises(PermissionError) as refusal:
            pf._assert_live_trading_client(refused)
        assert _FAKE_LIVE_KEY_ID not in str(refusal.value)
        assert _FAKE_PAPER_KEY_ID not in str(refusal.value)
        assert _FAKE_KEY_VALUE not in str(refusal.value)

    # assert_integrity re-runs the discriminator: a lane that is no longer what it was built as
    # is refused on every path, the protective ones included, before any broker call.
    for attr, tampered in (
        ("paper_only", True),
        ("venue_profile", "ALPACA_PAPER_1000"),
        ("trading_client", paper_sim),
    ):
        with monkeypatch.context() as patched:
            patched.setattr(lane, attr, tampered)
            _assert_paper_only_refusal(lane.assert_integrity)
            _assert_paper_only_refusal(lambda: lane.broker_cancel("no-such-order"))
            _assert_paper_only_refusal(lane.broker_flatten)
            assert lane.entry_hold_reason("OPERATOR_CONFIRMED_ENTRY") == "HOLD_LANE_INTEGRITY"
        lane.assert_integrity()
    paper_lane = _paper_lane(tmp_path / "paper", paper_sim)
    assert paper_lane.environment == "PAPER" and paper_lane.equity_verified_at is None
    paper_lane.assert_integrity()
    for attr, tampered in (("paper_only", False), ("live_execution_enabled", True)):
        with monkeypatch.context() as patched:
            patched.setattr(paper_lane, attr, tampered)
            _assert_paper_only_refusal(paper_lane.assert_integrity)
            _assert_paper_only_refusal(paper_lane.sync_broker_fills_and_status)
            _assert_paper_only_refusal(
                lambda: paper_lane.submit_guarded_entry(
                    symbol="NVDA", side="LONG", ref_price=Decimal("100.00")
                )
            )
        paper_lane.assert_integrity()
    assert sim.call_log == [] and paper_sim.call_log == []

    # Entry-side state is not lane integrity. An unverified equity, a sizing profile beyond the
    # risk defaults or a tier-3 flag that is not a real bool each hold every live entry, and
    # none of them stops a protective order from reaching the broker.
    sim.open_position("NVDA", 10, "100.00")
    not_timestamps: tuple[Any, ...] = (None, True, 0.0, -1.0, float("nan"), float("inf"), "17e8")
    for not_a_timestamp in not_timestamps:
        lane.equity_verified_at = not_a_timestamp
        held = lane.entry_hold_reason("OPERATOR_CONFIRMED_ENTRY")
        assert held == "HOLD_LIVE_EQUITY_UNVERIFIED"
    lane.equity_verified_at = 1.0
    assert lane.entry_hold_reason("OPERATOR_CONFIRMED_ENTRY") is None
    with monkeypatch.context() as patched:
        patched.setitem(profile, "max_notional_pct", Decimal("0.75"))
        held = lane.entry_hold_reason("OPERATOR_CONFIRMED_ENTRY")
        assert held == "HOLD_LIVE_PROFILE_OUTSIDE_RISK_DEFAULTS"
        lane.assert_integrity()
        stop = lane.broker_submit(_sell_stop("NVDA", 10, 98.0), intent="PROTECTIVE")
    with monkeypatch.context() as patched:
        patched.setattr(lane, "live_execution_enabled", "true")
        for entry_intent in _ENTRY_INTENTS:
            assert lane.entry_hold_reason(entry_intent, leg_merit=True) == "HOLD_TIER_FLAG_NOT_BOOL"
        assert lane.write_status()["live_execution_enabled"] is False
        lane.assert_integrity()
        lane.broker_cancel(stop.id)
    assert lane.entry_hold_reason("OPERATOR_CONFIRMED_ENTRY") is None
    assert [call.name for call in sim.call_log] == ["submit_order", "cancel_order_by_id"]


def test_live_credentials_resolve_from_env_names_and_one_client_build_site(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key_name, value_name = _LIVE_CREDENTIAL_NAMES
    good_env = {key_name: f" {_FAKE_LIVE_KEY_ID} ", value_name: f"{_FAKE_KEY_VALUE}\n"}
    assert pf.resolve_alpaca_live_env_creds(good_env) == (_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE)

    # Fail closed, naming variables only: no value of the mapping ever reaches the exception.
    bad_envs: tuple[dict[str, str], ...] = (
        {},
        {key_name: _FAKE_LIVE_KEY_ID},
        {value_name: _FAKE_KEY_VALUE},
        {key_name: "", value_name: _FAKE_KEY_VALUE},
        {key_name: _FAKE_PAPER_KEY_ID, value_name: _FAKE_KEY_VALUE},
        {key_name: _FAKE_LIVE_KEY_ID.lower(), value_name: _FAKE_KEY_VALUE},
        {"ALPACA_PA1_API_KEY": _FAKE_LIVE_KEY_ID, "ALPACA_PA1_SECRET_KEY": _FAKE_KEY_VALUE},
    )
    for bad_env in bad_envs:
        with pytest.raises(PermissionError, match="Refused live credential") as refusal:
            pf.resolve_alpaca_live_env_creds(bad_env)
        text = str(refusal.value)
        assert key_name in text
        assert not any(value and value in text for value in bad_env.values())
        assert refusal.value.__cause__ is None and refusal.value.__context__ is None
    monkeypatch.delenv(key_name, raising=False)
    monkeypatch.delenv(value_name, raising=False)
    with pytest.raises(PermissionError, match="must both be set"):
        pf.resolve_alpaca_live_env_creds()

    # The one build site: trading, market data and both stream kinds from the one live
    # credential, on alpaca-py's live endpoints. Nothing connects (no_live_broker_access).
    clients = pf.build_alpaca_live_clients(_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE)
    assert type(clients.trading) is TradingClient
    pf._assert_live_trading_client(clients.trading)
    assert clients.trading._sandbox is False
    assert clients.trading._base_url is BaseURL.TRADING_LIVE
    assert clients.trade_updates._endpoint is BaseURL.TRADING_STREAM_LIVE
    assert set(clients.market_streams) == {DataFeed.SIP, DataFeed.BOATS}
    for built in (
        clients.trading,
        clients.data,
        clients.trade_updates,
        *clients.market_streams.values(),
    ):
        assert built._api_key == _FAKE_LIVE_KEY_ID and built._secret_key == _FAKE_KEY_VALUE
    assert _FAKE_LIVE_KEY_ID not in repr(clients) and _FAKE_KEY_VALUE not in repr(clients)
    for bad_pair in (
        (_FAKE_PAPER_KEY_ID, _FAKE_KEY_VALUE),
        ("", _FAKE_KEY_VALUE),
        (_FAKE_LIVE_KEY_ID, ""),
    ):
        with pytest.raises(PermissionError, match="Refused live client build") as refusal:
            pf.build_alpaca_live_clients(*bad_pair)
        assert not any(value and value in str(refusal.value) for value in bad_pair)

    # In this module a non-paper client is built in that one function only, and every broker
    # mutation sits inside the lane's four choke-point methods (receiver ``self`` excepted: a
    # mock client or a NautilusTrader strategy calling its own method).
    tree = ast.parse(Path(inspect.getfile(pf)).read_text("utf-8"))
    live_build_sites: set[str] = set()
    mutation_sites: set[tuple[str, str]] = set()

    def visit(node: ast.AST, owner: str, function: str) -> None:
        if isinstance(node, ast.ClassDef):
            owner, function = node.name, ""
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            function = function or node.name
        elif isinstance(node, ast.Call):
            for keyword in node.keywords:
                literal = keyword.value
                if keyword.arg == "paper" and not (
                    isinstance(literal, ast.Constant) and literal.value is True
                ):
                    live_build_sites.add(function)
            target = node.func
            if isinstance(target, ast.Attribute) and target.attr in _BROKER_MUTATIONS:
                receiver = target.value
                if not (isinstance(receiver, ast.Name) and receiver.id == "self"):
                    mutation_sites.add((owner, function))
        for child in ast.iter_child_nodes(node):
            visit(child, owner, function)

    visit(tree, "", "")
    assert live_build_sites == {"build_alpaca_live_clients"}
    assert mutation_sites == {("AlpacaPaperLane", name) for name in _CHOKE_POINT_METHODS}


def test_coordinators_run_exactly_one_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (*_LIVE_CREDENTIAL_NAMES, "APCA_API_KEY_ID", "APCA_API_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)
    for acct in pf.ALPACA_LANE_PROFILES:
        for suffix in ("API_KEY", "SECRET", "SECRET_KEY"):
            monkeypatch.delenv(f"{acct}_{suffix}", raising=False)

    # Live: one lane on the tiered venue, no IBKR adapter, the venue's own 900 + 100 budget.
    live_farm = pf.AlpacaLiveVenueCoordinator(tmp_path / "live", trading_client=_live_sim())
    assert isinstance(live_farm, pf.PaperFarmCoordinator)
    assert live_farm.environment == "LIVE" and live_farm.autonomous_opt_in is False
    assert live_farm.required_accounts == (_LIVE_ACCOUNT,) == tuple(live_farm.lanes)
    assert not hasattr(live_farm, "ibkr") and live_farm.trade_update_streams() == {}
    live_lane = live_farm.lanes[_LIVE_ACCOUNT]
    assert live_lane.environment == "LIVE" and live_lane.symbol_lock is live_farm.symbol_lock
    assert live_lane.paper_only is False and live_lane.live_execution_enabled is False
    assert (live_lane.rate_budget.max_rpm, live_lane.rate_budget.exit_reserve_rpm) == (1000, 100)
    handles = live_farm.venue_order_handles(session="AFTER_HOURS")
    assert handles["paper_only"] is False and handles["live_execution_enabled"] is False
    assert handles["alpaca_venue_profile"] == LIVE_TIERED_VENUE_ID
    assert list(handles["venues"]) == [LIVE_TIERED_VENUE_ID]
    assert list(handles["per_account"]) == [_LIVE_ACCOUNT]
    assert handles["combined_max_rpm"] == 1000 and handles["combined_exit_reserve_rpm"] == 100
    assert handles["combined_entry_modify_rpm_budget"] == 900
    assert json.loads(json.dumps(handles)) == handles
    with pytest.raises(PermissionError, match="paper-only"):
        live_farm.dispatch_high_throughput([], macro_regime=1, session="RTH")

    # A scanner-originated dispatch on live without opt-in and merit is a quiet no-op.
    movers = [{"symbol": "NVDA", "last_price": 100.0, "natr_pct": 0.02}]
    assert live_farm.dispatch_movers(movers, macro_regime=1, session="RTH") == []
    assert live_lane.counters["entry_holds"] == 1
    assert live_lane.trading_client.call_log == [] and live_farm.symbol_lock.snapshot() == {}

    # The tier-3 opt-in travels coordinator -> lane -> stamps, and the injected clients are kept.
    clients = pf.build_alpaca_live_clients(_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE)
    opted_in = pf.AlpacaLiveVenueCoordinator(
        tmp_path / "live-opt-in",
        trading_client=_live_sim(),
        data_client=clients.data,
        autonomous_opt_in=True,
        market_streams=clients.market_streams,
        trade_updates_stream=clients.trade_updates,
    )
    assert opted_in.autonomous_opt_in is True
    assert opted_in.lanes[_LIVE_ACCOUNT].live_execution_enabled is True
    assert opted_in.venue_order_handles()["live_execution_enabled"] is True
    assert opted_in.trade_update_streams() == {_LIVE_ACCOUNT: clients.trade_updates}
    assert opted_in.market_streams == dict(clients.market_streams)
    assert opted_in.data_client is clients.data
    not_a_bool: Any = "true"
    for build in (
        lambda: pf.AlpacaLiveVenueCoordinator(
            tmp_path / "x", trading_client=FaultInjectingAlpacaSim()
        ),
        lambda: pf.AlpacaLiveVenueCoordinator(
            tmp_path / "x", trading_client=_live_sim(), autonomous_opt_in=not_a_bool
        ),
    ):
        _assert_paper_only_refusal(build)

    # Paper: as before, plus the environment and required-account attributes.
    paper_clients = {acct: FaultInjectingAlpacaSim() for acct in pf.ALPACA_LANE_PROFILES}
    paper_farm = pf.PaperFarmCoordinator(tmp_path / "farm", alpaca_clients=paper_clients)
    assert paper_farm.environment == "PAPER" and paper_farm.autonomous_opt_in is False
    assert paper_farm.required_accounts == tuple(pf.ALPACA_LANE_PROFILES) == tuple(paper_farm.lanes)
    assert paper_farm.ibkr.connection_spec["port"] == 4002
    assert all(lane.environment == "PAPER" for lane in paper_farm.lanes.values())
    assert paper_farm.trade_update_streams() == {}  # injected clients, no env credentials
    with pytest.raises(PermissionError, match="non-paper trading client"):
        pf.PaperFarmCoordinator(tmp_path / "farm", alpaca_clients={"ALPACA_PA1": _live_sim()})
    monkeypatch.setenv("ALPACA_PA2_API_KEY", _FAKE_PAPER_KEY_ID)
    monkeypatch.setenv("ALPACA_PA2_SECRET_KEY", _FAKE_KEY_VALUE)
    with_env = pf.PaperFarmCoordinator(tmp_path / "farm", alpaca_clients=paper_clients)
    streams = with_env.trade_update_streams()
    assert list(streams) == ["ALPACA_PA2"]
    assert streams["ALPACA_PA2"]._endpoint is BaseURL.TRADING_STREAM_PAPER
    assert with_env.trade_update_streams()["ALPACA_PA2"] is streams["ALPACA_PA2"]  # built once

    # One environment per coordinator: a foreign lane is refused, whichever way it is mixed.
    paper_farm.assert_single_environment()
    live_farm.assert_single_environment()
    with monkeypatch.context() as patched:
        patched.setitem(paper_farm.lanes, _LIVE_ACCOUNT, live_lane)
        with pytest.raises(PermissionError, match=r"coordinator \(PAPER\): ALPACA_LIVE1"):
            paper_farm.assert_single_environment()
    with monkeypatch.context() as patched:
        patched.setitem(live_farm.lanes, "ALPACA_PA1", paper_farm.lanes["ALPACA_PA1"])
        with pytest.raises(PermissionError, match=r"coordinator \(LIVE\): ALPACA_PA1"):
            live_farm.assert_single_environment()

    # The live manifest directory is separate: a directory holding a paper ledger is refused.
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path / "data-root"))
    assert pf.default_manifest_dir() == tmp_path / "data-root" / "manifests"
    assert pf.default_live_manifest_dir() == tmp_path / "data-root" / "live" / "manifests"
    paper_ledger = paper_farm.lanes["ALPACA_PA3"].duckdb_path
    paper_ledger.parent.mkdir(parents=True, exist_ok=True)
    paper_ledger.touch()
    with pytest.raises(PermissionError, match="paper manifest directory"):
        pf.AlpacaLiveVenueCoordinator(tmp_path / "farm", trading_client=_live_sim())

    # build_live_venue_coordinator: env credential -> the one client build site -> coordinator.
    with pytest.raises(PermissionError, match="must both be set"):
        pf.build_live_venue_coordinator(tmp_path / "built", autonomous_opt_in=False)
    monkeypatch.setattr(
        pf, "resolve_alpaca_live_env_creds", lambda: (_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE)
    )
    built = pf.build_live_venue_coordinator(tmp_path / "built", autonomous_opt_in=False)
    built_lane = built.lanes[_LIVE_ACCOUNT]
    assert type(built) is pf.AlpacaLiveVenueCoordinator and built.autonomous_opt_in is False
    assert type(built_lane.trading_client) is TradingClient
    assert built_lane.trading_client._base_url is BaseURL.TRADING_LIVE
    assert built_lane.live_execution_enabled is False and built_lane.environment == "LIVE"
    assert set(built.trade_update_streams()) == {_LIVE_ACCOUNT}
    assert set(built.market_streams) == {DataFeed.SIP, DataFeed.BOATS}
    assert built.data_client is not None


def test_entry_ledger_gains_tier_columns_and_entry_parameters(tmp_path: Path) -> None:
    # A ledger written before the tier model is upgraded in place (idempotently) and its rows
    # read back with no authority: a legacy row is never an owner lineage.
    legacy = tmp_path / "legacy.duckdb"
    with duckdb.connect(str(legacy)) as db:
        db.execute(
            "CREATE TABLE paper_entry_decisions ("
            "client_order_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, "
            "decision_price DECIMAL(18,6), arrival_price DECIMAL(18,6), session VARCHAR, "
            "origin VARCHAR, annual_rate DECIMAL(18,10), prior_close DECIMAL(18,6), "
            "initial_stop DECIMAL(18,6), natr_pct DECIMAL(18,8), closed_at TIMESTAMPTZ, "
            "active_stop DECIMAL(18,6), exit_triggered BOOLEAN DEFAULT false, "
            "decided_at TIMESTAMPTZ DEFAULT current_timestamp)"
        )
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side) "
            "VALUES ('legacy-1', 'NVDA', 'LONG')"
        )
        before = [row[0] for row in db.execute("DESCRIBE paper_entry_decisions").fetchall()]
        pf._ensure_entry_decisions_table(db)
        pf._ensure_entry_decisions_table(db)
        described = db.execute("DESCRIBE paper_entry_decisions").fetchall()
        columns = {row[0]: row[1] for row in described}
        assert [row[0] for row in described][: len(before)] == before
        assert {name: columns[name] for name in _TIER_LEDGER_COLUMNS} == _TIER_LEDGER_COLUMNS
        assert db.execute(_TIER_LEDGER_SELECT, ["legacy-1"]).fetchone() == (
            None,
            None,
            None,
            0,
            None,
            None,
            None,
            None,
        )

    # Paper lane: an entry without the new parameters goes out exactly as before and its row
    # carries the default authority, no lineage and the submitted quantity.
    sim = FaultInjectingAlpacaSim()
    sim.set_price("NVDA", "100.00")
    sim.set_price("AMD", "50.00")
    lane = _paper_lane(tmp_path, sim)
    plain = lane.submit_guarded_entry(
        symbol="NVDA", side="LONG", ref_price=Decimal("100.00"), client_order_id="noesis-plain"
    )
    assert plain is not None and plain["protective_stop_mode"] == "NATIVE_OTO_STOP"
    (plain_call,) = sim.calls("submit_order")
    assert plain_call.payload["order_class"] == "oto"
    assert plain_call.payload["client_order_id"] == "noesis-plain"
    assert _tier_ledger_row(lane, "noesis-plain") == (
        "AUTONOMOUS",
        None,
        None,
        0,
        Decimal(plain["qty"]),
        None,
        None,
        None,
    )
    assert "entry_holds" not in lane.counters  # a paper lane never holds an entry by tier

    # Lineage parameters and the quantity cap are recorded; paper ignores the intent itself.
    with lane.batch_ledger_conn():
        child = lane.submit_guarded_entry(
            symbol="AMD",
            side="LONG",
            ref_price=Decimal("50.00"),
            client_order_id="noesis-child",
            origin="TREND_ALIGNED_LONG_REENTRY",
            entry_authority="OWNER_LINEAGE",
            leg_merit=True,
            max_qty=3,
            lineage_root_id="adopted-root",
            lineage_parent_id="noesis-parent",
            lineage_depth=2,
            macro_regime=-1,
        )
    assert child is not None and child["qty"] == 3 < plain["qty"]
    assert _tier_ledger_row(lane, "noesis-child") == (
        "OWNER_LINEAGE",
        "adopted-root",
        "noesis-parent",
        2,
        Decimal(3),
        None,
        -1,
        None,
    )

    # An authority outside the two is recorded as, and treated as, the most restrictive one.
    odd_authority: Any = "OPERATOR_CONFIRMED"
    odd = lane.submit_guarded_entry(
        symbol="TSLA",
        side="LONG",
        ref_price=Decimal("200.00"),
        client_order_id="noesis-odd",
        entry_authority=odd_authority,
    )
    assert odd is not None
    odd_row = _tier_ledger_row(lane, "noesis-odd")
    assert odd_row is not None and odd_row[0] == "AUTONOMOUS"

    # max_qty below one share is a quiet HOLD before the lock, the budget and the ledger; a
    # non-integer cap is a caller bug and raises.
    calls, slots = len(sim.call_log), _budget_slots_used(lane)
    for capped in (0, -5):
        held = lane.submit_guarded_entry(
            symbol="MSFT",
            side="LONG",
            ref_price=Decimal("300.00"),
            client_order_id=f"noesis-capped-{capped}",
            max_qty=capped,
        )
        assert held is None
    not_share_counts: tuple[Any, ...] = (True, 2.5, "3", Decimal("3"))
    for not_a_share_count in not_share_counts:
        with pytest.raises(ValueError, match="max_qty must be an integer share count"):
            lane.submit_guarded_entry(
                symbol="MSFT",
                side="LONG",
                ref_price=Decimal("300.00"),
                max_qty=not_a_share_count,
            )
    assert len(sim.call_log) == calls and _budget_slots_used(lane) == slots
    assert "MSFT" not in lane.symbol_lock.snapshot()
    assert _tier_ledger_row(lane, "noesis-capped-0") is None


def test_k4_flatten_runs_through_the_lane_choke_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The Stage-4 K4 drill flattens every Alpaca lane through broker_flatten and still passes.
    flattened: list[str] = []
    real_flatten = pf.AlpacaPaperLane.broker_flatten

    def counting_flatten(self: pf.AlpacaPaperLane, **kwargs: Any) -> tuple[list[Any], list[Any]]:
        flattened.append(self.account)
        return real_flatten(self, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(pf.AlpacaPaperLane, "broker_flatten", counting_flatten)
        receipt = pf.run_k4_broker_flatten_drill(work_dir=tmp_path / "k4")
    assert receipt["passed"] is True and flattened == list(pf.ALPACA_LANE_PROFILES)
    assert receipt["remaining_orders"] == 0 and receipt["remaining_positions"] == 0
    for acct in pf.ALPACA_LANE_PROFILES:
        assert receipt["per_account"][acct]["cancel_orders_called"] is True
        assert receipt["per_account"][acct]["close_all_positions_cancel_orders_true"] is True

    # On a lane: cancel every order, then close every position, as PROTECTIVE by default.
    sim = FaultInjectingAlpacaSim()
    sim.open_position("NVDA", 10, "100.00")
    resting = sim.submit_order(_sell_stop("NVDA", 10, 98.0))
    sim.reset_call_log()
    lane = _paper_lane(tmp_path, sim)
    canceled, closed = lane.broker_flatten()
    assert [str(item.id) for item in canceled] == [str(resting.id)]
    assert [item.symbol for item in closed] == ["NVDA"]
    assert [call.name for call in sim.call_log] == ["cancel_orders", "close_all_positions"]
    assert sim.call_log[1].payload == {"cancel_orders": True}
    assert sim.inspect_position("NVDA") is None and sim.inspect_orders("open") == []

    # A failed cancel does not stop the close; the cancel error still reaches the caller.
    sim.open_position("AMD", 5, "50.00")
    sim.reset_call_log()
    sim.fail_next("cancel_orders", 500)
    with pytest.raises(APIError):
        lane.broker_flatten()
    assert [call.name for call in sim.call_log] == ["cancel_orders", "close_all_positions"]
    assert sim.inspect_position("AMD") is None

    # A flatten under a non-mutating intent is refused before any broker call.
    sim.reset_call_log()
    for not_mutating in ("READ_ONLY", "NOT_AN_INTENT", None):
        bad_intent: Any = not_mutating
        with pytest.raises(PermissionError, match="is not a mutating intent"):
            lane.broker_flatten(intent=bad_intent)
    assert sim.call_log == []


@_PROPERTY
@example(  # everything on the entry side is against it, and the broker refuses new orders
    opt_in=False,
    leg_merit=False,
    equity_verified=False,
    lineage_enabled=False,
    breaker_tripped=True,
    entry_budget_saturated=True,
    account_blocked=True,
    sim_session="CLOSED",
    order=["supervised_exit", "submit", "replace", "cancel"],
)
@example(  # the calm case: every protective order is accepted
    opt_in=True,
    leg_merit=True,
    equity_verified=True,
    lineage_enabled=True,
    breaker_tripped=False,
    entry_budget_saturated=False,
    account_blocked=False,
    sim_session="RTH",
    order=["replace", "cancel", "submit", "supervised_exit"],
)
@given(
    opt_in=st.booleans(),
    leg_merit=st.booleans(),
    equity_verified=st.booleans(),
    lineage_enabled=st.booleans(),
    breaker_tripped=st.booleans(),
    entry_budget_saturated=st.booleans(),
    account_blocked=st.booleans(),
    sim_session=st.sampled_from(SIM_SESSIONS),
    order=st.permutations(("replace", "cancel", "submit", "supervised_exit")),
)
def test_property_protective_intents_always_reach_broker(
    opt_in: bool,
    leg_merit: bool,
    equity_verified: bool,
    lineage_enabled: bool,
    breaker_tripped: bool,
    entry_budget_saturated: bool,
    account_blocked: bool,
    sim_session: Any,
    order: list[str],
) -> None:
    """A valid live lane never pre-empts a protective order, whatever the entry-side state.

    "Reaches the broker" means one mutating round trip is logged by the simulator. The broker
    may still answer with an error (blocked account, shares already held by a resting stop, an
    order that is gone): that is an ``APIError`` from the broker, never a ``PermissionError``.
    """
    now_s = 1_000_000.0
    with (
        tempfile.TemporaryDirectory(prefix="tier0-live-protective-") as raw_dir,
        mock.patch.object(pf, "LIVE_LINEAGE_ENTRIES_ENABLED", lineage_enabled),
    ):
        sim = _live_sim(session=sim_session)
        lane = _live_lane(Path(raw_dir), sim, live_execution_enabled=opt_in)
        # Positions the owner opened by hand; one already has a stop resting at the broker.
        sim.open_position("NVDA", 10, "100.00")
        owner_fill = sim.open_position("AMD", 5, "100.00")
        resting = sim.submit_order(_sell_stop("NVDA", 10, 98.0))
        sim.reset_call_log()
        parent_id = str(owner_fill.id)
        lane.supervised_stops[parent_id] = pf.ExtendedHoursStopSupervision(
            ts_utc=sim.now.isoformat(),
            account=_LIVE_ACCOUNT,
            lane_id=lane.profile["lane_id"],
            broker_order_id=parent_id,
            symbol="AMD",
            side="LONG",
            qty=5,
            session="AFTER_HOURS",
            protective_stop_mode="COLLARED_STOP_LIMIT_SUPERVISED",
            ref_price=Decimal("100.00"),
            stop_price=Decimal("98.00"),
            stop_limit_price=Decimal("97.50"),
            collar_bps=Decimal("50"),
            max_loss_pct=Decimal("0.02"),
        )

        if equity_verified:
            lane.equity_verified_at = now_s
        if breaker_tripped:
            lane.breaker.tripped = True
        if entry_budget_saturated:
            _saturate_entry_budget(lane, now_s)
        if account_blocked:
            sim.set_account(trading_blocked=True)
        slots_before = _budget_slots_used(lane)
        stop_id = [resting.id]

        def replace() -> None:
            stop_id[0] = lane.broker_replace(stop_id[0], ReplaceOrderRequest(stop_price=99.0)).id

        def cancel() -> None:
            lane.broker_cancel(stop_id[0], intent="PROTECTIVE")

        def submit() -> None:
            lane.broker_submit(
                _sell_stop("NVDA", 10, 97.0), intent="PROTECTIVE", leg_merit=leg_merit
            )

        def supervised_exit() -> None:
            lane.trigger_supervised_stop(parent_id, trigger_px=Decimal("97.00"), now_s=now_s)

        steps: dict[str, tuple[str, Callable[[], None]]] = {
            "replace": ("replace_order_by_id", replace),
            "cancel": ("cancel_order_by_id", cancel),
            "submit": ("submit_order", submit),
            "supervised_exit": ("submit_order", supervised_exit),
        }
        for step in order:
            call_name, action = steps[step]
            reached = len(sim.calls(call_name, kind=MUTATING))
            with contextlib.suppress(APIError):
                action()
            assert len(sim.calls(call_name, kind=MUTATING)) == reached + 1, step

        with contextlib.suppress(APIError):
            lane.broker_flatten()
        mutating = [call.name for call in sim.calls(kind=MUTATING)]
        assert mutating[-2:] == ["cancel_orders", "close_all_positions"]
        assert sorted(mutating[:-2]) == sorted(name for name, _ in steps.values())
        answers = {call.outcome for call in sim.calls(kind=MUTATING)}
        assert account_blocked is False or "error:403" in answers
        event("broker accepted all" if answers == {"ok"} else "broker answered with an error")
        # The choke point itself spends no rate budget; the one slot is the supervised exit's,
        # taken from the exit reserve that entry traffic cannot touch.
        assert _budget_slots_used(lane) == slots_before + 1
        assert lane.symbol_lock.snapshot() == {}


def _entry_case(**overrides: Any) -> dict[str, Any]:
    """One row of the tier table for ``@example``: equity verified, every tier flag off."""
    case: dict[str, Any] = {
        "opt_in": False,
        "leg_merit": False,
        "equity_verified": True,
        "lineage_enabled": False,
        "authority": "AUTONOMOUS",
        "direct_intent": "AUTONOMOUS_ENTRY",
        "session": "RTH",
        "side": "LONG",
        "breaker_tripped": False,
        "entry_budget_saturated": False,
        "poisoned_arguments": False,
        # Supervisor half: driven, the scanner candidate is new for the symbol, and it is held
        # where the candidates are built.
        "supervisor_driven": True,
        "supervisor_candidate": "FIRST",
        "supervisor_grant_at_build": False,
    }
    return case | overrides


_LINEAGE = {"authority": "OWNER_LINEAGE", "direct_intent": "OWNER_LINEAGE_ENTRY"}
# Weighted so that enough generated cases are granted and get past the pre-existing gates.
_MOSTLY_TRUE = st.sampled_from((True, True, True, False))
_MOSTLY_FALSE = st.sampled_from((False, False, False, True))


@settings(_PROPERTY, max_examples=250)
# Tier 3 needs the opt-in and the merit and a verified equity: all three, or nothing is sent.
@example(**_entry_case(opt_in=True, leg_merit=True))
@example(**_entry_case(opt_in=True, leg_merit=True, session="AFTER_HOURS", side="SHORT"))
@example(**_entry_case(opt_in=True, poisoned_arguments=True))
@example(**_entry_case(leg_merit=True, poisoned_arguments=True))
@example(**_entry_case(opt_in=True, leg_merit=True, equity_verified=False))
# Owner lineage: held while LIVE_LINEAGE_ENTRIES_ENABLED is False (the shipped state), whatever
# else is granted; sent once the constant is flipped.
@example(**_entry_case(opt_in=True, leg_merit=True, poisoned_arguments=True, **_LINEAGE))
@example(**_entry_case(lineage_enabled=True, **_LINEAGE))
@example(**_entry_case(lineage_enabled=True, equity_verified=False, **_LINEAGE))
# Tier 2 at the choke point; an authority outside the two is the most restrictive one.
@example(**_entry_case(authority="OPERATOR_CONFIRMED", direct_intent="OPERATOR_CONFIRMED_ENTRY"))
@example(**_entry_case(authority=None, direct_intent=None, equity_verified=False))
# Supervisor: with everything on the entry side granted except the leg merit, a candidate that
# gets past the candidate build is still held just before the submit, in every candidate kind.
@example(**_entry_case(opt_in=True, lineage_enabled=True, supervisor_grant_at_build=True))
@example(
    **_entry_case(
        opt_in=True,
        lineage_enabled=True,
        supervisor_candidate="REVERSE",
        supervisor_grant_at_build=True,
    )
)
@example(
    **_entry_case(
        opt_in=True,
        lineage_enabled=True,
        session="OVERNIGHT",
        side="SHORT",
        supervisor_candidate="REENTRY",
        supervisor_grant_at_build=True,
    )
)
@given(
    opt_in=st.booleans(),
    leg_merit=st.booleans(),
    equity_verified=_MOSTLY_TRUE,
    lineage_enabled=st.booleans(),
    authority=st.sampled_from(
        ("AUTONOMOUS", "OWNER_LINEAGE", "OPERATOR_CONFIRMED", "PROTECTIVE", "owner_lineage", None)
    ),
    direct_intent=st.sampled_from((*_INTENTS, "NOT_AN_INTENT", None)),
    session=st.sampled_from(_LANE_SESSIONS),
    side=st.sampled_from(("LONG", "SHORT")),
    breaker_tripped=_MOSTLY_FALSE,
    entry_budget_saturated=_MOSTLY_FALSE,
    poisoned_arguments=st.booleans(),
    # A supervisor drive is a whole run_execution (about a quarter of a second of DuckDB opens),
    # so the generated cases drive it for one case in four; every explicit example drives it.
    supervisor_driven=_MOSTLY_FALSE,
    supervisor_candidate=st.sampled_from(("FIRST", "REENTRY", "REVERSE")),
    supervisor_grant_at_build=st.booleans(),
)
def test_property_no_unauthorised_entry_reaches_submit_order(
    opt_in: bool,
    leg_merit: bool,
    equity_verified: bool,
    lineage_enabled: bool,
    authority: Any,
    direct_intent: Any,
    session: Any,
    side: Any,
    breaker_tripped: bool,
    entry_budget_saturated: bool,
    poisoned_arguments: bool,
    supervisor_driven: bool,
    supervisor_candidate: Any,
    supervisor_grant_at_build: bool,
) -> None:
    """Lane level: an entry reaches ``submit_order`` only when its tier grants it.

    A refused entry makes no broker call (not even a read), claims no symbol lock, consumes no
    rate budget, writes no ledger row and never raises, even with arguments that would raise on
    the permitted path. The choke point refuses the same entry loudly.

    Supervisor level: ``run_execution`` with a scanner candidate on the live lane sends no order
    and latches no entry fault, whichever of its two hold sites the candidate reaches.
    """
    now_s = 2_000_000.0
    intent = "OWNER_LINEAGE_ENTRY" if authority == "OWNER_LINEAGE" else "AUTONOMOUS_ENTRY"

    def tier_grants(entry_intent: Any) -> bool:
        # The tier table of the spec, restated independently of the lane.
        if not equity_verified:
            return False
        if entry_intent == "AUTONOMOUS_ENTRY":
            return opt_in and leg_merit
        if entry_intent == "OWNER_LINEAGE_ENTRY":
            return lineage_enabled
        return entry_intent == "OPERATOR_CONFIRMED_ENTRY"

    with (
        tempfile.TemporaryDirectory(prefix="tier0-live-entry-") as raw_dir,
        mock.patch.object(pf, "LIVE_LINEAGE_ENTRIES_ENABLED", lineage_enabled),
    ):
        sim = _live_sim(session=session)
        sim.set_price("NVDA", "100.00")
        lane = _live_lane(Path(raw_dir), sim, live_execution_enabled=opt_in)
        if equity_verified:
            lane.equity_verified_at = now_s
        if breaker_tripped:
            lane.breaker.tripped = True
        if entry_budget_saturated:
            _saturate_entry_budget(lane, now_s)
        slots_before = _budget_slots_used(lane)
        authorised = tier_grants(intent)

        # The lane is never more permissive than the engine's venue gate.
        for entry_intent in _ENTRY_INTENTS:
            if lane.entry_hold_reason(entry_intent, leg_merit=leg_merit) is None:
                assert tier_grants(entry_intent)
                validate_venue_order_capability(
                    LIVE_TIERED_VENUE_ID,
                    intent=entry_intent,
                    autonomous_opt_in=opt_in,
                    leg_merit=leg_merit,
                )
            else:
                assert not tier_grants(entry_intent)
        for not_an_entry in ("READ_ONLY", "PROTECTIVE", "NOT_AN_INTENT", None):
            not_an_entry_intent: Any = not_an_entry
            assert lane.entry_hold_reason(not_an_entry_intent, leg_merit=leg_merit) is not None

        entry: dict[str, Any] = {
            "symbol": "NVDA",
            "side": side,
            "ref_price": Decimal("100.00"),
            "session": session,
            "now_s": now_s,
            "client_order_id": "noesis-lane-property",
            "overnight_tradable": True,
            "entry_authority": authority,
            "leg_merit": leg_merit,
            "max_qty": 7,
        }
        if poisoned_arguments and not authorised:
            entry |= {"annual_borrow_rate": Decimal("-1"), "rth_entry_collar_pct": Decimal("1")}
        result = lane.submit_guarded_entry(**entry)
        event(
            f"entry {'granted' if authorised else 'refused'}, "
            f"{'sent' if result is not None else 'not sent'}"
        )

        if not authorised:
            assert result is None
            assert sim.call_log == []
            assert lane.symbol_lock.snapshot() == {}
            assert _budget_slots_used(lane) == slots_before
            assert not lane.duckdb_path.exists()
            assert lane.counters["entry_holds"] == 1 and lane.counters["orders_submitted"] == 0
        else:
            # A granted entry is still subject to the gates every entry has always had.
            gated = (
                breaker_tripped
                or entry_budget_saturated
                or (session == "OVERNIGHT" and side == "SHORT")
            )
            assert (result is None) is gated
            assert "entry_holds" not in lane.counters
            assert len(sim.calls(kind=MUTATING)) == len(sim.calls("submit_order")) == int(not gated)
            if result is not None:
                assert 1 <= result["qty"] <= 7
                assert lane.symbol_lock.snapshot() == {"NVDA": _LIVE_ACCOUNT}
                row = _tier_ledger_row(lane, "noesis-lane-property")
                assert row is not None
                assert row[0] == ("OWNER_LINEAGE" if authority == "OWNER_LINEAGE" else "AUTONOMOUS")
                assert row[4] == Decimal(result["qty"])

        # The choke point: PROTECTIVE always passes; an entry intent passes only by its tier;
        # anything else is refused. A refusal makes no broker call.
        request = LimitOrderRequest(
            symbol="AMD",
            qty=1,
            side=OrderSide.BUY,
            limit_price=10.0,
            time_in_force=TimeInForce.DAY,
        )
        calls_before = len(sim.call_log)
        if direct_intent == "PROTECTIVE" or (
            direct_intent in _ENTRY_INTENTS and tier_grants(direct_intent)
        ):
            lane.broker_submit(request, intent=direct_intent, leg_merit=leg_merit)
            assert len(sim.call_log) == calls_before + 1
            assert sim.call_log[-1].name == "submit_order"
        else:
            for refused_mutation in (
                lambda: lane.broker_submit(request, intent=direct_intent, leg_merit=leg_merit),
                lambda: lane.broker_replace("an-order-id", None, intent=direct_intent),
                lambda: lane.broker_cancel("an-order-id", intent=direct_intent),
                lambda: lane.broker_flatten(intent=direct_intent),
            ):
                with pytest.raises(PermissionError):
                    refused_mutation()
            assert len(sim.call_log) == calls_before

    # Supervisor level: the same tier state, driven through run_execution's ``handle`` with a
    # scanner candidate on a live coordinator backed by the simulator. Whatever the state, and
    # whether the hold falls at candidate build or just before the submit, no order reaches the
    # broker and no entry fault latches.
    if not supervisor_driven:
        return
    with tempfile.TemporaryDirectory(prefix="tier0-live-supervisor-") as raw_dir:
        run = _drive_live_supervisor(
            Path(raw_dir),
            opt_in=opt_in,
            session=session,
            side=side,
            equity_verified=equity_verified,
            lineage_enabled=lineage_enabled,
            breaker_tripped=breaker_tripped,
            candidate=supervisor_candidate,
            grant_at_candidate_build=supervisor_grant_at_build,
        )
        _assert_live_supervisor_held_quietly(run)
    event(f"supervisor hold: {run.hold_site}")
    if breaker_tripped:
        # No lane accepts entries, so no candidate exists and there is nothing to hold.
        assert run.hold_site == "no candidate" and run.status["entry_holds"] == {}
    elif not supervisor_grant_at_build:
        assert run.hold_site == "candidate build"
        # With the opt-in given the merit decides, and the rebuild that starts its calculation
        # does not have it yet (Item 1643). An inverse ETF belongs to no leg: no merit is asked.
        assert run.status["entry_holds"] == {
            run.symbol: "HOLD_TIER_NOT_GRANTED"
            if not opt_in or run.symbol != "NVDA"
            else execution.HOLD_LIVE_MERIT_NOT_CALCULATED
            if equity_verified
            else "HOLD_LIVE_EQUITY_UNVERIFIED"
        }
    else:
        assert run.hold_site == "before submit"
        assert run.status["entry_holds"] == {
            run.symbol: "HOLD_TIER_NOT_GRANTED"
            if supervisor_candidate == "FIRST"
            else "HOLD_LIVE_LINEAGE_UNRESOLVED"
        }


# ------------------------------------------------ supervisor (run_execution) on the live venue

_SCAN_MANIFEST = "live_whole_market_movers_manifest.json"
_TCA_MANIFEST = "tca_calibration_manifest.json"
_EXECUTION_STATUS = "paper_farm_execution_status.json"
# A published reconciliation that measured fills and found them inside the cost envelope.
_MEASURED_TCA_RECEIPT: dict[str, Any] = {
    "schema_version": "tier0.tca-calibration-manifest.v1",
    "paper_only": True,
    "live_execution_enabled": False,
    "duckdb_errors": [],
    "duckdb_tca_rows": 12,
    "parity_within_2x_envelope": True,
}
_REAL_CLASSIFY_SESSION = execution.engine.classify_us_equity_session_et
_WALL_CLOCK_WINDOW_NS = 86_400 * 1_000_000_000
_STILL_WATCHED = {"SPY", "QQQ"}


def _session_classifier(session: str) -> Callable[[int], str]:
    """``session`` for wall-clock instants (the supervisor), the real answer for any other.

    The simulator classifies its own virtual clock, years ahead of the wall clock, through the
    same engine function: a constant patch would move the simulator's sessions as well.
    """

    def classify(now_ns: int) -> str:
        if abs(now_ns - time.time_ns()) < _WALL_CLOCK_WINDOW_NS:
            return session
        return _REAL_CLASSIFY_SESSION(now_ns)

    return classify


def _dir_bytes(directory: Path) -> dict[str, bytes]:
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


_PRE_CUTOVER_OVERNIGHT_BOATS_UTC = datetime(2026, 12, 4, 3, 0, 0, tzinfo=UTC)


def _utc_ns(moment: datetime) -> int:
    utc = moment.astimezone(UTC)
    return (
        int((utc - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds()) * 1_000_000_000
        + utc.microsecond * 1_000
    )


_REAL_DATETIME = datetime


class _AnchoredDateTimeMeta(type):
    def __instancecheck__(cls, obj: object) -> bool:
        return isinstance(obj, _REAL_DATETIME)


def _anchor_execution_clock(stack: contextlib.ExitStack, fixed_now: datetime) -> None:
    """Anchor ``execution`` wall-clock reads to ``fixed_now`` without stubbing feed selection."""
    utc_now = fixed_now.astimezone(UTC)
    fixed_ns = _utc_ns(utc_now)
    fixed_s = utc_now.timestamp()

    class _AnchoredDateTime(datetime, metaclass=_AnchoredDateTimeMeta):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Any:
            return utc_now.astimezone(tz) if tz is not None else utc_now.replace(tzinfo=None)

    clock = SimpleNamespace(
        time_ns=lambda: fixed_ns,
        time=lambda: fixed_s,
        monotonic=time.monotonic,
        sleep=time.sleep,
    )
    stack.enter_context(mock.patch.object(execution, "time", clock))
    stack.enter_context(mock.patch.object(execution, "datetime", _AnchoredDateTime))


class _FreshQuotes:
    """Market-data client stand-in: a tight, fresh quote for whatever symbol is asked.

    ``symbol_or_symbols`` is one symbol (an entry or pyramid lookup) or a list of them (the
    guard keepalive poll), as on the real client.
    """

    def __init__(self, now_utc: datetime | None = None) -> None:
        self.now_utc = now_utc

    def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
        ts = self.now_utc if self.now_utc is not None else datetime.now(UTC)
        quote = SimpleNamespace(bid_price=100.0, ask_price=100.01, timestamp=ts)
        symbols = request.symbol_or_symbols
        wanted = [symbols] if isinstance(symbols, str) else list(symbols)
        return dict.fromkeys(wanted, quote)


class _ScriptedTradeStream:
    """One market-data stream of a ``_SupervisorDrive``."""

    def __init__(self, drive: _SupervisorDrive, feed: DataFeed) -> None:
        self.drive = drive
        self.feed = feed
        self.callback: Callable[[Any], Any] | None = None

    def subscribe_trades(self, callback: Callable[[Any], Any], *symbols: str) -> None:
        self.callback = callback
        self.drive.ever_subscribed.update(symbols)

    def unsubscribe_trades(self, *symbols: str) -> None:
        del symbols

    def run(self) -> None:
        drive = self.drive
        assert drive.candidates_built.wait(15), "the supervisor never completed a refresh"
        if self.feed is drive.feed:
            try:
                assert self.callback is not None
                for symbol in drive.prints:
                    trade_ts = drive.now_utc if drive.now_utc is not None else datetime.now(UTC)
                    trade = SimpleNamespace(symbol=symbol, price=100.0, timestamp=trade_ts)
                    asyncio.run(self.callback(trade))
            finally:
                drive.prints_delivered.set()
        assert drive.prints_delivered.wait(15), "the active feed never delivered its prints"

    def stop(self) -> None:
        self.drive.prints_delivered.set()


def _key_a_here(
    _running: dict[str, Any], evidence_dir: Path, **asked: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The scan's Key A calculation (Item 1643) without its process, for drives not about it."""
    return execution.live_merit.evaluate_promotion_state_with_freshness(evidence_dir, **asked)


class _SupervisorDrive:
    """Drives ``run_execution`` deterministically: prints go out after the candidate build.

    It stands in for the two market-data streams and for the supervisor loop's ``wait``. The
    loop refreshes, and builds its candidates, between two ``wait`` calls, so the second call
    means one refresh is complete. Only then, and once the scan's Key A calculation beside the
    loop is done (Item 1643), does the active feed deliver the scripted prints; when its ``run``
    returns, the supervisor stops.
    """

    def __init__(
        self,
        feed: DataFeed,
        prints: tuple[str, ...],
        *,
        now_utc: datetime | None = None,
    ) -> None:
        self.feed = feed
        self.prints = prints
        self.now_utc = now_utc
        self.loop_ticks = 0
        self.candidates_built = threading.Event()
        self.prints_delivered = threading.Event()
        self.ever_subscribed: set[str] = set()
        self.statuses: list[str] = []
        self.streams = {f: _ScriptedTradeStream(self, f) for f in (DataFeed.SIP, DataFeed.BOATS)}

    def wait(self, futures: Any, timeout: float | None = None, return_when: str = "") -> Any:
        del timeout  # the supervisor's 1 s tick, shortened so that a drive takes milliseconds
        self.loop_ticks += 1
        calculating = any("run_scan_merit" in thread.name for thread in threading.enumerate())
        if self.loop_ticks >= 2 and not calculating:
            self.candidates_built.set()
        return futures_wait(futures, timeout=0.005, return_when=return_when)

    def write_json(self, path: Path, payload: dict[str, Any]) -> None:
        if path.name == _EXECUTION_STATUS:
            self.statuses.append(str(payload["status"]))
        pf._atomic_write_json(path, payload)


def _scan_with_one_mover(
    session: str, side: str, *, now_utc: datetime | None = None
) -> tuple[dict[str, Any], str, str]:
    """A fresh scan manifest whose one eligible mover routes to ``(symbol, side)``."""
    now_iso = (now_utc if now_utc is not None else datetime.now(UTC)).isoformat()
    regime = 1 if side == "LONG" else -1
    mover: dict[str, Any] = {
        "symbol": "NVDA",
        "extreme_mover_eligible": True,
        "side": "BUY" if side == "LONG" else "SELL",
        "session": session,
        "bar_close_utc": now_iso,
        "natr_pct": 0.012,
        "last_price": 100,
        **MOVER_ADMISSION_EVIDENCE,
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
        "prior_close": 99.0,
        "annual_borrow_rate": 0.0,
    }
    # The inverse ETF a short falls back to overnight; it is quoted but not a mover itself.
    hedge = mover | {"symbol": "NVDS", "extreme_mover_eligible": False, "side": "BUY"}
    route = pf.select_short_or_inverse_fallback(
        "NVDA", market_regime=regime, borrow_meta=mover, session=session
    )
    assert route is not None
    doc = {
        "generated_at_utc": now_iso,
        "macro_regime": {"regime": regime},
        "entries": [mover, hedge],
    }
    return doc, route[0], route[1]


def _seed_closed_round_trip(
    lane: pf.AlpacaPaperLane,
    symbol: str,
    side: str,
    *,
    now_utc: datetime | None = None,
) -> None:
    """An earlier, long-closed entry for ``symbol``: the next candidate is a re-entry or reverse."""
    lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(lane.duckdb_path)) as db:
        pf._ensure_entry_decisions_table(db)
        if now_utc is None:
            db.execute(
                "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, decision_price, "
                "arrival_price, session, origin, annual_rate, initial_stop, natr_pct, closed_at) "
                "VALUES ('noesis-earlier-round-trip', ?, ?, 100, 100, 'RTH', "
                "'TREND_ALIGNED_LONG', 0, 98, 0.012, now() - INTERVAL '10 minutes')",
                [symbol, side],
            )
        else:
            db.execute(
                "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, decision_price, "
                "arrival_price, session, origin, annual_rate, initial_stop, natr_pct, "
                "decided_at, closed_at) "
                "VALUES ('noesis-earlier-round-trip', ?, ?, 100, 100, 'RTH', "
                "'TREND_ALIGNED_LONG', 0, 98, 0.012, ?, ?)",
                [symbol, side, now_utc - timedelta(minutes=15), now_utc - timedelta(minutes=10)],
            )


def _open_ledger_rows(lane: pf.AlpacaPaperLane) -> int:
    if not lane.duckdb_path.is_file():
        return 0
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
            return 0
        row = db.execute(
            "SELECT count(*) FROM paper_entry_decisions WHERE closed_at IS NULL"
        ).fetchone()
    assert row is not None
    return int(row[0])


def _drive_live_supervisor(
    root: Path,
    *,
    opt_in: bool,
    session: str = "RTH",
    side: str = "LONG",
    equity_verified: bool = True,
    lineage_enabled: bool = False,
    breaker_tripped: bool = False,
    candidate: str = "FIRST",
    grant_at_candidate_build: bool = False,
    hold_check_raises: bool = False,
    tca_receipt: dict[str, Any] | None = _MEASURED_TCA_RECEIPT,
    live_dir: Path | None = None,
    now_utc: datetime | None = None,
    data_client: Any = None,
) -> SimpleNamespace:
    """Run ``run_execution`` once on a simulator-backed live coordinator with one scanner mover.

    ``root/manifests`` is the shared (paper) directory with a fresh scan manifest and the TCA
    receipt; the live directory is ``root/live/manifests`` unless given. ``candidate`` seeds an
    earlier closed entry (``REENTRY`` same side, ``REVERSE`` opposite). With
    ``grant_at_candidate_build`` the first hold check answers "permitted", as if the scan's Key A
    were there and granted, so the candidate reaches the admission path and its second hold site.
    """
    shared_dir = root / "manifests"
    live_dir = root / "live" / "manifests" if live_dir is None else live_dir
    shared_dir.mkdir(parents=True, exist_ok=True)
    effective_now = (
        now_utc
        if now_utc is not None
        else (_PRE_CUTOVER_OVERNIGHT_BOATS_UTC if session == "OVERNIGHT" else None)
    )
    scan_doc, symbol, route_side = _scan_with_one_mover(session, side, now_utc=effective_now)
    (shared_dir / _SCAN_MANIFEST).write_text(json.dumps(scan_doc), encoding="utf-8")
    if tca_receipt is not None:
        (shared_dir / _TCA_MANIFEST).write_text(json.dumps(tca_receipt), encoding="utf-8")
    shared_before = _dir_bytes(shared_dir)

    sim = _live_sim(session=session)
    for quoted in ("NVDA", "NVDS"):
        sim.set_price(quoted, "100.00")
        sim.set_asset(quoted, attributes=["overnight_tradable"])
    drive_feed = (
        execution.resolve_session_market_feed(session, _utc_ns(effective_now))
        if effective_now is not None
        else DataFeed.SIP
    )
    drive = _SupervisorDrive(drive_feed, (symbol,), now_utc=effective_now)
    built: list[pf.AlpacaLiveVenueCoordinator] = []
    hold_checks: list[Any] = []
    real_scan_merit_hold = execution._scan_merit_hold

    def scan_merit_hold(*args: Any) -> tuple[str | None, bool, dict[str, Any] | None]:
        if grant_at_candidate_build and not hold_checks:
            hold_checks.append("AUTONOMOUS_ENTRY")
            return None, False, None
        return real_scan_merit_hold(*args)

    def refresh_accounts(
        farm: pf.PaperFarmCoordinator, now: datetime, _session: str, **_kwargs: Any
    ) -> dict[str, dict[str, Any]]:
        # Stand-in for runner.refresh_accounts, which still demands the three paper accounts:
        # the same three broker reads, the lane equity (stamped as verified on request) and the
        # symbol-lock reconcile.
        inventory: dict[str, dict[str, Any]] = {}
        owners: dict[str, str] = {}
        for acct, lane in farm.lanes.items():
            broker = lane.trading_client
            account = broker.get_account()
            positions = broker.get_all_positions()
            orders = broker.get_orders(GetOrdersRequest(limit=500))
            inventory[acct] = {position.symbol: position for position in positions}
            owners.update(dict.fromkeys({item.symbol for item in [*positions, *orders]}, acct))
            lane.start_equity = Decimal(str(account.equity))
            if equity_verified:
                lane.equity_verified_at = now.timestamp()
        farm.symbol_lock.reconcile(owners)
        return inventory

    with contextlib.ExitStack() as stack:

        def build_coordinator(
            manifest_dir: Path, *, autonomous_opt_in: bool
        ) -> pf.AlpacaLiveVenueCoordinator:
            farm = pf.AlpacaLiveVenueCoordinator(
                manifest_dir,
                trading_client=sim,
                data_client=(
                    _FreshQuotes(now_utc=effective_now) if data_client is None else data_client
                ),
                autonomous_opt_in=autonomous_opt_in,
                market_streams=drive.streams,
            )
            lane = farm.lanes[_LIVE_ACCOUNT]
            lane.breaker.tripped = breaker_tripped
            if candidate != "FIRST":
                opposite = "SHORT" if route_side == "LONG" else "LONG"
                _seed_closed_round_trip(
                    lane,
                    symbol,
                    route_side if candidate == "REENTRY" else opposite,
                    now_utc=effective_now,
                )
            real_hold_reason = lane.entry_hold_reason

            def hold_reason(intent: Any, *, leg_merit: bool = False) -> str | None:
                hold_checks.append(intent)
                if hold_check_raises:
                    raise RuntimeError("scripted hold-check failure")
                if grant_at_candidate_build and len(hold_checks) == 1:
                    return None
                return real_hold_reason(intent, leg_merit=leg_merit)

            stack.enter_context(mock.patch.object(lane, "entry_hold_reason", hold_reason))
            built.append(farm)
            return farm

        patches: list[tuple[Any, str, Any]] = [
            (pf, "LIVE_LINEAGE_ENTRIES_ENABLED", lineage_enabled),
            (execution, "build_live_venue_coordinator", build_coordinator),
            (execution, "refresh_accounts", refresh_accounts),
            (execution, "_scan_merit_hold", scan_merit_hold),
            (execution, "_evaluate_promotion_apart", _key_a_here),
            (execution, "wait", drive.wait),
            (execution, "_atomic_write_json", drive.write_json),
            # The simulator's virtual clock runs years ahead of the wall clock; these drives
            # are about the tiers, so the broker-clock comparison (R2) reads nothing here.
            (execution, "_measure_broker_clock_skew", lambda _broker: None),
        ]
        if effective_now is not None:
            _anchor_execution_clock(stack, effective_now)
        else:
            patches.append(
                (execution.engine, "classify_us_equity_session_et", _session_classifier(session))
            )
        for target, name, replacement in patches:
            stack.enter_context(mock.patch.object(target, name, replacement))
        stack.enter_context(
            mock.patch.object(
                execution.runner, "verify_live_environment", lambda: opt_in, create=True
            )
        )
        execution.run_execution(live_dir, venue_profile=LIVE_TIERED_VENUE_ID, shared_dir=shared_dir)

    (farm,) = built
    status = json.loads((live_dir / _EXECUTION_STATUS).read_text("utf-8"))
    if sim.calls("get_asset"):
        hold_site = "before submit"  # the admission path ran: clock, asset, quote, ledger
    elif status["entry_holds"]:
        hold_site = "candidate build"
    else:
        hold_site = "no candidate"
    return SimpleNamespace(
        sim=sim,
        farm=farm,
        lane=farm.lanes[_LIVE_ACCOUNT],
        drive=drive,
        status=status,
        symbol=symbol,
        feed=drive.feed,
        opt_in=opt_in,
        hold_site=hold_site,
        hold_checks=hold_checks,
        live_dir=live_dir,
        shared_dir=shared_dir,
        shared_before=shared_before,
        shared_after=_dir_bytes(shared_dir),
        seeded_rows=int(candidate != "FIRST"),
    )


def _assert_live_supervisor_held_quietly(run: SimpleNamespace) -> None:
    """The live supervisor sent nothing, latched no fault and wrote only its own directory."""
    assert run.sim.calls(kind=MUTATING) == [] and run.sim.mutating_call_count == 0
    status = run.status
    assert status["status"] == "STOPPED" and status["entry_fault"] is False
    assert "ENTRY_HELD" not in run.drive.statuses
    assert status["paper_only"] is False and status["live_execution_enabled"] is run.opt_in
    # Not a vacuous run: the account was read and the print got through handle's freshness gate.
    assert run.sim.calls("get_account")
    assert list(status["last_trade_utc"]) == [run.feed.value]
    if run.hold_site == "before submit":
        assert run.symbol in run.drive.ever_subscribed
    else:
        # Held where the candidates are built: never subscribed, never looked up at the broker.
        assert run.drive.ever_subscribed == _STILL_WATCHED
        assert run.sim.calls("get_clock") == []
    # The supervisor held it itself: the lane's own entry path was never entered.
    assert run.lane.counters["orders_submitted"] == 0 and "entry_holds" not in run.lane.counters
    assert run.farm.symbol_lock.snapshot() == {}
    assert run.lane.duckdb_path.is_file() and _open_ledger_rows(run.lane) == 0
    assert status["managed_symbols"] == [] and status["active_positions"] == []
    # Reads the shared directory, never writes there.
    assert run.shared_after == run.shared_before


# Mid-RTH Wednesday anchor (10:30 EST, strictly outside sealed Oct 2-15 holdout) so
# same-day NY reversal lineage checks never flake across the 00:00-00:10 ET rollover window.
_PAPER_RTH_ANCHOR_UTC = datetime(2026, 12, 16, 15, 30, 0, tzinfo=UTC)


def _drive_paper_supervisor(
    root: Path,
    *,
    reverse_candidate: bool = False,
    now_utc: datetime | None = None,
) -> SimpleNamespace:
    """The same scripted scan and print on a simulator-backed paper farm (regular session).

    ``reverse_candidate`` seeds an earlier closed short, so the long candidate is a reverse.
    Passing ``now_utc`` pins execution wall-clock reads, quotes, trades, and seeded closes so
    same-day New York reversal checks are invariant across midnight ET rollovers.
    """
    manifest_dir = root / "manifests"
    manifest_dir.mkdir(parents=True)
    scan_doc, symbol, _side = (
        _scan_with_one_mover("RTH", "LONG", now_utc=now_utc)
        if now_utc is not None
        else _scan_with_one_mover("RTH", "LONG")
    )
    (manifest_dir / _SCAN_MANIFEST).write_text(json.dumps(scan_doc), encoding="utf-8")
    sims = {acct: FaultInjectingAlpacaSim(session="RTH") for acct in pf.ALPACA_LANE_PROFILES}
    for sim in sims.values():
        sim.set_price(symbol, "100.00")
    farm = pf.PaperFarmCoordinator(manifest_dir, alpaca_clients=sims)
    if reverse_candidate:
        if now_utc is not None:
            _seed_closed_round_trip(farm.lanes["ALPACA_PA1"], symbol, "SHORT", now_utc=now_utc)
        else:
            _seed_closed_round_trip(farm.lanes["ALPACA_PA1"], symbol, "SHORT")
    drive = _SupervisorDrive(DataFeed.SIP, (symbol,), now_utc=now_utc)
    with contextlib.ExitStack() as stack:
        patches: list[tuple[Any, str, Any]] = [
            (execution, "verify_paper_environment", lambda: None),
            (execution, "resolve_alpaca_env_creds", lambda: ("", "")),
            (execution, "PaperFarmCoordinator", lambda _dir: farm),
            (execution, "StockDataStream", lambda *_args, feed: drive.streams[feed]),
            (execution, "wait", drive.wait),
            (execution, "_atomic_write_json", drive.write_json),
            # As in the live drive: the simulator clock is virtual, so no skew is measured.
            (execution, "_measure_broker_clock_skew", lambda _broker: None),
            (
                execution.ExtremeMoverScanner,
                "from_env",
                lambda: SimpleNamespace(data_client=_FreshQuotes(now_utc=now_utc)),
            ),
        ]
        if now_utc is not None:
            _anchor_execution_clock(stack, now_utc)
        else:
            patches.append(
                (execution.engine, "classify_us_equity_session_et", _session_classifier("RTH"))
            )
        for target, name, replacement in patches:
            stack.enter_context(mock.patch.object(target, name, replacement))
        execution.run_execution(manifest_dir)
    entry_origins: list[str] = []
    for lane in farm.lanes.values():
        with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
            if ("paper_entry_decisions",) in db.execute("SHOW TABLES").fetchall():
                entry_origins += [
                    str(row[0])
                    for row in db.execute(
                        "SELECT origin FROM paper_entry_decisions WHERE closed_at IS NULL"
                    ).fetchall()
                ]
    return SimpleNamespace(
        sims=sims,
        farm=farm,
        drive=drive,
        symbol=symbol,
        entry_origins=entry_origins,
        status=json.loads((manifest_dir / _EXECUTION_STATUS).read_text("utf-8")),
    )


def test_live_handle_holds_quietly_without_latching_entry_fault(tmp_path: Path) -> None:
    # Control: on the paper farm the same scripted scan and print do reach submit_order, so the
    # live runs below are held by the tier and not by a drive that never gets to handle.
    # The paper lineage suffix is what it was: a candidate after a closed opposite entry still
    # goes out, as an auto-reverse. The live holds below never apply to the paper farm.
    for reverse_candidate, origin in (
        (False, "TREND_ALIGNED_LONG"),
        (True, "TREND_ALIGNED_LONG_AUTO_REVERSE"),
    ):
        paper = _drive_paper_supervisor(
            tmp_path / f"paper-{origin.lower()}",
            reverse_candidate=reverse_candidate,
            now_utc=_PAPER_RTH_ANCHOR_UTC,
        )
        paper_entries = [call for sim in paper.sims.values() for call in sim.calls("submit_order")]
        assert len(paper_entries) == 1 and paper_entries[0].outcome == "ok"
        assert sum(sim.mutating_call_count for sim in paper.sims.values()) == 1
        assert paper.entry_origins == [origin]
        assert paper.status["entry_fault"] is False and "ENTRY_HELD" not in paper.drive.statuses
        assert "ORDER_ACKNOWLEDGED" in paper.drive.statuses
        assert paper.status["managed_symbols"] == [paper.symbol]
        # Reporting holds must not affect the successful paper order or its stamps.
        assert paper.status["paper_only"] is True
        assert paper.status["live_execution_enabled"] is False
        assert paper.status["entry_holds"] == {}
        assert paper.status["venue_order_handles"]["paper_only"] is True

    # Three refused prints, one change of reason. The last print gets as far as submit.
    sims = _paper_sims()
    for sim in sims.values():
        sim.set_price("NVDA", "100.00")

    def stale_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("NVDA", "100.00", datetime.now(UTC) - timedelta(minutes=3))

    def fresh_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("NVDA", "100.00")

    with mock.patch.object(
        execution, "_submit_supervised_entry", return_value=(None, None)
    ) as submit:
        withheld = _run_p3_supervisor(
            tmp_path / "withheld",
            sims,
            session="RTH",
            ticks=5,
            scan_doc=_scan_with_movers("NVDA"),
            script={2: stale_print, 3: stale_print, 4: fresh_print},
        )
    assert submit.call_count == 1
    assert _entry_submits(sims, "NVDA") == []
    assert withheld.status["entry_holds"] == {"NVDA": "ENTRY_NOT_SUBMITTED"}
    assert withheld.status["entry_hold_changes_total"] == {
        "STALE_ENTRY_PRINT": 1,
        "ENTRY_NOT_SUBMITTED": 1,
    }

    # 1. The shipped state (no tier-3 opt-in): the scanner candidate is held where candidates
    #    are built, so it is never subscribed and the broker is never asked about it.
    shipped = _drive_live_supervisor(tmp_path / "shipped", opt_in=False)
    _assert_live_supervisor_held_quietly(shipped)
    assert shipped.hold_site == "candidate build"
    assert shipped.status["entry_holds"] == {"NVDA": "HOLD_TIER_NOT_GRANTED"}
    assert shipped.hold_checks == ["AUTONOMOUS_ENTRY"]
    assert {call.name for call in shipped.sim.call_log} == {
        "get_account",
        "get_all_positions",
        "get_orders",
    }
    # Its own status, ledger and locks are under the live directory, and nowhere else.
    assert sorted(path.name for path in (tmp_path / "shipped").iterdir()) == ["live", "manifests"]
    live_files = {path.name for path in shipped.live_dir.iterdir()}
    assert {
        _EXECUTION_STATUS,
        "paper_farm_execution.duckdb",
        "paper_farm_runner.duckdb",
        shipped.lane.duckdb_path.name,
    } <= live_files
    assert set(shipped.shared_after) == {_SCAN_MANIFEST, _TCA_MANIFEST}
    handles = shipped.status["venue_order_handles"]
    assert handles["paper_only"] is False and handles["live_execution_enabled"] is False
    assert list(shipped.status["rate_budget_live_rpm"]["per_account"]) == [_LIVE_ACCOUNT]

    # 2. Opt-in given and equity verified, or equity unverified: still held. With both the merit
    #    decides, and the rebuild that starts its calculation does not have it yet (Item 1643).
    held_cases: tuple[tuple[str, str, dict[str, Any]], ...] = (
        ("opted-in", "HOLD_LIVE_MERIT_NOT_CALCULATED", {"opt_in": True, "lineage_enabled": True}),
        ("unverified", "HOLD_LIVE_EQUITY_UNVERIFIED", {"opt_in": True, "equity_verified": False}),
        (
            "short",
            "HOLD_TIER_NOT_GRANTED",
            {"opt_in": False, "side": "SHORT", "session": "AFTER_HOURS"},
        ),
    )
    for case, reason, kwargs in held_cases:
        held = _drive_live_supervisor(tmp_path / case, **kwargs)
        _assert_live_supervisor_held_quietly(held)
        assert held.hold_site == "candidate build"
        assert held.status["entry_holds"] == {"NVDA": reason}
    #    An overnight SHORT goes to the inverse ETF, which belongs to no leg: the merit is not
    #    asked, so the reason is the old one, at the candidate build and before the submit.
    for grant in (False, True):
        inverse = _drive_live_supervisor(
            tmp_path / f"inverse-{grant}",
            opt_in=True,
            side="SHORT",
            session="OVERNIGHT",
            grant_at_candidate_build=grant,
        )
        _assert_live_supervisor_held_quietly(inverse)
        assert inverse.hold_site == ("before submit" if grant else "candidate build")
        assert inverse.status["entry_holds"] == {"NVDS": "HOLD_TIER_NOT_GRANTED"}

    # 3. A candidate that was permitted when the candidates were built is checked again just
    #    before the submit: the whole admission path runs (reads only) and it is held there.
    late = _drive_live_supervisor(tmp_path / "late", opt_in=True, grant_at_candidate_build=True)
    _assert_live_supervisor_held_quietly(late)
    assert late.hold_site == "before submit"
    assert late.hold_checks == ["AUTONOMOUS_ENTRY", "AUTONOMOUS_ENTRY"]
    assert late.status["entry_holds"] == {"NVDA": "HOLD_TIER_NOT_GRANTED"}
    assert late.sim.calls("get_clock") and late.sim.calls("get_asset")

    # 4. A reverse or re-entry candidate is owner lineage on live. It is held until lineage is
    #    resolved, without asking the lane, even with the lineage constant already flipped.
    for candidate in ("REENTRY", "REVERSE"):
        lineage = _drive_live_supervisor(
            tmp_path / candidate.lower(),
            opt_in=True,
            lineage_enabled=True,
            candidate=candidate,
            grant_at_candidate_build=True,
        )
        _assert_live_supervisor_held_quietly(lineage)
        assert lineage.hold_site == "before submit"
        assert lineage.hold_checks == ["AUTONOMOUS_ENTRY"]
        assert lineage.status["entry_holds"] == {"NVDA": "HOLD_LIVE_LINEAGE_UNRESOLVED"}

    # 5. Even a hold check that raises is a quiet HOLD, not an exception folded into a fault.
    broken = _drive_live_supervisor(tmp_path / "broken", opt_in=True, hold_check_raises=True)
    _assert_live_supervisor_held_quietly(broken)
    assert broken.status["entry_holds"] == {"NVDA": "HOLD_ENTRY_CHECK_FAILED"}

    # 6. Without published TCA evidence in the shared directory no candidate is built at all:
    #    a status, not a fault. A fresh live directory never opens the cost gate.
    no_tca = _drive_live_supervisor(tmp_path / "no-tca", opt_in=True, tca_receipt=None)
    _assert_live_supervisor_held_quietly(no_tca)
    assert no_tca.hold_site == "no candidate" and no_tca.hold_checks == []
    assert "TCA_RECALIBRATION_REQUIRED" in no_tca.drive.statuses
    assert set(no_tca.shared_after) == {_SCAN_MANIFEST}

    # 7. Nothing latched: the next start on the same live directory begins without a fault.
    again = _drive_live_supervisor(tmp_path / "shipped", opt_in=False, live_dir=shipped.live_dir)
    _assert_live_supervisor_held_quietly(again)
    assert again.drive.statuses[0] == "AWAITING_MARKET_DATA"


def test_run_execution_live_venue_parameters_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parameters = inspect.signature(execution.run_execution).parameters
    assert list(parameters) == [
        "manifest_dir",
        "stop",
        "venue_profile",
        "shared_dir",
        "valkey_publisher",
    ]
    for name in ("stop", "venue_profile", "shared_dir", "valkey_publisher"):
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters[name].default is None

    started: list[str] = []

    def must_not_run(label: str) -> Callable[..., Any]:
        def record(*_args: Any, **_kwargs: Any) -> Any:
            started.append(label)
            raise AssertionError(f"{label} must not run")

        return record

    monkeypatch.setattr(execution, "verify_paper_environment", must_not_run("paper check"))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", must_not_run("paper coordinator"))
    monkeypatch.setattr(execution, "build_live_venue_coordinator", must_not_run("live coordinator"))
    monkeypatch.setattr(execution, "StockDataStream", must_not_run("paper stream"))
    live_dir, shared_dir = tmp_path / "live" / "manifests", tmp_path / "manifests"
    shared_dir.mkdir()

    # Only the paper farm (None) and the tiered live venue can be supervised.
    monkeypatch.setattr(
        execution.runner, "verify_live_environment", must_not_run("live check"), raising=False
    )
    for venue in _STILL_REFUSED_LIVE_VENUES:
        with pytest.raises(PermissionError) as refused:
            execution.run_execution(live_dir, venue_profile=venue, shared_dir=shared_dir)
        assert str(refused.value) == f"Refused live profile {venue!r}: live_execution_enabled=False"
    not_a_venue: Any = 1000
    for venue in ("ALPACA_PAPER_1000", "IBKR_PAPER_4002", "NOT_A_VENUE", "", not_a_venue):
        with pytest.raises(
            ValueError, match=r"supervises the paper farm|Unknown execution venue profile"
        ):
            execution.run_execution(live_dir, venue_profile=venue, shared_dir=shared_dir)
    # shared_dir belongs to the live venue: the paper farm keeps everything in one directory.
    with pytest.raises(ValueError, match="live venue only"):
        execution.run_execution(tmp_path / "paper", shared_dir=shared_dir)
    assert started == []

    # Live supervision starts only behind the runner's live-environment check, whose result is
    # the tier-3 opt-in: absent, failing or not a bool, nothing is built.
    def run_live(**overrides: Any) -> None:
        kwargs: dict[str, Any] = {"venue_profile": LIVE_TIERED_VENUE_ID, "shared_dir": shared_dir}
        execution.run_execution(live_dir, **(kwargs | overrides))

    monkeypatch.delattr(execution.runner, "verify_live_environment", raising=False)
    with pytest.raises(PermissionError, match="verify_live_environment is unavailable"):
        run_live()

    def failing_check() -> bool:
        raise PermissionError("Live profile isolation check failed")

    monkeypatch.setattr(execution.runner, "verify_live_environment", failing_check, raising=False)
    with pytest.raises(PermissionError, match="isolation check failed"):
        run_live()
    for not_an_opt_in in (None, "true", 1):
        monkeypatch.setattr(execution.runner, "verify_live_environment", lambda v=not_an_opt_in: v)
        with pytest.raises(PermissionError, match="no tier-3 opt-in"):
            run_live()

    # The live directory is its own: no shared directory, the shared one, or one inside it.
    monkeypatch.setattr(execution.runner, "verify_live_environment", lambda: False)
    with pytest.raises(ValueError, match="requires shared_dir"):
        run_live(shared_dir=None)
    for own in (shared_dir, shared_dir / "live"):
        with pytest.raises(PermissionError, match="inside the shared manifest directory"):
            execution.run_execution(own, venue_profile=LIVE_TIERED_VENUE_ID, shared_dir=shared_dir)
    assert started == [] and not live_dir.exists()
    assert list(shared_dir.iterdir()) == []

    # The coordinator it is handed must be the verified live one, with both feeds and a data
    # client; a refusal leaves no file behind, in either directory.
    def coordinator(**overrides: Any) -> Callable[..., Any]:
        def build(manifest_dir: Path, *, autonomous_opt_in: bool) -> Any:
            kwargs: dict[str, Any] = {
                "trading_client": _live_sim(),
                "data_client": _FreshQuotes(),
                "autonomous_opt_in": autonomous_opt_in,
                "market_streams": dict.fromkeys((DataFeed.SIP, DataFeed.BOATS), object()),
            }
            return pf.AlpacaLiveVenueCoordinator(manifest_dir, **(kwargs | overrides))

        return build

    for build, error, message in (
        (coordinator(market_streams={DataFeed.SIP: object()}), RuntimeError, "market data stream"),
        (coordinator(data_client=None), RuntimeError, "market data client"),
        (coordinator(autonomous_opt_in=True), PermissionError, "not the verified one"),
    ):
        monkeypatch.setattr(execution, "build_live_venue_coordinator", build)
        with pytest.raises(error, match=message):
            run_live()
    paper_clients = {acct: FaultInjectingAlpacaSim() for acct in pf.ALPACA_LANE_PROFILES}
    monkeypatch.setattr(
        execution,
        "build_live_venue_coordinator",
        lambda manifest_dir, *, autonomous_opt_in: pf.PaperFarmCoordinator(
            manifest_dir, alpaca_clients=paper_clients
        ),
    )
    with pytest.raises(PermissionError, match="not the verified one"):
        run_live()
    assert not live_dir.exists() and list(shared_dir.iterdir()) == []


def test_live_cost_calibration_gate_needs_published_measured_evidence(tmp_path: Path) -> None:
    gate = execution.cost_calibration_allows_entry
    environment = inspect.signature(gate).parameters["environment"]
    assert environment.kind is inspect.Parameter.KEYWORD_ONLY and environment.default == "PAPER"
    receipt_path = tmp_path / _TCA_MANIFEST
    strict: Any
    lowercase: Any = "live"
    strict_values: tuple[Any, ...] = ("LIVE", lowercase, None)

    # A fresh directory: the paper farm may enter, as before; a live lane may not.
    assert gate(tmp_path) is True and gate(tmp_path, environment="PAPER") is True
    for strict in strict_values:
        assert gate(tmp_path, environment=strict) is False

    # Published and measured inside the envelope: both may enter.
    receipt_path.write_text(json.dumps(_MEASURED_TCA_RECEIPT), encoding="utf-8")
    assert gate(tmp_path) is True and gate(tmp_path, environment="LIVE") is True

    # Published but nothing measured (or no usable row count): true only vacuously, so paper
    # keeps today's answer and live holds.
    for rows in (0, -1, True, "12", None):
        receipt_path.write_text(
            json.dumps(_MEASURED_TCA_RECEIPT | {"duckdb_tca_rows": rows}), encoding="utf-8"
        )
        assert gate(tmp_path) is True
        assert gate(tmp_path, environment="LIVE") is False
    unmeasured = {k: v for k, v in _MEASURED_TCA_RECEIPT.items() if k != "duckdb_tca_rows"}
    receipt_path.write_text(json.dumps(unmeasured), encoding="utf-8")
    assert gate(tmp_path) is True and gate(tmp_path, environment="LIVE") is False

    # An adverse or malformed receipt blocks both, exactly as it blocked paper before.
    for adverse in (
        {"parity_within_2x_envelope": False},
        {"duckdb_errors": ["locked"]},
        {"liquid_ge10_within_2x_envelope": False},
        {"paper_only": False},
        {"live_execution_enabled": True},
        {"schema_version": "tier0.tca-calibration-manifest.v0"},
    ):
        receipt_path.write_text(json.dumps(_MEASURED_TCA_RECEIPT | adverse), encoding="utf-8")
        assert gate(tmp_path) is False and gate(tmp_path, environment="LIVE") is False


def test_supervisor_broker_mutations_all_go_through_the_lane_choke_point() -> None:
    tree = ast.parse(Path(inspect.getfile(execution)).read_text(encoding="utf-8"))
    tv_confirm_calls = {
        id(node)
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef)
        and function.name.startswith("submit_confirmed_tv_preset_")
        for node in ast.walk(function)
    }
    direct: list[int] = []
    routed: dict[str, int] = dict.fromkeys(_CHOKE_POINT_METHODS, 0)
    integrity_checks = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            # The old per-site flag checks read lane.paper_only; assert_integrity replaced them.
            assert node.attr != "paper_only", f"line {node.lineno}"
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if isinstance(key, ast.Constant) and key.value in (
                    "paper_only",
                    "live_execution_enabled",
                ):
                    # A stamp is derived from the environment, never a literal.
                    assert not isinstance(value, ast.Constant), f"line {value.lineno}"
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        name = node.func.attr
        integrity_checks += int(name == "assert_integrity")
        if name in _BROKER_MUTATIONS:
            direct.append(node.lineno)
        if name not in _CHOKE_POINT_METHODS:
            continue
        routed[name] += 1
        intents = [keyword.value for keyword in node.keywords if keyword.arg == "intent"]
        if name == "broker_submit":
            assert len(intents) == 1 and isinstance(intents[0], ast.Constant)
            operator_confirmed = id(node) in tv_confirm_calls
            assert intents[0].value == (
                "OPERATOR_CONFIRMED_ENTRY" if operator_confirmed else "PROTECTIVE"
            ), f"line {node.lineno}"
        else:
            # Cancels and replaces take the PROTECTIVE default.
            assert intents == [], f"line {node.lineno}"
    assert direct == []
    assert routed["broker_submit"] >= 3 and routed["broker_cancel"] >= 4
    assert routed["broker_replace"] >= 1 and integrity_checks >= 2
    # The supervisor walks its coordinator's own accounts, never the paper lane table.
    supervisor_names = {
        node.id
        for function in ast.walk(tree)
        if isinstance(function, ast.FunctionDef) and function.name == "run_execution"
        for node in ast.walk(function)
        if isinstance(node, ast.Name)
    }
    assert supervisor_names and "ALPACA_LANE_PROFILES" not in supervisor_names


def test_tv_confirm_paper_handoff_refuses_a_live_lane(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.tv.bridge import stage_tv_alert_preset

    confirm_at = datetime(2026, 10, 15, 12, 30, tzinfo=UTC)  # 08:30 New York, pre-market
    payload: dict[str, object] = {
        "schema_version": "tier0.tv-alert.v1",
        "symbol": "NVDA",
        "ts_utc_ms": 1795746660000,
        "bar_confirmed": True,
        "side": "BUY",
        "qty": 1,
        "venue": "ALPACA",
        "session": "PRE_MARKET",
        "order_type": "STOP_LIMIT",
        "trigger_price": 100.0,
        "stop_price": 98.5,
        "limit_collar_bps": 35.0,
        "trailing_schedule": "baseline",
        "natr_pct": 0.02,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "SignalExecutionStrategy",
        "semi_auto_confirmed": False,
        "data_source": "alpaca_sip",
    }

    def stage(manifest_dir: Path) -> str:
        staged = stage_tv_alert_preset(
            payload,
            now_utc=confirm_at,
            origin=PresetOrigin.SCAN,
            staged_path=manifest_dir / "tv_sota_pack" / "staged_tv_presets.json",
            watchlist_path=manifest_dir / "missing_wl.json",
            venue="ALPACA",
            expected_source="alpaca_sip",
            live_intake=False,
        )
        return str(staged["alert_id"])

    quote = SimpleNamespace(bid_price=100.0, ask_price=100.01, timestamp=confirm_at)
    quotes = SimpleNamespace(get_stock_latest_quote=lambda _request: {"NVDA": quote})
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "cost_calibration_allows_entry", lambda _dir: True)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=quotes)
    )

    # Paper: the preview stamps are what they were, and the confirmed order goes out once.
    paper_dir = tmp_path / "paper"
    paper_sims = {acct: FaultInjectingAlpacaSim() for acct in pf.ALPACA_LANE_PROFILES}
    paper_farm = pf.PaperFarmCoordinator(paper_dir, alpaca_clients=paper_sims)
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: paper_farm)
    alert_id = stage(paper_dir)
    preview = execution.submit_confirmed_tv_preset_paper(
        paper_dir, alert_id=alert_id, dry_run=True, now_utc=confirm_at
    )
    assert preview["paper_only"] is True and preview["live_execution_enabled"] is False
    assert sum(sim.mutating_call_count for sim in paper_sims.values()) == 0
    sent = execution.submit_confirmed_tv_preset_paper(
        paper_dir, alert_id=alert_id, now_utc=confirm_at
    )
    assert sent["submitted"] is True and sent["paper_only"] is True
    assert [call.name for sim in paper_sims.values() for call in sim.calls(kind=MUTATING)] == [
        "submit_order"
    ]

    # Handed a live coordinator, the paper handoff refuses the lane and sends nothing: a valid
    # live lane passes its own integrity check, so the handoff checks the environment itself.
    live_dir = tmp_path / "live"
    live_sim = _live_sim()
    live_farm = pf.AlpacaLiveVenueCoordinator(live_dir, trading_client=live_sim)
    live_farm.lanes[_LIVE_ACCOUNT].equity_verified_at = confirm_at.timestamp()
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: live_farm)
    monkeypatch.setattr(execution, "refresh_accounts", lambda *_args, **_kwargs: {})
    live_alert_id = stage(live_dir)
    for dry_run in (True, False):
        with pytest.raises(PermissionError) as refusal:
            execution.submit_confirmed_tv_preset_paper(
                live_dir, alert_id=live_alert_id, dry_run=dry_run, now_utc=confirm_at
            )
        assert str(refusal.value) == "Live execution disabled; paper_only=True enforced."
    assert live_sim.call_log == []


def test_adoption_stop_attach_fault_still_builds_the_tick_supervised_guard(
    tmp_path: Path,
) -> None:
    sim = _live_sim(session="RTH")
    farm = pf.AlpacaLiveVenueCoordinator(tmp_path / "live", trading_client=sim)
    lane = farm.lanes[_LIVE_ACCOUNT]
    sim.open_position("AMD", 10, "100.00")
    sim.open_position("NVDA", 5, "200.00")
    slots_before = _budget_slots_used(lane)

    # The broker refuses the first native stop. Adoption carries on: that position gets a Guard
    # without a broker stop (tick-supervised), the next one gets its resting stop.
    sim.fail_next("submit_order", 403)
    guards: dict[str, execution.Guard] = {}
    adopted = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert [guard.symbol for guard in adopted] == ["AMD", "NVDA"] == list(guards)
    assert guards["AMD"].child is None and guards["NVDA"].child is not None
    assert lane.counters["adoption_stop_attach_faults"] == 1
    assert lane.counters["adopted_external"] == 2
    assert [call.outcome for call in sim.calls("submit_order")] == ["fault:403", "ok"]
    assert len(sim.calls(kind=MUTATING)) == 2
    assert _budget_slots_used(lane) == slots_before + 2  # both from the exit reserve
    resting = sim.inspect_orders("open")
    assert [(order.symbol, order.side, order.time_in_force) for order in resting] == [
        ("NVDA", OrderSide.SELL, TimeInForce.GTC)
    ]
    assert Decimal(str(resting[0].qty)) == Decimal("5")
    assert _open_ledger_rows(lane) == 2

    # The Guard without a broker stop still protects: a breach on a tick sends the exit, and
    # the Guard with one ratchets it. Both go through the lane's choke point.
    assert guards["AMD"].stop < Decimal("100.00")
    guards["AMD"].on_price(guards["AMD"].stop - Decimal("0.50"), "RTH")
    exits = sim.calls("submit_order")[2:]
    assert [call.outcome for call in exits] == ["ok"]
    assert exits[0].payload["symbol"] == "AMD" and exits[0].payload["side"] == "sell"
    assert sim.inspect_position("AMD") is None
    first_stop = guards["NVDA"].stop
    sim.set_price("NVDA", "230.00")
    guards["NVDA"].on_price(Decimal("230.00"), "RTH")
    # Pending replace does not advance guard.stop prematurely until the broker confirms it.
    assert guards["NVDA"].stop == first_stop
    assert [call.outcome for call in sim.calls("replace_order_by_id")] == ["ok"]
    assert lane.counters["stop_replaces"] == 1
    sim.complete_replace()
    guards["NVDA"].fetch()
    assert guards["NVDA"].stop > first_stop

    # Only a broker refusal is absorbed. A lane that is no longer what it was built as raises
    # the lane's own refusal before any position is read or any order is sent.
    sim.open_position("MSFT", 3, "300.00")
    calls_before = len(sim.call_log)
    with (
        mock.patch.object(lane, "paper_only", True),
        pytest.raises(PermissionError) as refusal,
    ):
        execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert str(refusal.value) == _PAPER_ONLY_REFUSAL
    assert len(sim.call_log) == calls_before and "MSFT" not in guards


# ------------------- stop coverage (R1), exit state machine (R4) and adoption (R5): simulator

_STOP_ORDER_TYPES = (OrderType.STOP, OrderType.STOP_LIMIT, OrderType.TRAILING_STOP)


def _live_farm(
    directory: Path, sim: FaultInjectingAlpacaSim
) -> tuple[pf.AlpacaLiveVenueCoordinator, pf.AlpacaPaperLane]:
    farm = pf.AlpacaLiveVenueCoordinator(directory, trading_client=sim)
    return farm, farm.lanes[_LIVE_ACCOUNT]


def _resting_stops(sim: FaultInjectingAlpacaSim, symbol: str) -> list[Any]:
    """Open orders that are stop coverage by the account-facts rule: GTC stops, not ``held``."""
    return [
        order
        for order in sim.inspect_orders("open", symbol)
        if order.type in _STOP_ORDER_TYPES
        and order.time_in_force is TimeInForce.GTC
        and order.status is not OrderStatus.HELD
    ]


def _stop_cover_qty(sim: FaultInjectingAlpacaSim, symbol: str) -> Decimal:
    return sum(
        (
            Decimal(str(order.qty)) - Decimal(str(order.filled_qty))
            for order in _resting_stops(sim, symbol)
        ),
        Decimal("0"),
    )


def _position_qty(sim: FaultInjectingAlpacaSim, symbol: str) -> Decimal:
    position = sim.inspect_position(symbol)
    return Decimal("0") if position is None else Decimal(str(position.qty))


def _cover(
    farm: pf.PaperFarmCoordinator, guards: dict[str, execution.Guard], session: str
) -> list[str]:
    return execution.ensure_native_protective_stops(
        farm, guards, session=session, now_utc=datetime.now(UTC)
    )


def _tick(guard: execution.Guard, price: Decimal | str, session: str) -> None:
    """One supervised print for the guard, with its one-second exit throttle lifted."""
    guard.last_exit_check = 0.0
    guard.on_price(Decimal(str(price)), session)


def _broker_positions(sim: FaultInjectingAlpacaSim) -> dict[str, dict[str, Any]]:
    return {_LIVE_ACCOUNT: {position.symbol: position for position in sim.get_all_positions()}}


def _collared(guard: execution.Guard, price: Decimal, session: str, rung: int) -> Decimal:
    """The exit limit of ladder rung ``rung`` (1 = the session collar, 3 = the widest)."""
    _, schedule = execution.engine.select_pooled_trailing_schedule(guard.natr)
    collar = execution.engine.get_session_protection_profile(session, schedule).limit_collar_pct
    return execution.engine.compute_collared_limit_price(price, guard.side, collar * rung)


class _IdleStream:
    """A market-data stream that never delivers a print."""

    def __init__(self, drive: _TimerDrive) -> None:
        self.drive = drive

    def subscribe_trades(self, callback: Callable[[Any], Any], *symbols: str) -> None:
        del callback
        self.drive.ever_subscribed.update(symbols)

    def unsubscribe_trades(self, *symbols: str) -> None:
        del symbols

    def run(self) -> None:
        assert self.drive.finished.wait(60), "the supervisor loop never finished its ticks"

    def stop(self) -> None:
        self.drive.finished.set()


class _TimerDrive:
    """Drives the supervisor loop tick by tick with no market data and no scanner file.

    ``script[n]`` runs just before the loop's n-th tick, on the supervisor's own thread and
    outside its lock: it plays the owner or the broker acting between two ticks.
    """

    def __init__(self, script: dict[int, Callable[[], None]], ticks: int) -> None:
        self.script = script
        self.ticks = ticks
        self.loop_ticks = 0
        self.finished = threading.Event()
        self.ever_subscribed: set[str] = set()
        self.streams = {feed: _IdleStream(self) for feed in (DataFeed.SIP, DataFeed.BOATS)}

    def wait(self, futures: Any, timeout: float | None = None, return_when: str = "") -> Any:
        del timeout  # the supervisor's 1 s tick, shortened so that a drive takes milliseconds
        self.loop_ticks += 1
        step = self.script.get(self.loop_ticks)
        if step is not None:
            step()
        if self.loop_ticks > self.ticks:
            self.finished.set()
            return futures_wait(futures, timeout=30, return_when=return_when)
        return futures_wait(futures, timeout=0.005, return_when=return_when)


def _run_live_supervisor_on_timer(
    root: Path,
    sim: FaultInjectingAlpacaSim,
    *,
    session: str,
    script: dict[int, Callable[[], None]],
    ticks: int,
) -> SimpleNamespace:
    """Run ``run_execution`` on a live coordinator with nothing but its own loop tick.

    The shared directory stays empty (no scanner manifest, no TCA receipt), no trade print is
    delivered, and the stop-coverage cadence is zero so that every loop tick reconciles.
    """
    shared_dir = root / "manifests"
    live_dir = root / "live" / "manifests"
    shared_dir.mkdir(parents=True)
    drive = _TimerDrive(script, ticks)
    built: list[pf.AlpacaLiveVenueCoordinator] = []
    account_refreshes: list[datetime] = []

    def build_coordinator(
        manifest_dir: Path, *, autonomous_opt_in: bool
    ) -> pf.AlpacaLiveVenueCoordinator:
        farm = pf.AlpacaLiveVenueCoordinator(
            manifest_dir,
            trading_client=sim,
            data_client=_FreshQuotes(),
            autonomous_opt_in=autonomous_opt_in,
            market_streams=drive.streams,
        )
        built.append(farm)
        return farm

    def refresh_accounts(
        farm: pf.PaperFarmCoordinator, now: datetime, _session: str, **_kwargs: Any
    ) -> dict[str, dict[str, Any]]:
        # Stand-in for runner.refresh_accounts (it still demands the three paper accounts).
        account_refreshes.append(now)
        inventory: dict[str, dict[str, Any]] = {}
        for acct, lane in farm.lanes.items():
            lane.start_equity = Decimal(str(lane.trading_client.get_account().equity))
            inventory[acct] = {pos.symbol: pos for pos in lane.trading_client.get_all_positions()}
        return inventory

    with contextlib.ExitStack() as stack:
        for target, name, replacement in (
            (execution, "build_live_venue_coordinator", build_coordinator),
            (execution, "refresh_accounts", refresh_accounts),
            (execution, "wait", drive.wait),
            (execution, "STOP_COVERAGE_RECONCILE_SECS", 0.0),
            (execution.engine, "classify_us_equity_session_et", _session_classifier(session)),
        ):
            stack.enter_context(mock.patch.object(target, name, replacement))
        stack.enter_context(
            mock.patch.object(
                execution.runner, "verify_live_environment", lambda: False, create=True
            )
        )
        execution.run_execution(live_dir, venue_profile=LIVE_TIERED_VENUE_ID, shared_dir=shared_dir)

    (farm,) = built
    return SimpleNamespace(
        farm=farm,
        lane=farm.lanes[_LIVE_ACCOUNT],
        drive=drive,
        status=json.loads((live_dir / _EXECUTION_STATUS).read_text("utf-8")),
        live_dir=live_dir,
        shared_dir=shared_dir,
        account_refreshes=len(account_refreshes),
    )


@pytest.mark.parametrize("session", ["PRE_MARKET", "AFTER_HOURS", "OVERNIGHT", "CLOSED"])
def test_offhours_adopted_position_gets_resting_gtc_stop(tmp_path: Path, session: str) -> None:
    sim = _live_sim(session=session)
    sim.set_asset("NVDA", attributes=["overnight_tradable"])
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}

    # Adoption alone arms the synthetic supervision of the session and sends nothing.
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session=session)
    assert sim.mutating_call_count == 0 and guard.child is None
    assert lane.supervised_stops[guard.client_id].status == "ARMED"

    # The stop-coverage reconciler rests a GTC stop for the whole position, in any session.
    slots = _budget_slots_used(lane)
    assert _cover(farm, guards, session) == [f"{_LIVE_ACCOUNT}:NVDA:STOP_ATTACHED"]
    (stop,) = sim.inspect_orders("open", "NVDA")
    assert stop.type is OrderType.STOP and stop.side is OrderSide.SELL
    assert stop.time_in_force is TimeInForce.GTC and stop.status is OrderStatus.ACCEPTED
    assert Decimal(str(stop.qty)) == 10 and Decimal(str(stop.stop_price)) == guard.stop
    assert stop.client_order_id.startswith(f"stop-{guard.client_id}-")
    assert guard.lifecycle_id in stop.client_order_id and guard.child.id == str(stop.id)
    assert _stop_cover_qty(sim, "NVDA") == _position_qty(sim, "NVDA") == 10
    assert lane.counters["stop_attaches"] == 1 and _budget_slots_used(lane) == slots + 1
    # The invariant holds now: a second pass sends nothing, and the synthetic supervision of
    # the session stays armed alongside the resting stop.
    assert _cover(farm, guards, session) == [] and len(sim.calls("submit_order")) == 1
    assert lane.supervised_stops[guard.client_id].status == "ARMED"

    # Off-hours the resting stop does not fire, however far the price goes through it.
    breach = guard.stop - Decimal("0.50")
    sim.set_price("NVDA", str(breach))
    assert sim.inspect_order(stop.id).status is OrderStatus.ACCEPTED
    assert _position_qty(sim, "NVDA") == 10

    if session == "CLOSED":
        # Nothing trades while the market is closed. At the next regular open the stop is
        # armed and the broker itself sells: no harness call is involved.
        mutations = sim.mutating_call_count
        sim.set_session("RTH")
        assert sim.inspect_order(stop.id).status is OrderStatus.FILLED
        assert sim.inspect_position("NVDA") is None and sim.mutating_call_count == mutations
        return

    # In a trading session the tick supervision acts: the first tick releases the shares the
    # resting stop holds, the next one sells with the session's collared extended-hours limit.
    _tick(guard, breach, session)
    assert [call.name for call in sim.calls(kind=MUTATING)] == [
        "submit_order",
        "cancel_order_by_id",
    ]
    assert sim.inspect_order(stop.id).status is OrderStatus.CANCELED
    _tick(guard, breach, session)
    exit_order = sim.calls("submit_order")[-1].payload
    assert exit_order["type"] == "limit" and exit_order["extended_hours"] is True
    assert exit_order["side"] == "sell" and Decimal(str(exit_order["qty"])) == 10
    assert Decimal(str(exit_order["limit_price"])) == _collared(guard, breach, session, 1)
    assert exit_order["client_order_id"] == f"exit-{guard.client_id}"
    assert sim.inspect_position("NVDA") is None
    # Flat by broker truth: the lifecycle and its ledger row are closed, no fault is left.
    _tick(guard, breach, session)
    assert guard.lifecycle_closed is True and guard.protection_fault_code is None
    assert _open_ledger_rows(lane) == 0 and len(sim.calls("submit_order")) == 2


def test_stop_reattached_after_external_cancel(tmp_path: Path) -> None:
    # 1. The reconciler itself: a stop cancelled from outside is found gone by its id and
    #    replaced by a new order of the same lifecycle under a new client order id.
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    (first,) = _resting_stops(sim, "NVDA")
    assert guard.child.id == str(first.id) and _cover(farm, guards, "RTH") == []

    sim.external_cancel(first.id)
    assert _stop_cover_qty(sim, "NVDA") == 0
    assert _cover(farm, guards, "RTH") == [f"{_LIVE_ACCOUNT}:NVDA:STOP_ATTACHED"]
    (second,) = _resting_stops(sim, "NVDA")
    assert second.id != first.id and second.client_order_id != first.client_order_id
    assert guard.lifecycle_id in first.client_order_id
    assert guard.lifecycle_id in second.client_order_id
    assert Decimal(str(second.qty)) == 10 and Decimal(str(second.stop_price)) == guard.stop
    assert guard.child.id == str(second.id) and _cover(farm, guards, "RTH") == []
    assert [call.outcome for call in sim.calls(kind=MUTATING)] == ["ok", "ok"]

    # A list that lags (it shows no open order at all) must not make the reconciler stack a
    # second stop: the stop the guard knows is asked for by its id. The same holds across a
    # rebuild of the guards, which finds no stop in such a list.
    with mock.patch.object(sim, "get_orders", return_value=[]):
        assert _cover(farm, guards, "RTH") == []
        rebuilt = execution.restore_guards(farm, _broker_positions(sim), existing_guards=guards)
        assert rebuilt["NVDA"].child is not None and rebuilt["NVDA"].child.id == str(second.id)
        assert _cover(farm, rebuilt, "RTH") == []
    assert len(sim.calls("submit_order")) == 2 and _stop_cover_qty(sim, "NVDA") == 10

    # 2. The supervisor loop does it on its own tick: no trade print arrives and there is no
    #    scanner file, yet the cancelled stop is back one tick later.
    timer_sim = _live_sim(session="RTH")
    timer_sim.open_position("NVDA", 10, "100.00")
    cancelled: list[Any] = []

    def cancel_stop_from_outside() -> None:
        (resting,) = _resting_stops(timer_sim, "NVDA")
        cancelled.append(resting.id)
        timer_sim.external_cancel(resting.id)

    run = _run_live_supervisor_on_timer(
        tmp_path / "timer",
        timer_sim,
        session="RTH",
        script={2: cancel_stop_from_outside},
        ticks=3,
    )
    (replacement,) = _resting_stops(timer_sim, "NVDA")
    assert len(cancelled) == 1 and replacement.id != cancelled[0]
    assert timer_sim.inspect_order(cancelled[0]).status is OrderStatus.CANCELED
    assert Decimal(str(replacement.qty)) == 10
    assert [call.outcome for call in timer_sim.calls(kind=MUTATING)] == ["ok", "ok"]
    status = run.status
    assert status["status"] == "STOPPED" and status["entry_fault"] is False
    assert status["managed_symbols"] == ["NVDA"] and status["last_trade_utc"] == {}
    assert status["stop_coverage"]["reconcile_faults"] == 0
    assert run.lane.counters["stop_attaches"] == 2 and run.drive.loop_ticks == 4
    assert list(run.shared_dir.iterdir()) == []


def test_stop_resized_when_position_grows(tmp_path: Path) -> None:
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    (first,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(first.qty)) == 10

    # The owner adds five shares by hand: one stop still, resized to the whole position.
    sim.open_position("NVDA", 5, "100.00")
    assert _stop_cover_qty(sim, "NVDA") == 10 and _position_qty(sim, "NVDA") == 15
    # A successful resize also ends an expired stop retry sequence.
    guard.stop_attach_fault_count = 2
    guard.next_stop_attach_mono = time.monotonic() - 1
    assert _cover(farm, guards, "RTH") == [f"{_LIVE_ACCOUNT}:NVDA:STOP_RESIZED"]
    assert (guard.stop_attach_fault_count, guard.next_stop_attach_mono) == (0, 0.0)
    # While the replacement is in transit (pending_new), the reconciler waits instead of cancelling.
    assert _cover(farm, guards, "RTH") == []
    sim.complete_replace()
    (grown,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(grown.qty)) == 15 and grown.replaces == first.id
    assert Decimal(str(grown.stop_price)) == guard.stop and guard.child.id == str(grown.id)
    assert lane.counters["stop_resizes"] == 1 and _cover(farm, guards, "RTH") == []

    # It follows the position down as well: a stop must never sell more than is held. The
    # resize above was a replace a moment ago, so this one waits out the LIVE replace
    # throttle (R14) and goes out on a later reconcile. Passing the reduced position snapshot
    # tests shrink-resize without violating Alpaca's resting-stop share reservation check.
    shrunk_snapshots = {
        _LIVE_ACCOUNT: (
            [
                SimpleNamespace(
                    symbol="NVDA",
                    qty="12",
                    side="long",
                    avg_entry_price="100.00",
                    current_price="100.00",
                )
            ],
            list(sim.inspect_orders("open")),
        )
    }
    now_utc = datetime.now(UTC)
    assert execution.ensure_native_protective_stops(
        farm, guards, session="RTH", now_utc=now_utc, snapshots=shrunk_snapshots
    ) == [f"{_LIVE_ACCOUNT}:NVDA:REPLACE_THROTTLED"]
    guard.last_stop_replace_mono -= 1.5
    assert execution.ensure_native_protective_stops(
        farm, guards, session="RTH", now_utc=now_utc, snapshots=shrunk_snapshots
    ) == [f"{_LIVE_ACCOUNT}:NVDA:STOP_RESIZED"]
    sim.complete_replace()
    (shrunk,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(shrunk.qty)) == 12
    # Three shares are now unreserved at the broker, so the owner's 3-share sale succeeds cleanly.
    sim.open_position("NVDA", -3, "100.00")
    assert Decimal(str(shrunk.qty)) == 12 == _position_qty(sim, "NVDA")
    assert guard.child.id == str(shrunk.id) and _cover(farm, guards, "RTH") == []
    assert [call.name for call in sim.calls(kind=MUTATING)] == [
        "submit_order",
        "replace_order_by_id",
        "replace_order_by_id",
    ]
    # The resized stop is the one the guard ratchets, and the one the broker executes. The
    # resize was a replace a moment ago, so the one-second replace throttle (R14) is lifted.
    sim.set_price("NVDA", "104.00")
    guard.last_stop_replace_mono = 0.0
    guard.on_price(Decimal("104.00"), "RTH")
    sim.complete_replace()
    guard.fetch()
    (ratcheted,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(ratcheted.stop_price)) == guard.stop > Decimal(str(shrunk.stop_price))
    assert Decimal(str(ratcheted.qty)) == 12
    # A ratcheted stop is still the harness's own (the replacement keeps the id form): when
    # the position grows again it is resized, not joined by a second stop.
    assert str(ratcheted.client_order_id).startswith(f"stop-{guard.client_id}-")
    sim.open_position("NVDA", 2, "104.00")
    guard.last_stop_replace_mono = 0.0  # the ratchet was a replace a moment ago (R14)
    assert _cover(farm, guards, "RTH") == [f"{_LIVE_ACCOUNT}:NVDA:STOP_RESIZED"]
    sim.complete_replace()
    guard.fetch()
    (regrown,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(regrown.qty)) == 14 and Decimal(str(regrown.stop_price)) == guard.stop
    sim.set_price("NVDA", str(guard.stop - Decimal("0.05")))
    assert sim.inspect_position("NVDA") is None


def test_premarket_to_rth_rollover_attaches_stop(tmp_path: Path) -> None:
    # 1. The pre-market attach is refused by an exhausted rate budget. That is counted, never
    #    silent, and retried; the position is tick-supervised meanwhile.
    sim = _live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "deferred", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")
    initial_stop = guard.stop
    before_open = datetime.now(UTC)
    for _ in range(lane.rate_budget.max_rpm):
        assert lane.rate_budget.try_consume(before_open.timestamp(), is_exit=True) is True
    for expected_count in (1, 2):
        assert execution.ensure_native_protective_stops(
            farm, guards, session="PRE_MARKET", now_utc=before_open
        ) == [f"{_LIVE_ACCOUNT}:NVDA:DEFERRED_RATE_BUDGET"]
        assert lane.counters["stop_attach_deferred_total"] == expected_count
    assert sim.mutating_call_count == 0 and _stop_cover_qty(sim, "NVDA") == 0

    # Pre-market prints ratchet the guard's own stop. At the regular open, with budget again,
    # the reconciler attaches the native stop at the ratcheted level and it is armed at once.
    sim.set_price("NVDA", "103.00")
    guard.on_price(Decimal("103.00"), "PRE_MARKET")
    assert guard.stop > initial_stop and sim.mutating_call_count == 0
    sim.set_session("RTH")
    at_open = before_open + timedelta(seconds=61)
    assert execution.ensure_native_protective_stops(
        farm, guards, session="RTH", now_utc=at_open
    ) == [f"{_LIVE_ACCOUNT}:NVDA:STOP_ATTACHED"]
    (stop,) = _resting_stops(sim, "NVDA")
    assert stop.status is OrderStatus.NEW and Decimal(str(stop.qty)) == 10
    assert Decimal(str(stop.stop_price)) == guard.stop
    # The broker owns the trigger now: a fall through the stop sells without a harness call.
    mutations = sim.mutating_call_count
    sim.set_price("NVDA", str(guard.stop - Decimal("0.05")))
    assert sim.inspect_position("NVDA") is None and sim.mutating_call_count == mutations

    # 2. A stop that has rested since pre-market keeps its price off-hours and is brought to
    #    the ratcheted level by the first reconcile of the regular session.
    resting_sim = _live_sim(session="PRE_MARKET")
    resting_sim.open_position("NVDA", 10, "100.00")
    resting_farm, resting_lane = _live_farm(tmp_path / "resting", resting_sim)
    resting_guards: dict[str, execution.Guard] = {}
    (resting_guard,) = execution.adopt_unmanaged_broker_positions(
        resting_farm, resting_guards, session="PRE_MARKET"
    )
    assert _cover(resting_farm, resting_guards, "PRE_MARKET") == [
        f"{_LIVE_ACCOUNT}:NVDA:STOP_ATTACHED"
    ]
    (queued,) = _resting_stops(resting_sim, "NVDA")
    assert queued.status is OrderStatus.ACCEPTED
    resting_sim.set_price("NVDA", "103.00")
    resting_guard.on_price(Decimal("103.00"), "PRE_MARKET")
    assert resting_guard.stop > Decimal(str(queued.stop_price))
    assert _cover(resting_farm, resting_guards, "PRE_MARKET") == []
    resting_sim.set_session("RTH")
    assert _cover(resting_farm, resting_guards, "RTH") == [f"{_LIVE_ACCOUNT}:NVDA:STOP_REPRICED"]
    resting_sim.complete_replace()
    (armed,) = _resting_stops(resting_sim, "NVDA")
    assert armed.status is OrderStatus.NEW and armed.replaces == queued.id
    assert Decimal(str(armed.stop_price)) == resting_guard.stop
    assert Decimal(str(armed.qty)) == 10 and resting_guard.child.id == str(armed.id)
    assert resting_lane.counters["stop_reprices"] == 1
    assert _cover(resting_farm, resting_guards, "RTH") == []
    assert _cover(resting_farm, resting_guards, "RTH") == []


def _partially_filled_oto_entry(
    root: Path, wash_trade_model: Literal["assumed", "documented"]
) -> tuple[FaultInjectingAlpacaSim, pf.PaperFarmCoordinator, dict[str, execution.Guard], int]:
    """A paper OTO entry of which four shares have filled; its stop leg is still ``held``."""
    sim = FaultInjectingAlpacaSim(session="RTH", auto_fill=False, wash_trade_model=wash_trade_model)
    sim.set_price("NVDA", "100.00")
    sims = {
        acct: sim if acct == "ALPACA_PA1" else FaultInjectingAlpacaSim(session="RTH")
        for acct in pf.ALPACA_LANE_PROFILES
    }
    farm = pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    lane = farm.lanes["ALPACA_PA1"]
    entry = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        client_order_id="noesis-partial-oto",
    )
    assert entry is not None and entry["protective_stop_mode"] == "NATIVE_OTO_STOP"
    full_qty = int(entry["qty"])
    assert full_qty > 4
    sim.fill_partial(entry["broker_order_id"], 4)
    parent = sim.get_order_by_id(entry["broker_order_id"], GetOrderByIdRequest(nested=True))
    stop = Decimal(str(entry["stop_price"]))
    guard = execution.Guard(
        lane,
        "noesis-partial-oto",
        "NVDA",
        "LONG",
        stop,
        stop,
        Decimal("0.015"),
        "RTH",
        False,
        parent,
    )
    guard.fetch()
    assert guard.child.status.value == "held" and _position_qty(sim, "NVDA") == 4
    # The held leg protects nothing: by the coverage rule no share has a resting stop.
    assert _stop_cover_qty(sim, "NVDA") == 0
    return sim, farm, {"NVDA": guard}, full_qty


def test_partial_oto_fill_gets_standalone_stop(tmp_path: Path) -> None:
    # 1. The filled shares of a partially filled OTO parent get a standalone stop of their own
    #    lifecycle (here the broker accepts a stop next to the open parent).
    sim, farm, guards, full_qty = _partially_filled_oto_entry(tmp_path / "accepted", "assumed")
    lane = farm.lanes["ALPACA_PA1"]
    guard = guards["NVDA"]
    assert _cover(farm, guards, "RTH") == ["ALPACA_PA1:NVDA:STOP_ATTACHED"]
    (standalone,) = _resting_stops(sim, "NVDA")
    assert standalone.type is OrderType.STOP and standalone.side is OrderSide.SELL
    assert Decimal(str(standalone.qty)) == 4 and Decimal(str(standalone.stop_price)) == guard.stop
    assert standalone.client_order_id.startswith(f"stop-{guard.parent.id}-")
    assert _cover(farm, guards, "RTH") == [] and lane.counters["stop_attaches"] == 1

    # When the parent fills completely its own stop leg arms for the full size. The standalone
    # stop is released, so the resting stop quantity never stays above the position.
    sim.fill(guard.parent.id)
    assert _position_qty(sim, "NVDA") == full_qty
    assert _cover(farm, guards, "RTH") == ["ALPACA_PA1:NVDA:STOP_RELEASED"]
    (leg,) = _resting_stops(sim, "NVDA")
    assert leg.id != standalone.id and Decimal(str(leg.qty)) == full_qty
    assert sim.inspect_order(standalone.id).status is OrderStatus.CANCELED
    assert _stop_cover_qty(sim, "NVDA") == _position_qty(sim, "NVDA")
    assert _cover(farm, guards, "RTH") == [] and lane.counters["stop_releases"] == 1

    # 2. By the broker's documented self-trade rule a stop against the still-open parent is
    #    refused (HTTP 403). That is its own counted outcome and backs off: it is not retried
    #    on every tick, and the tick-supervised guard still gets the filled shares out.
    refused_sim, refused_farm, refused_guards, _ = _partially_filled_oto_entry(
        tmp_path / "refused", "documented"
    )
    refused_lane = refused_farm.lanes["ALPACA_PA1"]
    refused_guard = refused_guards["NVDA"]
    assert _cover(refused_farm, refused_guards, "RTH") == [
        "ALPACA_PA1:NVDA:BLOCKED_BY_OPPOSITE_SIDE_ORDER"
    ]
    assert refused_lane.counters["stop_attach_blocked_opposite_side"] == 1
    assert refused_lane.counters["stop_attach_faults"] == 1
    assert [call.outcome for call in refused_sim.calls("submit_order")] == ["ok", "error:403"]
    for _ in range(3):
        assert _cover(refused_farm, refused_guards, "RTH") == ["ALPACA_PA1:NVDA:BACKOFF"]
    assert len(refused_sim.calls("submit_order")) == 2 and _stop_cover_qty(refused_sim, "NVDA") == 0
    breach = refused_guard.stop - Decimal("0.20")
    refused_sim.set_price("NVDA", str(breach))
    _tick(refused_guard, breach, "RTH")  # cancels the open parent (its held leg goes with it)
    _tick(refused_guard, breach, "RTH")  # sells what filled, from broker truth
    exit_order = refused_sim.calls("submit_order")[-1].payload
    assert exit_order["type"] == "market" and exit_order["side"] == "sell"
    assert Decimal(str(exit_order["qty"])) == 4
    assert exit_order["client_order_id"] == f"exit-{refused_guard.parent.id}"


def test_underwater_adoption_is_not_sold_on_first_print(tmp_path: Path) -> None:
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 10, "100.00")
    sim.set_price("NVDA", "90.00")  # ten percent under water when the harness first sees it
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")

    # The stop is anchored at the first-seen price (within the 2.00% cap of it), not at a
    # fill price the market left long ago, and the anchor is on record in the ledger.
    assert guard.adoption_anchor_price == Decimal("90.00")
    assert Decimal("88.20") <= guard.stop < Decimal("90.00") and guard.initial == guard.stop
    row = _tier_ledger_row(lane, guard.client_id)
    assert row is not None and row[0] == "OWNER_ADOPTED" and row[4] == 10 and row[7] == 90
    (stop,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(stop.stop_price)) == guard.stop and stop.status is OrderStatus.NEW
    snapshot = guard.to_position_snapshot("RTH")
    assert snapshot["entry_price"] == 100.0 and snapshot["adoption_anchor_price"] == 90.0

    # First prints at and around the first-seen price (the old stop, two percent under the
    # 100.00 fill, was 98.00: every one of them is far through it). Nothing is sold or sent.
    for print_px in ("90.00", "89.95", "90.10", "89.90"):
        sim.set_price("NVDA", print_px)
        guard.on_price(Decimal(print_px), "RTH")
        assert Decimal(print_px) < Decimal("98.00")
    assert guard.triggered is False and _position_qty(sim, "NVDA") == 10
    assert [call.name for call in sim.calls(kind=MUTATING)] == ["submit_order"]

    # Restart with the price lower still: the anchor is read back, not taken again, so the
    # stop is exactly where it was. The position is not adopted a second time.
    sim.set_price("NVDA", "89.00")
    restored = execution.restore_guards(farm, _broker_positions(sim))
    again = restored["NVDA"]
    assert again.client_id == guard.client_id and again.lifecycle_id == guard.lifecycle_id
    assert again.adoption_anchor_price == Decimal("90.00")
    assert again.stop == guard.stop and again.initial == guard.initial
    assert again.child.id == str(stop.id)
    assert execution.adopt_unmanaged_broker_positions(farm, restored, session="RTH") == []
    assert _open_ledger_rows(lane) == 1
    anchored = _tier_ledger_row(lane, guard.client_id)
    assert anchored is not None and anchored[7] == 90

    # From the anchor the stop only ever moves up as the price recovers.
    last_stop = again.stop
    for print_px in ("90.50", "92.00", "94.00"):
        sim.set_price("NVDA", print_px)
        again.last_stop_replace_mono = 0.0
        again.on_price(Decimal(print_px), "RTH")
        sim.complete_replace()
        again.fetch()
        assert again.stop >= last_stop
        last_stop = again.stop
    assert again.stop > guard.stop and again.triggered is False
    # A real break of the anchored, ratcheted stop still gets the position out.
    sim.set_price("NVDA", str(again.stop - Decimal("0.05")))
    assert sim.inspect_position("NVDA") is None


def test_partial_exit_on_adopted_guard_reaches_flat(tmp_path: Path) -> None:
    sim = _live_sim(session="AFTER_HOURS", auto_fill=False)
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="AFTER_HOURS")
    breach = guard.stop - Decimal("0.20")
    sim.set_price("NVDA", str(breach))

    # The first exit order sells 4 of 10 and then dies (cancelled from outside).
    _tick(guard, breach, "AFTER_HOURS")
    (first_exit,) = sim.inspect_orders("open", "NVDA")
    assert first_exit.client_order_id == f"exit-{guard.client_id}"
    sim.fill_partial(first_exit.id, 4)
    sim.external_cancel(first_exit.id)
    assert _position_qty(sim, "NVDA") == 6

    # The next exit is for what the broker says is held: 6, not "filled minus covered" (2).
    _tick(guard, breach, "AFTER_HOURS")
    (second_exit,) = sim.inspect_orders("open", "NVDA")
    assert second_exit.client_order_id == f"exit-{guard.client_id}-1"
    assert Decimal(str(second_exit.qty)) == 6
    sim.fill_partial(second_exit.id, 5)
    sim.external_cancel(second_exit.id)
    assert _position_qty(sim, "NVDA") == 1

    _tick(guard, breach, "AFTER_HOURS")
    (third_exit,) = sim.inspect_orders("open", "NVDA")
    assert Decimal(str(third_exit.qty)) == 1
    sim.fill(third_exit.id)
    assert sim.inspect_position("NVDA") is None
    assert [Decimal(str(call.payload["qty"])) for call in sim.calls("submit_order")] == [10, 6, 1]
    assert [call.outcome for call in sim.calls(kind=MUTATING)] == ["ok", "ok", "ok"]

    # Flat by broker truth: the lifecycle and its ledger row are closed. A closed lifecycle
    # never acts again, even when the owner buys the symbol back the next moment.
    _tick(guard, breach, "AFTER_HOURS")
    assert guard.lifecycle_closed is True and _open_ledger_rows(lane) == 0
    sim.open_position("NVDA", 3, "99.00")
    _tick(guard, breach, "AFTER_HOURS")
    assert len(sim.calls("submit_order")) == 3 and _position_qty(sim, "NVDA") == 3
    assert _cover(farm, guards, "AFTER_HOURS") == [f"{_LIVE_ACCOUNT}:NVDA:LIFECYCLE_ENDED"]

    # Shares another resting order holds: the exit sells what the broker says is free, reports
    # the rest as blocked (a protection fault, not an exception), and finishes once the order
    # that holds them can be seen and released.
    held_sim = _live_sim(session="AFTER_HOURS")
    held_sim.open_position("MU", 10, "100.00")
    owner_limit = held_sim.submit_order(
        LimitOrderRequest(
            symbol="MU",
            qty=3,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            limit_price=130.0,
        )
    )
    held_sim.reset_call_log()
    held_farm, _held_lane = _live_farm(tmp_path / "held", held_sim)
    held_guards: dict[str, execution.Guard] = {}
    (held_guard,) = execution.adopt_unmanaged_broker_positions(
        held_farm, held_guards, session="AFTER_HOURS"
    )
    held_breach = held_guard.stop - Decimal("0.20")
    held_sim.set_price("MU", str(held_breach))
    with mock.patch.object(held_sim, "get_orders", return_value=[]):  # the order list lags
        _tick(held_guard, held_breach, "AFTER_HOURS")
        assert _position_qty(held_sim, "MU") == 3
        _tick(held_guard, held_breach, "AFTER_HOURS")
        assert held_guard.protection_fault_code == "EXIT_BLOCKED_NO_QTY_AVAILABLE"
    assert [Decimal(str(call.payload["qty"])) for call in held_sim.calls("submit_order")] == [7]
    _tick(held_guard, held_breach, "AFTER_HOURS")  # sees the holding order and releases it
    assert held_sim.inspect_order(owner_limit.id).status is OrderStatus.CANCELED
    _tick(held_guard, held_breach, "AFTER_HOURS")
    assert held_sim.inspect_position("MU") is None
    assert [Decimal(str(call.payload["qty"])) for call in held_sim.calls("submit_order")] == [7, 3]
    assert {call.outcome for call in held_sim.calls(kind=MUTATING)} == {"ok"}
    assert held_guard.protection_fault_code is None

    # A fractional remainder: the guard sells the whole shares it supervises and ends there. It
    # does not come back on every tick for a fraction it will not sell; the remainder is
    # reported as a fractional-only position and is not adopted again.
    frac_sim = _live_sim(session="AFTER_HOURS")
    frac_sim.open_position("AMD", "7.5", "100.00")
    frac_farm, frac_lane = _live_farm(tmp_path / "frac", frac_sim)
    frac_guards: dict[str, execution.Guard] = {}
    (frac_guard,) = execution.adopt_unmanaged_broker_positions(
        frac_farm, frac_guards, session="AFTER_HOURS"
    )
    frac_breach = frac_guard.stop - Decimal("0.20")
    frac_sim.set_price("AMD", str(frac_breach))
    _tick(frac_guard, frac_breach, "AFTER_HOURS")
    assert [Decimal(str(call.payload["qty"])) for call in frac_sim.calls("submit_order")] == [7]
    assert _position_qty(frac_sim, "AMD") == Decimal("0.5")
    _tick(frac_guard, frac_breach, "AFTER_HOURS")
    assert frac_guard.lifecycle_closed is True and _open_ledger_rows(frac_lane) == 0
    assert frac_guard.fractional_remainder == Decimal("0.5")
    _tick(frac_guard, frac_breach, "AFTER_HOURS")
    assert frac_sim.mutating_call_count == 1 and frac_guard.protection_fault_code is None
    assert _cover(frac_farm, frac_guards, "AFTER_HOURS") == [f"{_LIVE_ACCOUNT}:AMD:LIFECYCLE_ENDED"]
    frac_rebuilt = execution.restore_guards(
        frac_farm, _broker_positions(frac_sim), existing_guards=frac_guards
    )
    frac_skipped: dict[str, dict[str, Any]] = {}
    assert (
        execution.adopt_unmanaged_broker_positions(
            frac_farm, frac_rebuilt, session="AFTER_HOURS", skipped=frac_skipped
        )
        == []
    )
    assert frac_rebuilt == {}
    assert frac_skipped[f"{_LIVE_ACCOUNT}:AMD"] == {
        "reason": "FRACTIONAL_ONLY",
        "qty": "0.5",
        "side": "LONG",
    }


@pytest.mark.parametrize("session", ["PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"])
def test_rejected_exit_escalates_and_never_raises(tmp_path: Path, session: str) -> None:
    # 1. Two rejected exits, then one refused outright: each climbs a rung (1x, 2x, 3x the
    #    session collar). The last rung must still be executable in the current session.
    sim = _live_sim(session=session)
    sim.set_asset("NVDA", attributes=["overnight_tradable"])
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "ladder", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session=session)
    breach = guard.stop - Decimal("0.20")
    sim.set_price("NVDA", str(breach))

    sim.reject_next_order(times=2)
    _tick(guard, breach, session)
    assert guard.protection_fault_code == "EXIT_REJECTED" and guard.protection_fault_count == 1
    _tick(guard, breach, session)
    sim.fail_next("submit_order", 403)
    _tick(guard, breach, session)
    assert guard.protection_fault_code == "EXIT_REFUSED_HTTP_403"
    _tick(guard, breach, session)
    assert guard.protection_fault_code == "EXIT_ESCALATED_CLOSE_POSITION"
    assert guard.protection_fault_count == 4 and lane.counters["protection_faults"] == 4

    sent = sim.calls("submit_order")
    assert [call.outcome for call in sent] == ["ok", "ok", "fault:403", "ok"]
    assert [call.payload["type"] for call in sent] == ["limit"] * 4
    assert [Decimal(str(call.payload["limit_price"])) for call in sent] == [
        _collared(guard, breach, session, rung) for rung in (1, 2, 3, 3)
    ]
    assert _collared(guard, breach, "PRE_MARKET", 3) < _collared(guard, breach, "PRE_MARKET", 1)
    stem = f"exit-{guard.client_id}"
    assert [call.payload["client_order_id"] for call in sent] == [
        stem,
        f"{stem}-1",
        f"{stem}-2",
        f"{stem}-2",  # the refused order never existed, so its id was still free
    ]
    close_order = sent[-1].payload
    assert close_order["time_in_force"] == "day" and Decimal(str(close_order["qty"])) == 10
    assert close_order["extended_hours"] is True
    assert sim.inspect_position("NVDA") is None
    # Flat in the same session. Further ticks send nothing more.
    for _ in range(5):
        _tick(guard, breach, session)
    assert len(sim.calls("submit_order")) == 4 and sim.calls("cancel_order_by_id") == []
    assert guard.lifecycle_closed is True and guard.protection_fault_code is None
    assert _open_ledger_rows(lane) == 0


def test_exhausted_and_transient_exit_failures(tmp_path: Path) -> None:
    # 2. A broker that rejects every exit: the ladder ends after a fixed number of orders with
    #    a standing protection fault. No tick raises, and none sends a sixteenth order.
    stuck_sim = _live_sim(session="PRE_MARKET")
    stuck_sim.open_position("NVDA", 10, "100.00")
    stuck_farm, stuck_lane = _live_farm(tmp_path / "stuck", stuck_sim)
    stuck_guards: dict[str, execution.Guard] = {}
    (stuck,) = execution.adopt_unmanaged_broker_positions(
        stuck_farm, stuck_guards, session="PRE_MARKET"
    )
    breach = stuck.stop - Decimal("0.20")
    stuck_sim.set_price("NVDA", str(breach))
    stuck_sim.reject_next_order(times=100)
    ladder_orders = execution.MAX_SUPERVISED_EXIT_ATTEMPTS + execution.CLOSE_RUNG_MAX_ATTEMPTS
    for _ in range(ladder_orders + 10):
        _tick(stuck, breach, "PRE_MARKET")
    rejected = stuck_sim.calls("submit_order")
    assert len(rejected) == ladder_orders == 15
    assert [call.payload["type"] for call in rejected] == ["limit"] * ladder_orders
    assert len({call.payload["client_order_id"] for call in rejected}) == ladder_orders
    assert stuck.protection_fault_code == "EXIT_LADDER_EXHAUSTED"
    assert stuck.protection_fault_count >= execution.PROTECTION_FAULT_ALERT_COUNT
    assert _position_qty(stuck_sim, "NVDA") == 10 and stuck.lifecycle_closed is False
    assert stuck_lane.counters["protection_faults"] == stuck.protection_fault_count

    # 3. A broker error on the exit path (a failed read, a transient 5xx on the order) is a
    #    protection fault of the guard as well, retried on the next tick. It is not raised, and
    #    a transient error does not climb the ladder: the retry is at the same collar.
    flaky_sim = _live_sim(session="PRE_MARKET")
    flaky_sim.open_position("NVDA", 10, "100.00")
    flaky_farm, _flaky_lane = _live_farm(tmp_path / "flaky", flaky_sim)
    flaky_guards: dict[str, execution.Guard] = {}
    (flaky,) = execution.adopt_unmanaged_broker_positions(
        flaky_farm, flaky_guards, session="PRE_MARKET"
    )
    flaky_sim.set_price("NVDA", str(breach))
    flaky_sim.fail_next("get_open_position", 500)
    _tick(flaky, breach, "PRE_MARKET")
    assert flaky.protection_fault_code == "EXIT_BROKER_ERROR_500"
    assert flaky_sim.mutating_call_count == 0
    flaky_sim.fail_next("submit_order", 503)
    _tick(flaky, breach, "PRE_MARKET")
    assert flaky.protection_fault_code == "EXIT_REFUSED_HTTP_503"
    assert flaky.exit_refusal_count == 0 and flaky.protection_fault_count == 2
    _tick(flaky, breach, "PRE_MARKET")
    retried = flaky_sim.calls("submit_order")
    assert [call.outcome for call in retried] == ["fault:503", "ok"]
    assert [Decimal(str(call.payload["limit_price"])) for call in retried] == [
        _collared(flaky, breach, "PRE_MARKET", 1)
    ] * 2
    assert flaky.protection_fault_code is None and flaky_sim.inspect_position("NVDA") is None


def test_client_order_ids_unique_across_lifecycles(tmp_path: Path) -> None:
    sim = _live_sim(session="RTH")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    lifecycles: list[execution.Guard] = []

    # The same symbol, size and average price three times over: the case in which an id built
    # from account, symbol, side and price alone comes round again.
    for _ in range(3):
        sim.set_price("NVDA", "100.00")
        sim.open_position("NVDA", 10, "100.00")
        (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
        assert _stop_cover_qty(sim, "NVDA") == 10
        guard.reverse_flatten = True
        _tick(guard, "100.00", "RTH")  # releases the resting stop
        _tick(guard, "100.00", "RTH")  # market exit
        assert sim.inspect_position("NVDA") is None
        _tick(guard, "100.00", "RTH")  # sees flat
        assert guard.lifecycle_closed is True
        guards = execution.restore_guards(farm, _broker_positions(sim), existing_guards=guards)
        assert guards == {}
        lifecycles.append(guard)

    harness_ids = [
        str(order.client_order_id)
        for order in sim.inspect_orders("all", "NVDA")
        if not str(order.client_order_id).startswith("owner-")
    ]
    assert len(harness_ids) == len(set(harness_ids)) == 6
    assert len({guard.lifecycle_id for guard in lifecycles}) == 3
    assert len({guard.client_id for guard in lifecycles}) == 3
    for guard in lifecycles:
        assert guard.client_id.endswith(f"-{guard.lifecycle_id}")
        own = [cid for cid in harness_ids if guard.lifecycle_id in cid]
        assert sorted(cid.split("-", 1)[0] for cid in own) == ["exit", "stop"]
    # The broker never had to refuse a recycled id (HTTP 422), or anything else.
    assert {call.outcome for call in sim.calls(kind=MUTATING)} == {"ok"}
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        rows = db.execute(
            "SELECT client_order_id, closed_at IS NOT NULL FROM paper_entry_decisions"
        ).fetchall()
    assert sorted(row[0] for row in rows) == sorted(guard.client_id for guard in lifecycles)
    assert all(row[1] for row in rows)


def test_side_flip_at_the_broker_rebuilds_the_guard_for_the_new_side(tmp_path: Path) -> None:
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (long_guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    (long_stop,) = _resting_stops(sim, "NVDA")

    # The owner cancels the long's sell stop (per Alpaca's share reservation rules) and sells
    # fifteen by hand, leaving the account short five. Re-attaching a stale wrong-side sell stop
    # on the short also verifies that restore_guards actively cancels stale wrong-side stops.
    sim.external_cancel(long_stop.id)
    sim.open_position("NVDA", -15, "100.00")
    stale_sell_stop = sim.submit_order(
        StopOrderRequest(
            symbol="NVDA",
            qty=5,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            stop_price=float(long_guard.stop),
            client_order_id=f"stop-{long_guard.client_id}-stale",
        )
    )
    long_guard.child = stale_sell_stop
    assert _position_qty(sim, "NVDA") == -5
    assert _cover(farm, guards, "RTH") == [f"{_LIVE_ACCOUNT}:NVDA:SIDE_FLIP"]
    assert long_guard.side_flip_detected is True
    assert len(sim.calls(kind=MUTATING)) == 2  # the reconciler touched nothing

    # The rebuild ends the long lifecycle (stale stop cancelled, ledger row closed) and adopts
    # the short as a new lifecycle with a buy stop above the market.
    guards = execution.restore_guards(farm, _broker_positions(sim), existing_guards=guards)
    assert guards == {} and _open_ledger_rows(lane) == 0
    assert sim.inspect_order(stale_sell_stop.id).status is OrderStatus.CANCELED
    assert lane.counters["side_flip_rebuilds"] == 1
    (short_guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert short_guard.side == "SHORT" and short_guard.lifecycle_id != long_guard.lifecycle_id
    assert short_guard.stop > Decimal("100.00")
    (cover_stop,) = _resting_stops(sim, "NVDA")
    assert cover_stop.side is OrderSide.BUY and Decimal(str(cover_stop.qty)) == 5
    assert Decimal(str(cover_stop.stop_price)) == short_guard.stop
    assert _cover(farm, guards, "RTH") == [] and _open_ledger_rows(lane) == 1

    # A guard that meets the other side on its own exit path stands down instead of trading it.
    stale = _live_sim(session="AFTER_HOURS")
    stale.open_position("AMD", 10, "100.00")
    stale_farm, _stale_lane = _live_farm(tmp_path / "stale", stale)
    stale_guards: dict[str, execution.Guard] = {}
    (stale_guard,) = execution.adopt_unmanaged_broker_positions(
        stale_farm, stale_guards, session="AFTER_HOURS"
    )
    stale.open_position("AMD", -14, "100.00")
    _tick(stale_guard, stale_guard.stop - Decimal("0.20"), "AFTER_HOURS")
    assert stale_guard.side_flip_detected is True and stale.mutating_call_count == 0


def _owner_stop(
    symbol: str, side: str, stop_price: Decimal | str, qty: int = 1
) -> StopOrderRequest:
    """A hand-placed GTC stop on the exit side of a LONG or SHORT position."""
    return StopOrderRequest(
        symbol=symbol,
        qty=qty,
        side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
        time_in_force=TimeInForce.GTC,
        stop_price=float(stop_price),
    )


def _journal_stop(lane: pf.AlpacaPaperLane) -> Decimal:
    with pf.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
        row = db.execute("SELECT active_stop FROM paper_entry_decisions").fetchone()
    assert row is not None
    return Decimal(str(row[0]))


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("broker_tighter", [True, False])
def test_adoption_and_cold_restore_keep_tighter_working_stop(
    tmp_path: Path, broker_tighter: bool, side: str
) -> None:
    long = side == "LONG"
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 1 if long else -1, "100")
    tighter, looser = ("99.95", "97") if long else ("100.05", "103")
    broker_stop = Decimal(tighter if broker_tighter else looser)
    sim.submit_order(_owner_stop("NVDA", side, broker_stop))
    farm, lane = _live_farm(tmp_path, sim)
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    expected = (max if long else min)(adopted.initial, broker_stop)
    # The journal keeps the harness's own stop; the owner's price lives in memory only.
    saved = _journal_stop(lane)
    guards = execution.restore_guards(farm, _broker_positions(sim))
    restored = guards["NVDA"]
    cold_stop = restored.stop
    _cover(farm, guards, "RTH")
    for _ in range(2):
        _tick(restored, "100", "RTH")
        sim.complete_replace()
        restored.fetch()
    prices = [Decimal(str(c.payload["stop_price"])) for c in sim.calls("replace_order_by_id")]
    assert all(price >= expected if long else price <= expected for price in prices)
    assert prices or broker_tighter
    (resting,) = _resting_stops(sim, "NVDA")
    assert cold_stop == restored.stop == Decimal(str(resting.stop_price)) == expected
    assert adopted.stop == expected
    assert saved == adopted.initial == _journal_stop(lane)


def _adopted_behind_owner_stop(
    tmp_path: Path, side: str, owner_px: Decimal
) -> tuple[
    FaultInjectingAlpacaSim, pf.AlpacaLiveVenueCoordinator, pf.AlpacaPaperLane, Any, Decimal
]:
    """Adopt under a tighter owner stop: the guard takes it, the journal keeps the harness's."""
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 1 if side == "LONG" else -1, "100")
    owner = sim.submit_order(_owner_stop("NVDA", side, owner_px))
    farm, lane = _live_farm(tmp_path, sim)
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert adopted.stop == owner_px
    assert _journal_stop(lane) == adopted.initial
    return sim, farm, lane, owner, adopted.initial


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_off_hours_cold_restore_does_not_raise_through_the_market(
    tmp_path: Path, side: str
) -> None:
    long = side == "LONG"
    owner_px = Decimal("99.95" if long else "100.05")
    sim, farm, lane, owner, journal_stop = _adopted_behind_owner_stop(tmp_path, side, owner_px)
    # Between the journal stop and the owner's stop, inside the adverse-cut band.
    between = "99.70" if long else "100.30"
    sim.set_session("AFTER_HOURS")
    sim.set_price("NVDA", between)
    restored = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    assert restored.stop == journal_stop
    sim.reset_call_log()
    for _ in range(2):
        _tick(restored, between, "AFTER_HOURS")
    # The off-hours ratchet may tighten the guard itself; it stays behind the owner's stop.
    assert not restored.triggered
    if long:
        assert journal_stop <= restored.stop < owner_px
    else:
        assert owner_px < restored.stop <= journal_stop
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
    assert not sim.calls("replace_order_by_id")
    (resting,) = _resting_stops(sim, "NVDA")
    assert resting.id == owner.id and Decimal(str(resting.stop_price)) == owner_px
    # Regular hours, a print clear of the owner's stop: the guard takes its price in memory,
    # no replace, and the journal keeps what the guard's own ratchet last wrote.
    journal_before = _journal_stop(lane)
    clear = "100.10" if long else "99.90"
    sim.set_price("NVDA", clear)
    sim.set_session("RTH")
    for _ in range(2):
        _tick(restored, clear, "RTH")
    assert not sim.calls("replace_order_by_id") and not sim.calls("cancel_order_by_id")
    assert restored.stop == owner_px
    assert _journal_stop(lane) == journal_before != owner_px
    (resting,) = _resting_stops(sim, "NVDA")
    assert resting.id == owner.id and Decimal(str(resting.stop_price)) == owner_px


def test_cold_restore_without_a_stated_price_keeps_the_journal_stop(tmp_path: Path) -> None:
    owner_px = Decimal("99.95")
    sim, farm, lane, owner, journal_stop = _adopted_behind_owner_stop(tmp_path, "LONG", owner_px)
    positions = _broker_positions(sim)
    held = positions[_LIVE_ACCOUNT]
    held["NVDA"] = held["NVDA"].model_copy(update={"current_price": None})
    restored = execution.restore_guards(farm, positions)["NVDA"]
    assert restored.stop == journal_stop == _journal_stop(lane)
    sim.reset_call_log()
    for _ in range(2):
        _tick(restored, "100", "RTH")
    assert not sim.calls("replace_order_by_id") and not restored.triggered
    assert restored.stop == owner_px
    assert _journal_stop(lane) == journal_stop
    (resting,) = _resting_stops(sim, "NVDA")
    assert resting.id == owner.id and Decimal(str(resting.stop_price)) == owner_px


def _relinked_hand_stop(
    tmp_path: Path, side: str
) -> tuple[FaultInjectingAlpacaSim, execution.Guard, Any, Decimal]:
    """The fetch door: the tracked stop is cancelled and fetch re-points to a tighter hand stop."""
    long = side == "LONG"
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 1 if long else -1, "100")
    farm, _lane = _live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    (own,) = _resting_stops(sim, "NVDA")
    assert str(guard.child.id) == str(own.id) and Decimal(str(own.stop_price)) == guard.stop
    hand_px = Decimal("99.95" if long else "100.05")
    sim.external_cancel(own.id)
    hand = sim.submit_order(_owner_stop("NVDA", side, hand_px))
    guard.fetch()
    assert str(guard.child.id) == str(hand.id) and guard.stop == guard.initial
    sim.reset_call_log()
    return sim, guard, hand, hand_px


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_fetch_relinked_whole_cover_hand_stop_is_never_replaced_looser(
    tmp_path: Path, side: str
) -> None:
    # The hand stop holds every share of the position; a stop for part is left to main's code.
    sim, guard, hand, hand_px = _relinked_hand_stop(tmp_path, side)
    journal_before = _journal_stop(guard.lane)
    for _ in range(2):
        _tick(guard, "100", "RTH")
    assert not sim.calls("replace_order_by_id") and not guard.triggered
    (resting,) = _resting_stops(sim, "NVDA")
    assert resting.id == hand.id and Decimal(str(resting.stop_price)) == hand_px
    assert guard.stop == hand_px
    assert _journal_stop(guard.lane) == journal_before == guard.initial


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("where", ["at", "through"])
def test_whole_cover_working_stop_at_or_through_the_print_is_left_alone(
    tmp_path: Path, side: str, where: str
) -> None:
    long = side == "LONG"
    sim, guard, hand, hand_px = _relinked_hand_stop(tmp_path, side)
    # The hand stop holds every share. At or through it, clear of the guard stop; the
    # simulator price stays at 100.
    print_px = hand_px if where == "at" else Decimal("99.90" if long else "100.10")
    for _ in range(2):
        _tick(guard, print_px, "RTH")
    assert not sim.calls("replace_order_by_id") and not sim.calls("cancel_order_by_id")
    assert not sim.calls("submit_order")
    assert not guard.triggered and guard.stop == guard.initial
    (resting,) = _resting_stops(sim, "NVDA")
    assert resting.id == hand.id and Decimal(str(resting.stop_price)) == hand_px


@pytest.mark.parametrize("path", ["adopt", "cold_restore"])
def test_partly_filled_owner_stop_limit_is_not_taken_over(tmp_path: Path, path: str) -> None:
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 10, "100")
    owner = sim.submit_order(
        StopLimitOrderRequest(
            symbol="NVDA",
            qty=10,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=99.95,
            limit_price=99.50,
        )
    )
    farm, lane = _live_farm(tmp_path, sim)
    if path == "adopt":
        sim.fill_partial(owner.id, 4, "99.50")
        sim.reset_call_log()
        (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    else:
        (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
        with pf.open_bounded_duckdb(lane.duckdb_path) as db:
            db.execute("UPDATE paper_entry_decisions SET active_stop=?", [adopted.initial])
        sim.fill_partial(owner.id, 4, "99.50")
        sim.reset_call_log()
        guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    assert guard.stop == guard.initial < Decimal("99.70")
    for _ in range(2):
        _tick(guard, "99.70", "RTH")
    assert guard.stop == guard.initial == _journal_stop(lane) and not guard.triggered
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
    assert not sim.calls("replace_order_by_id")
    order = sim.inspect_order(owner.id)
    assert order.status is OrderStatus.PARTIALLY_FILLED
    assert Decimal(str(order.qty)) - Decimal(str(order.filled_qty)) == Decimal("6")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_profit_side_owner_stop_does_not_arm_fast_sell_on_rebuild(
    tmp_path: Path, side: str
) -> None:
    # A journal stop on the profit side of the entry arms fast-sell when a guard is rebuilt
    # from it. An owner's price must never get there; the gain stays below break-even.
    long = side == "LONG"
    owner_px = Decimal("100.02" if long else "99.98")
    peak, pullback = ("100.10", "100.04") if long else ("99.90", "99.96")
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", peak)
    sim.open_position("NVDA", 1 if long else -1, "100")
    owner = sim.submit_order(_owner_stop("NVDA", side, owner_px))
    farm, lane = _live_farm(tmp_path, sim)
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert not adopted.fast_sell_armed and adopted.stop == owner_px
    journal_adopted = _journal_stop(lane)
    guards = {"NVDA": adopted}
    warm = execution.restore_guards(farm, _broker_positions(sim), existing_guards=guards)
    assert not warm["NVDA"].fast_sell_armed and warm["NVDA"].stop == owner_px
    journal_warm = _journal_stop(lane)
    cold = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    assert not cold.fast_sell_armed and cold.stop == owner_px
    assert journal_adopted == journal_warm == _journal_stop(lane) == adopted.initial != owner_px
    # A small pullback still clear of the owner's stop: no exit, the owner's order rests.
    sim.reset_call_log()
    sim.set_price("NVDA", pullback)
    for _ in range(2):
        _tick(cold, pullback, "RTH")
    assert not cold.triggered and cold.stop == owner_px
    assert not cold.fast_sell_armed
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
    assert not sim.calls("replace_order_by_id")
    (resting,) = _resting_stops(sim, "NVDA")
    assert resting.id == owner.id and Decimal(str(resting.stop_price)) == owner_px
    assert resting.status is OrderStatus.NEW


def _adopted_under_owner_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, *, partial: bool
) -> tuple[FaultInjectingAlpacaSim, pf.AlpacaLiveVenueCoordinator, Any, Any, Decimal]:
    """Adopt 100 shares at 100 under an owner GTC stop at 99.90 (100.10 for a short).

    ``partial``: the stop holds 50 shares and an owner GTC limit at 103 (97) the other 50, so
    nothing is free to attach; otherwise the stop holds all 100 and there is no limit.
    """
    long = side == "LONG"
    owner_px = Decimal("99.90" if long else "100.10")
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    owner = sim.submit_order(_owner_stop("NVDA", side, owner_px, qty=50 if partial else 100))
    limit = None
    if partial:
        limit = sim.submit_order(
            LimitOrderRequest(
                symbol="NVDA",
                qty=50,
                side=OrderSide.SELL if long else OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                limit_price=103.0 if long else 97.0,
            )
        )
        (held,) = sim.get_all_positions()
        assert Decimal(str(held.qty_available)) == 0
    coverage: list[list[str]] = []
    real_coverage = execution._ensure_guard_stop_coverage

    def recorded_coverage(*args: Any, **kwargs: Any) -> list[str]:
        actions = real_coverage(*args, **kwargs)
        coverage.append(actions)
        return actions

    monkeypatch.setattr(execution, "_ensure_guard_stop_coverage", recorded_coverage)
    sim.reset_call_log()
    farm, lane = _live_farm(tmp_path, sim)
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert not sim.calls("submit_order") and not sim.calls("cancel_order_by_id")
    journal_stop = _journal_stop(lane)
    assert journal_stop == adopted.initial
    if partial:
        # As on main: the coverage pass stops before it links the owner's stop.
        assert coverage == [[f"{_LIVE_ACCOUNT}:NVDA:UNCOVERED_NO_QTY_AVAILABLE"]]
        assert adopted.child is None and adopted.stop == adopted.initial
    else:
        assert coverage == [[]]
        assert str(adopted.child.id) == str(owner.id) and adopted.stop == owner_px
    return sim, farm, owner, limit, journal_stop


def _cold_restore(
    sim: FaultInjectingAlpacaSim, farm: pf.AlpacaLiveVenueCoordinator, side: str, path: str
) -> execution.Guard:
    """``restore``: the broker states a price clear of the owner's stop; ``take``: no price."""
    positions = _broker_positions(sim)
    if path == "restore":
        sim.set_price("NVDA", "100.05" if side == "LONG" else "99.95")
        positions = _broker_positions(sim)
    else:
        held = positions[_LIVE_ACCOUNT]
        held["NVDA"] = held["NVDA"].model_copy(update={"current_price": None})
    return execution.restore_guards(farm, positions)["NVDA"]


def _regular_hours_clear_print(
    sim: FaultInjectingAlpacaSim, guard: execution.Guard, side: str
) -> None:
    sim.reset_call_log()
    clear = "100.05" if side == "LONG" else "99.95"
    sim.set_price("NVDA", clear)
    for _ in range(2):
        _tick(guard, clear, "RTH")
    assert not sim.calls("replace_order_by_id") and not sim.calls("cancel_order_by_id")
    assert not sim.calls("submit_order") and not guard.triggered


def _partial_cover_clear_print(
    sim: FaultInjectingAlpacaSim, guard: execution.Guard, side: str
) -> None:
    """Two regular-hours prints clear of the partial stop; a replacement sent takes effect."""
    sim.reset_call_log()
    clear = "100.05" if side == "LONG" else "99.95"
    sim.set_price("NVDA", clear)
    for _ in range(2):
        _tick(guard, clear, "RTH")
    # Only after a replacement: fetching while the owner's stop works would raise the guard to it.
    if sim.calls("replace_order_by_id"):
        sim.complete_replace()
        guard.fetch()
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
    assert not guard.triggered


def _scale_out_still_working(sim: FaultInjectingAlpacaSim, limit: Any, side: str) -> None:
    """One resting stop for 50 shares, the owner's limit for the other 50, all 100 still held."""
    (resting,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(resting.qty)) - Decimal(str(resting.filled_qty)) == 50
    working = sim.inspect_order(limit.id)
    assert working.status in (OrderStatus.NEW, OrderStatus.ACCEPTED)
    assert Decimal(str(working.qty)) - Decimal(str(working.filled_qty)) == 50
    assert _position_qty(sim, "NVDA") == (100 if side == "LONG" else -100)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("path", ["restore", "take"])
def test_partial_cover_owner_stop_never_sets_the_whole_position_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, side: str
) -> None:
    # A scale-out: the owner's stop holds half the shares, a resting limit the other half. The
    # coverage pass never links that stop, so its price must not become the exit level of all.
    long = side == "LONG"
    sim, farm, owner, limit, journal_stop = _adopted_under_owner_cover(
        tmp_path, monkeypatch, side, partial=True
    )
    lane = farm.lanes[_LIVE_ACCOUNT]
    owner_px = Decimal(str(owner.stop_price))
    restored = _cold_restore(sim, farm, side, path)
    assert restored.stop == journal_stop
    if path == "take":
        # Regular hours: whatever the existing code does with the partial stop, the guard's
        # own stop stays behind that stop's original price and the journal never holds it.
        _partial_cover_clear_print(sim, restored, side)
        if long:
            assert journal_stop <= restored.stop < owner_px
        else:
            assert owner_px < restored.stop <= journal_stop
        assert _journal_stop(lane) != owner_px
        _scale_out_still_working(sim, limit, side)
    # Off-hours prints between the journal stop and the owner's stop, inside the adverse band.
    between = Decimal("99.80" if long else "100.20")
    assert (journal_stop < between < owner_px) if long else (owner_px < between < journal_stop)
    journal_before = _journal_stop(lane)
    sim.reset_call_log()
    sim.set_session("AFTER_HOURS")
    sim.set_price("NVDA", between)
    for _ in range(2):
        _tick(restored, between, "AFTER_HOURS")
    assert not restored.triggered
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
    assert not sim.calls("replace_order_by_id")
    # The off-hours ratchet may tighten the guard's own stop and journal it; that stays behind
    # the owner's stop and never takes its price.
    assert _journal_stop(lane) == restored.stop
    if long:
        assert journal_before <= restored.stop < between < owner_px
    else:
        assert owner_px < between < restored.stop <= journal_before
    _scale_out_still_working(sim, limit, side)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_partial_cover_move_through_owner_price_does_not_exit_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # The scale-out after a cold restore and a clear regular-hours print, then a regular-hours
    # move through the partial stop's original price, a coverage pass and two prints there.
    # The guard must not sell the shares the owner's limit holds, nor cancel that limit. On
    # main the clear print has replaced the partial stop at the guard's own price, so nothing
    # fills; the assertions below hold as well if the owner's stop fills at its own trigger.
    long = side == "LONG"
    sim, farm, owner, limit, _journal_stop_px = _adopted_under_owner_cover(
        tmp_path, monkeypatch, side, partial=True
    )
    owner_px = Decimal(str(owner.stop_price))
    restored = _cold_restore(sim, farm, side, "restore")
    _partial_cover_clear_print(sim, restored, side)
    through = Decimal("99.85" if long else "100.15")
    assert (through < owner_px) if long else (owner_px < through)
    sim.set_price("NVDA", through)
    _cover(farm, {"NVDA": restored}, "RTH")
    for _ in range(2):
        _tick(restored, through, "RTH")
    assert not restored.triggered
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
    assert not sim.calls("close_position") and not sim.calls("close_all_positions")
    working = sim.inspect_order(limit.id)
    assert working.status in (OrderStatus.NEW, OrderStatus.ACCEPTED)
    assert Decimal(str(working.qty)) - Decimal(str(working.filled_qty)) == 50
    assert abs(_position_qty(sim, "NVDA")) >= 50


@pytest.mark.parametrize("path", ["restore", "take"])
def test_whole_cover_owner_stop_is_still_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    # Control: the owner's stop holds every share, the coverage pass links it and raises to it,
    # and so do the restore and the regular-hours take.
    sim, farm, owner, _limit, journal_stop = _adopted_under_owner_cover(
        tmp_path, monkeypatch, "LONG", partial=False
    )
    owner_px = Decimal(str(owner.stop_price))
    restored = _cold_restore(sim, farm, "LONG", path)
    if path == "restore":
        assert restored.stop == owner_px
    else:
        assert restored.stop == journal_stop
        _regular_hours_clear_print(sim, restored, "LONG")
        assert restored.stop == owner_px
    assert _journal_stop(farm.lanes[_LIVE_ACCOUNT]) == journal_stop
    (resting,) = _resting_stops(sim, "NVDA")
    assert resting.id == owner.id and Decimal(str(resting.stop_price)) == owner_px


def test_linked_stop_price_is_never_written_to_the_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    saves: list[str] = []
    real_save = execution.Guard.save

    def counted_save(guard: execution.Guard) -> None:
        saves.append(guard.symbol)
        real_save(guard)

    monkeypatch.setattr(execution.Guard, "save", counted_save)
    owner_px = Decimal("99.95")
    # 1. The coverage link at adoption raises the guard to the owner's tighter stop.
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 1, "100")
    sim.submit_order(_owner_stop("NVDA", "LONG", owner_px))
    farm, _lane = _live_farm(tmp_path, sim)
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert adopted.stop == owner_px and saves == []
    # 2. A cold restore with a stated price clear of the owner's stop raises again.
    restored = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    assert restored.stop == owner_px and saves == []
    # 3. The fetch door: a clear regular-hours print takes the hand stop's price.
    fetch_dir = tmp_path / "fetch"
    fetch_dir.mkdir()
    _sim, guard, _hand, hand_px = _relinked_hand_stop(fetch_dir, "LONG")
    saves.clear()
    for _ in range(2):
        _tick(guard, "100", "RTH")
    assert guard.stop == hand_px and saves == []


# Owner ruling (Item #75): when an owner's stop for part of an adopted position fills, the rest
# stays protected at the guard's own stop, the owner's other order keeps working, and nothing is
# sold or cancelled at the filled stop's price. Prices are a LONG's; a SHORT mirrors them at 100.


def _mirrored(price: str, side: str) -> Decimal:
    px = Decimal(price)
    return px if side == "LONG" else Decimal("200") - px


def _rest_held_at_guard_stop(
    sim: FaultInjectingAlpacaSim,
    guard: execution.Guard,
    other: Any,
    side: str,
    *,
    rest: int,
    stop: Decimal,
    filled_px: Decimal,
) -> None:
    """The ruling's outcome once the owner's stop for part of the shares has filled."""
    assert not guard.triggered
    assert guard.stop == stop != filled_px
    working = sim.inspect_order(other.id)
    assert working.status in (OrderStatus.NEW, OrderStatus.ACCEPTED)
    assert Decimal(str(working.qty)) - Decimal(str(working.filled_qty)) == rest
    assert _position_qty(sim, "NVDA") == (rest if side == "LONG" else -rest)
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
    assert not sim.calls("close_position") and not sim.calls("close_all_positions")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("then", ["hold", "own_stop_breach"])
def test_partial_cover_owner_stop_gap_fill_keeps_the_rest_at_the_guard_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, then: str, side: str
) -> None:
    # (a) After a cold restore the first regular-hours print gaps through the owner's stop for
    # 50, which fills; then a coverage pass and two prints at that price.
    sim, farm, owner, limit, journal_stop = _adopted_under_owner_cover(
        tmp_path, monkeypatch, side, partial=True
    )
    owner_px = Decimal(str(owner.stop_price))
    restored = _cold_restore(sim, farm, side, "restore")
    sim.reset_call_log()
    through = _mirrored("99.85", side)
    sim.set_price("NVDA", through)
    assert sim.inspect_order(owner.id).status is OrderStatus.FILLED
    _tick(restored, through, "RTH")
    _cover(farm, {"NVDA": restored}, "RTH")
    for _ in range(2):
        _tick(restored, through, "RTH")
    _rest_held_at_guard_stop(
        sim, restored, limit, side, rest=50, stop=journal_stop, filled_px=owner_px
    )
    assert _journal_stop(farm.lanes[_LIVE_ACCOUNT]) == journal_stop
    if then == "own_stop_breach":
        # Left as it is (owner, Item #85: protection wins): at the guard's own later trigger the
        # exit ladder cancels the owner's limit to free the shares, then sells them.
        below = _mirrored("98.40", side)
        assert (below < journal_stop) if side == "LONG" else (below > journal_stop)
        sim.set_price("NVDA", below)
        for _ in range(2):
            _tick(restored, below, "RTH")
        assert restored.triggered and restored.trigger_cause == "STOP_BREACH"
        assert sim.inspect_order(limit.id).status is OrderStatus.CANCELED
        assert len(sim.calls("submit_order")) == 1 and _position_qty(sim, "NVDA") == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_partial_cover_owner_stop_filled_before_a_print_is_never_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # (b) The broker fills the owner's stop for 50 while the guard's next print is still clear
    # of it; a looser replacement sent there is refused, the stop being filled. The price then
    # comes back through: a coverage pass and two prints.
    sim, farm, owner, limit, journal_stop = _adopted_under_owner_cover(
        tmp_path, monkeypatch, side, partial=True
    )
    owner_px = Decimal(str(owner.stop_price))
    restored = _cold_restore(sim, farm, side, "restore")
    sim.fill(owner.id, owner_px)
    sim.reset_call_log()
    _tick(restored, _mirrored("100.05", side), "RTH")
    through = _mirrored("99.85", side)
    sim.set_price("NVDA", through)
    _cover(farm, {"NVDA": restored}, "RTH")
    for _ in range(2):
        _tick(restored, through, "RTH")
    _rest_held_at_guard_stop(
        sim, restored, limit, side, rest=50, stop=journal_stop, filled_px=owner_px
    )
    assert _journal_stop(farm.lanes[_LIVE_ACCOUNT]) == journal_stop
    assert not sim.calls("replace_order_by_id")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_partial_cover_owner_resize_found_by_replaced_by_keeps_the_rest_at_the_guard_stop(
    tmp_path: Path, side: str
) -> None:
    # (c) The owner's stop holds every share, behind the guard's own stop, so linking it takes
    # nothing. The owner resizes it to a stop for 50 ahead of the guard and puts a limit on the
    # other 50. A coverage pass follows replaced_by to the 50-share stop, which then fills.
    long = side == "LONG"
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    whole_cover = sim.submit_order(_owner_stop("NVDA", side, _mirrored("98.00", side), qty=100))
    farm, lane = _live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    journal_stop = _journal_stop(lane)
    assert str(guard.child.id) == str(whole_cover.id)
    assert guard.stop == guard.initial == journal_stop
    owner_px = _mirrored("99.90", side)
    resized = sim.replace_order_by_id(
        whole_cover.id, ReplaceOrderRequest(qty=50, stop_price=float(owner_px))
    )
    sim.complete_replace(whole_cover.id)
    limit = sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=50,
            side=OrderSide.SELL if long else OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            limit_price=103.0 if long else 97.0,
        )
    )
    (held,) = sim.get_all_positions()
    assert Decimal(str(held.qty_available)) == 0
    sim.reset_call_log()
    _cover(farm, {"NVDA": guard}, "RTH")
    assert str(guard.child.id) == str(resized.id)
    through = _mirrored("99.85", side)
    sim.set_price("NVDA", through)
    assert sim.inspect_order(resized.id).status is OrderStatus.FILLED
    _cover(farm, {"NVDA": guard}, "RTH")
    for _ in range(2):
        _tick(guard, through, "RTH")
    _rest_held_at_guard_stop(
        sim, guard, limit, side, rest=50, stop=journal_stop, filled_px=owner_px
    )
    assert _journal_stop(lane) == journal_stop


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_partial_cover_owner_stop_ahead_never_replaced_while_the_guard_ratchets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # (d) The scale-out shape adopted at a 1% gain, the owner's stop for 50 on the profit side.
    # (At the shared fixture's prices the guard's own stop jumps from its hard cap past the
    # owner's 99.90 to break-even, so it never moves while behind that stop.) Regular-hours
    # prints rise: the guard's own stop moves up and stays behind the owner's stop. A replace
    # takes effect at once, so a looser replacement, if sent, carries part of the ratchet too.
    long = side == "LONG"
    sim = _live_sim(session="RTH", replace_pending="never")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    sim.set_price("NVDA", _mirrored("101.00", side))
    owner_px = _mirrored("100.90", side)
    owner = sim.submit_order(_owner_stop("NVDA", side, owner_px, qty=50))
    sim.submit_order(
        LimitOrderRequest(
            symbol="NVDA",
            qty=50,
            side=OrderSide.SELL if long else OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            limit_price=103.0 if long else 97.0,
        )
    )
    (held,) = sim.get_all_positions()
    assert Decimal(str(held.qty_available)) == 0
    farm, lane = _live_farm(tmp_path, sim)
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert adopted.child is None
    journal_stop = _journal_stop(lane)
    restored = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    assert str(restored.child.id) == str(owner.id) and restored.stop == journal_stop
    # The guard's own ratchet with no owner order: a twin of the same journal row, no child,
    # writing nothing.
    twin = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    twin.child = None
    monkeypatch.setattr(twin, "save", lambda **_: None)
    sim.reset_call_log()
    for price in ("101.05", "101.10", "101.15"):
        px = _mirrored(price, side)
        sim.set_price("NVDA", px)
        _tick(restored, px, "RTH")
        _tick(twin, px, "RTH")
    assert not sim.calls("replace_order_by_id")
    (resting,) = _resting_stops(sim, "NVDA")
    assert resting.id == owner.id and Decimal(str(resting.stop_price)) == owner_px
    desired = twin.stop
    assert (journal_stop < desired < owner_px) if long else (owner_px < desired < journal_stop)
    assert restored.stop == desired == _journal_stop(lane) and not restored.triggered


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_partial_cover_owner_stop_ahead_costs_no_write_while_the_ratchet_stands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # The scale-out after a cold restore; regular-hours prints clear of the owner's stop at
    # which the guard's own stop does not move: nothing is sent and nothing is written.
    sim, farm, _owner, _limit, journal_stop = _adopted_under_owner_cover(
        tmp_path, monkeypatch, side, partial=True
    )
    restored = _cold_restore(sim, farm, side, "restore")
    saves: list[Decimal] = []
    real_save = execution.Guard.save

    def counted_save(guard: execution.Guard, **kwargs: Any) -> None:
        saves.append(guard.stop)
        real_save(guard, **kwargs)

    monkeypatch.setattr(execution.Guard, "save", counted_save)
    sim.reset_call_log()
    for _ in range(3):
        _tick(restored, _mirrored("100.05", side), "RTH")
    assert not sim.calls("replace_order_by_id")
    assert saves == [] and restored.stop == journal_stop == _journal_stop(restored.lane)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_partial_cover_owner_stop_linked_by_coverage_fill_keeps_the_rest(
    tmp_path: Path, side: str
) -> None:
    # (e) Two owner stops hold every share together, 60 ahead of the guard's own stop and 40
    # between the two. The coverage pass links the larger one; it fills. The 40 left are then
    # held whole by the owner's other stop, which is taken in memory as #214 takes any stop
    # that covers every share; the filled stop's price never sets their exit.
    long = side == "LONG"
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    first_px, second_px = _mirrored("99.90", side), _mirrored("99.00", side)
    first = sim.submit_order(_owner_stop("NVDA", side, first_px, qty=60))
    second = sim.submit_order(_owner_stop("NVDA", side, second_px, qty=40))
    farm, lane = _live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    journal_stop = _journal_stop(lane)
    assert str(guard.child.id) == str(first.id)
    sim.reset_call_log()
    through = _mirrored("99.85", side)
    sim.set_price("NVDA", through)
    assert sim.inspect_order(first.id).status is OrderStatus.FILLED
    _cover(farm, {"NVDA": guard}, "RTH")
    for _ in range(2):
        _tick(guard, through, "RTH")
    _rest_held_at_guard_stop(sim, guard, second, side, rest=40, stop=second_px, filled_px=first_px)
    assert _journal_stop(lane) == journal_stop


# A stop replace the guard sends itself is acknowledged pending (the simulator's default, as the
# broker documents it). The confirmed price of that replace is the guard's own, so it reaches the
# guard's stop whatever share count the successor holds. Each test below runs that default on a
# monotonic clock that moves with the simulator's own and lifts no read or replace throttle:
# prints arrive as they do in production. Prices are a LONG's; a SHORT mirrors them.


class _PrintClock:
    """The supervisor's monotonic clock, moved only together with the simulator's clock."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Started above the real clock, so no stamp taken before the patch lies in its future.
        self.now = time.monotonic() + 10_000.0
        monkeypatch.setattr(execution, "time", mock.Mock(wraps=time, monotonic=lambda: self.now))

    def advance(self, sim: FaultInjectingAlpacaSim, seconds: float) -> None:
        self.now += seconds
        sim.advance(seconds)

    def print_at(
        self,
        sim: FaultInjectingAlpacaSim,
        price: Decimal,
        seconds: float,
        *guards: execution.Guard,
    ) -> None:
        """A regular-hours print ``seconds`` after the last one, seen by each guard."""
        self.advance(sim, seconds)
        sim.set_price("NVDA", price)
        for guard in guards:
            _tick(guard, price, "RTH")


def _owner_limit(side: str, qty: int) -> LimitOrderRequest:
    """The owner's GTC scale-out limit at 103 (97 for a short)."""
    return LimitOrderRequest(
        symbol="NVDA",
        qty=qty,
        side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
        time_in_force=TimeInForce.GTC,
        limit_price=103.0 if side == "LONG" else 97.0,
    )


def _own_ratchet_twin(
    farm: pf.PaperFarmCoordinator,
    positions: dict[str, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> execution.Guard:
    """The guard's own ratchet with no stop order: the same journal row, no child, no writes.

    Fed the same prints, its stop is the ``desired`` of the guard under test.
    """
    twin = execution.restore_guards(farm, positions)["NVDA"]
    twin.child = None
    monkeypatch.setattr(twin, "save", lambda **_: None)
    return twin


def _replace_prices(sim: FaultInjectingAlpacaSim) -> list[Decimal]:
    return [Decimal(str(call.payload["stop_price"])) for call in sim.calls("replace_order_by_id")]


def _own_replace_layout(
    tmp_path: Path, side: str, layout: str
) -> tuple[FaultInjectingAlpacaSim, pf.AlpacaLiveVenueCoordinator, execution.Guard]:
    """100 shares adopted at 100 in regular hours; the guard tracks a stop for part of them.

    ``harness_part``: an owner stop for 40 far behind, so the coverage pass attaches the
    harness's own stop for the other 60. ``owner_added``: an owner stop for all 100 far behind;
    the owner then buys 50 more, the coverage pass attaches the harness's stop for those, and
    the guard tracks the owner's stop for 100 of 150. ``owner_part``: the ruling's scale-out, an
    owner stop for 50 at 99.90 and a limit for 50, restored cold.
    """
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if side == "LONG" else -100, "100")
    if layout == "harness_part":
        sim.submit_order(_owner_stop("NVDA", side, _mirrored("98.00", side), qty=40))
    elif layout == "owner_added":
        sim.submit_order(_owner_stop("NVDA", side, _mirrored("98.00", side), qty=100))
    else:
        sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=50))
        sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    if layout == "harness_part":
        _cover(farm, {"NVDA": guard}, "RTH")
        held = 60
    elif layout == "owner_added":
        sim.open_position("NVDA", 50 if side == "LONG" else -50, "100")
        for _ in range(2):  # attach the harness's stop for 50, then link the largest stop
            _cover(farm, {"NVDA": guard}, "RTH")
        held = 100
    else:
        sim.set_price("NVDA", _mirrored("100.05", side))
        guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
        held = 50
    assert execution._is_harness_stop(guard.child) == (layout == "harness_part")
    assert Decimal(str(guard.child.qty)) == held < abs(_position_qty(sim, "NVDA"))
    return sim, farm, guard


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("layout", ["harness_part", "owner_part"])
@pytest.mark.parametrize("spacing", [0.2, 1.5])
def test_own_stop_replace_for_part_of_the_shares_is_sent_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spacing: float, layout: str, side: str
) -> None:
    # (H5 with prints 0.2 s apart, H4 with prints 1.5 s apart) The price rises to 100.30 and
    # holds there for 20 s; the guard's own stop moves to its break-even, past the stop it
    # tracks. One replace to that price, then none: the guard's stop takes the confirmed price
    # of its own replace, whatever share count the stop holds.
    clock = _PrintClock(monkeypatch)
    sim, farm, guard = _own_replace_layout(tmp_path, side, layout)
    twin = _own_ratchet_twin(farm, _broker_positions(sim), monkeypatch)
    sim.reset_call_log()
    for raw in ("100.10", "100.20"):
        clock.print_at(sim, _mirrored(raw, side), spacing, guard, twin)
    for _ in range(round(20 / spacing)):
        clock.print_at(sim, _mirrored("100.30", side), spacing, guard, twin)
    desired = twin.stop
    assert _replace_prices(sim) == [desired]
    assert guard.stop == desired == Decimal(str(sim.inspect_order(guard.child.id).stop_price))
    assert not guard.triggered
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("layout", ["harness_part", "owner_added"])
def test_coverage_pass_relinking_the_guard_own_replace_takes_its_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, side: str
) -> None:
    # Prints 2 s apart, as for a quiet symbol, with the coverage pass (every 2 s) between them.
    # Once the broker confirms the guard's own replace, the pass links the successor before any
    # print reads it. Its price is the guard's own, so the link takes it, as on main: every
    # replace (the guard's, and the pass's own reprice of the harness's stop for the shares the
    # owner added) moves its order tighter, none repeats a price, and the guard's stop ends at
    # its own desired.
    clock = _PrintClock(monkeypatch)
    sim, farm, guard = _own_replace_layout(tmp_path, side, layout)
    twin = _own_ratchet_twin(farm, _broker_positions(sim), monkeypatch)
    sim.reset_call_log()
    for raw in ("100.10", "100.20", *["100.30"] * 10):
        clock.print_at(sim, _mirrored(raw, side), 1.0, guard, twin)
        clock.advance(sim, 1.0)
        _cover(farm, {"NVDA": guard}, "RTH")
    desired = twin.stop
    replaces = sim.calls("replace_order_by_id")
    assert replaces
    for call in replaces:
        sent = Decimal(str(call.payload["stop_price"]))
        held = Decimal(str(sim.inspect_order(call.path.rsplit("/", 1)[-1]).stop_price))
        assert sent > held if side == "LONG" else sent < held
    assert guard.stop == desired == Decimal(str(sim.inspect_order(guard.child.id).stop_price))
    assert not guard.triggered
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_owner_stop_for_part_exactly_at_the_guard_stop_is_replaced_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # (I2, the decided equality edge) Adopted before the open; in regular hours the owner places
    # a stop for 50 exactly at the guard's own break-even stop and a limit for 50; cold restore;
    # prints at 100.30, 1.5 s apart. One same-price replace, then the owner's order keeps its id.
    clock = _PrintClock(monkeypatch)
    sim = _live_sim(session="PRE_MARKET")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if side == "LONG" else -100, "100")
    farm, _lane = _live_farm(tmp_path, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="PRE_MARKET")
    sim.set_session("RTH")
    sim.set_price("NVDA", _mirrored("100.30", side))
    owner_px = _mirrored("100.10", side)
    owner = sim.submit_order(_owner_stop("NVDA", side, owner_px, qty=50))
    sim.submit_order(_owner_limit(side, 50))
    guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    assert str(guard.child.id) == str(owner.id)
    twin = _own_ratchet_twin(farm, _broker_positions(sim), monkeypatch)
    sim.reset_call_log()
    for _ in range(12):
        clock.print_at(sim, _mirrored("100.30", side), 1.5, guard, twin)
    assert twin.stop == owner_px
    assert _replace_prices(sim) == [owner_px]
    (resting,) = _resting_stops(sim, "NVDA")
    assert str(resting.id) == str(guard.child.id)
    assert Decimal(str(resting.stop_price)) == owner_px == guard.stop
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_owner_stop_moved_to_the_guard_stop_fills_and_the_rest_exits_at_that_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # (K2) The ruling's scale-out, prints 1.5 s apart. The price rises past the owner's stop for
    # 50 and holds; the guard replaces that stop at its own break-even stop. The price falls to
    # 100.05 and the stop fills 50. After a coverage pass the other 50 are held at the guard's
    # own stop: they trigger on the first print through it, 100.04, as on main.
    clock = _PrintClock(monkeypatch)
    sim, farm, guard = _own_replace_layout(tmp_path, side, "owner_part")
    for raw in ("100.10", "100.20", "100.30", "100.30", "100.30", "100.30"):
        clock.print_at(sim, _mirrored(raw, side), 1.5, guard)
    own_stop = _mirrored("100.10", side)
    assert guard.stop == own_stop
    clock.print_at(sim, _mirrored("100.05", side), 1.5, guard)
    assert _position_qty(sim, "NVDA") == (50 if side == "LONG" else -50)
    clock.advance(sim, 2.0)
    _cover(farm, {"NVDA": guard}, "RTH")
    assert not guard.triggered and guard.stop == own_stop
    sim.reset_call_log()
    triggered_at: list[str] = []
    for raw in ("100.04", "100.03", "100.02"):
        clock.print_at(sim, _mirrored(raw, side), 1.5, guard)
        if guard.triggered and not triggered_at:
            triggered_at.append(raw)
    assert triggered_at == ["100.04"]
    (exit_order,) = sim.calls("submit_order")
    assert Decimal(str(exit_order.payload["qty"])) == 50
    assert _position_qty(sim, "NVDA") == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_paper_partial_harness_stop_is_replaced_once_per_level(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # The paper lane: an owner limit for 50 leaves 50 free, so the harness's own stop holds 50
    # of 100. Prints 0.25 s apart rise through four levels, 2 s each, then hold for 20 s: one
    # replace per level, none in the hold, and the guard's stop is its own desired.
    clock = _PrintClock(monkeypatch)
    sim = FaultInjectingAlpacaSim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if side == "LONG" else -100, "100")
    sim.submit_order(_owner_limit(side, 50))
    farm = pf.PaperFarmCoordinator(
        tmp_path,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(session="RTH"),
            "ALPACA_PA3": FaultInjectingAlpacaSim(session="RTH"),
        },
    )
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert guard.lane.environment == "PAPER"
    assert execution._is_harness_stop(guard.child) and Decimal(str(guard.child.qty)) == 50
    positions = {"ALPACA_PA1": {held.symbol: held for held in sim.get_all_positions()}}
    twin = _own_ratchet_twin(farm, positions, monkeypatch)
    sim.reset_call_log()
    for raw in ("100.50", "101.00", "101.50", "102.00"):
        for _ in range(8):
            clock.print_at(sim, _mirrored(raw, side), 0.25, guard, twin)
    ramp = _replace_prices(sim)
    for _ in range(80):
        clock.print_at(sim, _mirrored("102.00", side), 0.25, guard, twin)
    assert _replace_prices(sim) == ramp
    assert len(set(ramp)) == len(ramp) == 4
    assert guard.stop == twin.stop == Decimal(str(sim.inspect_order(guard.child.id).stop_price))
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")


def _rebuilt_as_the_supervisor(
    sim: FaultInjectingAlpacaSim,
    farm: pf.AlpacaLiveVenueCoordinator,
    guard: execution.Guard,
    rebuild: str,
) -> execution.Guard:
    """The guard rebuilt as the supervisor rebuilds it: restore, adoption, stop-coverage pass.

    ``cold_restart`` restores from the journal; ``warm_reconcile`` from the guard it replaces.
    """
    positions = _broker_positions(sim)
    existing = {"NVDA": guard} if rebuild == "warm_reconcile" else None
    guards = execution.restore_guards(farm, positions, existing_guards=existing)
    adopted = execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions, session="RTH"
    )
    assert adopted == []
    _cover(farm, guards, "RTH")
    return guards["NVDA"]


def _assert_no_looser_replace(sim: FaultInjectingAlpacaSim, side: str) -> None:
    """Every replace sent moved its order's stop tighter or kept it."""
    for call in sim.calls("replace_order_by_id"):
        sent = Decimal(str(call.payload["stop_price"]))
        held = Decimal(str(sim.inspect_order(call.path.rsplit("/", 1)[-1]).stop_price))
        assert sent >= held if side == "LONG" else sent <= held


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("layout", ["harness_part", "owner_part"])
@pytest.mark.parametrize("rebuild", ["cold_restart", "warm_reconcile"])
def test_rebuild_while_the_guard_own_replace_is_pending_sends_at_most_one_more(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuild: str, layout: str, side: str
) -> None:
    # The guard's own replace of a stop for part of the shares is acknowledged pending, and the
    # guard is rebuilt before its next print, as the supervisor rebuilds it: cold from the
    # journal, or warm from the guard it replaces. The price holds, so the next print's desired
    # is the price the guard sent. At most one more replace, at that price, and never a looser
    # one.
    clock = _PrintClock(monkeypatch)
    sim, farm, guard = _own_replace_layout(tmp_path, side, layout)
    twin = _own_ratchet_twin(farm, _broker_positions(sim), monkeypatch)
    sim.reset_call_log()
    for raw in ("100.10", "100.20", "100.30"):
        clock.print_at(sim, _mirrored(raw, side), 1.5, guard, twin)
    (sent,) = _replace_prices(sim)
    assert guard.child.status.value == "pending_new"
    guard = _rebuilt_as_the_supervisor(sim, farm, guard, rebuild)
    sim.reset_call_log()
    for _ in range(10):
        clock.print_at(sim, _mirrored("100.30", side), 1.5, guard, twin)
    assert twin.stop == sent
    # The one more is sent only after a restart that lost the record of the guard's replace of
    # an owner's stop: the cold window, which journaling that replace when sent (A7) closes.
    # Every other rebuild sends none.
    expected = [sent] if (rebuild, layout) == ("cold_restart", "owner_part") else []
    assert _replace_prices(sim) == expected
    assert guard.stop == sent == Decimal(str(sim.inspect_order(guard.child.id).stop_price))
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")


def _rebuilt_in_the_own_replace_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, when: str, rebuild: str
) -> tuple[_PrintClock, FaultInjectingAlpacaSim, pf.AlpacaLiveVenueCoordinator, execution.Guard]:
    """The ruling's scale-out, rebuilt between the guard's own replace and its next read.

    Prints at 100.10, 100.20 and 100.30, 1.5 s apart: the 100.30 print replaces the owner's stop
    for 50 at the guard's own break-even stop, 100.10, acknowledged pending. ``when``: the guard
    is rebuilt at once, or 1 s later once the broker has confirmed it, before any print.
    """
    clock = _PrintClock(monkeypatch)
    sim, farm, guard = _own_replace_layout(tmp_path, side, "owner_part")
    sim.reset_call_log()
    for raw in ("100.10", "100.20", "100.30"):
        clock.print_at(sim, _mirrored(raw, side), 1.5, guard)
    assert _replace_prices(sim)[-1] == _mirrored("100.10", side)
    assert guard.child.status.value == "pending_new"
    if when == "confirmed":
        clock.advance(sim, 1.0)
        assert sim.inspect_order(guard.child.id).status is OrderStatus.NEW
    sim.reset_call_log()
    return clock, sim, farm, _rebuilt_as_the_supervisor(sim, farm, guard, rebuild)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("when", ["pending", "confirmed"])
def test_warm_rebuild_in_the_own_replace_window_keeps_its_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str, side: str
) -> None:
    # (K2 after a warm rebuild) The running supervisor rebuilds the guard between its own
    # replace and its next read. It sent that replace, so the rebuilt guard still takes the
    # confirmed price as its own, as on main. The price then falls at once and the stop for 50
    # fills at 100.05. Still pending at the rebuild: that print reads the successor, through its
    # price, and the other 50 trigger there. Confirmed: the coverage pass reads the fill, and
    # they trigger on the next print, 100.04.
    clock, sim, farm, guard = _rebuilt_in_the_own_replace_window(
        tmp_path, monkeypatch, side, when, "warm_reconcile"
    )
    own_stop = _mirrored("100.10", side)
    clock.print_at(sim, _mirrored("100.05", side), 1.5, guard)
    # R10 P1-1: when "pending", 100.05 triggers immediately, cancels the resting 50-share limit,
    # re-reads availability within the exit budget, and flattens the remaining 50 in this same
    # callback. When "confirmed", the guard has not triggered yet until _cover + 100.04.
    assert _position_qty(sim, "NVDA") == (
        0 if when == "pending" else (50 if side == "LONG" else -50)
    )
    clock.advance(sim, 2.0)
    _cover(farm, {"NVDA": guard}, "RTH")
    assert guard.stop == own_stop
    assert guard.triggered == (when == "pending")
    clock.print_at(sim, _mirrored("100.04", side), 1.5, guard)
    assert guard.triggered
    for raw in ("100.03", "100.02"):
        clock.print_at(sim, _mirrored(raw, side), 1.5, guard)
    (exit_order,) = sim.calls("submit_order")
    assert Decimal(str(exit_order.payload["qty"])) == 50
    assert _position_qty(sim, "NVDA") == 0
    _assert_no_looser_replace(sim, side)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("when", ["pending", "confirmed"])
def test_cold_restart_in_the_own_replace_window_keeps_the_rest_at_the_journal_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str, side: str
) -> None:
    # The same window across a restart. The record of the guard's own replace lived in memory
    # only, so to the restarted guard its successor is an owner's stop for 50 beside the owner's
    # limit for 50, with the journal behind it: sequence (a). The ruling decides, not the exit
    # price: when that stop fills, the rest stays at the guard's own stop, the journal's; nothing
    # looser is sent; nothing is cancelled or sold before a print reaches the guard's own stop.
    # The checks hold however far the journal lags the guard's own replace (A7).
    long = side == "LONG"
    clock, sim, farm, guard = _rebuilt_in_the_own_replace_window(
        tmp_path, monkeypatch, side, when, "cold_restart"
    )
    lane = farm.lanes[_LIVE_ACCOUNT]

    def held_at_own_stop(rest: int) -> None:
        assert not guard.triggered
        assert guard.stop == _journal_stop(lane)
        assert _position_qty(sim, "NVDA") == (rest if long else -rest)
        assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
        assert not sim.calls("close_position") and not sim.calls("close_all_positions")

    held_at_own_stop(100)
    for raw in ("100.05", "100.04", "100.03", "100.01", "99.95", "99.80", "99.50", "98.00"):
        if raw == "100.04":
            clock.advance(sim, 2.0)
            _cover(farm, {"NVDA": guard}, "RTH")
            held_at_own_stop(50)
        own_stop = guard.stop
        price = _mirrored(raw, side)
        clock.print_at(sim, price, 1.5, guard)
        if guard.triggered:
            assert price <= own_stop if long else price >= own_stop
            break
        held_at_own_stop(50)
    assert guard.triggered
    _assert_no_looser_replace(sim, side)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_regt_relabelled_owner_stop_is_never_replaced_looser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # At 15:50 ET the Reg-T trim shrinks the owner's stop for all 3000 shares to the 1500 that
    # stay overnight and relabels it with a harness client id; the broker acknowledges the
    # replace as pending. The guard, restored cold without a stated price, still holds its journal
    # stop behind the owner's. Prints at an unchanged price, with the trim and the coverage pass
    # every 2 s as the supervisor runs them: the guard takes the relabelled stop's price, as on
    # main, and never replaces it looser; the one order sent is the trim.
    clock = _PrintClock(monkeypatch)
    long = side == "LONG"

    def px(raw: str) -> Decimal:
        # Mirrored around the 133.33 entry for a short.
        return Decimal(raw) if long else Decimal("266.66") - Decimal(raw)

    sim = FaultInjectingAlpacaSim(
        start=datetime(2026, 11, 30, 20, 49, tzinfo=UTC),  # 15:49 ET
        session="RTH",
        wash_trade_model="documented",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset(
        "NVDA", marginable=True, margin_requirement_long="25", margin_requirement_short="25"
    )
    price = px("133.33")
    sim.set_price("NVDA", price)
    sim.open_position("NVDA", 3000 if long else -3000, "133.33")
    owner_px = px("132.50")
    owner = sim.submit_order(_owner_stop("NVDA", side, owner_px, qty=3000))
    farm = pf.PaperFarmCoordinator(
        tmp_path,
        alpaca_clients={
            "ALPACA_PA1": sim,
            "ALPACA_PA2": FaultInjectingAlpacaSim(start=sim.now),
            "ALPACA_PA3": FaultInjectingAlpacaSim(start=sim.now),
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    positions = execution.runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH", now_utc=sim.now)
    journal_stop = _journal_stop(lane)
    held = positions["ALPACA_PA1"]
    held["NVDA"] = held["NVDA"].model_copy(update={"current_price": None})
    guards = execution.restore_guards(farm, positions)
    guard = guards["NVDA"]
    assert str(guard.child.id) == str(owner.id) and guard.stop == journal_stop != owner_px
    clock.now += 60.0
    sim.set_time(datetime(2026, 11, 30, 20, 50, tzinfo=UTC))  # 15:50 ET
    assert execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now) == [
        "ALPACA_PA1:NVDA:REGT_TRIM_STOP_RESIZE_PENDING"
    ]
    relabelled = guard.child
    assert execution._is_harness_stop(relabelled) and Decimal(str(relabelled.qty)) == 1500
    assert Decimal(str(relabelled.stop_price)) == owner_px
    sim.reset_call_log()
    for n in range(1, 41):
        clock.print_at(sim, price, 0.25, guard)
        if n % 8 == 0:
            execution.reconcile_eod_regt_trims(farm, guards, session="RTH", now_utc=sim.now)
            execution.ensure_native_protective_stops(farm, guards, session="RTH", now_utc=sim.now)
    assert not sim.calls("replace_order_by_id") and not sim.calls("cancel_order_by_id")
    (trim,) = sim.calls("submit_order")
    assert trim.payload["type"] == "market" and Decimal(str(trim.payload["qty"])) == 1500
    assert _position_qty(sim, "NVDA") == (1500 if long else -1500)
    (resting,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(resting.stop_price)) == owner_px == guard.stop
    assert _journal_stop(lane) == journal_stop and not guard.triggered


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("owner_adds", [False, True], ids=["A2", "A"])
def test_owner_stop_beside_the_harness_stop_fills_and_the_rest_stays_at_the_guard_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner_adds: bool, side: str
) -> None:
    # (Layout B) An owner stop for 60 and the harness's own stop for the rest. A2: the coverage
    # pass attaches the harness stop for the other 40. A: an owner limit holds the other 40; the
    # owner then buys 50 more, and the harness attaches its stop for those. Coverage passes 2 s
    # apart, then a gap fills the owner's stop: the rest stays at the guard's own stop and the
    # owner's limit keeps working. (On main, linking the owner's stop raised the guard to its
    # price, the coverage pass moved the harness stop there and the gap closed the rest.)
    clock = _PrintClock(monkeypatch)
    long = side == "LONG"
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    owner = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=60))
    limit = sim.submit_order(_owner_limit(side, 40)) if owner_adds else None
    farm, lane = _live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    journal_stop = _journal_stop(lane)
    if owner_adds:
        sim.open_position("NVDA", 50 if long else -50, "100")
    sim.reset_call_log()
    for _ in range(4):
        clock.advance(sim, 2.0)
        _cover(farm, {"NVDA": guard}, "RTH")
    (harness,) = [stop for stop in _resting_stops(sim, "NVDA") if execution._is_harness_stop(stop)]
    rest = 50 if owner_adds else 40
    assert Decimal(str(harness.qty)) == rest and Decimal(str(harness.stop_price)) == journal_stop
    through = _mirrored("99.85", side)
    clock.advance(sim, 1.0)
    sim.set_price("NVDA", through)
    assert sim.inspect_order(owner.id).status is OrderStatus.FILLED
    clock.advance(sim, 1.0)
    _cover(farm, {"NVDA": guard}, "RTH")
    for _ in range(3):
        clock.print_at(sim, through, 1.0, guard)
    left = 90 if owner_adds else 40
    assert _position_qty(sim, "NVDA") == (left if long else -left)
    assert not guard.triggered and guard.stop == journal_stop
    (resting,) = _resting_stops(sim, "NVDA")
    assert resting.id == harness.id and Decimal(str(resting.stop_price)) == journal_stop
    if limit is not None:
        assert sim.inspect_order(limit.id).status in (OrderStatus.NEW, OrderStatus.ACCEPTED)
    assert not sim.calls("replace_order_by_id") and not sim.calls("cancel_order_by_id")
    # A: the one order sent is the harness's stop for the shares the owner added.
    assert len(sim.calls("submit_order")) == (1 if owner_adds else 0)
    assert not sim.calls("close_position") and not sim.calls("close_all_positions")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_owner_stop_left_holding_every_share_is_tightened_once_to_the_guard_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # (Decided: main's tighter replace stays.) Two owner stops hold every share: 60 ahead of the
    # guard's own stop, 40 behind it. A gap fills the 60. The 40 then hold every share left,
    # and #214's whole-cover path replaces that stop once, tighter, to the guard's own stop: no
    # cancel and no exit; the position and the journal are unchanged.
    clock = _PrintClock(monkeypatch)
    long = side == "LONG"
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    first = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=60))
    second = sim.submit_order(_owner_stop("NVDA", side, _mirrored("98.00", side), qty=40))
    farm, lane = _live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    journal_stop = _journal_stop(lane)
    sim.reset_call_log()
    through = _mirrored("99.85", side)
    clock.advance(sim, 1.0)
    sim.set_price("NVDA", through)
    assert sim.inspect_order(first.id).status is OrderStatus.FILLED
    _cover(farm, {"NVDA": guard}, "RTH")
    for _ in range(4):
        clock.print_at(sim, through, 1.0, guard)
    (replace,) = sim.calls("replace_order_by_id")
    assert replace.path.rsplit("/", 1)[-1] == str(second.id)
    assert Decimal(str(replace.payload["stop_price"])) == journal_stop
    assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
    assert not sim.calls("close_position") and not sim.calls("close_all_positions")
    assert not guard.triggered and guard.stop == journal_stop
    assert _position_qty(sim, "NVDA") == (40 if long else -40)
    assert _journal_stop(lane) == journal_stop
    (resting,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(resting.stop_price)) == journal_stop and Decimal(str(resting.qty)) == 40


# A guard holds the stop it tracks as working until it reads it, and while a print is through
# that stop's price it leaves the trigger to the broker, also below its own stop. The coverage
# pass reads the stop, but its reads wait while the lane's pacer is down to its exit reserve. A
# trade-update fill event naming the stop ends the wait instead: the guard reads that stop once,
# paid from the exit reserve. No fill event, no read. Prices are a LONG's; a SHORT mirrors them.


def _spend_to_the_exit_reserve(lane: pf.AlpacaPaperLane) -> int:
    """Fill the lane's pacer up to its exit reserve; return the slots used at that point.

    A read is then refused (the coverage pass is deferred); an exit still goes. The stamps are
    the real clock's, as the pacer's own.
    """
    budget = lane.rate_budget
    budget._timestamps.clear()
    full = budget.max_rpm - budget.exit_reserve_rpm
    budget._timestamps.extend([time.time()] * full)
    assert not budget.try_consume(time.time(), is_exit=False)
    return full


def _budgeted_pass(
    farm: pf.PaperFarmCoordinator, guards: dict[str, execution.Guard], session: str = "RTH"
) -> list[str]:
    """The supervisor's stop-coverage pass: one budgeted pair of reads per lane, then coverage."""
    snapshots, tags = execution._read_broker_snapshots(farm, time.time())
    return tags + execution.ensure_native_protective_stops(
        farm, guards, session=session, now_utc=datetime.now(UTC), snapshots=snapshots
    )


def _fill_event(guard: execution.Guard, order: Any) -> None:
    """The supervisor hands the trade-update fill event of ``order`` to the guard tracking it."""
    assert str(guard.child.id) == str(order.id)
    guard.child_fill_event_id = str(order.id)


def _scale_out_adopted(
    directory: Path, side: str
) -> tuple[FaultInjectingAlpacaSim, pf.AlpacaLiveVenueCoordinator, execution.Guard, Any, Any]:
    """Round 1's scale-out, adopted in regular hours: an owner stop for 50 at 99.90 and an
    owner limit for 50. The guard is the one adoption returns (it tracks no stop yet); the price
    is then 100.05, clear of the owner's stop."""
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if side == "LONG" else -100, "100")
    owner = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(directory, sim)
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert adopted.child is None
    sim.set_price("NVDA", _mirrored("100.05", side))
    return sim, farm, adopted, owner, limit


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("rebuild", ["cold_restart", "warm_reconcile"])
def test_owner_stop_fill_event_ends_the_deferral_with_the_reads_spent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rebuild: str, side: str
) -> None:
    # Sequence (a) with the lane's pacer down to its exit reserve, so every coverage pass is
    # deferred. The guard tracks the owner's stop for 50, restored from the journal or rebuilt
    # warm from the guard adoption returned. A gap fills that stop and its fill event reaches the
    # guard. Prints 1 s apart fall through the guard's own stop, with a pass every 2 s. The rest
    # triggers on the first print through the guard's own stop, 98.40, and the exit ladder
    # cancels the owner's limit and sells the 50 (Item #85). Up to the trigger the guard read the
    # filled stop once, from the exit reserve. No replace is ever sent.
    clock = _PrintClock(monkeypatch)
    sim, farm, adopted, owner, limit = _scale_out_adopted(tmp_path, side)
    lane = farm.lanes[_LIVE_ACCOUNT]
    own_stop = _journal_stop(lane)
    if rebuild == "cold_restart":
        guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    else:
        guard = _rebuilt_as_the_supervisor(sim, farm, adopted, "warm_reconcile")
    assert str(guard.child.id) == str(owner.id) and guard.stop == own_stop
    guards = {"NVDA": guard}
    full = _spend_to_the_exit_reserve(lane)
    sim.reset_call_log()
    clock.print_at(sim, _mirrored("99.85", side), 1.0, guard)  # the gap fills the owner's stop
    assert sim.inspect_order(owner.id).status is OrderStatus.FILLED
    assert _budgeted_pass(farm, guards) == [f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"]
    _fill_event(guard, owner)
    triggered_at = None
    up_to_trigger: tuple[list[str], int] = ([], 0)
    for n, raw in enumerate(("99.85", "99.00", "98.40", "98.00", "97.50"), start=1):
        clock.print_at(sim, _mirrored(raw, side), 1.0, guard)
        if not guard.triggered:
            reads = sorted(call.name for call in sim.calls(kind="read"))
            up_to_trigger = (reads, len(lane.rate_budget._timestamps) - full)
            assert not sim.calls("cancel_order_by_id") and not sim.calls("submit_order")
        elif triggered_at is None:
            triggered_at = raw
            assert guard.trigger_cause == "STOP_BREACH" and guard.stop == own_stop
        if n % 2 == 0:
            assert _budgeted_pass(farm, guards) == [f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"]
    assert triggered_at == "98.40"
    assert up_to_trigger == (["get_open_position", "get_order_by_id"], 1)
    assert sim.inspect_order(limit.id).status is OrderStatus.CANCELED
    (exit_order,) = sim.calls("submit_order")
    assert Decimal(str(exit_order.payload["qty"])) == 50 and _position_qty(sim, "NVDA") == 0
    assert not sim.calls("replace_order_by_id")
    assert not sim.calls("close_position") and not sim.calls("close_all_positions")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_fill_event_read_that_fails_is_retried_bounded_and_flattens_at_breach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # Sequence (a) restored cold, with the lane's pacer down to its exit reserve.
    # 1) A single transient HTTP 500 on get_open_position must NOT erase the pending fill event:
    #    the next print retries under the exit reserve, reconciles the filled owner stop, triggers
    #    STOP_BREACH at the guard's own stop, cancels the scale-out limit (Item #85), and flattens
    #    the remaining 50 shares (0 unprotected shares).
    clock = _PrintClock(monkeypatch)
    sim, farm, _adopted, owner, limit = _scale_out_adopted(tmp_path / "transient", side)
    lane = farm.lanes[_LIVE_ACCOUNT]
    own_stop = _journal_stop(lane)
    guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    _spend_to_the_exit_reserve(lane)
    sim.reset_call_log()
    clock.print_at(sim, _mirrored("99.85", side), 1.0, guard)  # fills the owner's stop
    assert sim.inspect_order(owner.id).status is OrderStatus.FILLED
    _fill_event(guard, owner)
    sim.fail_next("get_open_position", 500)
    with pytest.raises(APIError):
        clock.print_at(sim, _mirrored("99.00", side), 1.0, guard)
    assert sim.inspect_order(limit.id).status is OrderStatus.NEW  # Item #75 before breach
    for raw in ("98.40", "98.00", "97.50", "97.00", "96.50"):
        clock.print_at(sim, _mirrored(raw, side), 1.0, guard)
    assert guard.triggered and guard.trigger_cause == "STOP_BREACH" and guard.stop == own_stop
    assert sim.inspect_order(limit.id).status is OrderStatus.CANCELED
    (exit_order,) = sim.calls("submit_order")
    assert Decimal(str(exit_order.payload["qty"])) == 50 and _position_qty(sim, "NVDA") == 0
    assert not sim.calls("replace_order_by_id")

    # 2) Persistent HTTP 500s before guard breach stay strictly bounded by _FILL_EVENT_MAX_RETRIES
    #    so the exit reserve is never drained by repeated prints.
    sim2, farm2, _adopted2, owner2, _limit2 = _scale_out_adopted(tmp_path / "persistent", side)
    lane2 = farm2.lanes[_LIVE_ACCOUNT]
    guard2 = execution.restore_guards(farm2, _broker_positions(sim2))["NVDA"]
    full2 = _spend_to_the_exit_reserve(lane2)
    sim2.reset_call_log()
    clock.print_at(sim2, _mirrored("99.85", side), 1.0, guard2)
    _fill_event(guard2, owner2)
    for idx in range(10):
        sim2.fail_next("get_open_position", 500)
        if idx < execution._FILL_EVENT_MAX_RETRIES:
            with pytest.raises(APIError):
                clock.print_at(sim2, _mirrored("99.85", side), 1.0, guard2)
        else:
            clock.print_at(sim2, _mirrored("99.85", side), 1.0, guard2)
    assert len(sim2.calls("get_open_position")) == execution._FILL_EVENT_MAX_RETRIES
    assert len(lane2.rate_budget._timestamps) - full2 == execution._FILL_EVENT_MAX_RETRIES
    assert not guard2.triggered and not sim2.calls(kind="mutating")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_own_replace_fill_event_after_a_warm_rebuild_triggers_on_the_next_print(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # Round 3's confirmed window, rebuilt warm: the guard's own replace of the owner's stop is
    # confirmed at 100.10, and the rebuilt guard keeps that replace's id. Prints 1 s apart: 100.05
    # fills the successor and its fill event reaches the guard; the coverage pass comes 2 s after
    # the fill print. The rest triggers on the next print, 100.04, at the successor's price (the
    # guard's own, as on main); one exit for 50; no replace looser than the order it moves.
    clock, sim, farm, guard = _rebuilt_in_the_own_replace_window(
        tmp_path, monkeypatch, side, "confirmed", "warm_reconcile"
    )
    own = guard.child
    own_stop = _mirrored("100.10", side)
    assert str(own.id) == guard.own_replace_id and Decimal(str(own.stop_price)) == own_stop
    clock.print_at(sim, _mirrored("100.05", side), 1.0, guard)
    assert _position_qty(sim, "NVDA") == (50 if side == "LONG" else -50)
    _fill_event(guard, own)
    clock.print_at(sim, _mirrored("100.04", side), 1.0, guard)
    assert guard.triggered and guard.stop == own_stop
    clock.advance(sim, 1.0)
    _budgeted_pass(farm, {"NVDA": guard})
    clock.print_at(sim, _mirrored("100.03", side), 0.0, guard)
    clock.print_at(sim, _mirrored("100.02", side), 1.0, guard)
    (exit_order,) = sim.calls("submit_order")
    assert Decimal(str(exit_order.payload["qty"])) == 50 and _position_qty(sim, "NVDA") == 0
    _assert_no_looser_replace(sim, side)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(
    "row", ["stop_limit_not_marketable", "off_hours", "own_replace_before_its_fill"]
)
def test_stop_working_through_the_print_costs_no_read_however_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str, side: str
) -> None:
    # The stop the guard tracks keeps working while the print stays through its price, and it
    # does not fill: an owner stop-limit for 50 that the gap triggered but whose limit is not
    # marketable (C2); the owner's stop for 50 outside regular hours, where it does not trigger;
    # K2's successor before the broker fills it. No fill event, so no read: with the pacer down
    # to its exit reserve and a coverage pass every 2 s, the guard has read nothing from the
    # broker and spent nothing from the exit reserve after 5 prints, and still none after 20.
    long = side == "LONG"
    clock = _PrintClock(monkeypatch)
    session = "RTH"
    if row == "own_replace_before_its_fill":
        sim, farm, guard = _own_replace_layout(tmp_path, side, "owner_part")
        for raw in ("100.10", "100.20", "100.30", "100.30", "100.30", "100.30"):
            clock.print_at(sim, _mirrored(raw, side), 1.5, guard)
        assert guard.stop == _mirrored("100.10", side) == Decimal(str(guard.child.stop_price))
        sim.auto_fill = False  # the broker has not filled it yet
        through = _mirrored("100.05", side)
    else:
        if row == "stop_limit_not_marketable":
            sim = _live_sim(session="RTH")
            sim.set_price("NVDA", "100")
            sim.open_position("NVDA", 100 if long else -100, "100")
            sim.submit_order(
                StopLimitOrderRequest(
                    symbol="NVDA",
                    qty=50,
                    side=OrderSide.SELL if long else OrderSide.BUY,
                    time_in_force=TimeInForce.GTC,
                    stop_price=float(_mirrored("99.90", side)),
                    limit_price=float(_mirrored("99.80", side)),
                )
            )
            sim.submit_order(_owner_limit(side, 50))
            farm, _lane = _live_farm(tmp_path, sim)
            execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
            sim.set_price("NVDA", _mirrored("100.05", side))
        else:
            sim, farm, _adopted, _owner, _limit = _scale_out_adopted(tmp_path, side)
        guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
        if row == "off_hours":
            session = "AFTER_HOURS"
            sim.set_session("AFTER_HOURS")
            through = _mirrored("99.80", side)
        else:
            through = _mirrored("99.70", side)  # triggers the stop; its limit is not marketable
    tracked = guard.child
    lane = farm.lanes[_LIVE_ACCOUNT]
    held = _position_qty(sim, "NVDA")
    full = _spend_to_the_exit_reserve(lane)
    sim.reset_call_log()
    spent: list[tuple[int, int]] = []
    for n in range(1, 21):
        clock.advance(sim, 1.0)
        sim.set_price("NVDA", through)
        _tick(guard, through, session)
        if n % 2 == 0:
            assert _budgeted_pass(farm, {"NVDA": guard}, session) == [
                f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"
            ]
        if n in (5, 20):
            spent.append((len(sim.calls(kind="read")), len(lane.rate_budget._timestamps) - full))
    assert spent == [(0, 0), (0, 0)]
    working = sim.inspect_order(tracked.id)
    assert working.status in (OrderStatus.NEW, OrderStatus.ACCEPTED)
    assert Decimal(str(working.stop_price)) == Decimal(str(tracked.stop_price))
    assert (
        (through < Decimal(str(working.stop_price)))
        if long
        else (through > Decimal(str(working.stop_price)))
    )
    assert _position_qty(sim, "NVDA") == held
    assert not sim.calls(kind="mutating")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("prints", ["stream", "rest_poll"])
def test_supervisor_hands_the_fill_event_to_the_guard_with_the_reads_spent(
    tmp_path: Path, prints: str, side: str
) -> None:
    # Sequence (a) in the supervisor itself, restarted onto the journal of the adoption, with the
    # lane's pacer down to its exit reserve: the stop-coverage pass that the fill forces is
    # deferred. The trade-update stream reports the fill of the owner's stop with its order id.
    # The next print reads that stop once, whether it comes from the stream (in the same step,
    # before the loop's next tick) or from the REST poll (inside the tick): the rest triggers on
    # the first print through the guard's own stop, 98.40, and the exit ladder cancels the
    # owner's limit (Item #85). No replace is ever sent.
    root = tmp_path / prints
    manifest_dir = root / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, farm, _adopted, owner, limit = _scale_out_adopted(manifest_dir, side)
    own_stop = _journal_stop(farm.lanes[_LIVE_ACCOUNT])
    rest = _LatestTrades()
    seen: dict[str, Any] = {"triggered_at": None, "driven": None}

    def note(ctx: SimpleNamespace) -> None:
        # The state after the last print: the stream's in this step, the REST poll's last tick.
        guard = ctx.guards["NVDA"]
        if not guard.triggered:
            seen["reads_up_to_trigger"] = sorted(call.name for call in sim.calls(kind="read"))
        elif seen["triggered_at"] is None:
            seen["triggered_at"] = seen["driven"]
            seen["stop_at_trigger"] = guard.stop

    def trade(ctx: SimpleNamespace, raw: str) -> None:
        price = _mirrored(raw, side)
        sim.set_price("NVDA", price)
        ctx.guards["NVDA"].last_exit_check = 0.0  # each print may take the exit ladder's step
        seen["driven"] = raw
        if prints == "stream":
            ctx.sip.deliver("NVDA", price)
            note(ctx)
        else:
            rest.latest["NVDA"] = SimpleNamespace(price=float(price), timestamp=datetime.now(UTC))

    def fill_event(ctx: SimpleNamespace) -> None:
        update = SimpleNamespace(event="fill", order=SimpleNamespace(id=owner.id, symbol="NVDA"))
        asyncio.run(ctx.drive.trade_updates.handler(update))

    def gap(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(owner.id) and guard.stop == own_stop
        _spend_to_the_exit_reserve(ctx.farm.lanes[_LIVE_ACCOUNT])
        sim.reset_call_log()
        trade(ctx, "99.85")  # fills the owner's stop
        if prints == "stream":
            fill_event(ctx)
            for raw in ("99.00", "98.40"):
                trade(ctx, raw)

    script: dict[int, Callable[[SimpleNamespace], Any]]
    if prints == "stream":
        script = {
            1: gap,
            2: lambda ctx: trade(ctx, "98.00"),
            3: lambda ctx: trade(ctx, "97.50"),
        }
    else:

        def after_tick(raw: str | None) -> Callable[[SimpleNamespace], Any]:
            def step(ctx: SimpleNamespace) -> None:
                note(ctx)
                if raw is not None:
                    trade(ctx, raw)

            return step

        def event_then(ctx: SimpleNamespace) -> None:
            note(ctx)
            fill_event(ctx)
            trade(ctx, "99.00")

        script = {
            1: gap,
            2: event_then,
            3: after_tick("98.40"),
            4: after_tick("98.00"),
            5: after_tick("97.50"),
            6: after_tick(None),
        }
    run = _run_p3_supervisor(
        root,
        sim,
        session="RTH",
        ticks=len(script) + 1,
        script=script,
        data_client=rest,
        trade_updates=True,
        cadence=3600.0,
        constants=(
            {"GUARD_PRICE_REST_FALLBACK_SECS": 0.0, "GUARD_REST_POLL_SECS": 0.0}
            if prints == "rest_poll"
            else None
        ),
    )
    guard = run.ctx.guards["NVDA"]
    assert seen["triggered_at"] == "98.40" and seen["stop_at_trigger"] == own_stop
    assert guard.trigger_cause == "STOP_BREACH"
    assert seen["reads_up_to_trigger"] == ["get_open_position", "get_order_by_id"]
    assert run.farm.lanes[_LIVE_ACCOUNT].counters.get("reads_deferred_total", 0) > 0
    assert sim.inspect_order(limit.id).status is OrderStatus.CANCELED
    assert not sim.calls("replace_order_by_id")
    assert not sim.calls("close_position") and not sim.calls("close_all_positions")


# The fill-event read is for the ruling's event only: the stop of an adopted position that is not
# the harness's and holds part of the shares the guard records. A fill event of any other stop
# buys no read, as on main: the harness's OTO leg, the harness's fixed stop (a Reg-T relabel
# included) and an owner's stop for every share. The read also raises the guard's stop to no
# price but the guard's own, so when the stop it reads holds every share still left (the owner
# sold the others first), the rest keeps the guard's own stop.


def _counted_saves(monkeypatch: pytest.MonkeyPatch, guard: execution.Guard) -> list[Decimal]:
    """The stop each journal write of ``guard`` records, in order."""
    saves: list[Decimal] = []
    real_save = guard.save

    def save(**kwargs: Any) -> None:
        saves.append(guard.stop)
        real_save(**kwargs)

    monkeypatch.setattr(guard, "save", save)
    return saves


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("fill", ["all", "part"])
@pytest.mark.parametrize("stop", ["harness_for_all", "harness_for_part", "owner_for_all"])
def test_fill_event_of_a_stop_outside_the_ruling_buys_no_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str, fill: str, side: str
) -> None:
    # 100 shares adopted and restored cold, with the lane's pacer down to its exit reserve, so
    # every coverage pass is deferred. The guard tracks the harness's own stop for all 100, the
    # harness's stop for 60 beside an owner stop for 40 far behind, or an owner stop for all 100.
    # A gap fills that stop, wholly or 40 of its shares, and its fill event reaches the guard.
    # Prints 1 s apart stay through it, with a pass every 2 s. None of these is the ruling's
    # event: as on main, the guard reads nothing, spends nothing from the exit reserve, does not
    # trigger, writes nothing to the journal and sends nothing.
    clock = _PrintClock(monkeypatch)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if side == "LONG" else -100, "100")
    if stop == "harness_for_part":
        sim.submit_order(_owner_stop("NVDA", side, _mirrored("98.00", side), qty=40))
    elif stop == "owner_for_all":
        sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=100))
    farm, lane = _live_farm(tmp_path, sim)
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    if stop != "owner_for_all":
        _cover(farm, {"NVDA": adopted}, "RTH")  # attaches the harness's stop
    guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    tracked = guard.child
    assert execution._is_harness_stop(tracked) == stop.startswith("harness")
    assert Decimal(str(tracked.qty)) == (60 if stop == "harness_for_part" else 100)
    through = _mirrored("99.85" if stop == "owner_for_all" else "98.40", side)
    saves = _counted_saves(monkeypatch, guard)
    full = _spend_to_the_exit_reserve(lane)
    sim.reset_call_log()
    if fill == "part":
        sim.auto_fill = False
        clock.advance(sim, 1.0)
        sim.set_price("NVDA", through)
        sim.fill_partial(tracked.id, 40)
        _tick(guard, through, "RTH")
    else:
        clock.print_at(sim, through, 1.0, guard)  # the gap fills the stop
    filled = OrderStatus.PARTIALLY_FILLED if fill == "part" else OrderStatus.FILLED
    assert sim.inspect_order(tracked.id).status is filled
    _fill_event(guard, tracked)
    for n in range(1, 6):
        clock.print_at(sim, through, 1.0, guard)
        if n % 2 == 0:
            assert _budgeted_pass(farm, {"NVDA": guard}) == [f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"]
    assert not sim.calls(kind="read")
    assert len(lane.rate_budget._timestamps) == full
    assert not guard.triggered and saves == []
    assert not sim.calls(kind="mutating")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("pacer", ["free", "spent"])
def test_supervisor_paper_oto_stop_out_with_its_fill_event_stays_the_broker_s(
    tmp_path: Path, pacer: str, side: Literal["LONG", "SHORT"]
) -> None:
    # A paper lane's harness OTO entry, journaled and filled before the supervisor starts, which
    # restores its guard. A gap through the stop leg sells the whole position, the trade-update
    # stream reports that fill with the leg's order id, and prints keep coming through the stop.
    # The leg is the harness's stop for every share, not the ruling's event. As on main: the
    # event's print reads nothing, the guard never triggers, nothing is written to the journal
    # and nothing is sent. With the pacer free, the pass the fill forces finds the position flat
    # and closes the row as the broker's stop-out; with the pacer spent, the row waits as it is.
    root = tmp_path / pacer
    shared = root / "manifests"
    shared.mkdir(parents=True)
    sims = _paper_sims("RTH")
    sim = sims[_PA1]
    sim.set_price("NVDA", "100.00")
    cid = "noesis-oto-stop-out"
    entry_farm = pf.PaperFarmCoordinator(shared, alpaca_clients=sims)
    entry = entry_farm.lanes[_PA1].submit_guarded_entry(
        symbol="NVDA", side=side, ref_price=Decimal("100.00"), session="RTH", client_order_id=cid
    )
    assert entry is not None and entry["protective_stop_mode"] == "NATIVE_OTO_STOP"
    stop = Decimal(str(entry["stop_price"]))
    through = stop - Decimal("0.10") if side == "LONG" else stop + Decimal("0.10")
    seen: dict[str, Any] = {"triggered": False, "saves": 0, "event_reads": None}
    real_save = execution.Guard.save

    def counting_save(self: execution.Guard, **kwargs: Any) -> None:
        seen["saves"] += 1
        real_save(self, **kwargs)

    def gap(ctx: SimpleNamespace) -> None:
        leg = ctx.guards["NVDA"].child
        if pacer == "spent":
            _spend_to_the_exit_reserve(ctx.farm.lanes[_PA1])
        sim.reset_call_log()
        sim.set_price("NVDA", through)  # the broker fills the stop leg: flat
        ctx.sip.deliver("NVDA", through)
        assert sim.inspect_order(leg.id).status is OrderStatus.FILLED
        update = SimpleNamespace(event="fill", order=SimpleNamespace(id=leg.id, symbol="NVDA"))
        asyncio.run(ctx.drive.trade_updates.handler(update))
        before = len(sim.calls(kind="read"))
        ctx.sip.deliver("NVDA", through)
        seen["event_reads"] = [call.name for call in sim.calls(kind="read")][before:]
        seen["triggered"] = seen["triggered"] or ctx.guards["NVDA"].triggered

    def later(ctx: SimpleNamespace) -> None:
        if "NVDA" in ctx.guards:
            ctx.sip.deliver("NVDA", through)
            seen["triggered"] = seen["triggered"] or ctx.guards["NVDA"].triggered

    with mock.patch.object(execution.Guard, "save", counting_save):
        run = _run_p3_supervisor(
            root,
            sims,
            session="RTH",
            ticks=4,
            script={1: gap, 2: later, 3: later},
            trade_updates=True,
            cadence=2.0,
            scan_doc={"generated_at_utc": "2020-01-02T00:00:00+00:00"},
            # Regular hours (10:00 ET), whatever the host clock says: no EOD Reg-T pass.
            constants={"_minute_of_day_et": lambda _dt: 600},
        )
    assert seen["event_reads"] == [] and not seen["triggered"] and seen["saves"] == 0
    assert not sim.calls(kind="mutating")
    with pf.open_bounded_duckdb(run.farm.lanes[_PA1].duckdb_path, read_only=True) as db:
        row = db.execute(
            "SELECT exit_triggered, closed_at IS NOT NULL, close_cause "
            "FROM paper_entry_decisions WHERE client_order_id=?",
            [cid],
        ).fetchone()
    closed = (True, "NATIVE_STOP_OR_EXTERNAL_CLOSE") if pacer == "free" else (False, None)
    assert row == (False, *closed)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("stop_fills", ["the_rest", "part_of_the_rest"])
def test_fill_event_after_the_owner_limit_filled_first_takes_no_owner_price(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_fills: str, side: str
) -> None:
    # Round 1's scale-out restored cold, with the lane's pacer down to its exit reserve. The
    # owner's limit fills first, so 50 are left and the owner's stop holds every one of them,
    # while the guard still records 100. Then a gap fills that stop: the 50 left (flat), or 20
    # of them (30 left, all still held by that stop). Its fill event reaches the guard, which
    # cannot tell this from the ruling's event and reads once. Prints 1 s apart fall through the
    # guard's own stop, with a pass every 2 s.
    # - Flat: the position read finds none and the guard stops there: it reads no stop, never
    #   triggers and writes nothing; closing the row is left to the pass, as on main.
    # - 30 left: the guard takes no price from the owner's stop. The rest triggers at the guard's
    #   own stop, 98.40, as on main, restarted or not, and the exit ladder cancels the owner's
    #   stop and sells the 30.
    clock = _PrintClock(monkeypatch)
    sim, farm, _adopted, owner, limit = _scale_out_adopted(tmp_path, side)
    lane = farm.lanes[_LIVE_ACCOUNT]
    own_stop = _journal_stop(lane)
    guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    assert str(guard.child.id) == str(owner.id) and Decimal(guard.parent.filled_qty) == 100
    saves = _counted_saves(monkeypatch, guard)
    full = _spend_to_the_exit_reserve(lane)
    clock.advance(sim, 1.0)
    sim.fill(limit.id)  # the owner's limit fills first; the guard reads nothing
    sim.reset_call_log()
    through = _mirrored("99.85", side)
    if stop_fills == "part_of_the_rest":
        sim.auto_fill = False
        clock.advance(sim, 1.0)
        sim.set_price("NVDA", through)
        sim.fill_partial(owner.id, 20)
        _tick(guard, through, "RTH")
    else:
        clock.print_at(sim, through, 1.0, guard)  # the gap fills the owner's stop
    left = 30 if stop_fills == "part_of_the_rest" else 0
    assert _position_qty(sim, "NVDA") == (left if side == "LONG" else -left)
    _fill_event(guard, owner)
    triggered_at = None
    for n, raw in enumerate(("99.85", "99.00", "98.40", "98.00", "97.50"), start=1):
        clock.print_at(sim, _mirrored(raw, side), 1.0, guard)
        if guard.triggered and triggered_at is None:
            triggered_at = raw
            assert guard.trigger_cause == "STOP_BREACH"
        if n % 2 == 0:
            assert _budgeted_pass(farm, {"NVDA": guard}) == [f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"]
    if stop_fills == "the_rest":
        assert [call.name for call in sim.calls(kind="read")] == ["get_open_position"]
        assert len(lane.rate_budget._timestamps) - full == 1
        assert triggered_at is None and saves == []
        assert not sim.calls(kind="mutating")
        return
    assert triggered_at == "98.40"
    assert saves == [own_stop]  # the trigger's write records the guard's own stop
    assert sim.inspect_order(owner.id).status is OrderStatus.CANCELED
    (exit_order,) = sim.calls("submit_order")  # the simulator fills nothing by itself here
    assert Decimal(str(exit_order.payload["qty"])) == 30
    assert not sim.calls("replace_order_by_id")
    assert not sim.calls("close_position") and not sim.calls("close_all_positions")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_fill_event_buys_no_read_once_the_guard_found_no_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # An owner's stop for all 100 adopted shares, restored cold, with the lane's pacer down to
    # its exit reserve. A gap fills it (flat) and its fill event reaches the guard: no read, the
    # stop held every share. Prints 1 s apart then rebound: the guard's ratchet sends a replace
    # of that stop, the broker refuses it (the stop is filled) and the read after the refusal
    # finds no position. From then on the guard records no share, so no stop holds part of its
    # shares and the event still buys no read, as on main: one position read and one
    # exit-reserve slot in all (the refused replace's), no trigger, no journal write.
    clock = _PrintClock(monkeypatch)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if side == "LONG" else -100, "100")
    owner = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=100))
    farm, lane = _live_farm(tmp_path, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    assert str(guard.child.id) == str(owner.id)
    saves = _counted_saves(monkeypatch, guard)
    full = _spend_to_the_exit_reserve(lane)
    sim.reset_call_log()
    clock.print_at(sim, _mirrored("99.85", side), 1.0, guard)  # the gap fills the owner's stop
    assert sim.inspect_order(owner.id).status is OrderStatus.FILLED
    _fill_event(guard, owner)
    for raw in ("99.95", "100.50", "101.00", "101.50", "102.00"):
        clock.print_at(sim, _mirrored(raw, side), 1.0, guard)
    assert Decimal(guard.parent.filled_qty) == 0  # the refused replace's read found no position
    assert [call.name for call in sim.calls(kind="read")] == ["get_open_position"]
    assert len(lane.rate_budget._timestamps) - full == 1
    assert [(call.name, call.outcome) for call in sim.calls(kind="mutating")] == [
        ("replace_order_by_id", "error:422")
    ]
    assert not guard.triggered and saves == []


def _journal_signature(lane: pf.AlpacaPaperLane) -> tuple[tuple[int, int, int] | None, ...]:
    """The lane journal's file stats, which the supervisor's refresh compares between ticks."""
    signature: list[tuple[int, int, int] | None] = []
    for path in (lane.duckdb_path, Path(f"{lane.duckdb_path}.wal")):
        try:
            stat = path.stat()
        except FileNotFoundError:
            signature.append(None)
            continue
        signature.append((stat.st_mtime_ns, stat.st_size, stat.st_ino))
    return tuple(signature)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_own_replace_fill_without_its_event_triggers_after_the_journal_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # Round 3's confirmed window, rebuilt warm, with the lane's pacer down to its exit reserve and
    # no fill event (the stream missed it). Prints 1 s apart: 100.05 fills the guard's own
    # successor, and on that print the guard's ratchet writes its stop to the journal. Before
    # each print, the supervisor's refresh rebuilds the guard when the journal changed since it
    # last looked (restore, adoption, a coverage pass with its own reads); otherwise the pass
    # runs every 2 s and is deferred. That rebuild reads the filled successor: the rest triggers
    # on the next print, 100.04, at the successor's price, the guard's own. Without the
    # ratchet's write nothing ends the wait until the pacer frees (N-2 as first proposed).
    clock, sim, farm, guard = _rebuilt_in_the_own_replace_window(
        tmp_path, monkeypatch, side, "confirmed", "warm_reconcile"
    )
    lane = farm.lanes[_LIVE_ACCOUNT]
    own_stop = _mirrored("100.10", side)
    assert str(guard.child.id) == guard.own_replace_id
    assert Decimal(str(guard.child.stop_price)) == own_stop
    _spend_to_the_exit_reserve(lane)
    seen = _journal_signature(lane)
    clock.print_at(sim, _mirrored("100.05", side), 1.0, guard)  # fills the guard's own successor
    assert _position_qty(sim, "NVDA") == (50 if side == "LONG" else -50)
    triggered_at = None
    descent = ("100.04", "100.03", "100.02", "100.01", "99.95", "99.85", "99.50")
    for n, raw in enumerate(descent, start=1):
        if not guard.triggered and _journal_signature(lane) != seen:  # the refresh's rebuild
            guard = _rebuilt_as_the_supervisor(sim, farm, guard, "warm_reconcile")
            seen = _journal_signature(lane)
        elif n % 2 == 0:
            assert _budgeted_pass(farm, {"NVDA": guard}) == [f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"]
        clock.print_at(sim, _mirrored(raw, side), 1.0, guard)
        if guard.triggered and triggered_at is None:
            triggered_at = raw
            assert guard.stop == own_stop
    assert triggered_at == "100.04"
    (exit_order,) = sim.calls("submit_order")
    assert Decimal(str(exit_order.payload["qty"])) == 50 and _position_qty(sim, "NVDA") == 0
    _assert_no_looser_replace(sim, side)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("mode", ["chain_print_first", "chain_event_first", "dropped_replaces"])
def test_supervisor_owner_stop_replacement_chain_fill_flattens_at_guard_breach(
    tmp_path: Path, side: str, mode: str
) -> None:
    # P1-1 regression: guard tracks owner partial stop A (50 shares) beside a 50-share scale-out
    # limit. Owner replaces A -> B -> C (still 50 shares) and C fills while ordinary reads are
    # spent (READ_DEFERRED). Supervisor trade-update callbacks must follow A -> B -> C (and even
    # recover if intermediate replaced events were dropped), keep the scale-out limit intact before
    # guard breach (Item #75), cancel it at breach (Item #85), and flatten to 0 unprotected shares.
    long = side == "LONG"
    root = tmp_path / mode
    manifest_dir = root / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, farm, _adopted, stop_a, limit = _scale_out_adopted(manifest_dir, side)
    own_stop = _journal_stop(farm.lanes[_LIVE_ACCOUNT])
    exit_side = "sell" if long else "buy"
    seen: dict[str, Any] = {
        "limit_before_breach": None,
        "triggered_at": None,
        "stop_at_trigger": None,
    }

    def deliver_trade(ctx: SimpleNamespace, raw: str) -> None:
        price = _mirrored(raw, side)
        sim.set_price("NVDA", price)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", price)
        guard = ctx.guards["NVDA"]
        if raw == "99.00":
            seen["limit_before_breach"] = sim.inspect_order(limit.id).status
        if guard.triggered and seen["triggered_at"] is None:
            seen["triggered_at"] = raw
            seen["stop_at_trigger"] = guard.stop

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(stop_a.id) and guard.stop == own_stop
        # Owner replaces A -> B -> C while guard still caches A (pacer spent).
        stop_b = sim.replace_order_by_id(
            stop_a.id, ReplaceOrderRequest(stop_price=float(_mirrored("99.92", side)))
        )
        sim.complete_replace(stop_a.id)
        stop_c = sim.replace_order_by_id(
            stop_b.id, ReplaceOrderRequest(stop_price=float(_mirrored("99.95", side)))
        )
        sim.complete_replace(stop_b.id)
        _spend_to_the_exit_reserve(ctx.farm.lanes[_LIVE_ACCOUNT])
        sim.reset_call_log()
        if mode != "dropped_replaces":
            asyncio.run(
                ctx.drive.trade_updates.handler(
                    SimpleNamespace(
                        event="replaced",
                        order=SimpleNamespace(
                            id=stop_a.id,
                            replaced_by=stop_b.id,
                            symbol="NVDA",
                            side=exit_side,
                            type="stop",
                            status="replaced",
                        ),
                    )
                )
            )
            asyncio.run(
                ctx.drive.trade_updates.handler(
                    SimpleNamespace(
                        event="replaced",
                        order=SimpleNamespace(
                            id=stop_b.id,
                            replaced_by=stop_c.id,
                            replaces=stop_a.id,
                            symbol="NVDA",
                            side=exit_side,
                            type="stop",
                            status="replaced",
                        ),
                    )
                )
            )

        def send_c_fill() -> None:
            asyncio.run(
                ctx.drive.trade_updates.handler(
                    SimpleNamespace(
                        event="fill",
                        position_qty="50" if long else "-50",
                        order=SimpleNamespace(
                            id=stop_c.id,
                            replaces=stop_b.id,
                            symbol="NVDA",
                            side=exit_side,
                            type="stop",
                            qty="50",
                            filled_qty="50",
                            status="filled",
                        ),
                    )
                )
            )

        if mode == "chain_event_first":
            sim.set_price("NVDA", _mirrored("99.85", side))
            assert sim.inspect_order(stop_c.id).status is OrderStatus.FILLED
            send_c_fill()
            for raw in ("99.85", "99.00", "98.40", "98.00", "97.50", "95.00"):
                deliver_trade(ctx, raw)
        else:
            deliver_trade(ctx, "99.85")
            assert sim.inspect_order(stop_c.id).status is OrderStatus.FILLED
            send_c_fill()
            for raw in ("99.85", "99.00", "98.40", "98.00", "97.50", "95.00"):
                deliver_trade(ctx, raw)

    run = _run_p3_supervisor(
        root,
        sim,
        session="RTH",
        ticks=2,
        script={1: drive},
        trade_updates=True,
        cadence=3600.0,
    )
    guard = run.ctx.guards["NVDA"]
    assert seen["limit_before_breach"] is OrderStatus.NEW
    assert seen["triggered_at"] == "98.40" and seen["stop_at_trigger"] == own_stop
    assert guard.trigger_cause == "STOP_BREACH"
    assert sim.inspect_order(limit.id).status is OrderStatus.CANCELED
    (exit_order,) = sim.calls("submit_order")
    assert Decimal(str(exit_order.payload["qty"])) == 50 and _position_qty(sim, "NVDA") == 0
    assert not sim.calls("replace_order_by_id")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("fault", ["stale_order_once", "http_500_once", "stale_order_persistent"])
@pytest.mark.parametrize("ordering", ["print_before_event", "event_before_print"])
def test_supervisor_fill_event_recovers_from_stale_read_or_transient_500(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, fault: str, ordering: str
) -> None:
    # P1-2 regression: a single lagging pre-fill "new" order read, a single HTTP 500 on
    # get_open_position, or even persistent pre-breach stale order reads must NEVER erase a
    # confirmed terminal fill event in either event/print ordering. Scale-out limit stays untouched
    # before guard breach (Item #75), is canceled at breach (Item #85), and remaining 50 shares
    # flatten to 0 unprotected shares.
    long = side == "LONG"
    root = tmp_path / f"{fault}_{ordering}"
    manifest_dir = root / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, farm, _adopted, owner, limit = _scale_out_adopted(manifest_dir, side)
    own_stop = _journal_stop(farm.lanes[_LIVE_ACCOUNT])
    exit_side = "sell" if long else "buy"
    seen: dict[str, Any] = {"limit_before_breach": None, "triggered_at": None}
    stale_snapshot = SimpleNamespace(
        id=owner.id,
        symbol="NVDA",
        side=SimpleNamespace(value=exit_side),
        status=SimpleNamespace(value="new"),
        stop_price=str(_mirrored("99.90", side)),
        replaced_by=None,
        filled_qty="0",
        qty="50",
        client_order_id=str(getattr(owner, "client_order_id", "") or ""),
        order_type="stop",
        time_in_force="gtc",
    )
    stale_budget = {
        "remaining": 1
        if fault == "stale_order_once"
        else (10 if fault == "stale_order_persistent" else 0)
    }
    real_get_order = sim.get_order_by_id

    def flaky_get_order(order_id: Any, filter: Any = None) -> Any:
        if str(order_id) == str(owner.id) and stale_budget["remaining"] > 0:
            stale_budget["remaining"] -= 1
            return stale_snapshot
        return real_get_order(order_id, filter)

    def deliver_trade(ctx: SimpleNamespace, raw: str) -> None:
        price = _mirrored(raw, side)
        sim.set_price("NVDA", price)
        ctx.guards["NVDA"].last_exit_check = 0.0
        if fault == "stale_order_persistent" and raw == "98.40":
            # Broker catches up during the exit ladder after pre-breach reads all lagged.
            stale_budget["remaining"] = 0
        ctx.sip.deliver("NVDA", price)
        guard = ctx.guards["NVDA"]
        if raw == "99.00":
            seen["limit_before_breach"] = sim.inspect_order(limit.id).status
        if guard.triggered and seen["triggered_at"] is None:
            seen["triggered_at"] = raw

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(owner.id) and guard.stop == own_stop
        _spend_to_the_exit_reserve(ctx.farm.lanes[_LIVE_ACCOUNT])
        sim.reset_call_log()
        monkeypatch.setattr(sim, "get_order_by_id", flaky_get_order)

        def send_fill() -> None:
            asyncio.run(
                ctx.drive.trade_updates.handler(
                    SimpleNamespace(
                        event="fill",
                        position_qty="50" if long else "-50",
                        order=SimpleNamespace(
                            id=owner.id,
                            symbol="NVDA",
                            side=exit_side,
                            type="stop",
                            qty="50",
                            filled_qty="50",
                            status="filled",
                        ),
                    )
                )
            )

        if ordering == "event_before_print":
            sim.set_price("NVDA", _mirrored("99.85", side))
            assert sim.inspect_order(owner.id).status is OrderStatus.FILLED
            send_fill()
            if fault == "http_500_once":
                sim.fail_next("get_open_position", 500)
            for raw in ("99.85", "99.00", "98.40", "98.00", "97.50", "95.00"):
                deliver_trade(ctx, raw)
        else:
            deliver_trade(ctx, "99.85")
            assert sim.inspect_order(owner.id).status is OrderStatus.FILLED
            send_fill()
            if fault == "http_500_once":
                sim.fail_next("get_open_position", 500)
            for raw in ("99.85", "99.00", "98.40", "98.00", "97.50", "95.00"):
                deliver_trade(ctx, raw)

    run = _run_p3_supervisor(
        root,
        sim,
        session="RTH",
        ticks=2,
        script={1: drive},
        trade_updates=True,
        cadence=3600.0,
    )
    guard = run.ctx.guards["NVDA"]
    assert seen["limit_before_breach"] is OrderStatus.NEW
    assert seen["triggered_at"] == "98.40"
    assert guard.trigger_cause == "STOP_BREACH" and guard.stop == own_stop
    assert sim.inspect_order(limit.id).status is OrderStatus.CANCELED
    (exit_order,) = sim.calls("submit_order")
    assert Decimal(str(exit_order.payload["qty"])) == 50 and _position_qty(sim, "NVDA") == 0
    assert not sim.calls("replace_order_by_id")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_partial_fill_stale_order_once_preserves_working_qty_and_flattens_at_breach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # P1-2 partial-fill nuance: a partial_fill (20 of 50 filled, 30 still working) hitting a
    # single stale "new" read retries, reconciles to partially_filled preserving the 30 working
    # shares before breach (Item #75), and flattens cleanly at guard breach (Item #85).
    long = side == "LONG"
    clock = _PrintClock(monkeypatch)
    sim, farm, _adopted, owner, limit = _scale_out_adopted(tmp_path, side)
    lane = farm.lanes[_LIVE_ACCOUNT]
    own_stop = _journal_stop(lane)
    guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    _spend_to_the_exit_reserve(lane)
    sim.reset_call_log()
    sim.auto_fill = False
    clock.advance(sim, 1.0)
    sim.set_price("NVDA", _mirrored("99.85", side))
    sim.fill_partial(owner.id, 20)
    guard._record_child_fill_event(
        child_id=str(owner.id),
        terminal=False,
        confirmed_chain=True,
        post_qty=Decimal("80"),
        post_remaining=Decimal("30"),
    )
    stale = {"once": True}
    real_get_order = sim.get_order_by_id

    def flaky_get_order(order_id: Any) -> Any:
        if str(order_id) == str(owner.id) and stale["once"]:
            stale["once"] = False
            return SimpleNamespace(
                id=owner.id,
                symbol="NVDA",
                side=SimpleNamespace(value="sell" if long else "buy"),
                status=SimpleNamespace(value="new"),
                stop_price=str(_mirrored("99.90", side)),
                replaced_by=None,
                filled_qty="0",
                qty="50",
                order_type="stop",
                time_in_force="gtc",
            )
        return real_get_order(order_id)

    monkeypatch.setattr(sim, "get_order_by_id", flaky_get_order)
    clock.print_at(sim, _mirrored("99.50", side), 1.0, guard)
    assert guard.child.status.value == "new" and guard.child_fill_event_id == str(owner.id)
    clock.print_at(sim, _mirrored("99.00", side), 1.0, guard)
    assert guard.child.status.value == "partially_filled"
    assert Decimal(str(guard.child.qty)) - Decimal(str(guard.child.filled_qty)) == 30
    assert sim.inspect_order(limit.id).status is OrderStatus.NEW and not guard.triggered
    # At guard breach (98.40), exit ladder cancels the still-working 30-share stop, then the
    # 50-share scale-out limit (Item #85), then sells all 80 remaining shares to 0.
    clock.print_at(sim, _mirrored("98.40", side), 1.0, guard)
    assert guard.triggered and guard.stop == own_stop
    assert sim.inspect_order(owner.id).status is OrderStatus.CANCELED
    sim.auto_fill = True
    for raw in ("98.00", "97.50", "97.00"):
        clock.print_at(sim, _mirrored(raw, side), 1.0, guard)
    assert sim.inspect_order(limit.id).status is OrderStatus.CANCELED
    assert _position_qty(sim, "NVDA") == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("with_position_qty", [True, False])
def test_supervisor_owner_addition_before_full_cover_stop_fill_flattens_residual(
    tmp_path: Path, side: str, with_position_qty: bool
) -> None:
    # P1-3 (RC-3): guard records 100 shares with a 100-share owner stop. Owner adds +50 shares
    # and rests a 50-share scale-out limit, then the 100-share stop fills. Both fills are delivered
    # in order with ordinary reads spent. The guard must NOT suppress its protective read using the
    # stale 100-share count; it must reconcile, cancel the limit, and flatten the 50 shares to 0.
    long = side == "LONG"
    root = tmp_path / f"posqty_{with_position_qty}"
    manifest_dir = root / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    owner_stop = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=100))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", _mirrored("100.05", side))
    entry_side = "buy" if long else "sell"
    exit_side = "sell" if long else "buy"
    limit_holder: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(owner_stop.id)
        assert Decimal(guard.parent.filled_qty) == 100
        _spend_to_the_exit_reserve(ctx.farm.lanes[_LIVE_ACCOUNT])
        sim.reset_call_log()
        # Owner adds +50 shares externally and reserves them with a 50-share scale-out limit.
        sim.open_position("NVDA", 50 if long else -50, "100")
        limit_holder["limit"] = sim.submit_order(_owner_limit(side, 50))
        assert _position_qty(sim, "NVDA") == (150 if long else -150)
        add_update = SimpleNamespace(
            event="fill",
            position_qty=("150" if long else "-150") if with_position_qty else None,
            order=SimpleNamespace(
                id="owner-add-50",
                symbol="NVDA",
                side=entry_side,
                type="market",
                qty="50",
                filled_qty="50",
                status="filled",
            ),
        )
        asyncio.run(ctx.drive.trade_updates.handler(add_update))
        # Gap fills the 100-share owner stop; 50 shares remain reserved by the scale-out limit.
        sim.set_price("NVDA", _mirrored("99.85", side))
        assert sim.inspect_order(owner_stop.id).status is OrderStatus.FILLED
        assert _position_qty(sim, "NVDA") == (50 if long else -50)
        stop_update = SimpleNamespace(
            event="fill",
            position_qty=("50" if long else "-50") if with_position_qty else None,
            order=SimpleNamespace(
                id=owner_stop.id,
                symbol="NVDA",
                side=exit_side,
                type="stop",
                qty="100",
                filled_qty="100",
                status="filled",
            ),
        )
        asyncio.run(ctx.drive.trade_updates.handler(stop_update))
        for raw in ("99.85", "99.00", "98.40", "98.00", "97.00", "96.00"):
            price = _mirrored(raw, side)
            sim.set_price("NVDA", price)
            ctx.guards["NVDA"].last_exit_check = 0.0
            ctx.sip.deliver("NVDA", price)

    run = _run_p3_supervisor(
        root,
        sim,
        session="RTH",
        ticks=2,
        script={1: drive},
        trade_updates=True,
        cadence=3600.0,
    )
    guard = run.ctx.guards["NVDA"]
    assert guard.triggered and guard.trigger_cause == "STOP_BREACH"
    assert sim.inspect_order(limit_holder["limit"].id).status is OrderStatus.CANCELED
    assert _position_qty(sim, "NVDA") == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_supervisor_genuine_flat_full_cover_stop_fill_spends_zero_extra_reads(
    tmp_path: Path, side: str
) -> None:
    # Companion invariant for P1-3: a genuine full stop-out (100 shares, 100-share owner stop,
    # position_qty=0) spends zero extra reads and zero exit slots.
    long = side == "LONG"
    root = tmp_path / "flat"
    manifest_dir = root / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    owner_stop = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=100))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", _mirrored("100.05", side))
    exit_side = "sell" if long else "buy"
    seen: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        lane = ctx.farm.lanes[_LIVE_ACCOUNT]
        full = _spend_to_the_exit_reserve(lane)
        sim.reset_call_log()
        sim.set_price("NVDA", _mirrored("99.85", side))
        assert sim.inspect_order(owner_stop.id).status is OrderStatus.FILLED
        assert _position_qty(sim, "NVDA") == 0
        asyncio.run(
            ctx.drive.trade_updates.handler(
                SimpleNamespace(
                    event="fill",
                    position_qty="0",
                    order=SimpleNamespace(
                        id=owner_stop.id,
                        symbol="NVDA",
                        side=exit_side,
                        type="stop",
                        qty="100",
                        filled_qty="100",
                        status="filled",
                    ),
                )
            )
        )
        for raw in ("99.85", "99.00", "98.40", "96.00"):
            price = _mirrored(raw, side)
            sim.set_price("NVDA", price)
            ctx.sip.deliver("NVDA", price)
        seen["reads"] = [c.name for c in sim.calls(kind="read")]
        seen["slots"] = len(lane.rate_budget._timestamps) - full
        seen["mutating"] = [c.name for c in sim.calls(kind="mutating")]
        seen["triggered"] = ctx.guards["NVDA"].triggered

    _run_p3_supervisor(
        root,
        sim,
        session="RTH",
        ticks=2,
        script={1: drive},
        trade_updates=True,
        cadence=3600.0,
    )
    assert seen == {"reads": [], "slots": 0, "mutating": [], "triggered": False}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_partial_cover_unmarketable_stop_limit_does_not_defer_guard_breach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # P1-4 (C2): a non-marketable 50-share GTC stop-limit beside a 50-share scale-out limit
    # (100 shares total) must NOT defer synthetic protection at guard breach. Before breach
    # (99.70), both orders stay untouched (Item #75). Through breach (98.40 -> 96.00), the guard
    # triggers, cancels the unmarketable stop-limit and scale-out limit (Item #85), and flattens
    # to 0 unprotected shares. Full-cover 100-share stop-limit deferral remains preserved.
    long = side == "LONG"
    clock = _PrintClock(monkeypatch)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    stop_lim = sim.submit_order(
        StopLimitOrderRequest(
            symbol="NVDA",
            qty=50,
            side=OrderSide.SELL if long else OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            stop_price=float(_mirrored("99.90", side)),
            limit_price=float(_mirrored("99.80", side)),
        )
    )
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, lane = _live_farm(tmp_path / "partial", sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    own_stop = _journal_stop(lane)
    sim.set_price("NVDA", _mirrored("100.05", side))
    guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    assert str(guard.child.id) == str(stop_lim.id) and guard.stop == own_stop
    sim.reset_call_log()
    # Between owner trigger (99.90) and guard stop (98.50): Item #75 preserves both orders.
    clock.print_at(sim, _mirrored("99.70", side), 1.0, guard)
    assert not guard.triggered
    assert sim.inspect_order(stop_lim.id).status in (OrderStatus.NEW, OrderStatus.ACCEPTED)
    assert sim.inspect_order(limit.id).status is OrderStatus.NEW
    assert not sim.calls(kind="mutating")
    # Gap through guard stop (98.40 -> 96.00): partial stop-limit must NOT defer protection.
    for raw in ("98.40", "98.00", "97.00", "96.00"):
        clock.print_at(sim, _mirrored(raw, side), 1.0, guard)
        _cover(farm, {"NVDA": guard}, "RTH")
    assert guard.triggered and guard.trigger_cause == "STOP_BREACH" and guard.stop == own_stop
    assert sim.inspect_order(stop_lim.id).status is OrderStatus.CANCELED
    assert sim.inspect_order(limit.id).status is OrderStatus.CANCELED
    assert _position_qty(sim, "NVDA") == 0

    # Full-cover 100-share stop-limit still defers to the broker on breach.
    sim_full = _live_sim(session="RTH")
    sim_full.set_price("NVDA", "100")
    sim_full.open_position("NVDA", 100 if long else -100, "100")
    full_sl = sim_full.submit_order(
        StopLimitOrderRequest(
            symbol="NVDA",
            qty=100,
            side=OrderSide.SELL if long else OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            stop_price=float(_mirrored("99.90", side)),
            limit_price=float(_mirrored("99.80", side)),
        )
    )
    farm_full, _lane_full = _live_farm(tmp_path / "full", sim_full)
    execution.adopt_unmanaged_broker_positions(farm_full, {}, session="RTH")
    sim_full.set_price("NVDA", _mirrored("100.05", side))
    guard_full = execution.restore_guards(farm_full, _broker_positions(sim_full))["NVDA"]
    assert str(guard_full.child.id) == str(full_sl.id)
    sim_full.reset_call_log()
    clock.print_at(sim_full, _mirrored("98.40", side), 1.0, guard_full)
    assert not guard_full.triggered
    assert not sim_full.calls(kind="mutating")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("bad_stop_price", ["NaN", "Infinity", "-Infinity", "0", "-1", "not-a-num"])
def test_malformed_broker_stop_price_is_rejected_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, bad_stop_price: str
) -> None:
    # NB-1: malformed, non-finite, or non-positive broker stop prices must never raise Decimal
    # InvalidOperation, must never be adopted as guard.stop, must be ignored by discovery/relink,
    # and must fail closed (never deferring synthetic protection at guard breach).
    long = side == "LONG"
    clock = _PrintClock(monkeypatch)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if long else -100, "100")
    owner = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=100))
    farm, lane = _live_farm(tmp_path, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    own_stop = _journal_stop(lane)
    sim.set_price("NVDA", _mirrored("100.05", side))
    guard = execution.restore_guards(farm, _broker_positions(sim))["NVDA"]
    guard.stop = own_stop
    exit_side = "sell" if long else "buy"
    malformed_order = SimpleNamespace(
        id=owner.id,
        symbol="NVDA",
        side=SimpleNamespace(value=exit_side),
        status=SimpleNamespace(value="new"),
        stop_price=bad_stop_price,
        replaced_by=None,
        filled_qty="0",
        qty="100",
        client_order_id="",
        order_type="stop",
        time_in_force="gtc",
    )
    # 1) Discovery rejects malformed stop price.
    assert (
        execution._find_open_broker_stop(sim, "NVDA", exit_side, open_orders=[malformed_order])
        is None
    )
    # 2) _retain_linked_stop ignores malformed stop price.
    guard.child = malformed_order
    execution._retain_linked_stop(guard)
    assert guard.stop == own_stop
    # 3) fetch() by ID never raises InvalidOperation and never adopts malformed stop price.
    monkeypatch.setattr(sim, "get_order_by_id", lambda _oid: malformed_order)
    guard.fetch()
    assert guard.stop == own_stop
    assert guard.child.stop_price is None
    # 4) on_price fails closed: malformed child never defers synthetic protection at breach.
    clock.print_at(sim, _mirrored("98.40", side), 1.0, guard)
    assert guard.triggered and guard.trigger_cause == "STOP_BREACH" and guard.stop == own_stop


def _emit_r7_trade_update(
    ctx: SimpleNamespace,
    event: str,
    order: Any,
    *,
    position_qty: int | None = None,
    execution_id: str | None = None,
    timestamp: Any = None,
) -> None:
    payload = SimpleNamespace(
        event=event,
        order=order,
        position_qty=position_qty,
        execution_id=execution_id,
        timestamp=timestamp,
    )
    asyncio.run(ctx.drive.trade_updates.handler(payload))


def _r7_unprotected_count(ctx: SimpleNamespace, sim: FaultInjectingAlpacaSim) -> int:
    guard = ctx.guards["NVDA"]
    lane = guard.lane
    pos = sim.inspect_position("NVDA")
    orders = sim.inspect_orders("open", "NVDA")
    audit = execution.build_lossless_coverage_record(
        ctx.farm,
        ctx.guards,
        {lane.account: {"NVDA": pos} if pos is not None else {}},
        session="RTH",
        now_utc=datetime.now(UTC),
        last_feed_trade={},
        open_orders={lane.account: orders},
    )
    return int(audit["unprotected_shares_count"])


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize(
    "variant", ["dropped_stale_a", "late_edge_stale_a", "late_edge_timer_deferred"]
)
def test_supervisor_r7_p1_1_stale_ancestor_keeps_successor_fill_and_rematches_late_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    variant: str,
) -> None:
    # R7 P1-1: when A -> B -> C completes with A -> B dropped or delayed, C's terminal fill
    # arrives with B as predecessor, and get_order_by_id(A) returns stale pre-replacement "new"
    # once, the supervisor must keep the pending fill across bounded inconclusive reads AND
    # re-match it when late replacement-only edges arrive (including under READ_DEFERRED).
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, _farm, _adopted, order_a, limit = _scale_out_adopted(manifest_dir, side)
    out: dict[str, Any] = {}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    if variant == "late_edge_timer_deferred":
        state: dict[str, Any] = {}

        def start(ctx: SimpleNamespace) -> None:
            guard = ctx.guards["NVDA"]
            assert str(guard.child.id) == str(order_a.id)
            _spend_to_the_exit_reserve(guard.lane)
            stale_a = sim.inspect_order(order_a.id)
            order_b = sim.replace_order_by_id(
                order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
            )
            sim.complete_replace(order_a.id)
            order_c = sim.replace_order_by_id(
                order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
            )
            sim.complete_replace(order_b.id)
            state["edges"] = [sim.inspect_order(order_b.id), sim.inspect_order(order_a.id)]
            real_get = sim.get_order_by_id
            lag = [True]

            def lag_once(oid: Any, *args: Any, **kwargs: Any) -> Any:
                if str(oid) == str(order_a.id) and lag:
                    lag.pop()
                    return stale_a
                return real_get(oid, *args, **kwargs)

            monkeypatch.setattr(sim, "get_order_by_id", lag_once)
            sim.reset_call_log()
            sim.set_price("NVDA", px("99.85"))
            if ordering == "print_first":
                tick(ctx, "99.85")
            _emit_r7_trade_update(
                ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign
            )
            tick(ctx, "99.85")

        def later(ctx: SimpleNamespace) -> None:
            for edge in state.pop("edges"):
                _emit_r7_trade_update(ctx, "replaced", edge)
            tick(ctx, "99.00")
            out["pre_limit"] = sim.inspect_order(limit.id).status.value
            out["tags"] = _budgeted_pass(ctx.farm, ctx.guards)

        def finish(ctx: SimpleNamespace) -> None:
            tick(ctx, "94.00")
            out["triggered"] = ctx.guards["NVDA"].triggered
            out["limit_end"] = sim.inspect_order(limit.id).status.value
            out["pos_end"] = _position_qty(sim, "NVDA")
            out["unprotected"] = _r7_unprotected_count(ctx, sim)

        _run_p3_supervisor(
            tmp_path,
            sim,
            session="RTH",
            ticks=7,
            cadence=0,
            trade_updates=True,
            script={
                1: start,
                2: later,
                3: lambda c: tick(c, "98.40"),
                4: lambda c: tick(c, "98.00"),
                5: lambda c: tick(c, "97.50"),
                6: lambda c: tick(c, "96.00"),
                7: finish,
            },
        )
        assert out["tags"] == [f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"]
        assert out["pre_limit"] == "new"
        assert out["triggered"] is True
        assert out["limit_end"] == "canceled"
        assert out["pos_end"] == 0 and out["unprotected"] == 0
        return

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(order_a.id)
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        a_edge = sim.inspect_order(order_a.id)
        b_edge = sim.inspect_order(order_b.id)
        real_get = sim.get_order_by_id
        lag = [True]

        def lag_once(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and lag:
                lag.pop()
                return stale_a
            return real_get(oid, *args, **kwargs)

        monkeypatch.setattr(sim, "get_order_by_id", lag_once)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick(ctx, "99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick(ctx, "99.85")
        if variant == "late_edge_stale_a":
            _emit_r7_trade_update(ctx, "replaced", b_edge)
            _emit_r7_trade_update(ctx, "replaced", a_edge)
        tick(ctx, "99.00")
        out["pre_limit"] = sim.inspect_order(limit.id).status.value
        for raw in ("98.40", "98.00", "97.50", "97.00", "96.00", "94.00"):
            tick(ctx, raw)
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["unprotected"] = _r7_unprotected_count(ctx, sim)

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["pre_limit"] == "new"
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["unprotected"] == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("replay_order", ["confirmed_then_old_flat", "old_flat_then_confirmed"])
def test_supervisor_r7_p1_2_unrelated_flat_fill_cannot_overwrite_confirmed_fill(
    tmp_path: Path,
    side: str,
    ordering: str,
    replay_order: str,
) -> None:
    # R7 P1-2: an unrelated historical owner stop's terminal fill (position_qty=0) queued in the
    # same drain as the real tracked 50-share stop fill (position_qty=±50) must never overwrite
    # the confirmed fill's position_qty or trigger the flat shortcut.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", sign, "100")
    old_stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(old_stop.id)
    assert _position_qty(sim, "NVDA") == 0
    old_snapshot = sim.inspect_order(old_stop.id)

    sim.open_position("NVDA", 100 * sign, "100")
    real_stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(real_stop.id)
        _spend_to_the_exit_reserve(guard.lane)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        real_snapshot = sim.inspect_order(real_stop.id)
        if replay_order == "confirmed_then_old_flat":
            _emit_r7_trade_update(
                ctx,
                "fill",
                real_snapshot,
                position_qty=50 * sign,
                execution_id=str(real_snapshot.id),
                timestamp=real_snapshot.filled_at or real_snapshot.updated_at,
            )
            _emit_r7_trade_update(
                ctx,
                "fill",
                old_snapshot,
                position_qty=0,
                execution_id=str(old_snapshot.id),
                timestamp=old_snapshot.filled_at or old_snapshot.updated_at,
            )
        else:
            _emit_r7_trade_update(
                ctx,
                "fill",
                old_snapshot,
                position_qty=0,
                execution_id=str(old_snapshot.id),
                timestamp=old_snapshot.filled_at or old_snapshot.updated_at,
            )
            _emit_r7_trade_update(
                ctx,
                "fill",
                real_snapshot,
                position_qty=50 * sign,
                execution_id=str(real_snapshot.id),
                timestamp=real_snapshot.filled_at or real_snapshot.updated_at,
            )
        tick("99.85")
        tick("99.00")
        out["pre_limit"] = sim.inspect_order(limit.id).status.value
        tick("98.40")
        out["breach_triggered"] = guard.triggered
        for raw in ("98.00", "97.50", "97.00", "96.00", "94.00"):
            tick(raw)
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["unprotected"] = _r7_unprotected_count(ctx, sim)
        out["key_b"] = guard.lane.live_execution_enabled

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["key_b"] is False
    assert out["pre_limit"] == "new"
    assert out["breach_triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["unprotected"] == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("replay_kind", ["identical_replay", "distinct_ids"])
def test_supervisor_r7_p1_3_historical_stop_replays_cannot_drain_exit_reserve(
    tmp_path: Path,
    side: str,
    ordering: str,
    replay_kind: str,
) -> None:
    # R7 P1-3: replaying an identical historical 1-share stop fill once per clear-side print
    # (or flooding distinct unrelated historical stop IDs) must be deduplicated/capped so the
    # exit reserve remains intact for a subsequent genuine 50-share stop fill and breach exit.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    historical = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(historical.id)
    old_snapshot = sim.inspect_order(historical.id)
    assert _position_qty(sim, "NVDA") == sign
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    real_stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        lane = guard.lane
        assert str(guard.child.id) == str(real_stop.id)
        initial_used = _spend_to_the_exit_reserve(lane)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        if replay_kind == "identical_replay":
            for _ in range(lane.rate_budget.exit_reserve_rpm):
                _emit_r7_trade_update(ctx, "fill", old_snapshot, position_qty=sign)
                tick("100.00")
        else:
            for idx in range(20):
                fake_old = old_snapshot.model_copy(update={"id": uuid4()})
                _emit_r7_trade_update(
                    ctx, "fill", fake_old, position_qty=sign, execution_id=f"hist-{idx}"
                )
                tick("100.00")
        out["replay_slots"] = len(lane.rate_budget._timestamps) - initial_used
        out["replay_mutations"] = len(sim.calls(kind="mutating"))
        out["replay_limit"] = sim.inspect_order(limit.id).status.value

        # Now the genuine 50-share owner stop fills and price breaches the guard stop.
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(real_stop.id), position_qty=50 * sign)
        tick("99.85")
        tick("99.00")
        out["pre_limit"] = sim.inspect_order(limit.id).status.value
        for raw in ("98.40", "98.00", "97.50", "97.00", "96.00", "94.00"):
            tick(raw)
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["unprotected"] = _r7_unprotected_count(ctx, sim)

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    if replay_kind == "identical_replay":
        assert out["replay_slots"] <= execution._FALLBACK_FILL_UNCONFIRMED_MAX_RETRIES
    else:
        assert out["replay_slots"] <= execution._FALLBACK_FILL_MAX_UNRESOLVED_READS_PER_GUARD
    assert out["replay_mutations"] == 0
    assert out["replay_limit"] == "new" and out["pre_limit"] == "new"
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["unprotected"] == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize(
    "coverage", ["partial_50_of_100", "partial_50_pre_then_breach", "full_100_of_100"]
)
def test_supervisor_r7_p1_4_confirmed_partial_fill_stale_read_does_not_defer_breach(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    coverage: str,
) -> None:
    # R7 P1-4: a confirmed partial_fill leaving uncovered shares (20 of 50 filled -> 30 working
    # on 80 held) with a stale "new" read on the first breach print must trigger immediately on
    # that first breached print, while preserving the 30 working shares and scale-out limit
    # before breach; a full-cover partial (20 of 100 -> 80 working on 80 held) defers to broker.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 * sign, "100")
    full = coverage == "full_100_of_100"
    pre_first = coverage == "partial_50_pre_then_breach"
    stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=100 if full else 50))
    limit = None if full else sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(stop.id)
        _spend_to_the_exit_reserve(guard.lane)
        stale_stop = sim.inspect_order(stop.id)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        sim.auto_fill = False
        first_px = "99.85" if pre_first else "98.40"
        sim.set_price("NVDA", px(first_px))
        sim.fill_partial(stop.id, 20)
        if ordering == "print_first":
            tick(first_px)
        partial_snap = sim.inspect_order(stop.id)
        _emit_r7_trade_update(
            ctx,
            "partial_fill",
            partial_snap,
            position_qty=80 * sign,
            execution_id=f"partial-{stop.id}",
            timestamp=partial_snap.updated_at,
        )
        real_get = sim.get_order_by_id
        lag = [True]

        def lag_once(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(stop.id) and lag:
                lag.pop()
                return stale_stop
            return real_get(oid, *args, **kwargs)

        monkeypatch.setattr(sim, "get_order_by_id", lag_once)
        if pre_first:
            tick("99.85")
            tick("99.00")
            stop_now = sim.inspect_order(stop.id)
            assert limit is not None
            out["pre_working"] = Decimal(str(stop_now.qty)) - Decimal(str(stop_now.filled_qty))
            out["pre_limit"] = sim.inspect_order(limit.id).status.value
            out["pre_triggered"] = guard.triggered
        tick("98.40")
        out["breach_triggered"] = guard.triggered
        out["breach_mutations"] = len(sim.calls(kind="mutating"))
        tick("98.00")
        sim.auto_fill = True
        for raw in ("97.50", "97.00", "96.00", "95.00", "94.00"):
            tick(raw)
        out["end_triggered"] = guard.triggered
        out["end_mutations"] = len(sim.calls(kind="mutating"))
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["limit_end"] = None if limit is None else sim.inspect_order(limit.id).status.value
        out["unprotected"] = _r7_unprotected_count(ctx, sim)
        out["key_b"] = guard.lane.live_execution_enabled

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["key_b"] is False
    if full:
        assert out["breach_triggered"] is False
        assert out["breach_mutations"] == 0
        assert out["end_triggered"] is False
        assert out["end_mutations"] == 0
        assert out["pos_end"] == 0 and out["unprotected"] == 0
    else:
        if pre_first:
            assert out["pre_working"] == 30
            assert out["pre_limit"] == "new"
            assert out["pre_triggered"] is False
        assert out["breach_triggered"] is True
        assert out["limit_end"] == "canceled"
        assert out["pos_end"] == 0 and out["unprotected"] == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("chain_len", [3, 6])
def test_supervisor_r8_p1_1_exhausted_stale_ancestor_retains_evidence_and_flattens_at_breach(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    chain_len: int,
) -> None:
    # R8 P1-1: after A -> ... -> terminal completes with A -> B withheld and 4 stale reads of
    # ancestor A ("new", qty=50) while position truth already shows ±50, the guard must NOT
    # discard its unresolved fill evidence, must NOT adopt A's price (99.90/100.10) as full cover
    # on clear-side prints, and MUST reconcile position/orders at breach to cancel the limit and
    # flatten ±50.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, farm, _adopted, order_a, limit = _scale_out_adopted(manifest_dir, side)
    own_stop = _journal_stop(farm.lanes[_LIVE_ACCOUNT])
    out: dict[str, Any] = {}
    state: dict[str, Any] = {"stale_left": 4}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def start(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(order_a.id)
        assert guard.stop == own_stop
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)
        cur = order_a
        for step in range(1, chain_len):
            nxt_px = Decimal("99.90") + Decimal("0.01") * step
            nxt = sim.replace_order_by_id(
                cur.id, ReplaceOrderRequest(stop_price=float(px(str(nxt_px))))
            )
            sim.complete_replace(cur.id)
            cur = nxt
        terminal_order = cur
        real_get = sim.get_order_by_id

        def lag_four(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and state["stale_left"] > 0:
                state["stale_left"] -= 1
                return stale_a
            return real_get(oid, *args, **kwargs)

        monkeypatch.setattr(sim, "get_order_by_id", lag_four)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick(ctx, "99.85")
        _emit_r7_trade_update(
            ctx, "fill", sim.inspect_order(terminal_order.id), position_qty=50 * sign
        )
        # Exhaust all 4 stale ancestor reads on clear-side prints.
        for _ in range(4):
            tick(ctx, "99.85")
        assert state["stale_left"] == 0
        # Clear-side print at 100 must NOT pull guard.stop to 99.90/100.10 or trigger at 99.88.
        tick(ctx, "100.00")
        out["stop_after_clear"] = guard.stop
        out["triggered_after_clear"] = guard.triggered

    def deferred_clear(ctx: SimpleNamespace) -> None:
        tick(ctx, "99.88")
        out["deferred_tags"] = _budgeted_pass(ctx.farm, ctx.guards)
        out["stop_during_deferred"] = ctx.guards["NVDA"].stop
        out["triggered_during_deferred"] = ctx.guards["NVDA"].triggered
        out["limit_during_deferred"] = sim.inspect_order(limit.id).status.value

    def breach_finish(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        tick(ctx, "94.00")
        out["breach_1_triggered"] = guard.triggered
        for _ in range(6):
            tick(ctx, "94.00")
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=7,
        cadence=0,
        trade_updates=True,
        script={
            1: start,
            2: deferred_clear,
            3: deferred_clear,
            4: deferred_clear,
            5: deferred_clear,
            6: deferred_clear,
            7: breach_finish,
        },
    )
    assert out["deferred_tags"] == [f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"]
    assert out["stop_after_clear"] == own_stop
    assert out["stop_during_deferred"] == own_stop
    assert out["triggered_after_clear"] is False
    assert out["triggered_during_deferred"] is False
    assert out["limit_during_deferred"] == "new"
    assert out["breach_1_triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("on_last_read", [False, True])
def test_supervisor_r8_p1_2_rest_traversal_to_reported_successor_promotes_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    on_last_read: bool,
) -> None:
    # R8 P1-2: when stream lacks A -> B and REST traversal reaches reported successor C
    # (even on the last permitted read), while C returns stale "new" twice, REST identity
    # promotion must mark child_fill_event_confirmed_chain=True so breach print 1 starts the
    # protective exit and cancels the scale-out limit immediately.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, _farm, _adopted, order_a, limit = _scale_out_adopted(manifest_dir, side)
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(order_a.id)
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        stale_c = sim.inspect_order(order_c.id)
        assert stale_c.status is OrderStatus.NEW
        real_get = sim.get_order_by_id
        stale_a_reads = [3 if on_last_read else 0]
        stale_c_reads = [2]

        def flaky_get(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and stale_a_reads[0] > 0:
                stale_a_reads[0] -= 1
                return stale_a
            if str(oid) == str(order_c.id) and stale_c_reads[0] > 0:
                stale_c_reads[0] -= 1
                return stale_c
            return real_get(oid, *args, **kwargs)

        monkeypatch.setattr(sim, "get_order_by_id", flaky_get)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        clear_ticks = 4 if on_last_read else 1
        for _ in range(clear_ticks):
            tick("99.85")
        out["confirmed_after_rest"] = guard.child_fill_event_confirmed_chain
        out["child_id_after_rest"] = str(getattr(guard.child, "id", "") or "")
        out["pre_limit"] = sim.inspect_order(limit.id).status.value
        tick("94.00")
        out["breach_1_triggered"] = guard.triggered
        for _ in range(6):
            tick("94.00")
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]
        out["c_id"] = str(order_c.id)

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["confirmed_after_rest"] is True
    assert out["child_id_after_rest"] == out["c_id"]
    assert out["pre_limit"] == "new"
    assert out["breach_1_triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r8_p1_3_enriched_same_execution_uuid_populates_missing_position_qty(
    tmp_path: Path,
    side: str,
    ordering: str,
) -> None:
    # R8 P1-3: start with a 100-share stop, add +50 shares externally without a stream notice,
    # fill the 100-share stop, deliver its terminal update WITHOUT position_qty first, then
    # deliver the same order + identical execution UUID WITH position_qty=±50 in the next drain.
    # The enriched replay must populate the missing position_qty and flatten ±50 cleanly.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 * sign, "100")
    stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=100))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(stop.id)
        _spend_to_the_exit_reserve(guard.lane)
        # External +50 share add and 50-share scale-out limit WITHOUT stream fill notice.
        sim.open_position("NVDA", 50 * sign, "100")
        limit = sim.submit_order(_owner_limit(side, 50))
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        filled_snap = sim.inspect_order(stop.id)
        assert filled_snap.status is OrderStatus.FILLED
        exec_uuid = str(uuid4())
        # Drain 1: missing optional position_qty.
        _emit_r7_trade_update(ctx, "fill", filled_snap, position_qty=None, execution_id=exec_uuid)
        tick("99.85")
        # Drain 2: identical execution UUID enriched with position_qty=±50.
        _emit_r7_trade_update(
            ctx, "fill", filled_snap, position_qty=50 * sign, execution_id=exec_uuid
        )
        tick("99.85")
        for _ in range(7):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r8_p1_4_breach_probe_recovers_unlinked_fill_after_six_historical_checks(
    tmp_path: Path,
    side: str,
    ordering: str,
) -> None:
    # R8 P1-4: after 8 distinct historical 1-share stop fills exhaust the 6-read clear-side
    # speculative cap, a genuine A -> B -> C fill with dropped A -> B stream notice must still
    # spend 0 clear-side slots while performing a bounded breach-time check of current position
    # and open orders to cancel the scale-out limit and flatten ±50.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        lane = guard.lane
        assert str(guard.child.id) == str(order_a.id)
        initial_used = _spend_to_the_exit_reserve(lane)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r8-hist-{idx}"
            )
            tick("100.00")
        out["slots_after_hist"] = len(lane.rate_budget._timestamps) - initial_used

        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick("99.85")
        out["slots_after_unlinked_clear"] = len(lane.rate_budget._timestamps) - initial_used
        out["pre_limit"] = sim.inspect_order(limit.id).status.value
        for _ in range(7):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["slots_after_hist"] <= execution._FALLBACK_FILL_MAX_UNRESOLVED_READS_PER_GUARD
    assert out["slots_after_unlinked_clear"] == out["slots_after_hist"]
    assert out["pre_limit"] == "new"
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("live_rpm", [200, 1000])
@pytest.mark.parametrize("free_exit_slots", [4, 6, 8, 10])
def test_supervisor_r8_p1_5_unconfirmed_historical_reads_preserve_last_exit_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    live_rpm: int,
    free_exit_slots: int,
) -> None:
    # R8 P1-5 / Sentinel P1-2R: with only 4/6/8/10 exit-reserve slots left at either 200 or 1000
    # RPM, replaying 8 distinct historical 1-share stop fills must preserve the scaled headroom
    # floor (>= 4 final slots at 200 RPM, 10/6 at 1000 RPM) so a subsequent tracked stop fill and
    # breach still cancels the scale-out limit and flattens ±50 with 0 unflattened shares.
    monkeypatch.setenv("TIER0_ALPACA_LIVE_RPM", str(live_rpm))
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    real_stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        lane = guard.lane
        assert str(guard.child.id) == str(real_stop.id)
        _spend_to_the_exit_reserve(lane)
        spend_count = lane.rate_budget.exit_reserve_rpm - free_exit_slots
        assert spend_count >= 0
        for _ in range(spend_count):
            assert lane.rate_budget.try_consume(time.time(), is_exit=True)
        out["fallback_floor"] = execution._scaled_exit_headroom_slots(
            lane.rate_budget, execution._SPECULATIVE_FALLBACK_MIN_EXIT_HEADROOM_SLOTS
        )
        used_before_hist = len(lane.rate_budget._timestamps)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r8-p15-{idx}"
            )
            tick("100.00")
        out["hist_slots"] = len(lane.rate_budget._timestamps) - used_before_hist

        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(real_stop.id), position_qty=50 * sign)
        tick("99.85")
        for _ in range(7):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    max_allowed_hist = min(
        execution._FALLBACK_FILL_MAX_UNRESOLVED_READS_PER_GUARD,
        max(0, free_exit_slots - out["fallback_floor"]),
    )
    assert out["fallback_floor"] >= 4
    assert out["hist_slots"] <= max_allowed_hist
    assert free_exit_slots - out["hist_slots"] >= 4
    if free_exit_slots <= out["fallback_floor"]:
        assert out["hist_slots"] == 0
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r8_p1_6_confirmed_partial_fill_latches_breach_before_http_500_refresh(
    tmp_path: Path,
    side: str,
    ordering: str,
) -> None:
    # R8 P1-6: fill 20 of 50 (confirmed ±80 position, 30 working), fail get_open_position with
    # one HTTP 500 on the sole breached print (94/106), then deliver 6 recovery prints at 100.
    # The guard must latch triggered=True from confirmed evidence BEFORE the fallible refresh so
    # recovery prints at 100 cancel the working stop and scale-out limit and flatten all ±80.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, _farm, _adopted, stop, limit = _scale_out_adopted(manifest_dir, side)
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(stop.id)
        _spend_to_the_exit_reserve(guard.lane)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        sim.auto_fill = False
        sim.set_price("NVDA", px("94.00"))
        sim.fill_partial(stop.id, 20)
        if ordering == "print_first":
            # R9 P1-7: deliver the SOLE breached print (94/106) BEFORE the partial_fill update,
            # followed strictly by clear-side recovery prints at 100 (first position read = 500).
            tick("94.00")
            _emit_r7_trade_update(
                ctx, "partial_fill", sim.inspect_order(stop.id), position_qty=80 * sign
            )
            sim.fail_next("get_open_position", 500, times=1)
            sim.auto_fill = True
            tick("100.00")
            out["triggered_after_500"] = guard.triggered
            for _ in range(6):
                tick("100.00")
        else:
            _emit_r7_trade_update(
                ctx, "partial_fill", sim.inspect_order(stop.id), position_qty=80 * sign
            )
            sim.fail_next("get_open_position", 500, times=1)
            tick("94.00")
            out["triggered_after_500"] = guard.triggered
            # Recovery prints rebound to 100 (clear of 98.50/101.50).
            sim.auto_fill = True
            for _ in range(6):
                tick("100.00")
        out["stop_end"] = sim.inspect_order(stop.id).status.value
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["triggered_after_500"] is True
    assert out["stop_end"] == "canceled"
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("80")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("rebuild", ["warm", "cold"])
def test_supervisor_r8_p1_7_pooled_managed_restore_keeps_journal_stop_over_partial_owner_stop(
    tmp_path: Path,
    side: Literal["LONG", "SHORT"],
    rebuild: str,
) -> None:
    # R8 P1-7: a filled harness OTO whose native stop leg is canceled and replaced by a half-size
    # owner stop (99.90/100.10) plus a half-size scale-out limit must NOT adopt the partial owner
    # stop price on warm or cold pooled restore; filling that owner stop at 99.85/100.15 must
    # keep the scale-out limit open and leave the remaining shares protected at the journal stop.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    root = tmp_path / rebuild
    shared = root / "manifests"
    shared.mkdir(parents=True)
    sims = _paper_sims("RTH")
    sim = sims[_PA1]
    sim.set_price("NVDA", "100.00")
    cid = f"noesis-pooled-partial-{side.lower()}-{rebuild}"
    entry_farm = pf.PaperFarmCoordinator(shared, alpaca_clients=sims)
    entry = entry_farm.lanes[_PA1].submit_guarded_entry(
        symbol="NVDA",
        side=side,
        ref_price=Decimal("100.00"),
        session="RTH",
        client_order_id=cid,
    )
    assert entry is not None and entry["protective_stop_mode"] == "NATIVE_OTO_STOP"
    journal_stop = Decimal(str(entry["stop_price"]))
    total_qty = abs(int(_position_qty(sim, "NVDA")))
    assert total_qty >= 2
    half_qty = total_qty // 2
    rem_qty = total_qty - half_qty

    def _pa1_positions() -> dict[str, dict[str, Any]]:
        pos = sim.inspect_position("NVDA")
        return {acct: ({"NVDA": pos} if acct == _PA1 and pos is not None else {}) for acct in sims}

    # Warm baseline before canceling native OTO stop leg.
    prev_guards = (
        execution.restore_guards(entry_farm, _pa1_positions()) if rebuild == "warm" else None
    )
    oto_leg = next(
        o for o in sim.inspect_orders("open", "NVDA") if _enum_text_safe(o.type) == "stop"
    )
    sim.cancel_order_by_id(oto_leg.id)
    owner_stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=half_qty))
    limit = sim.submit_order(_owner_limit(side, rem_qty))
    sim.set_price("NVDA", px("100.05"))

    restored = execution.restore_guards(entry_farm, _pa1_positions(), existing_guards=prev_guards)
    guard = restored["NVDA"]
    assert guard._synthetic_parent is True
    assert str(guard.child.id) == str(owner_stop.id)
    assert guard.stop == journal_stop

    # Filling the half-size owner stop at 99.85/100.15 (still clear of journal_stop) must NOT
    # trigger or liquidate the remaining shares or cancel the scale-out limit.
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        g = ctx.guards["NVDA"]
        out["restored_stop"] = g.stop
        _spend_to_the_exit_reserve(g.lane)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        _emit_r7_trade_update(
            ctx, "fill", sim.inspect_order(owner_stop.id), position_qty=rem_qty * sign
        )
        g.last_exit_check = 0.0
        ctx.sip.deliver("NVDA", px("99.85"))
        g.last_exit_check = 0.0
        ctx.sip.deliver("NVDA", px("99.50"))
        out["triggered"] = g.triggered
        out["limit_status"] = sim.inspect_order(limit.id).status.value
        out["pos_after_owner_fill"] = _position_qty(sim, "NVDA")
        out["mutations"] = len(sim.calls(kind="mutating"))

    _run_p3_supervisor(
        root,
        sims,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
        scan_doc={"generated_at_utc": "2020-01-02T00:00:00+00:00"},
        constants={"_minute_of_day_et": lambda _dt: 600},
    )
    assert out["restored_stop"] == journal_stop
    assert out["triggered"] is False
    assert out["limit_status"] == "new"
    assert out["pos_after_owner_fill"] == rem_qty * sign
    assert out["mutations"] == 0


def _enum_text_safe(raw: Any) -> str:
    return str(getattr(raw, "value", raw) or "").strip().lower()


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r9_p1_1_warm_timer_rebuild_stale_open_orders_keeps_journal_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
) -> None:
    # R9 P1-1: after C fills and 4 stale A reads occur, the broker-read window reopens and a
    # second simulated holding triggers a real warm timer rebuild where position truth reports
    # ±50 while get_orders() still includes stale A ("new", qty=50 at 99.90/100.10). Warm restore
    # must merge pending fill evidence BEFORE accepting A's price, keeping the journal stop
    # (98.50/101.50) and leaving the limit open on 99.88/100.12 until real breach (94/106).
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, farm, _adopted, order_a, limit = _scale_out_adopted(manifest_dir, side)
    own_stop = _journal_stop(farm.lanes[_LIVE_ACCOUNT])
    out: dict[str, Any] = {}
    state: dict[str, Any] = {"stale_order_reads": 4, "stale_book": False}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def start(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(order_a.id)
        assert guard.stop == own_stop
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        real_get_order = sim.get_order_by_id
        real_get_orders = sim.get_orders

        def lag_order(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and state["stale_order_reads"] > 0:
                state["stale_order_reads"] -= 1
                return stale_a
            return real_get_order(oid, *args, **kwargs)

        def lag_orders(*args: Any, **kwargs: Any) -> Any:
            orders = list(real_get_orders(*args, **kwargs))
            if state["stale_book"] and not any(str(o.id) == str(order_a.id) for o in orders):
                orders.append(stale_a)
            return orders

        monkeypatch.setattr(sim, "get_order_by_id", lag_order)
        monkeypatch.setattr(sim, "get_orders", lag_orders)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick(ctx, "99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        for _ in range(4):
            tick(ctx, "99.85")
        assert state["stale_order_reads"] == 0
        # Reopen ordinary read budget and open a second symbol (AAPL) to force a warm timer
        # rebuild while get_orders() still reports stale A ("new", qty=50 at 99.90/100.10).
        guard.lane.rate_budget._timestamps.clear()
        sim.set_price("AAPL", "100.00")
        sim.open_position("AAPL", 10 * sign, "100.00")
        sim.set_price("NVDA", px("100.05"))
        state["stale_book"] = True

    def after_rebuild(ctx: SimpleNamespace) -> None:
        # Restore truthful reads after the timer warm rebuild completed.
        state["stale_book"] = False
        guard = ctx.guards["NVDA"]
        out["aapl_adopted"] = "AAPL" in ctx.guards
        out["stop_after_rebuild"] = guard.stop
        # Clear-side print at 99.88/100.12 (clear of 98.50/101.50) must NOT liquidate!
        sim.reset_call_log()
        tick(ctx, "99.88")
        tick(ctx, "99.88")
        out["stop_after_clear"] = guard.stop
        out["triggered_after_clear"] = guard.triggered
        out["limit_after_clear"] = sim.inspect_order(limit.id).status.value
        out["pos_after_clear"] = _position_qty(sim, "NVDA")
        out["clear_mutations"] = len(sim.calls(kind="mutating"))

    def breach_exit(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        for _ in range(7):
            tick(ctx, "94.00")
        out["triggered_end"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [
            Decimal(str(c.payload["qty"]))
            for c in sim.calls("submit_order")
            if c.payload.get("symbol") == "NVDA"
        ]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=5,
        cadence=0,
        trade_updates=True,
        script={1: start, 3: after_rebuild, 4: breach_exit},
    )
    assert out["aapl_adopted"] is True
    assert out["stop_after_rebuild"] == own_stop
    assert out["stop_after_clear"] == own_stop
    assert out["triggered_after_clear"] is False
    assert out["limit_after_clear"] == "new"
    assert out["pos_after_clear"] == 50 * sign
    assert out["clear_mutations"] == 0
    assert out["triggered_end"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r9_p1_2_last_read_rest_promotion_cancels_limit_on_first_breach(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
) -> None:
    # R9 P1-2: withhold A -> B, return stale A 3 times, reach C on read 4 with C cached "new"
    # twice. On the VERY FIRST 94/106 breach callback, after broker_cancel(C) gets HTTP 422 and
    # fetch() confirms C is terminal, _run_exit_ladder must continue immediately to cancel the
    # 50-share scale-out limit in that same first-breach callback.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, _farm, _adopted, order_a, limit = _scale_out_adopted(manifest_dir, side)
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(order_a.id)
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        stale_c = sim.inspect_order(order_c.id)
        real_get = sim.get_order_by_id
        stale_a_left = [3]
        stale_c_left = [2]

        def flaky_get(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and stale_a_left[0] > 0:
                stale_a_left[0] -= 1
                return stale_a
            if str(oid) == str(order_c.id) and stale_c_left[0] > 0:
                stale_c_left[0] -= 1
                return stale_c
            return real_get(oid, *args, **kwargs)

        monkeypatch.setattr(sim, "get_order_by_id", flaky_get)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        for _ in range(4):
            tick("99.85")
        assert guard.child_fill_event_confirmed_chain is True
        # FIRST breach print must latch, cancel the scale-out limit, AND submit the 50-share exit
        # immediately in this same callback once the broker frees the reserved shares (R10 P1-1)!
        tick("94.00")
        out["breach_1_triggered"] = guard.triggered
        out["breach_1_limit"] = sim.inspect_order(limit.id).status.value
        out["breach_1_pos"] = _position_qty(sim, "NVDA")
        out["breach_1_exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]
        for _ in range(6):
            tick("94.00")
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["breach_1_triggered"] is True
    assert out["breach_1_limit"] == "canceled"
    assert out["breach_1_pos"] == 0
    assert out["breach_1_exits"] == [Decimal("50")]
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r9_p1_3_partial_then_terminal_enriched_zero_replay_stays_flat_zero_reads(
    tmp_path: Path,
    side: str,
    ordering: str,
) -> None:
    # R9 P1-3: fill 20/100 reporting position_qty=±80, then fill remaining 80/100 delivering the
    # terminal execution UUID WITHOUT position_qty, followed by replay of the SAME terminal UUID
    # enriched with position_qty=0 before the next callback. The guard must NOT retain 80, must
    # stay triggered=False, and must spend 0 reserve slots and 0 REST reads across breach prints.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 * sign, "100")
    stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=100))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        lane = guard.lane
        assert str(guard.child.id) == str(stop.id)
        initial_used = _spend_to_the_exit_reserve(lane)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        sim.auto_fill = False
        sim.set_price("NVDA", px("99.85"))
        sim.fill_partial(stop.id, 20)
        partial_snap = sim.inspect_order(stop.id)
        sim.fill(stop.id)
        terminal_snap = sim.inspect_order(stop.id)
        assert _position_qty(sim, "NVDA") == 0
        if ordering == "print_first":
            tick("99.85")
        exec_partial = str(uuid4())
        exec_terminal = str(uuid4())
        _emit_r7_trade_update(
            ctx, "partial_fill", partial_snap, position_qty=80 * sign, execution_id=exec_partial
        )
        _emit_r7_trade_update(
            ctx, "fill", terminal_snap, position_qty=None, execution_id=exec_terminal
        )
        _emit_r7_trade_update(
            ctx, "fill", terminal_snap, position_qty=0, execution_id=exec_terminal
        )
        for _ in range(7):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["slots"] = len(lane.rate_budget._timestamps) - initial_used
        out["reads"] = len(sim.calls(kind="read"))
        out["mutations"] = len(sim.calls(kind="mutating"))
        out["pos_end"] = _position_qty(sim, "NVDA")

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["triggered"] is False
    assert out["slots"] == 0
    assert out["reads"] == 0
    assert out["mutations"] == 0
    assert out["pos_end"] == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("book_also_lags_once", [False, True])
def test_supervisor_r9_p1_4_stale_c_on_first_breach_after_cap_still_reconciles_and_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    book_also_lags_once: bool,
) -> None:
    # R9 P1-4: after 8 distinct historical 1-share fills exhaust the 6-read clear-side cap and an
    # unlinked C fill arrives (A -> B dropped), the first breach follows A -> B -> C with one
    # stale "new" C response (with either a fresh or also once-lagging open-order book). The guard
    # must inspect the open book for reached successor C and carry/promote C so it cancels the
    # limit and flattens ±50 cleanly.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(order_a.id)
        _spend_to_the_exit_reserve(guard.lane)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r9-p14-{idx}"
            )
            tick("100.00")

        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        stale_c = sim.inspect_order(order_c.id)
        real_get = sim.get_order_by_id
        real_orders = sim.get_orders
        stale_c_left = [1]
        stale_book_left = [1 if book_also_lags_once else 0]

        def lag_c(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_c.id) and stale_c_left[0] > 0:
                stale_c_left[0] -= 1
                return stale_c
            return real_get(oid, *args, **kwargs)

        def lag_book(*args: Any, **kwargs: Any) -> Any:
            orders = list(real_orders(*args, **kwargs))
            if stale_book_left[0] > 0:
                stale_book_left[0] -= 1
                if not any(str(o.id) == str(order_c.id) for o in orders):
                    orders.append(stale_c)
            return orders

        monkeypatch.setattr(sim, "get_order_by_id", lag_c)
        monkeypatch.setattr(sim, "get_orders", lag_book)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick("99.85")
        for _ in range(8):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r9_p1_5_two_breach_http_500s_do_not_exhaust_breach_probe(
    tmp_path: Path,
    side: str,
    ordering: str,
) -> None:
    # R9 P1-5: after 8 distinct historical fills exhaust the 6-read clear-side cap and unlinked C
    # fills, failing the first TWO breach-time get_open_position calls with HTTP 500 must NOT
    # exhaust the breach probe; healthy REST on subsequent breached prints must reconcile, cancel
    # the limit, and flatten ±50 cleanly.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        assert str(guard.child.id) == str(order_a.id)
        _spend_to_the_exit_reserve(guard.lane)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r9-p15-{idx}"
            )
            tick("100.00")

        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick("99.85")
        sim.fail_next("get_open_position", 500, times=2)
        for _ in range(8):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("live_rpm", [200, 1000])
@pytest.mark.parametrize("free_exit_slots", [4, 6, 8, 10])
def test_supervisor_r9_p1_6_historical_fills_at_breach_preserve_final_exit_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    live_rpm: int,
    free_exit_slots: int,
) -> None:
    # R9 P1-6 / Sentinel P1-2R: starting with 4/6/8/10 exit-reserve slots remaining at 200 or 1000
    # RPM, delivering 8 distinct historical 1-share fills at 100 followed by 8 MORE distinct
    # historical fills AT breached price 94/106 while the tracked 50-share stop still works must
    # preserve the scaled breach headroom floor (>= 4 final slots at 200 RPM, 6 at 1000 RPM),
    # leaving full capacity for the subsequent real tracked stop fill to cancel the limit and
    # flatten ±50 with 0 unflattened shares.
    monkeypatch.setenv("TIER0_ALPACA_LIVE_RPM", str(live_rpm))
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    real_stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        lane = guard.lane
        assert str(guard.child.id) == str(real_stop.id)
        _spend_to_the_exit_reserve(lane)
        spend_count = lane.rate_budget.exit_reserve_rpm - free_exit_slots
        assert spend_count >= 0
        for _ in range(spend_count):
            assert lane.rate_budget.try_consume(time.time(), is_exit=True)
        out["breach_floor"] = execution._scaled_exit_headroom_slots(
            lane.rate_budget, execution._BREACH_SPECULATIVE_MIN_EXIT_HEADROOM_SLOTS
        )
        used_before_hist = len(lane.rate_budget._timestamps)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r9-p16-clear-{idx}"
            )
            tick("100.00")
        # Pause auto_fill so the tracked stop stays working while historical fills arrive at 94/106.
        sim.auto_fill = False
        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r9-p16-breach-{idx}"
            )
            tick("94.00")
        out["hist_slots_spent"] = len(lane.rate_budget._timestamps) - used_before_hist
        # Now the real tracked 50-share stop fills and breaches.
        sim.auto_fill = True
        sim.fill(real_stop.id)
        if ordering == "print_first":
            tick("94.00")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(real_stop.id), position_qty=50 * sign)
        for _ in range(8):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["breach_floor"] >= 4
    assert out["hist_slots_spent"] <= max(0, free_exit_slots - out["breach_floor"])
    assert free_exit_slots - out["hist_slots_spent"] >= 4
    if free_exit_slots <= out["breach_floor"]:
        assert out["hist_slots_spent"] == 0
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_supervisor_r10_p1_1_settling_cancel_preserves_deferred_exit_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
) -> None:
    # R10 P1-1 control: when shares remain reserved right after canceling the scale-out limit
    # (broker still settling), the first breach callback must cancel the limit and defer without
    # submitting a short-qty exit, then submit the full 50-share exit on the next tick once free.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, _farm, _adopted, stop, limit = _scale_out_adopted(manifest_dir, side)
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        sim.set_price("NVDA", px("99.85"))
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(stop.id), position_qty=50 * sign)
        real_pos = sim.get_open_position
        settling_reads = [1]

        def settling_pos(sym: str) -> Any:
            pos = real_pos(sym)
            if (
                sym == "NVDA"
                and sim.inspect_order(limit.id).status is OrderStatus.CANCELED
                and settling_reads[0] > 0
            ):
                settling_reads[0] -= 1
                return pos.model_copy(update={"qty_available": "0"})
            return pos

        monkeypatch.setattr(sim, "get_open_position", settling_pos)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        tick("94.00")
        out["breach_1_limit"] = sim.inspect_order(limit.id).status.value
        out["breach_1_exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]
        out["breach_1_pos"] = _position_qty(sim, "NVDA")
        tick("94.00")
        out["breach_2_exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]
        out["breach_2_pos"] = _position_qty(sim, "NVDA")

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["breach_1_limit"] == "canceled"
    assert out["breach_1_exits"] == []
    assert out["breach_1_pos"] == 50 * sign
    assert out["breach_2_exits"] == [Decimal("50")]
    assert out["breach_2_pos"] == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r10_p1_2_clear_print_ratchet_after_capped_warm_restore_keeps_journal_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
) -> None:
    # R10 P1-2: after 8 historical fills exhaust the 6-read clear-side cap, deliver unlinked C's
    # fill and run a warm timer rebuild with stale A ("new", 50 at 99.90/100.10). A clear print
    # at 100 must NOT adopt stale A's price in the clear-print ratchet, so 99.88/100.12 keeps the
    # journal stop and scale-out limit untouched until real breach at 94/106 exits 50.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    own_stop = _journal_stop(farm.lanes[_LIVE_ACCOUNT])
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}
    state: dict[str, Any] = {"stale_book": False}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def start(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)
        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r10-p12-{idx}"
            )
            tick(ctx, "100.00")
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        real_orders = sim.get_orders

        def lag_orders(*args: Any, **kwargs: Any) -> Any:
            orders = list(real_orders(*args, **kwargs))
            if state["stale_book"] and not any(str(o.id) == str(order_a.id) for o in orders):
                orders.append(stale_a)
            return orders

        monkeypatch.setattr(sim, "get_orders", lag_orders)
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick(ctx, "99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick(ctx, "99.85")
        guard.lane.rate_budget._timestamps.clear()
        sim.set_price("AAPL", "100.00")
        sim.open_position("AAPL", 10 * sign, "100.00")
        sim.set_price("NVDA", px("100.05"))
        state["stale_book"] = True

    def after_rebuild(ctx: SimpleNamespace) -> None:
        state["stale_book"] = False
        guard = ctx.guards["NVDA"]
        out["stop_after_rebuild"] = guard.stop
        sim.reset_call_log()
        tick(ctx, "100.00")
        out["stop_after_100"] = guard.stop
        tick(ctx, "99.88")
        tick(ctx, "99.88")
        out["stop_after_clear"] = guard.stop
        out["triggered_after_clear"] = guard.triggered
        out["limit_after_clear"] = sim.inspect_order(limit.id).status.value
        out["pos_after_clear"] = _position_qty(sim, "NVDA")
        out["clear_mutations"] = len(sim.calls(kind="mutating"))

    def breach_exit(ctx: SimpleNamespace) -> None:
        for _ in range(7):
            tick(ctx, "94.00")
        out["triggered_end"] = ctx.guards["NVDA"].triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [
            Decimal(str(c.payload["qty"]))
            for c in sim.calls("submit_order")
            if c.payload.get("symbol") == "NVDA"
        ]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=5,
        cadence=0,
        trade_updates=True,
        script={1: start, 3: after_rebuild, 4: breach_exit},
    )
    assert out["stop_after_rebuild"] == own_stop
    assert out["stop_after_100"] == own_stop
    assert out["stop_after_clear"] == own_stop
    assert out["triggered_after_clear"] is False
    assert out["limit_after_clear"] == "new"
    assert out["pos_after_clear"] == 50 * sign
    assert out["clear_mutations"] == 0
    assert out["triggered_end"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r10_p1_3_warm_restore_advancing_to_stale_successor_c_keeps_fill_and_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
) -> None:
    # R10 P1-3: warm timer rebuild sees stale successor C ("new", 50 at 99.95/100.05) instead of A
    # in get_orders(). Restore must match C against prev's recorded fill source/chain, keep the
    # journal stop (98.50/101.50), hold clear prints, and exit 50 at 94/106.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, farm, _adopted, order_a, limit = _scale_out_adopted(manifest_dir, side)
    own_stop = _journal_stop(farm.lanes[_LIVE_ACCOUNT])
    out: dict[str, Any] = {}
    state: dict[str, Any] = {"stale_order_reads": 4, "stale_book": False}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def start(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        stale_c = sim.inspect_order(order_c.id)
        real_get_order = sim.get_order_by_id
        real_get_orders = sim.get_orders

        def lag_order(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and state["stale_order_reads"] > 0:
                state["stale_order_reads"] -= 1
                return stale_a
            return real_get_order(oid, *args, **kwargs)

        def lag_orders(*args: Any, **kwargs: Any) -> Any:
            orders = list(real_get_orders(*args, **kwargs))
            if state["stale_book"] and not any(str(o.id) == str(order_c.id) for o in orders):
                orders.append(stale_c)
            return orders

        monkeypatch.setattr(sim, "get_order_by_id", lag_order)
        monkeypatch.setattr(sim, "get_orders", lag_orders)
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick(ctx, "99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        for _ in range(4):
            tick(ctx, "99.85")
        guard.lane.rate_budget._timestamps.clear()
        sim.set_price("AAPL", "100.00")
        sim.open_position("AAPL", 10 * sign, "100.00")
        sim.set_price("NVDA", px("100.05"))
        state["stale_book"] = True

    def after_rebuild(ctx: SimpleNamespace) -> None:
        state["stale_book"] = False
        guard = ctx.guards["NVDA"]
        out["stop_after_rebuild"] = guard.stop
        sim.reset_call_log()
        tick(ctx, "100.00")
        tick(ctx, "99.88")
        out["stop_after_clear"] = guard.stop
        out["triggered_after_clear"] = guard.triggered
        out["limit_after_clear"] = sim.inspect_order(limit.id).status.value
        out["clear_mutations"] = len(sim.calls(kind="mutating"))

    def breach_exit(ctx: SimpleNamespace) -> None:
        for _ in range(7):
            tick(ctx, "94.00")
        out["triggered_end"] = ctx.guards["NVDA"].triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [
            Decimal(str(c.payload["qty"]))
            for c in sim.calls("submit_order")
            if c.payload.get("symbol") == "NVDA"
        ]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=5,
        cadence=0,
        trade_updates=True,
        script={1: start, 3: after_rebuild, 4: breach_exit},
    )
    assert out["stop_after_rebuild"] == own_stop
    assert out["stop_after_clear"] == own_stop
    assert out["triggered_after_clear"] is False
    assert out["limit_after_clear"] == "new"
    assert out["clear_mutations"] == 0
    assert out["triggered_end"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r10_p1_4_breach_position_outage_recovers_on_rebound_prints(
    tmp_path: Path,
    side: str,
    ordering: str,
) -> None:
    # R10 P1-4: after historical cap and unlinked C fill, fail the first two paced breach
    # get_open_position reads with HTTP 500 at 94/106, then rebound to 100 with healthy REST.
    # Rebound callbacks must finish reconciliation using the captured breach price and exit 50.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r10-p14-{idx}"
            )
            tick("100.00")

        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick("99.85")
        sim.fail_next("get_open_position", 500, times=2)
        tick("94.00")
        tick("94.00")
        assert guard.triggered is False
        # REST is now healthy, but price rebounds to 100 (clear of 98.50/101.50)!
        for _ in range(8):
            tick("100.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r10_p1_5_open_book_oserror_does_not_burn_breach_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
) -> None:
    # R10 P1-5: after clear cap and unlinked C fill, return stale working A twice while get_orders
    # raises OSError on both breach reads. Neither failed book read may charge breach_reconcile
    # attempts, so subsequent healthy breached prints reconcile, cancel the limit, and exit 50.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r10-p15-{idx}"
            )
            tick("100.00")

        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        real_get = sim.get_order_by_id
        real_orders = sim.get_orders
        stale_a_left = [2]
        book_err_left = [2]

        def flaky_get(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and stale_a_left[0] > 0:
                stale_a_left[0] -= 1
                return stale_a
            return real_get(oid, *args, **kwargs)

        def flaky_orders(*args: Any, **kwargs: Any) -> Any:
            if book_err_left[0] > 0:
                book_err_left[0] -= 1
                raise OSError("simulated open-book transport failure")
            return real_orders(*args, **kwargs)

        monkeypatch.setattr(sim, "get_order_by_id", flaky_get)
        monkeypatch.setattr(sim, "get_orders", flaky_orders)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick("99.85")
        tick("94.00")
        tick("94.00")
        out["attempts_after_book_errors"] = guard.breach_reconcile_attempts
        for _ in range(8):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["attempts_after_book_errors"] == 0
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r10_p1_6_two_historical_replacement_probes_do_not_suppress_real_successor(
    tmp_path: Path,
    side: str,
    ordering: str,
) -> None:
    # R10 P1-6: after clear cap, probe two historical replacement fills during breach while A
    # demonstrably works (attempts == 2). Then replace A->B->C, fill C, withhold A->B, and deliver
    # C's fill with its real B predecessor. Materially unseen (C, B) replacement evidence must get
    # a bounded probe, cancel the limit, and flatten 50 cleanly.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r10-p16-clr-{idx}"
            )
            tick("100.00")

        # Pause auto_fill so A genuinely works while two historical replacement fills are probed.
        sim.auto_fill = False
        for idx in range(2):
            hist_rep = old_snapshot.model_copy(update={"id": uuid4(), "replaces": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", hist_rep, position_qty=sign, execution_id=f"r10-p16-rep-{idx}"
            )
            tick("94.00")
        out["attempts_after_two_hist_reps"] = guard.breach_reconcile_attempts
        assert guard.triggered is False

        # Now real A -> B -> C with A -> B withheld and C filled.
        sim.auto_fill = True
        sim.set_price("NVDA", px("100.05"))
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("94.00")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        for _ in range(8):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["attempts_after_two_hist_reps"] == 2
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r10_p1_7_warm_rebuild_partially_filled_same_child_keeps_sole_breach(
    tmp_path: Path,
    side: str,
    ordering: str,
) -> None:
    # R10 P1-7: fill 20/50 (leaving 80 held, 30 working), queue HTTP 500 on get_open_position,
    # deliver the sole 94/106 print, reopen ordinary budget and run a real warm timer rebuild
    # seeing the same child ID as partially_filled before the partial update, then 7 prints at 100.
    # Both stop and scale-out limit must be canceled and all 80 shares exited cleanly.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, _farm, _adopted, stop, limit = _scale_out_adopted(manifest_dir, side)
    out: dict[str, Any] = {}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def start(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        sim.reset_call_log()
        sim.auto_fill = False
        sim.set_price("NVDA", px("94.00"))
        sim.fill_partial(stop.id, 20)
        if ordering == "event_first":
            _emit_r7_trade_update(
                ctx, "partial_fill", sim.inspect_order(stop.id), position_qty=80 * sign
            )
            sim.fail_next("get_open_position", 500, times=1)
            tick(ctx, "94.00")
        else:
            sim.fail_next("get_open_position", 500, times=1)
            tick(ctx, "94.00")
        # Reopen ordinary read budget and trigger a real warm timer rebuild seeing partially_filled.
        guard.lane.rate_budget._timestamps.clear()
        sim.set_price("AAPL", "100.00")
        sim.open_position("AAPL", 10 * sign, "100.00")
        sim.set_price("NVDA", px("100.00"))

    def after_rebuild(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        out["aapl_adopted"] = "AAPL" in ctx.guards
        out["child_status_after_rebuild"] = _enum_text_safe(getattr(guard.child, "status", ""))
        sim.auto_fill = True
        if ordering == "print_first":
            _emit_r7_trade_update(
                ctx, "partial_fill", sim.inspect_order(stop.id), position_qty=80 * sign
            )
        for _ in range(7):
            tick(ctx, "100.00")
        out["triggered"] = guard.triggered
        out["stop_end"] = sim.inspect_order(stop.id).status.value
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [
            Decimal(str(c.payload["qty"]))
            for c in sim.calls("submit_order")
            if c.payload.get("symbol") == "NVDA"
        ]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=5,
        cadence=0,
        trade_updates=True,
        script={1: start, 3: after_rebuild},
    )
    assert out["aapl_adopted"] is True
    assert out["triggered"] is True
    assert out["stop_end"] == "canceled"
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("80")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r10_p1_8_speculative_historical_read_does_not_preempt_sole_breach_capture(
    tmp_path: Path,
    side: str,
    ordering: str,
) -> None:
    # R10 P1-8: queue one unrelated historical fill before the 20/50 partial scenario so its
    # speculative fetch gets the armed HTTP 500 on the sole 94/106 breach print. Sole-breach
    # capture must run BEFORE the fallible speculative fetch so the genuine partial update and
    # seven rebound prints at 100 still cancel both orders and flatten all 80 shares.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    stop = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        sim.auto_fill = False
        sim.set_price("NVDA", px("94.00"))
        sim.fill_partial(stop.id, 20)
        # Queue one unrelated historical fill right before the sole breach print!
        fake_old = old_snapshot.model_copy(update={"id": uuid4()})
        _emit_r7_trade_update(ctx, "fill", fake_old, position_qty=sign, execution_id="r10-p18-hist")
        if ordering == "event_first":
            _emit_r7_trade_update(
                ctx, "partial_fill", sim.inspect_order(stop.id), position_qty=80 * sign
            )
            sim.fail_next("get_open_position", 500, times=1)
            tick("94.00")
            sim.auto_fill = True
            for _ in range(7):
                tick("100.00")
        else:
            sim.fail_next("get_open_position", 500, times=1)
            tick("94.00")
            _emit_r7_trade_update(
                ctx, "partial_fill", sim.inspect_order(stop.id), position_qty=80 * sign
            )
            sim.auto_fill = True
            for _ in range(7):
                tick("100.00")
        out["triggered"] = guard.triggered
        out["stop_end"] = sim.inspect_order(stop.id).status.value
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["triggered"] is True
    assert out["stop_end"] == "canceled"
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("80")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("missing_mode", ["none", "blank", "valid_control"])
@pytest.mark.parametrize("traversal_phase", ["breach_direct", "clear_then_breach"])
def test_supervisor_r10_p1_9_missing_or_blank_broker_stop_price_never_fabricates_native_cover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    missing_mode: str,
    traversal_phase: str,
) -> None:
    # R10 P1-9: replace the 50-share owner stop with a 90/110 stop while the other 50 shares rest
    # in a limit, then deliver a historical fill to trigger REST traversal. If the successor REST
    # response carries stop_price=None or "", normalization must preserve it as unknown instead of
    # fabricating self.stop (98.50/101.50), so 94/106 cancels both orders and flattens all 100.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("90.00")))
        )
        sim.complete_replace(order_a.id)
        real_get = sim.get_order_by_id

        def masked_get(oid: Any, *args: Any, **kwargs: Any) -> Any:
            res = real_get(oid, *args, **kwargs)
            if str(oid) == str(order_b.id) and missing_mode != "valid_control":
                return res.model_copy(update={"stop_price": None if missing_mode == "none" else ""})
            return res

        monkeypatch.setattr(sim, "get_order_by_id", masked_get)
        sim.reset_call_log()

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        fake_old = old_snapshot.model_copy(update={"id": uuid4()})
        _emit_r7_trade_update(ctx, "fill", fake_old, position_qty=sign, execution_id="r10-p19-hist")
        if traversal_phase == "clear_then_breach":
            tick("100.00")
            if missing_mode == "valid_control":
                sim.complete_replace()
            out["child_stop_after_traversal"] = getattr(guard.child, "stop_price", None)
        for _ in range(8):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["stop_b_end"] = sim.inspect_order(order_b.id).status.value
        out["open_stops_end"] = [
            o.id for o in sim.inspect_orders("open", "NVDA") if _enum_text_safe(o.type) == "stop"
        ]
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    if traversal_phase == "clear_then_breach" and missing_mode != "valid_control":
        assert out["child_stop_after_traversal"] is None
    assert out["open_stops_end"] == []
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0
    if traversal_phase == "breach_direct" or missing_mode != "valid_control":
        assert out["triggered"] is True
        assert out["stop_b_end"] == "canceled"
        assert out["exits"] == [Decimal("100")]
    else:
        # On a clear print with valid 90/110 pricing, the guard legitimately tightens the looser
        # 50-share stop up to the journal stop (98.50/101.50); on 94/106 that 50-share stop fills
        # and the guard cancels the limit and exits the remaining 50 shares.
        assert out["exits"] == [Decimal("50")]


def _r11_saturated_open_orders(base_orders: list[Any], *, omit_id: str = "") -> list[Any]:
    """Pad an open-order page to OPEN_ORDER_READ_LIMIT (optionally omitting one order ID)."""
    out = [o for o in base_orders if not omit_id or str(getattr(o, "id", "")) != omit_id]
    while len(out) < execution.runner.OPEN_ORDER_READ_LIMIT:
        out.append(
            SimpleNamespace(
                id=str(uuid4()),
                symbol="ZZZZ",
                side=SimpleNamespace(value="sell"),
                status=SimpleNamespace(value="new"),
                type=SimpleNamespace(value="limit"),
                qty="1",
                filled_qty="0",
                stop_price=None,
                time_in_force=SimpleNamespace(value="gtc"),
                client_order_id="",
            )
        )
    return out


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r11_f1_regressing_warm_book_keeps_journal_stop_and_exits_at_breach(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
) -> None:
    # R11 F1: coverage timer relinks child A -> stale C (moving event key to C), then a following
    # warm timer rebuild regresses to stale A ("new", 50 at 99.90/100.10). Proven ancestor IDs
    # retained in child_fill_event_lineage_ids must reject A's price on restore and clear prints
    # (100, 99.88/100.12) until real breach (94/106) exits 50.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim, farm, _adopted, order_a, limit = _scale_out_adopted(manifest_dir, side)
    own_stop = _journal_stop(farm.lanes[_LIVE_ACCOUNT])
    out: dict[str, Any] = {}
    state: dict[str, Any] = {"stale_order_reads": 4, "book_mode": "real"}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def start(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        stale_c = sim.inspect_order(order_c.id)
        real_get_order = sim.get_order_by_id
        real_get_orders = sim.get_orders

        def lag_order(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and state["stale_order_reads"] > 0:
                state["stale_order_reads"] -= 1
                return stale_a
            return real_get_order(oid, *args, **kwargs)

        def lag_orders(*args: Any, **kwargs: Any) -> Any:
            orders = list(real_get_orders(*args, **kwargs))
            mode = state["book_mode"]
            if mode == "stale_c":
                if not any(str(o.id) == str(order_c.id) for o in orders):
                    orders.append(stale_c)
            elif mode == "stale_a":
                orders = [o for o in orders if str(o.id) != str(order_c.id)]
                if not any(str(o.id) == str(order_a.id) for o in orders):
                    orders.append(stale_a)
            return orders

        monkeypatch.setattr(sim, "get_order_by_id", lag_order)
        monkeypatch.setattr(sim, "get_orders", lag_orders)
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick(ctx, "99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        for _ in range(4):
            tick(ctx, "99.85")
        guard.lane.rate_budget._timestamps.clear()
        sim.set_price("NVDA", px("100.05"))
        # Timer pass 2: coverage relinks child A -> stale C.
        state["book_mode"] = "stale_c"

    def trigger_regressing_restore(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        out["stop_after_c_relink"] = guard.stop
        # Timer pass 4: open AAPL to force warm restore while book regresses C -> stale A!
        guard.lane.rate_budget._timestamps.clear()
        sim.set_price("AAPL", "100.00")
        sim.open_position("AAPL", 10 * sign, "100.00")
        sim.set_price("NVDA", px("100.05"))
        state["book_mode"] = "stale_a"

    def after_regressing_restore(ctx: SimpleNamespace) -> None:
        state["book_mode"] = "real"
        guard = ctx.guards["NVDA"]
        out["aapl_adopted"] = "AAPL" in ctx.guards
        out["stop_after_regress"] = guard.stop
        sim.reset_call_log()
        tick(ctx, "100.00")
        tick(ctx, "99.88")
        tick(ctx, "99.88")
        out["stop_after_clear"] = guard.stop
        out["triggered_after_clear"] = guard.triggered
        out["limit_after_clear"] = sim.inspect_order(limit.id).status.value
        out["pos_after_clear"] = _position_qty(sim, "NVDA")
        out["clear_mutations"] = len(sim.calls(kind="mutating"))
        for _ in range(7):
            tick(ctx, "94.00")
        out["triggered_end"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [
            Decimal(str(c.payload["qty"]))
            for c in sim.calls("submit_order")
            if c.payload.get("symbol") == "NVDA"
        ]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=7,
        cadence=0,
        trade_updates=True,
        script={1: start, 3: trigger_regressing_restore, 5: after_regressing_restore},
    )
    assert out["aapl_adopted"] is True
    assert out["stop_after_c_relink"] == own_stop
    assert out["stop_after_regress"] == own_stop
    assert out["stop_after_clear"] == own_stop
    assert out["triggered_after_clear"] is False
    assert out["limit_after_clear"] == "new"
    assert out["pos_after_clear"] == 50 * sign
    assert out["clear_mutations"] == 0
    assert out["triggered_end"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("fault_mode", ["oserror", "saturated_page"])
@pytest.mark.parametrize("followup", ["rebound_100", "breach_94"])
def test_supervisor_r11_f2_book_outage_after_a_to_c_keeps_rebound_and_breach_reconciliation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    fault_mode: str,
    followup: str,
) -> None:
    # R11 F2: after clear cap and unlinked C fill, breach 1 traverses A->B->C returning cached-new
    # C while that same callback's open-book read fails (OSError or saturated full page). Tracking
    # identities must commit atomically with C so 8 healthy follow-up prints (rebound 100 OR breach
    # 94/106) reconcile C, cancel the limit, and exit 50 cleanly.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r11-f2-{idx}"
            )
            tick("100.00")

        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        stale_c = sim.inspect_order(order_c.id)
        real_get = sim.get_order_by_id
        real_orders = sim.get_orders
        stale_c_left = [1]
        book_fault_left = [1]

        def flaky_get(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_c.id) and stale_c_left[0] > 0:
                stale_c_left[0] -= 1
                return stale_c
            return real_get(oid, *args, **kwargs)

        def flaky_orders(*args: Any, **kwargs: Any) -> Any:
            if book_fault_left[0] > 0:
                book_fault_left[0] -= 1
                if fault_mode == "oserror":
                    raise OSError("book outage after A->C")
                return _r11_saturated_open_orders(list(real_orders(*args, **kwargs)))
            return real_orders(*args, **kwargs)

        monkeypatch.setattr(sim, "get_order_by_id", flaky_get)
        monkeypatch.setattr(sim, "get_orders", flaky_orders)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick("99.85")
        # Breach 1 traverses A -> B -> C (cached new) and suffers open-book outage!
        tick("94.00")
        assert str(guard.child.id) == str(order_c.id)
        out["attempts_after_outage"] = guard.breach_reconcile_attempts
        follow_raw = "100.00" if followup == "rebound_100" else "94.00"
        for _ in range(8):
            tick(follow_raw)
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["attempts_after_outage"] == 0
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("fault_mode", ["oserror", "saturated_page"])
@pytest.mark.parametrize("clear_between", [False, True])
def test_supervisor_r11_f3_canceled_child_unreadable_or_saturated_book_preserves_working_stop_d(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    fault_mode: str,
    clear_between: bool,
) -> None:
    # R11 F3: cancel tracked stop A and place independent working owner stop D (50 shares) beside
    # the 50-share limit. When canceled-child fallback lookup encounters OSError or a saturated
    # page omitting D, the guard must preserve pending state and submit ZERO cancellations/exits;
    # once a complete book is returned, it discovers D and still submits ZERO exits.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r11-f3-{idx}"
            )
            tick("100.00")

        # Cancel A and place independent working owner stop D (50 shares at 99.90/100.10).
        sim.cancel_order_by_id(order_a.id)
        order_d = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
        real_orders = sim.get_orders
        book_fault = [True]

        def flaky_orders(*args: Any, **kwargs: Any) -> Any:
            if book_fault[0]:
                if fault_mode == "oserror":
                    raise OSError("canceled-child open-book read failed")
                return _r11_saturated_open_orders(
                    list(real_orders(*args, **kwargs)), omit_id=str(order_d.id)
                )
            return real_orders(*args, **kwargs)

        monkeypatch.setattr(sim, "get_orders", flaky_orders)
        sim.auto_fill = False
        sim.reset_call_log()
        # Deliver one more unlinked fill to ensure breach check is armed on A.
        fake_more = old_snapshot.model_copy(update={"id": uuid4(), "replaces": uuid4()})
        _emit_r7_trade_update(ctx, "fill", fake_more, position_qty=sign, execution_id="r11-f3-arm")
        if clear_between:
            tick("100.00")
        tick("94.00")
        out["d_status_during_fault"] = sim.inspect_order(order_d.id).status.value
        out["limit_status_during_fault"] = sim.inspect_order(limit.id).status.value
        out["exits_during_fault"] = len(sim.calls("submit_order"))
        out["triggered_during_fault"] = guard.triggered
        # Restore complete open-order book: guard discovers working stop D and keeps both intact.
        book_fault[0] = False
        tick("94.00")
        out["child_id_after_complete"] = str(getattr(guard.child, "id", "") or "")
        out["expected_d_id"] = str(order_d.id)
        out["d_status_end"] = sim.inspect_order(order_d.id).status.value
        out["limit_status_end"] = sim.inspect_order(limit.id).status.value
        out["exits_end"] = len(sim.calls("submit_order"))
        out["triggered_end"] = guard.triggered

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["triggered_during_fault"] is False
    assert out["d_status_during_fault"] == "new"
    assert out["limit_status_during_fault"] == "new"
    assert out["exits_during_fault"] == 0
    assert out["child_id_after_complete"] == out["expected_d_id"]
    assert out["triggered_end"] is False
    assert out["d_status_end"] == "new"
    assert out["limit_status_end"] == "new"
    assert out["exits_end"] == 0


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("initial_book_error", [True, False])
def test_supervisor_r11_f4_stale_complete_book_never_retires_unresolved_position_drop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    initial_book_error: bool,
) -> None:
    # R11 F4: after C fills and position drops 100->50, return stale A on get_order_by_id alongside
    # either (1 book error + 1 stale complete book) or (2 stale complete books). The contradiction
    # (stale A=50 + limit=50 > pos=50) must NEVER verify A or retire the unresolved check, so
    # subsequent healthy breached prints reconcile C, cancel the limit, and flatten 50 cleanly.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r11-f4-{idx}"
            )
            tick("100.00")

        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        real_get = sim.get_order_by_id
        real_orders = sim.get_orders
        stale_a_left = [2]
        book_plan = ["error", "stale_a"] if initial_book_error else ["stale_a", "stale_a"]

        def flaky_get(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and stale_a_left[0] > 0:
                stale_a_left[0] -= 1
                return stale_a
            return real_get(oid, *args, **kwargs)

        def flaky_orders(*args: Any, **kwargs: Any) -> Any:
            if book_plan:
                step = book_plan.pop(0)
                if step == "error":
                    raise OSError("initial book outage")
                orders = list(real_orders(*args, **kwargs))
                if not any(str(o.id) == str(order_a.id) for o in orders):
                    orders.append(stale_a)
                return orders
            return real_orders(*args, **kwargs)

        monkeypatch.setattr(sim, "get_order_by_id", flaky_get)
        monkeypatch.setattr(sim, "get_orders", flaky_orders)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick("99.85")
        tick("94.00")
        tick("94.00")
        out["unlinked_still_set"] = guard.breach_reconcile_unlinked_child_id == str(order_a.id)
        for _ in range(8):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["unlinked_still_set"] is True
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("live_rpm", [200, 1000])
def test_supervisor_r11_f5_ninth_genuine_replacement_pair_reconciles_while_preserving_floor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    live_rpm: int,
) -> None:
    # R11 F5: after clear cap, probe EIGHT distinct historical replacement fills while A genuinely
    # works (attempts == 8, budget still ample), then replace A->B->C, fill C, withhold A->B, and
    # deliver the NINTH genuine (C, B) pair. The ninth pair must replenish a paced reconciliation
    # opportunity, cancel the limit, and flatten 50 cleanly at both 200 and 1000 RPM.
    monkeypatch.setenv("TIER0_ALPACA_LIVE_RPM", str(live_rpm))
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r11-f5-clr-{idx}"
            )
            tick("100.00")

        sim.auto_fill = False
        for idx in range(8):
            hist_rep = old_snapshot.model_copy(update={"id": uuid4(), "replaces": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", hist_rep, position_qty=sign, execution_id=f"r11-f5-rep-{idx}"
            )
            tick("94.00")
        out["attempts_after_eight_hist_reps"] = guard.breach_reconcile_attempts
        assert guard.triggered is False

        sim.auto_fill = True
        sim.set_price("NVDA", px("100.05"))
        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("94.00")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        for _ in range(8):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["attempts_after_eight_hist_reps"] == 8
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r11_f6_unrelated_limit_fill_never_lets_speculative_retries_burn_final_six_slots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
) -> None:
    # R11 F6: with clear cap spent and 8 exit-reserve slots left, fill 20 of the scale-out limit
    # while stop A is still working (position drops 100 -> 80) and trigger open-book outages during
    # an unrelated historical-stop inquiry. Speculative retries must NOT bypass the 6-slot reserve
    # floor on an unlinked position drop; when A then genuinely fills (leaving 30 + 30-share limit),
    # all 6 final slots remain available to cancel the limit and flatten the remaining 30 shares.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        lane = guard.lane
        _spend_to_the_exit_reserve(lane)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r11-f6-clr-{idx}"
            )
            tick("100.00")

        # Drain exit reserve until exactly 8 slots remain.
        while execution._rate_budget_has_capacity(
            lane.rate_budget, time.time(), is_exit=True, slots=9
        ):
            assert lane.rate_budget.try_consume(time.time(), is_exit=True)
        assert execution._rate_budget_has_capacity(
            lane.rate_budget, time.time(), is_exit=True, slots=8
        )

        # Partially fill 20 of the 50-share scale-out limit while stop A still works!
        sim.auto_fill = False
        sim.fill_partial(limit.id, 20)
        assert _position_qty(sim, "NVDA") == 80 * sign

        real_orders = sim.get_orders
        book_outage = [True]

        def flaky_orders(*args: Any, **kwargs: Any) -> Any:
            if book_outage[0]:
                raise OSError("book outage during unrelated limit fill")
            return real_orders(*args, **kwargs)

        monkeypatch.setattr(sim, "get_orders", flaky_orders)
        fake_hist = old_snapshot.model_copy(update={"id": uuid4(), "replaces": uuid4()})
        _emit_r7_trade_update(ctx, "fill", fake_hist, position_qty=sign, execution_id="r11-f6-hist")
        for _ in range(8):
            tick("94.00")
        out["six_slots_preserved"] = execution._rate_budget_has_capacity(
            lane.rate_budget, time.time(), is_exit=True, slots=6
        )
        assert guard.triggered is False

        # Book recovers and stop A genuinely fills 50 shares, leaving 30 shares + 30-share limit.
        book_outage[0] = False
        sim.auto_fill = True
        sim.reset_call_log()
        sim.fill(order_a.id)
        if ordering == "print_first":
            tick("94.00")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_a.id), position_qty=30 * sign)
        for _ in range(8):
            tick("94.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["six_slots_preserved"] is True
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("30")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("mask_mode", ["none", "blank", "unmasked_control"])
@pytest.mark.parametrize("verify_on_rth_print", [False, True])
def test_supervisor_r11_f7_resize_ack_null_or_blank_stop_price_verifies_by_id_and_exits_ah(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    mask_mode: str,
    verify_on_rth_print: bool,
) -> None:
    # R11 F7: coverage timer resizes a 50-share harness stop to 100 at 99.90/100.10 while ONLY the
    # replace_order_by_id acknowledgment masks stop_price as None or "". Normalization must NOT
    # fabricate guard.stop (98.50/101.50); verifying by order ID (either immediately on resize or
    # on the clear RTH print when immediate lookup fails) must recover 99.90/100.10 so after-hours
    # prints at 99.80/100.20 trigger and flatten all 100 shares cleanly.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", 100 * sign, "100.00")
    farm, lane = _live_farm(manifest_dir, sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    journal_stop = _journal_stop(lane)
    assert guard.stop == journal_stop
    # Replace the initial 100-share harness stop with a 50-share harness stop at 99.90/100.10.
    assert guard.child is not None
    sim.cancel_order_by_id(guard.child.id)
    half_stop = sim.submit_order(
        StopOrderRequest(
            symbol="NVDA",
            qty=50,
            side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
            stop_price=float(px("99.90")),
            time_in_force=TimeInForce.GTC,
            client_order_id=guard._next_stop_client_id(),
        )
    )
    guard.child = execution._normalize_broker_stop_child(
        half_stop, symbol="NVDA", exit_side="sell" if side == "LONG" else "buy", stop_price=None
    )
    guard.last_stop_replace_mono = 0.0
    sim.set_price("NVDA", px("100.05"))

    real_replace = sim.replace_order_by_id
    real_get = sim.get_order_by_id
    fail_verify_once = [1 if (verify_on_rth_print and mask_mode != "unmasked_control") else 0]

    def masked_replace(*args: Any, **kwargs: Any) -> Any:
        ack = real_replace(*args, **kwargs)
        sim.complete_replace()
        confirmed = sim.inspect_order(ack.id)
        if mask_mode != "unmasked_control":
            return confirmed.model_copy(update={"stop_price": None if mask_mode == "none" else ""})
        return confirmed

    def flaky_get(oid: Any, *args: Any, **kwargs: Any) -> Any:
        if fail_verify_once[0] > 0:
            fail_verify_once[0] -= 1
            raise OSError("transient verify outage during resize")
        return real_get(oid, *args, **kwargs)

    monkeypatch.setattr(sim, "replace_order_by_id", masked_replace)
    monkeypatch.setattr(sim, "get_order_by_id", flaky_get)
    sim.reset_call_log()
    actions = _cover(farm, guards, "RTH")
    assert any("STOP_RESIZED" in act for act in actions)
    # Must NEVER fabricate journal_stop (98.50/101.50)!
    child_px_after_resize = execution.runner._positive_decimal(
        getattr(guard.child, "stop_price", None)
    )
    if verify_on_rth_print and mask_mode != "unmasked_control":
        assert child_px_after_resize is None
    else:
        assert child_px_after_resize == px("99.90")

    # Clear RTH print verifies by ID (if still None) and adopts 99.90/100.10 on all 100 shares.
    sim.set_price("NVDA", px("100.05"))
    guard.checked = 0.0
    guard.on_price(px("100.05"), "RTH")
    assert guard.stop == px("99.90")

    # After-hours prints at 99.80/100.20 (through 99.90/100.10, clear of 98.50/101.50) exit 100!
    sim.set_session("AFTER_HOURS")
    sim.reset_call_log()
    for _ in range(8):
        sim.set_price("NVDA", px("99.80"))
        guard.last_exit_check = 0.0
        guard.on_price(px("99.80"), "AFTER_HOURS")
    assert guard.triggered is True
    assert _position_qty(sim, "NVDA") == 0
    assert [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")] == [Decimal("100")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
def test_supervisor_r12_p1_1_interrupted_a_b_c_traversal_retains_sole_breach_on_rebound(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
) -> None:
    # R12 P1-1: after clear cap and unlinked C fill (A->B withheld), deliver ONE 94/106 breach
    # print where get_order_by_id returns A and B then raises OSError on C. Staged traversal must
    # NOT publish intermediate B (status=replaced) while tracking names A; eight healthy rebounds
    # at 100 must finish reconciling A->B->C, cancel the limit, and flatten 50 cleanly.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r12-p11-{idx}"
            )
            tick("100.00")

        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        real_get = sim.get_order_by_id
        fail_c_once = [1]

        def flaky_get(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_c.id) and fail_c_once[0] > 0:
                fail_c_once[0] -= 1
                raise OSError("mid-chain OSError on C")
            return real_get(oid, *args, **kwargs)

        monkeypatch.setattr(sim, "get_order_by_id", flaky_get)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick("99.85")
        # Sole breach print: A -> B -> OSError on C.
        tick("94.00")
        out["child_id_after_mid_hop_err"] = str(getattr(guard.child, "id", "") or "")
        out["expected_a_id"] = str(order_a.id)
        out["attempts_after_err"] = guard.breach_reconcile_attempts
        assert guard.triggered is False
        # Eight healthy rebound prints at 100 must finish reconciling and exit 50!
        for _ in range(8):
            tick("100.00")
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["child_id_after_mid_hop_err"] == out["expected_a_id"]
    assert out["attempts_after_err"] == 0
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("followup", ["rebound_100", "breach_94"])
def test_supervisor_r12_p1_2_complete_book_successor_discovery_rebinds_and_checks_contradiction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    followup: str,
) -> None:
    # R12 P1-2: fill C leaving 50 beside a 50-share limit. On breach 1, get_order_by_id(A) returns
    # cached working A, while a short complete open-order page returns cached working C (50) and
    # the limit (50). Book discovery installing C must rebind/promote pending tracking AND apply
    # the whole-page contradiction check so rebounds at 100 and continued breaches both exit 50.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)
        stale_a = sim.inspect_order(order_a.id)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r12-p12-{idx}"
            )
            tick("100.00")

        order_b = sim.replace_order_by_id(
            order_a.id, ReplaceOrderRequest(stop_price=float(px("99.92")))
        )
        sim.complete_replace(order_a.id)
        order_c = sim.replace_order_by_id(
            order_b.id, ReplaceOrderRequest(stop_price=float(px("99.95")))
        )
        sim.complete_replace(order_b.id)
        stale_c = sim.inspect_order(order_c.id)
        real_get = sim.get_order_by_id
        real_orders = sim.get_orders
        stale_a_once = [1]
        stale_c_book_once = [1]

        def flaky_get(oid: Any, *args: Any, **kwargs: Any) -> Any:
            if str(oid) == str(order_a.id) and stale_a_once[0] > 0:
                stale_a_once[0] -= 1
                return stale_a
            return real_get(oid, *args, **kwargs)

        def flaky_orders(*args: Any, **kwargs: Any) -> Any:
            orders = list(real_orders(*args, **kwargs))
            if stale_c_book_once[0] > 0:
                stale_c_book_once[0] -= 1
                orders = [o for o in orders if str(o.id) != str(order_a.id)]
                if not any(str(o.id) == str(order_c.id) for o in orders):
                    orders.append(stale_c)
            return orders

        monkeypatch.setattr(sim, "get_order_by_id", flaky_get)
        monkeypatch.setattr(sim, "get_orders", flaky_orders)
        sim.reset_call_log()
        sim.set_price("NVDA", px("99.85"))
        if ordering == "print_first":
            tick("99.85")
        _emit_r7_trade_update(ctx, "fill", sim.inspect_order(order_c.id), position_qty=50 * sign)
        tick("99.85")
        tick("94.00")
        follow_raw = "100.00" if followup == "rebound_100" else "94.00"
        for _ in range(8):
            tick(follow_raw)
        out["triggered"] = guard.triggered
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = _position_qty(sim, "NVDA")
        out["exits"] = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["triggered"] is True
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == 0 and out["exits"] == [Decimal("50")]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("ordering", ["event_first", "print_first"])
@pytest.mark.parametrize("by_id_read", ["canceled_snapshot", "missing_404", "missing_404_twice"])
def test_supervisor_r12_p1_3_saturated_page_with_weaker_visible_stop_never_cancels_owner_orders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    ordering: str,
    by_id_read: str,
) -> None:
    # R12 P1-3: cancel A and place a 40-share stop at 99.90/100.10, a 10-share weaker stop at
    # 90/110, and a 50-share limit. Returning a saturated open-order page that omits the 40-share
    # stop while exposing the 10-share weaker stop must NOT accept the weaker stop or cancel owner
    # orders; once a complete page arrives, the governing 40-share stop is selected with 0 exits.
    # R13 P1: the same holds when the by-ID read of canceled A answers 404 instead of its canceled
    # snapshot, on the first breach print or on both. A lone 404 is no terminal evidence: the
    # saturated page cannot corroborate it, so the guard keeps A and the pending breach. Only the
    # complete page, which does not list A, ends A and selects the governing 40-share stop.
    sign = 1 if side == "LONG" else -1
    by_id_faults = {"canceled_snapshot": 0, "missing_404": 1, "missing_404_twice": 2}[by_id_read]

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 2 * sign, "100")
    hist = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=1))
    sim.fill(hist.id)
    old_snapshot = sim.inspect_order(hist.id)
    sim.open_position("NVDA", -sign, "100")

    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    sim.set_price("NVDA", px("100.05"))
    out: dict[str, Any] = {}

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        _spend_to_the_exit_reserve(guard.lane)

        def tick(raw: str) -> None:
            target = px(raw)
            sim.set_price("NVDA", target)
            guard.last_exit_check = 0.0
            ctx.sip.deliver("NVDA", target)

        for idx in range(8):
            fake_old = old_snapshot.model_copy(update={"id": uuid4()})
            _emit_r7_trade_update(
                ctx, "fill", fake_old, position_qty=sign, execution_id=f"r12-p13-{idx}"
            )
            tick("100.00")

        sim.cancel_order_by_id(order_a.id)
        strong_40 = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=40))
        weak_10 = sim.submit_order(_owner_stop("NVDA", side, px("90.00"), qty=10))
        real_orders = sim.get_orders
        saturated = [True]

        def flaky_orders(*args: Any, **kwargs: Any) -> Any:
            orders = list(real_orders(*args, **kwargs))
            if saturated[0]:
                # Omit strong 40-share stop while leaving weaker 10-share stop visible!
                return _r11_saturated_open_orders(orders, omit_id=str(strong_40.id))
            return orders

        monkeypatch.setattr(sim, "get_orders", flaky_orders)
        sim.auto_fill = False
        sim.reset_call_log()
        fake_arm = old_snapshot.model_copy(update={"id": uuid4(), "replaces": uuid4()})
        if ordering == "print_first":
            tick("100.00")
        _emit_r7_trade_update(ctx, "fill", fake_arm, position_qty=sign, execution_id="r12-p13-arm")
        if by_id_faults:
            sim.fail_next("get_order_by_id", 404, times=by_id_faults)
        tick("94.00")
        out["by_id_reads_sat"] = [c.outcome for c in sim.calls("get_order_by_id")]
        out["triggered_sat"] = guard.triggered
        out["strong_sat"] = sim.inspect_order(strong_40.id).status.value
        out["weak_sat"] = sim.inspect_order(weak_10.id).status.value
        out["limit_sat"] = sim.inspect_order(limit.id).status.value
        out["exits_sat"] = len(sim.calls("submit_order"))

        # Complete page exposes all three orders: must select strong_40 and submit 0 exits!
        saturated[0] = False
        tick("94.00")
        out["child_id_complete"] = str(getattr(guard.child, "id", "") or "")
        out["expected_strong_id"] = str(strong_40.id)
        out["triggered_end"] = guard.triggered
        out["strong_end"] = sim.inspect_order(strong_40.id).status.value
        out["weak_end"] = sim.inspect_order(weak_10.id).status.value
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["exits_end"] = len(sim.calls("submit_order"))
        out["by_id_reads_end"] = [c.outcome for c in sim.calls("get_order_by_id")]
        out["cancels_end"] = len(sim.calls("cancel_order_by_id"))

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["by_id_reads_sat"] == (["fault:404"] if by_id_faults else ["ok"])
    assert out["by_id_reads_end"] == ["fault:404"] * by_id_faults + ["ok"] * (2 - by_id_faults)
    assert out["cancels_end"] == 0
    assert out["triggered_sat"] is False
    assert out["strong_sat"] == "new"
    assert out["weak_sat"] == "new"
    assert out["limit_sat"] == "new"
    assert out["exits_sat"] == 0
    assert out["child_id_complete"] == out["expected_strong_id"]
    assert out["triggered_end"] is False
    assert out["strong_end"] == "new"
    assert out["weak_end"] == "new"
    assert out["limit_end"] == "new"
    assert out["exits_end"] == 0


def _r13_adopted_under_whole_owner_stop(
    tmp_path: Path, side: str
) -> tuple[FaultInjectingAlpacaSim, execution.Guard, Any]:
    """Adopt 100 shares at 100 under an owner GTC stop for all 100 at 99.90 (100.10 short)."""
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if side == "LONG" else -100, "100")
    owner = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=100))
    farm, _lane = _live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert guard.child is not None and str(guard.child.id) == str(owner.id)
    assert guard.stop == _mirrored("99.90", side)
    return sim, guard, owner


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r13_by_id_404_with_the_stop_still_listed_keeps_the_stop_and_its_pending_fill(
    tmp_path: Path, side: str
) -> None:
    # R13 P1: a by-ID 404 while the open-order page still lists the stop is a failed lookup.
    # The page stands in for the by-ID answer: the stop stays tracked as working, and the pending
    # fill event and deferred breach that name it are kept.
    sim, guard, owner = _r13_adopted_under_whole_owner_stop(tmp_path, side)
    owner_id = str(owner.id)
    guard._record_child_fill_event(
        child_id=owner_id,
        terminal=False,
        confirmed_chain=True,
        post_qty=Decimal("60"),
        post_remaining=Decimal("60"),
    )
    guard.deferred_breach_child_id = owner_id
    guard.deferred_breach_price = _mirrored("99.85", side)
    sim.reset_call_log()
    sim.fail_next("get_order_by_id", 404)
    guard.fetch()
    assert [c.outcome for c in sim.calls("get_order_by_id")] == ["fault:404"]
    assert [c.outcome for c in sim.calls("get_orders")] == ["ok"]
    assert guard.child is not None and str(guard.child.id) == owner_id
    assert guard.child.status.value == "new"
    assert Decimal(guard.child.stop_price) == _mirrored("99.90", side)
    assert guard._last_fetch_book_incomplete is False
    assert guard.child_fill_event_id == owner_id and guard._has_pending_child_fill_event()
    assert guard.deferred_breach_child_id == owner_id
    assert guard.deferred_breach_price == _mirrored("99.85", side)
    assert guard.stop == _mirrored("99.90", side) and not guard.triggered
    assert sim.inspect_order(owner.id).status is OrderStatus.NEW
    assert not sim.calls(kind="mutating")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r13_by_id_404_with_a_complete_page_without_the_stop_exits_at_the_breach(
    tmp_path: Path, side: str
) -> None:
    # R13 P1 control (legitimate exit): the owner cancelled the stop, its by-ID read answers 404
    # and a complete open-order page does not list it. That corroborates the stop is gone, so the
    # breach print that asks for it triggers and sells all 100 shares in the same callback.
    sim, guard, owner = _r13_adopted_under_whole_owner_stop(tmp_path, side)
    sim.cancel_order_by_id(owner.id)
    guard.breach_reconcile_unlinked_child_id = str(owner.id)
    sim.reset_call_log()
    sim.fail_next("get_order_by_id", 404)
    below = _mirrored("99.80", side)
    sim.set_price("NVDA", below)
    _tick(guard, below, "RTH")
    assert guard.child is None
    assert guard.triggered and guard.trigger_cause == "STOP_BREACH"
    assert [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")] == [Decimal("100")]
    assert _position_qty(sim, "NVDA") == 0
    # The one page read is the corroboration: with no order left, the exit ladder reads none.
    assert [c.outcome for c in sim.calls("get_order_by_id")] == ["fault:404"]
    assert [c.outcome for c in sim.calls("get_orders")] == ["ok"]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r13_by_id_404_on_a_triggered_guard_still_exits_in_the_same_callback(
    tmp_path: Path, side: str
) -> None:
    # R13 P1 control (protected exit path): once the guard has triggered, a by-ID 404 leaves the
    # child unset as before. The exit ladder then frees the shares the still-listed owner stop
    # reserves and submits the exit in that same callback, with the release as its only page read.
    sim, guard, owner = _r13_adopted_under_whole_owner_stop(tmp_path, side)
    sim.set_session("AFTER_HOURS")
    sim.reset_call_log()
    sim.fail_next("get_order_by_id", 404)
    through = _mirrored("99.80", side)
    sim.set_price("NVDA", through)
    _tick(guard, through, "AFTER_HOURS")
    assert guard.triggered and guard.trigger_cause == "STOP_BREACH"
    assert [c.outcome for c in sim.calls("get_order_by_id")] == ["fault:404"]
    assert [c.outcome for c in sim.calls("get_orders")] == ["ok"]
    assert sim.inspect_order(owner.id).status is OrderStatus.CANCELED
    assert [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")] == [Decimal("100")]


# R14 (Sentinel item 366, four P1s): order ownership and timing around a by-ID 404. Prices are a
# LONG's; a SHORT mirrors them at 100. Each test reads the simulator's own order and position
# state right after the callback, apart from what the guard believes.


def _r14_adopt(
    tmp_path: Path,
    side: str,
    *,
    owner_stop: tuple[str, int] | None = None,
    owner_limit: tuple[str, int] | None = None,
    auto_fill: bool = False,
) -> tuple[FaultInjectingAlpacaSim, pf.PaperFarmCoordinator, execution.Guard, Any, Any]:
    """Adopt 100 shares at 100 under an optional owner GTC stop and scale-out limit."""
    sim = _live_sim(session="RTH", auto_fill=auto_fill)
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if side == "LONG" else -100, "100")
    exit_side = OrderSide.SELL if side == "LONG" else OrderSide.BUY
    owner = (
        sim.submit_order(_owner_stop("NVDA", side, _mirrored(owner_stop[0], side), owner_stop[1]))
        if owner_stop is not None
        else None
    )
    limit = (
        sim.submit_order(
            LimitOrderRequest(
                symbol="NVDA",
                qty=owner_limit[1],
                side=exit_side,
                time_in_force=TimeInForce.GTC,
                limit_price=float(_mirrored(owner_limit[0], side)),
            )
        )
        if owner_limit is not None
        else None
    )
    farm, _lane = _live_farm(tmp_path, sim)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    return sim, farm, guard, owner, limit


def _r14_link(guard: execution.Guard, sim: FaultInjectingAlpacaSim, order: Any, side: str) -> None:
    """Track ``order`` as the guard's stop, as the coverage pass links an owner's stop."""
    guard.child = execution._normalize_broker_stop_child(
        sim.inspect_order(order.id),
        symbol="NVDA",
        exit_side="sell" if side == "LONG" else "buy",
    )


def _r14_script_page(
    sim: FaultInjectingAlpacaSim,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    *,
    skip: int = 0,
    omit_id: str = "",
    stale: tuple[Any, ...] = (),
) -> None:
    """Script the open-order page read after ``skip`` truthful ones (one scripted read).

    ``saturated`` pads the page to the read limit without ``omit_id``; ``unreadable`` raises an
    I/O error; ``stale_complete`` is a complete page that still lists the ``stale`` snapshots, and
    ``stale_saturated`` the same page padded to the read limit.
    """
    real = sim.get_orders
    seen = [0]

    def scripted(*args: Any, **kwargs: Any) -> Any:
        seen[0] += 1
        if seen[0] != skip + 1:
            return real(*args, **kwargs)
        if mode == "unreadable":
            raise OSError("open-order page outage")
        orders = list(real(*args, **kwargs))
        if mode == "saturated":
            return _r11_saturated_open_orders(orders, omit_id=omit_id)
        stale_ids = {str(order.id) for order in stale}
        page = [*stale, *(order for order in orders if str(order.id) not in stale_ids)]
        if mode == "stale_saturated":
            return _r11_saturated_open_orders(page)
        assert mode == "stale_complete"
        return page

    monkeypatch.setattr(sim, "get_orders", scripted)


def _r14_open(sim: FaultInjectingAlpacaSim, *order_ids: Any) -> list[str]:
    return [sim.inspect_order(order_id).status.value for order_id in order_ids]


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("verify_page", ["saturated", "unreadable", "stale_complete"])
@pytest.mark.parametrize("successor", ["harness_b50", "none"])
def test_r14_p1_1_coverage_never_counts_an_unconfirmed_predecessor_as_cover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    verify_page: str,
    successor: str,
) -> None:
    # R14 P1-1: the broker settled owner A100 into harness successor B50 (or the owner cancelled
    # A outright). The coverage page truthfully lists B50 only; A's by-ID read answers 404 and the
    # verification page is saturated, unreadable, or complete but still listing A100. A stale
    # predecessor is never cover: B50 survives and the shares are covered up to qty_available.
    sim, farm, guard, owner, _ = _r14_adopt(tmp_path, side, owner_stop=("99.90", 100))
    assert guard.child is not None and str(guard.child.id) == str(owner.id)
    stale_a = sim.inspect_order(owner.id)
    successor_id = ""
    if successor == "harness_b50":
        b50 = sim.replace_order_by_id(
            owner.id, ReplaceOrderRequest(qty=50, client_order_id="stop-r14-b50")
        )
        sim.complete_replace(owner.id)
        successor_id = str(b50.id)
        assert _r14_open(sim, owner.id, b50.id) == ["replaced", "new"]
    else:
        sim.external_cancel(owner.id)
    _r14_script_page(sim, monkeypatch, verify_page, skip=1, stale=(stale_a,))
    sim.fail_next("get_order_by_id", 404)
    sim.reset_call_log()
    actions = _cover(farm, {"NVDA": guard}, "RTH")
    # Read straight after the callback, before any settlement.
    cancels = [c.path.rsplit("/", 1)[-1] for c in sim.calls("cancel_order_by_id")]
    by_id = [c.outcome for c in sim.calls("get_order_by_id")]
    assert by_id == ["fault:404"]
    assert cancels == []
    tag = f"{_LIVE_ACCOUNT}:NVDA:"
    if successor == "harness_b50":
        assert actions == [tag + "STOP_RESIZED"]
        resized = sim.inspect_order(successor_id)
        assert resized.status.value in {"new", "pending_replace", "replaced"}
        sim.complete_replace()
        stops = _resting_stops(sim, "NVDA")
        assert [str(s.replaces) for s in stops] == [successor_id]
        assert [s.client_order_id.startswith("stop-") for s in stops] == [True]
    else:
        assert actions == [tag + "STOP_ATTACHED"]
        submitted = [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")]
        assert submitted == [Decimal("100")]
    assert _stop_cover_qty(sim, "NVDA") == Decimal("100")
    assert abs(_position_qty(sim, "NVDA")) == Decimal("100")
    assert guard.child is not None and str(guard.child.id) != str(owner.id)
    assert not guard.triggered


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(
    "stop_state",
    ["canceled_saturated", "canceled_unreadable", "canceled_complete", "working_listed"],
)
def test_r14_p1_2_replace_race_reread_never_lets_a_canceled_own_stop_suppress_the_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    stop_state: str,
) -> None:
    # R14 P1-2: the guard's own stop A100 is truly cancelled. A favourable print tries to ratchet
    # it and gets the broker's 422; the immediate reread gets one by-ID 404 and a saturated or
    # unreadable page. A is kept only as unverified, so the next breach reads it once (it is gone)
    # and exits 100 in that callback. Controls: a complete page without A exits as well; a truly
    # working A listed on the page keeps owning the trigger, and nothing is sent.
    sim, _farm, guard, _, _ = _r14_adopt(tmp_path, side)
    # Adoption attaches the guard's own full-size stop.
    own_a = guard.child
    assert own_a is not None and own_a.client_order_id.startswith("stop-")
    a_id = str(own_a.id)
    if stop_state == "working_listed":
        sim.fail_next("replace_order_by_id", 422)
    else:
        sim.external_cancel(a_id)
    if stop_state in {"canceled_saturated", "canceled_unreadable"}:
        _r14_script_page(sim, monkeypatch, stop_state.removeprefix("canceled_"), omit_id=a_id)
    sim.fail_next("get_order_by_id", 404)
    sim.reset_call_log()
    favourable = _mirrored("101", side)
    _tick(guard, favourable, "RTH")
    replace_outcome = "fault:422" if stop_state == "working_listed" else "error:422"
    assert [c.outcome for c in sim.calls("replace_order_by_id")] == [replace_outcome]
    assert [c.outcome for c in sim.calls("get_order_by_id")] == ["fault:404"]
    unverified = stop_state in {"canceled_saturated", "canceled_unreadable"}
    # The reread keeps A (from its snapshot or the listing); a complete page without A drops it.
    expected_child = "" if stop_state == "canceled_complete" else a_id
    assert str(getattr(guard.child, "id", "") or "") == expected_child
    assert not guard.triggered
    breach = _mirrored("94", side)
    per_callback: list[tuple[int, int, list[Decimal], bool]] = []
    for _ in range(3):
        sim.reset_call_log()
        sim.advance(2)
        _tick(guard, breach, "RTH")
        per_callback.append(
            (
                len(sim.calls("get_order_by_id")),
                len(sim.calls("get_orders")),
                [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")],
                guard.triggered,
            )
        )
    if stop_state == "working_listed":
        # R15 P1-2a: the listing only stood in for a by-ID 404, so the first breach reads the
        # stop once. It is working: the broker owns the trigger and nothing is sent.
        assert per_callback == [(1, 0, [], False), (0, 0, [], False), (0, 0, [], False)]
        assert _r14_open(sim, a_id) == ["new"]
        assert _stop_cover_qty(sim, "NVDA") == Decimal("100")
        return
    reads_first, pages_first, sent_first, triggered_first = per_callback[0]
    assert triggered_first is True
    assert guard.trigger_cause in {"STOP_BREACH", "FAST_SELL_GAIN_PROTECT"}
    assert sent_first == [Decimal("100")]
    # One protective reread settles the unverified stop; the complete-page control had none left.
    assert reads_first == (1 if unverified else 0)
    assert pages_first >= (1 if unverified else 0)
    assert all(not sent for _, _, sent, _ in per_callback[1:])
    assert abs(_position_qty(sim, "NVDA")) == Decimal("100")  # auto-fill off: exit is working


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("first_page", ["saturated", "unreadable", "listed_saturated"])
@pytest.mark.parametrize("stop_kind", ["owner_a50_limit_l50", "owner_whole", "harness_whole"])
def test_r14_p1_3_unconfirmed_pending_replacement_never_authorizes_the_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    first_page: str,
    stop_kind: str,
) -> None:
    # R14 P1-3: the guard ratchets owner stop A50 and receives successor B50 as pending_new; the
    # broker completes it (B50 new) with the owner's 50-share scale-out limit still working. On
    # the 94/106 breach B's by-ID read is 404 and the page omits B or fails. That status read is
    # no evidence either way: B stays tracked as unverified, the breach is held, and neither B nor
    # the limit is cancelled and no exit is sent. The next read confirms B and it owns the trigger.
    # The same holds for a whole-size owner stop and for the guard's own (harness) stop.
    if stop_kind == "owner_a50_limit_l50":
        sim, _farm, guard, owner, limit = _r14_adopt(
            tmp_path, side, owner_stop=("95", 50), owner_limit=("110", 50)
        )
        _r14_link(guard, sim, owner, side)
    elif stop_kind == "owner_whole":
        sim, _farm, guard, owner, limit = _r14_adopt(tmp_path, side, owner_stop=("95", 100))
        _r14_link(guard, sim, owner, side)
    else:
        sim, _farm, guard, owner, limit = _r14_adopt(tmp_path, side)
        owner = guard.child  # adoption attached the guard's own stop
        assert owner is not None and owner.client_order_id.startswith("stop-")
    _tick(guard, _mirrored("101", side), "RTH")
    assert guard.child is not None and guard.child.status.value == "pending_new"
    b_id = str(guard.child.id)
    assert b_id != str(owner.id) and guard.own_replace_id == b_id
    sim.complete_replace(owner.id)
    working = [b_id] if limit is None else [b_id, str(limit.id)]
    assert _r14_open(sim, *working) == ["new"] * len(working)
    if first_page == "listed_saturated":
        _r14_script_page(sim, monkeypatch, "saturated")
    else:
        _r14_script_page(sim, monkeypatch, first_page, omit_id=b_id)
    sim.fail_next("get_order_by_id", 404)
    sim.reset_call_log()
    guard.checked = 0.0
    breach = _mirrored("94", side)
    _tick(guard, breach, "RTH")
    assert [c.outcome for c in sim.calls("get_order_by_id")] == ["fault:404"]
    assert not sim.calls("cancel_order_by_id")
    assert not sim.calls("submit_order")
    assert not guard.triggered
    assert guard.child is not None and str(guard.child.id) == b_id
    assert _r14_open(sim, *working) == ["new"] * len(working)
    if first_page != "listed_saturated":
        assert guard.deferred_breach_child_id == b_id
        assert guard.protection_fault_code == "BREACH_CHILD_UNVERIFIED"
    # Recovery: truthful reads confirm B, which owns the trigger; still nothing is cancelled.
    sim.reset_call_log()
    sim.advance(2)
    guard.checked = 0.0
    _tick(guard, breach, "RTH")
    assert str(guard.child.id) == b_id and guard.child.status.value == "new"
    assert not sim.calls("cancel_order_by_id")
    assert not sim.calls("submit_order")
    assert not guard.triggered
    assert _r14_open(sim, *working) == ["new"] * len(working)
    assert abs(_position_qty(sim, "NVDA")) == Decimal("100")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("recovery_book", ["limit_50", "stop_20_limit_30"])
@pytest.mark.parametrize("by_id", ["missing_404", "filled_snapshot"])
@pytest.mark.parametrize("fill_event", ["after_cover", "before_cover"])
def test_r14_p1_4_coverage_pass_keeps_the_breach_a_filled_stop_left_behind(
    tmp_path: Path,
    side: str,
    recovery_book: str,
    by_id: str,
    fill_event: str,
) -> None:
    # R14 P1-4: 100 held under owner stop A50 and scale-out limit L50. A 94/106 print is deferred
    # to A, then A fills 50 (50 held). The coverage pass runs before the fill event reaches the
    # guard (or after it): A's by-ID read is 404 and a complete page no longer lists A. The breach
    # stays with the 50 shares A left, so the first rebound print exits them. The control reads
    # A's filled snapshot by ID. An unrelated 20-share stop and 30-share limit at recovery change
    # nothing: the breached level still governs the shares A left.
    sim, farm, guard, owner, limit = _r14_adopt(
        tmp_path, side, owner_stop=("99.90", 50), owner_limit=("110", 50)
    )
    _r14_link(guard, sim, owner, side)
    a_id = str(owner.id)
    breach = _mirrored("94", side)
    sim.reset_call_log()
    _tick(guard, breach, "RTH")
    assert not guard.triggered and not sim.calls(kind="mutating")
    assert guard.deferred_breach_child_id == a_id
    sim.fill(owner.id, _mirrored("99.90", side))
    assert abs(_position_qty(sim, "NVDA")) == Decimal("50")
    recovery_orders = [limit.id]
    if recovery_book == "stop_20_limit_30":
        sim.external_cancel(limit.id)
        extra_stop = sim.submit_order(_owner_stop("NVDA", side, _mirrored("90", side), qty=20))
        extra_limit = sim.submit_order(
            LimitOrderRequest(
                symbol="NVDA",
                qty=30,
                side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
                limit_price=float(_mirrored("110", side)),
            )
        )
        recovery_orders = [extra_stop.id, extra_limit.id]
    if fill_event == "before_cover":
        guard._record_child_fill_event(
            child_id=a_id,
            terminal=True,
            confirmed_chain=True,
            post_qty=Decimal("50"),
            post_remaining=Decimal("0"),
            source_order_id=a_id,
        )
    if by_id == "missing_404":
        sim.fail_next("get_order_by_id", 404)
    sim.reset_call_log()
    _cover(farm, {"NVDA": guard}, "RTH")
    assert [c.outcome for c in sim.calls("get_order_by_id")] == [
        "fault:404" if by_id == "missing_404" else "ok"
    ]
    assert not sim.calls("submit_order") and not sim.calls("cancel_order_by_id")
    assert not guard.triggered
    rebound = _mirrored("100", side)
    sent: list[list[Decimal]] = []
    for _ in range(4):
        sim.reset_call_log()
        sim.advance(2)
        _tick(guard, rebound, "RTH")
        sent.append([Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")])
    assert guard.triggered and guard.trigger_cause == "STOP_BREACH"
    if recovery_book == "limit_50" or by_id == "filled_snapshot":
        # The first rebound latches, frees the limit's shares and sends the exit.
        assert sent == [[Decimal("50")], [], [], []]
        assert all(order_status == "canceled" for order_status in _r14_open(sim, *recovery_orders))
    else:
        # Residual stop preservation: working stop S20 stays intact, only non-stop L30 is
        # cancelled, and the uncovered 30 shares exit immediately within the broker's qty bound.
        assert sent == [[Decimal("30")], [], [], []]
        assert _r14_open(sim, *recovery_orders) == ["new", "canceled"]
    assert abs(_position_qty(sim, "NVDA")) == Decimal("50")  # auto-fill off: exit is working


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_r14_p1_4_control_a_cancelled_deferred_stop_hands_over_to_the_governing_stop(
    tmp_path: Path, side: str
) -> None:
    # R14 P1-4 control: the deferred stop A only went missing (404, absent from a complete page)
    # with every share still held. That is a cancellation, not a fill: the breach is not latched,
    # the governing stop the page shows takes over, and rebounds send nothing.
    sim, farm, guard, owner, limit = _r14_adopt(
        tmp_path, side, owner_stop=("99.90", 50), owner_limit=("110", 50)
    )
    _r14_link(guard, sim, owner, side)
    _tick(guard, _mirrored("94", side), "RTH")
    assert guard.deferred_breach_child_id == str(owner.id)
    sim.external_cancel(owner.id)
    governing = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=50))
    sim.fail_next("get_order_by_id", 404)
    sim.reset_call_log()
    _cover(farm, {"NVDA": guard}, "RTH")
    assert guard.child is not None and str(guard.child.id) == str(governing.id)
    assert guard.deferred_breach_child_id is None
    for _ in range(4):
        sim.advance(2)
        _tick(guard, _mirrored("100", side), "RTH")
    assert not guard.triggered
    assert not sim.calls("submit_order") and not sim.calls("cancel_order_by_id")
    assert _r14_open(sim, governing.id, limit.id) == ["new", "new"]
    assert abs(_position_qty(sim, "NVDA")) == Decimal("100")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("by_id", ["missing_404", "filled_snapshot"])
def test_supervisor_r14_p1_4_forced_coverage_timer_keeps_the_breach_for_the_residual(
    tmp_path: Path, side: str, by_id: str
) -> None:
    # R14 P1-4 (supervisor): 100 held under owner stop A50 and limit L50. The trade callback defers
    # one 94/106 print to A; A then fills 50 and the account's fill event forces the coverage
    # timer before any further print. A's by-ID read in that pass is 404 (or the truthful filled
    # snapshot) and the complete page lists L50 only. The first rebound print at 100 must exit the
    # 50 shares A left; the fill identity and the breach survive the timer.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    out: dict[str, Any] = {}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def breach_and_fill(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        sim.auto_fill = False
        guard.child = execution._normalize_broker_stop_child(
            sim.inspect_order(order_a.id), symbol="NVDA", exit_side="sell" if sign > 0 else "buy"
        )
        sim.reset_call_log()
        tick(ctx, "94.00")
        out["deferred"] = guard.deferred_breach_child_id == str(order_a.id)
        out["breach_mutations"] = len(sim.calls(kind="mutating"))
        sim.fill(order_a.id, px("99.90"))
        if by_id == "missing_404":
            sim.fail_next("get_order_by_id", 404)
        sim.reset_call_log()
        _emit_r7_trade_update(
            ctx, "fill", sim.inspect_order(order_a.id), position_qty=50 * sign, execution_id="r14-a"
        )

    def rebounds(ctx: SimpleNamespace) -> None:
        out["timer_by_id"] = [c.outcome for c in sim.calls("get_order_by_id")]
        out["timer_mutations"] = [c.name for c in sim.calls(kind="mutating")]
        out["triggered_after_timer"] = ctx.guards["NVDA"].triggered
        sent: list[list[Decimal]] = []
        for _ in range(4):
            sim.reset_call_log()
            sim.advance(2)
            tick(ctx, "100.00")
            sent.append([Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")])
        out["sent"] = sent
        out["limit_end"] = sim.inspect_order(limit.id).status.value
        out["pos_end"] = abs(_position_qty(sim, "NVDA"))

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=3600.0,
        trade_updates=True,
        script={1: breach_and_fill, 2: rebounds},
    )
    assert out["deferred"] is True and out["breach_mutations"] == 0
    assert out["timer_by_id"] == ["fault:404" if by_id == "missing_404" else "ok"]
    assert out["timer_mutations"] == [] and out["triggered_after_timer"] is False
    assert out["sent"] == [[Decimal("50")], [], [], []]
    assert out["limit_end"] == "canceled"
    assert out["pos_end"] == Decimal("50")  # auto-fill off: the exit is working


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("replacement_event", ["before_breach", "after_breach"])
@pytest.mark.parametrize("first_page", ["saturated", "unreadable"])
def test_supervisor_r14_p1_3_pending_successor_404_never_cancels_owner_orders(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    replacement_event: str,
    first_page: str,
) -> None:
    # R14 P1-3 (supervisor): the guard ratchets owner stop A50 into B50 (pending_new) with the
    # owner's L50 working; the broker completes B. The replacement event reaches the trade-update
    # stream before or after the 94/106 breach print, whose status read gets B's by-ID 404 and a
    # saturated or unreadable page. No order is cancelled and nothing is sent; the next print
    # confirms B, which owns the trigger.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("95"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    out: dict[str, Any] = {}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        guard = ctx.guards["NVDA"]
        guard.last_exit_check = 0.0
        guard.checked = 0.0
        ctx.sip.deliver("NVDA", target)

    def drive(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        sim.auto_fill = False
        guard.child = execution._normalize_broker_stop_child(
            sim.inspect_order(order_a.id), symbol="NVDA", exit_side="sell" if sign > 0 else "buy"
        )
        tick(ctx, "101.00")
        out["ratchet_status"] = guard.child.status.value if guard.child is not None else ""
        b_id = str(getattr(guard.child, "id", "") or "")
        sim.complete_replace(order_a.id)
        replaced_a = sim.inspect_order(order_a.id)
        if replacement_event == "before_breach":
            _emit_r7_trade_update(ctx, "replaced", replaced_a, execution_id="r14-p13-replaced")
        _r14_script_page(sim, monkeypatch, first_page, omit_id=b_id)
        sim.fail_next("get_order_by_id", 404)
        sim.reset_call_log()
        tick(ctx, "94.00")
        out["breach_by_id"] = [c.outcome for c in sim.calls("get_order_by_id")]
        out["breach_mutations"] = [c.name for c in sim.calls(kind="mutating")]
        out["breach_triggered"] = guard.triggered
        out["breach_child"] = str(getattr(guard.child, "id", "") or "") == b_id
        if replacement_event == "after_breach":
            _emit_r7_trade_update(ctx, "replaced", replaced_a, execution_id="r14-p13-replaced")
        sim.reset_call_log()
        sim.advance(2)
        tick(ctx, "94.00")
        out["recovery_mutations"] = [c.name for c in sim.calls(kind="mutating")]
        out["recovery_triggered"] = guard.triggered
        out["orders_end"] = _r14_open(sim, b_id, limit.id)
        out["pos_end"] = abs(_position_qty(sim, "NVDA"))

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=2,
        cadence=3600.0,
        trade_updates=True,
        script={1: drive},
    )
    assert out["ratchet_status"] == "pending_new"
    assert out["breach_by_id"] == ["fault:404"]
    assert out["breach_mutations"] == [] and out["breach_triggered"] is False
    assert out["breach_child"] is True
    assert out["recovery_mutations"] == [] and out["recovery_triggered"] is False
    assert out["orders_end"] == ["new", "new"]
    assert out["pos_end"] == Decimal("100")


# R15 (independent review of 4e1f4ca0, four P1s). LONG prices; a SHORT mirrors them at 100.


def _r15_canceled_own_stop_after_replace_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, reread_page: str
) -> tuple[FaultInjectingAlpacaSim, execution.Guard, str]:
    """Adopt 100 under the guard's own stop A100, cancel A, and race a favourable ratchet.

    The replace gets the broker's 422; its reread gets one by-ID 404 and ``reread_page``.
    """
    sim, _farm, guard, _, _ = _r14_adopt(tmp_path, side)
    own_a = guard.child
    assert own_a is not None and own_a.client_order_id.startswith("stop-")
    a_id = str(own_a.id)
    stale_a = sim.inspect_order(a_id)
    sim.external_cancel(a_id)
    if reread_page in {"stale_complete", "stale_saturated"}:
        _r14_script_page(sim, monkeypatch, reread_page, stale=(stale_a,))
    else:
        _r14_script_page(sim, monkeypatch, reread_page, omit_id=a_id)
    sim.fail_next("get_order_by_id", 404)
    sim.reset_call_log()
    _tick(guard, _mirrored("101", side), "RTH")
    assert [c.outcome for c in sim.calls("replace_order_by_id")] == ["error:422"]
    assert [c.outcome for c in sim.calls("get_order_by_id")] == ["fault:404"]
    assert str(getattr(guard.child, "id", "") or "") == a_id and not guard.triggered
    return sim, guard, a_id


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("reread_page", ["stale_complete", "stale_saturated"])
def test_r15_p1_2a_stale_positive_listing_never_suppresses_the_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, reread_page: str
) -> None:
    # R15 P1-2a: after the replace race, the reread's page still lists A's last working snapshot
    # (complete-looking or saturated) though A is cancelled. That listing contradicts the by-ID
    # 404, so A stays unverified: the first breach reads A once, finds it cancelled and exits 100
    # in that callback. Three breaches two seconds apart send exactly one exit; nothing fills.
    sim, guard, a_id = _r15_canceled_own_stop_after_replace_race(
        tmp_path, monkeypatch, side, reread_page
    )
    assert guard._child_unverified()
    breach = _mirrored("94", side)
    per_callback: list[tuple[int, list[Decimal]]] = []
    for _ in range(3):
        sim.reset_call_log()
        sim.advance(2)
        _tick(guard, breach, "RTH")
        per_callback.append(
            (
                len(sim.calls("get_order_by_id")),
                [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")],
            )
        )
    assert per_callback[0] == (1, [Decimal("100")])
    assert all(not sent for _, sent in per_callback[1:])
    assert guard.triggered and _r14_open(sim, a_id) == ["canceled"]
    exits = [o for o in sim.inspect_orders("open", "NVDA") if o.type is OrderType.MARKET]
    assert [(Decimal(str(o.qty)), Decimal(str(o.filled_qty))) for o in exits] == [
        (Decimal("100"), Decimal("0"))
    ]
    assert abs(_position_qty(sim, "NVDA")) == Decimal("100")  # submitted, not filled


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("spacing", ["200ms", "1200ms"])
def test_r15_p1_2b_frequent_prints_never_postpone_the_verification_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, spacing: str
) -> None:
    # R15 P1-2b: after the replace-race 404, the first breach's read gets another 404 and an
    # incomplete page, so A stays unverified and the breach is held. Later reads all succeed.
    # Natural on_price callbacks every 200 ms (no throttle reset) must still read again once a
    # second has passed since the last read attempt, find A cancelled and exit 100.
    sim, guard, a_id = _r15_canceled_own_stop_after_replace_race(
        tmp_path, monkeypatch, side, "saturated"
    )
    anchor_sec = int(time.monotonic()) + 1000
    step_ns = 200_000_000 if spacing == "200ms" else 1_200_000_000
    elapsed_ns = 0
    # Derive each timestamp from integer nanoseconds relative to a whole-second anchor so
    # repeated sub-second steps never drift below 1.0 s across runner monotonic magnitudes.
    monkeypatch.setattr(
        execution.time,
        "monotonic",
        lambda: (anchor_sec * 1_000_000_000 + elapsed_ns) / 1_000_000_000,
    )
    breach = _mirrored("94", side)
    _r14_script_page(sim, monkeypatch, "saturated", omit_id=a_id)
    sim.fail_next("get_order_by_id", 404)
    reads: list[int] = []
    sent: list[list[Decimal]] = []
    for tick in range(12):
        elapsed_ns = tick * step_ns
        sim.reset_call_log()
        guard.on_price(breach, "RTH")
        reads.append(len(sim.calls("get_order_by_id")))
        sent.append([Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")])
    first_exit = next(i for i, qty in enumerate(sent) if qty)
    assert reads[0] == 1 and sent[0] == []  # the 404 read: held, nothing sent
    assert sent[first_exit] == [Decimal("100")]
    assert sum(1 for qty in sent if qty) == 1
    # The second read comes once a second has passed since the first, not later.
    assert first_exit == (5 if spacing == "200ms" else 1)
    assert sum(reads[:first_exit]) == 1
    assert guard.triggered and _r14_open(sim, a_id) == ["canceled"]
    assert abs(_position_qty(sim, "NVDA")) == Decimal("100")  # submitted, not filled


def _r15_supervise_owner_fill(
    tmp_path: Path,
    side: str,
    *,
    scenario: str,
    by_id: str,
) -> dict[str, Any]:
    """Run the supervisor: one breach deferred to owner stop A50 (L50 working), then a fill.

    ``limit_fill``: A is cancelled unfilled, L50 really fills, and the owner works B20 and L30 on
    the 50 left. ``stop_partial``: A fills 10 and its remainder is cancelled, and the owner works
    B40 next to L50 on the 90 left. The fill event forces the coverage timer, whose by-ID read of
    A is a 404 (complete page) or A's truthful cancelled snapshot. Four rebounds at 100 follow.
    """
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    out: dict[str, Any] = {}

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def breach_and_fill(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        sim.auto_fill = False
        guard.child = execution._normalize_broker_stop_child(
            sim.inspect_order(order_a.id), symbol="NVDA", exit_side="sell" if sign > 0 else "buy"
        )
        sim.reset_call_log()
        tick(ctx, "94.00")
        out["deferred"] = guard.deferred_breach_child_id == str(order_a.id)
        out["breach_mutations"] = len(sim.calls(kind="mutating"))
        if scenario == "limit_fill":
            sim.external_cancel(order_a.id)
            sim.fill(limit.id)
            filled_order = sim.inspect_order(limit.id)
            out["owner_orders"] = [
                sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=20)).id,
                sim.submit_order(_owner_limit(side, 30)).id,
            ]
            event, held = "fill", 50
        else:
            sim.fill_partial(order_a.id, 10, px("99.90"))
            sim.external_cancel(order_a.id)
            filled_order = sim.inspect_order(order_a.id)
            out["owner_orders"] = [
                sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=40)).id,
                limit.id,
            ]
            event, held = "partial_fill", 90
        out["held_before"] = abs(_position_qty(sim, "NVDA"))
        if by_id == "missing_404":
            sim.fail_next("get_order_by_id", 404)
        sim.reset_call_log()
        _emit_r7_trade_update(
            ctx, event, filled_order, position_qty=held * sign, execution_id="r15-fill"
        )

    def rebounds(ctx: SimpleNamespace) -> None:
        out["timer_by_id"] = [c.outcome for c in sim.calls("get_order_by_id")]
        out["timer_mutations"] = [c.name for c in sim.calls(kind="mutating")]
        sent: list[list[Decimal]] = []
        cancels: list[int] = []
        for _ in range(4):
            sim.reset_call_log()
            sim.advance(2)
            tick(ctx, "100.00")
            sent.append([Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")])
            cancels.append(len(sim.calls("cancel_order_by_id")))
        out["sent"] = sent
        out["cancels"] = cancels
        out["triggered"] = ctx.guards["NVDA"].triggered
        out["owner_end"] = _r14_open(sim, *out["owner_orders"])
        out["held_end"] = abs(_position_qty(sim, "NVDA"))
        exits = [
            o
            for o in sim.inspect_orders("all", "NVDA")
            if str(o.client_order_id or "").startswith(execution._HARNESS_EXIT_PREFIX)
        ]
        out["exit_filled"] = [Decimal(str(o.filled_qty)) for o in exits]

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=3600.0,
        trade_updates=True,
        script={1: breach_and_fill, 2: rebounds},
    )
    assert out["deferred"] is True and out["breach_mutations"] == 0
    assert out["timer_by_id"] == ["fault:404" if by_id == "missing_404" else "ok"]
    assert out["timer_mutations"] == []
    return out


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("by_id", ["missing_404", "canceled_snapshot"])
def test_supervisor_r15_p1_3_owner_limit_fill_is_never_taken_for_the_stops_fill(
    tmp_path: Path, side: str, by_id: str
) -> None:
    # R15 P1-3: A50 is cancelled unfilled and the owner's L50 fills; B20 and L30 then work on the
    # 50 left. The limit's fill event reaches the guard before the forced coverage pass, so the
    # smaller position is the limit's, not A's: neither a 404 + complete page nor A's cancelled
    # snapshot releases the owner's orders. Four rebounds leave B20/L30 working, with no exit.
    out = _r15_supervise_owner_fill(tmp_path, side, scenario="limit_fill", by_id=by_id)
    assert out["held_before"] == Decimal("50")
    assert out["sent"] == [[], [], [], []] and out["cancels"] == [0, 0, 0, 0]
    assert out["triggered"] is False
    assert out["owner_end"] == ["new", "new"]
    assert out["held_end"] == Decimal("50") and out["exit_filled"] == []


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("by_id", ["canceled_snapshot", "missing_404"])
def test_supervisor_r15_p1_4_partial_stop_fill_keeps_the_breach_for_the_residual(
    tmp_path: Path, side: str, by_id: str
) -> None:
    # R15 P1-4: A50 fills 10 and its remainder is cancelled; the matching partial_fill event is
    # delivered and the owner works B40 next to L50 on the 90 left. A's truthful cancelled
    # snapshot (filled_qty 10), like a 404 + complete page, keeps the breach A owned, so the
    # rebounds release B40 and then L50 and submit one market exit for the 90 left (not filled).
    out = _r15_supervise_owner_fill(tmp_path, side, scenario="stop_partial", by_id=by_id)
    assert out["held_before"] == Decimal("90")
    assert out["triggered"] is True
    assert out["sent"] == [[Decimal("50")], [], [], []]
    assert out["cancels"][:2] == [1, 0]
    assert out["owner_end"] == ["new", "canceled"]
    assert out["held_end"] == Decimal("90") and out["exit_filled"] == [Decimal("0")]


# R16 (independent review of 4b732bf6, three P1s). LONG prices; a SHORT mirrors them at 100.
# Each test records separately: exits submitted, exit shares the simulator filled (auto-fill is
# off, so none), whole shares still held, and the working native stop cover the book shows.


def _r16_book(sim: FaultInjectingAlpacaSim) -> dict[str, Any]:
    """The simulator's own NVDA state: held shares, working stop cover and exit fills."""
    cover = sum(
        (
            Decimal(str(o.qty)) - Decimal(str(o.filled_qty))
            for o in sim.inspect_orders("open", "NVDA")
            if o.type is OrderType.STOP
        ),
        Decimal("0"),
    )
    exits = [
        o
        for o in sim.inspect_orders("all", "NVDA")
        if str(o.client_order_id or "").startswith(execution._HARNESS_EXIT_PREFIX)
    ]
    return {
        "held": abs(_position_qty(sim, "NVDA")),
        "cover": cover,
        "exit_filled": [Decimal(str(o.filled_qty)) for o in exits],
    }


def _r16_sent(sim: FaultInjectingAlpacaSim) -> list[Decimal]:
    return [
        Decimal(str(c.payload["qty"]))
        for c in sim.calls("submit_order")
        if str(c.payload.get("client_order_id", "")).startswith(execution._HARNESS_EXIT_PREFIX)
    ]


def _r16_stale_book(
    sim: FaultInjectingAlpacaSim, monkeypatch: pytest.MonkeyPatch, stale: Any, allow: list[bool]
) -> None:
    """While ``allow[0]``, every open-order page still lists ``stale`` (A's working snapshot)."""
    real = sim.get_orders

    def book(*args: Any, **kwargs: Any) -> Any:
        page = list(real(*args, **kwargs))
        if allow[0] and not any(str(o.id) == str(stale.id) for o in page):
            page.append(stale)
        return page

    monkeypatch.setattr(sim, "get_orders", book)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("mode", ["canceled_rebuild", "canceled_no_rebuild", "working_rebuild"])
def test_supervisor_r16_p1_1_rebuild_keeps_an_unverified_stop_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, mode: str
) -> None:
    # R16 P1-1: the guard's own stop A100 is cancelled outside the harness; a favourable print's
    # ratchet gets the broker's 422, A's by-ID read a 404, and the page still lists A's working
    # row, so A is unverified. A new one-share AMD position makes the production timer rebuild
    # the guards while the book still lists A. The rebuilt guard keeps A unverified: once the
    # book is truthful, the first breach reads A, finds it cancelled and submits one market 100.
    # Controls: with no rebuild the same happens; a working A (replace refused) survives the
    # rebuild as cover, with no exit.
    sign = 1 if side == "LONG" else -1
    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH", auto_fill=False)
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 * sign, "100")
    request = _owner_stop("NVDA", side, _mirrored("99.90", side), qty=100)
    request.client_order_id = "stop-r16-A"
    order_a = sim.submit_order(request)
    farm, _lane = _live_farm(manifest_dir, sim)
    (adopted,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    assert str(getattr(adopted.child, "id", "")) == str(order_a.id)
    out: dict[str, Any] = {}
    allow_stale = [True]

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = _mirrored(raw, side)
        sim.advance(2)
        sim.set_price("NVDA", target)
        ctx.sip.deliver("NVDA", target)

    def race(ctx: SimpleNamespace) -> None:
        out["guard_before"] = ctx.guards["NVDA"]
        stale_a = sim.inspect_order(order_a.id)
        if mode == "working_rebuild":
            sim.fail_next("replace_order_by_id", 422)
        else:
            sim.external_cancel(order_a.id)
        if mode != "canceled_no_rebuild":
            sim.set_price("AMD", "100")
            sim.open_position("AMD", 1, "100")
        _r16_stale_book(sim, monkeypatch, stale_a, allow_stale)
        sim.reset_call_log()
        sim.fail_next("get_order_by_id", 404)
        tick(ctx, "102")
        guard = ctx.guards["NVDA"]
        out["race_replace"] = [c.outcome for c in sim.calls("replace_order_by_id")]
        out["race_unverified"] = guard._child_unverified()

    def breaches(ctx: SimpleNamespace) -> None:
        allow_stale[0] = False
        guard = ctx.guards["NVDA"]
        out["rebuilt"] = guard is not out["guard_before"]
        out["unverified_after_timer"] = guard._child_unverified()
        out["amd_guarded"] = "AMD" in ctx.guards
        rows = []
        for _ in range(4):
            sim.reset_call_log()
            tick(ctx, "94")
            rows.append(
                (
                    len(sim.calls("get_order_by_id")),
                    _r16_sent(sim),
                    len(sim.calls("cancel_order_by_id")),
                )
            )
        out["rows"] = rows
        out["triggered"] = guard.triggered
        out["a_end"] = _r14_open(sim, order_a.id)
        out.update(_r16_book(sim))

    _run_p3_supervisor(
        tmp_path, sim, session="RTH", ticks=2, cadence=0.0, script={1: race, 2: breaches}
    )
    assert out["race_replace"] in (["error:422"], ["fault:422"])
    assert out["race_unverified"] is True
    assert out["rebuilt"] is (mode != "canceled_no_rebuild")
    assert out["amd_guarded"] is (mode != "canceled_no_rebuild")
    sent = [qty for _, row_sent, _ in out["rows"] for qty in row_sent]
    if mode == "working_rebuild":
        assert sent == [] and out["triggered"] is False
        assert out["a_end"] == ["new"] and out["cover"] == Decimal("100")
        assert out["exit_filled"] == []
    else:
        # The first breach reads A, finds it cancelled and submits the exit in that callback.
        assert out["rows"][0][:2] == (1, [Decimal("100")])
        assert sent == [Decimal("100")] and out["triggered"] is True
        assert out["a_end"] == ["canceled"] and out["cover"] == Decimal("0")
        assert out["exit_filled"] == [Decimal("0")]  # submitted, not filled
        assert out["unverified_after_timer"] is True  # the timer's rebuild read nothing of A
    assert out["held"] == Decimal("100")


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("listing", ["empty", "stale", "working_control", "no_restore_control"])
def test_r16_p1_1_restore_keeps_an_unverified_stop_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, listing: str
) -> None:
    # R16 P1-1 (direct restore): after the replace-race 404 leaves A unverified, a warm restore
    # whose page omits A (``empty``) or still lists its working row (``stale``) keeps A
    # unverified, so the first of four breaches reads A, finds it cancelled and exits 100.
    # Controls: a working A (replace refused) restores as cover with no exit; no restore exits.
    sim, farm, guard, _, _ = _r14_adopt(tmp_path, side)
    own_a = guard.child
    assert own_a is not None
    a_id = str(own_a.id)
    stale_a = sim.inspect_order(a_id)
    if listing == "working_control":
        sim.fail_next("replace_order_by_id", 422)
    else:
        sim.external_cancel(a_id)
    real = sim.get_orders
    pages = [0]

    def page(*args: Any, **kwargs: Any) -> Any:
        pages[0] += 1
        orders = list(real(*args, **kwargs))
        if pages[0] == 1:  # the race's reread: saturated, still listing A
            return _r11_saturated_open_orders(
                orders if listing == "working_control" else [stale_a, *orders]
            )
        if pages[0] == 2 and listing == "stale":  # the restore's page
            return [stale_a, *orders]
        return orders

    monkeypatch.setattr(sim, "get_orders", page)
    sim.fail_next("get_order_by_id", 404)
    clock = _PrintClock(monkeypatch)
    clock.print_at(sim, _mirrored("102", side), 2, guard)
    assert guard._child_unverified()
    unverified_after_restore = True
    if listing != "no_restore_control":
        guard = execution.restore_guards(
            farm, _broker_positions(sim), existing_guards={"NVDA": guard}
        )["NVDA"]
        unverified_after_restore = guard._child_unverified()
    rows = []
    for _ in range(4):
        sim.reset_call_log()
        clock.print_at(sim, _mirrored("94", side), 2, guard)
        rows.append((len(sim.calls("get_order_by_id")), _r16_sent(sim)))
    sent = [qty for _, row_sent in rows for qty in row_sent]
    book = _r16_book(sim)
    if listing == "working_control":
        assert sent == [] and not guard.triggered
        assert _r14_open(sim, a_id) == ["new"] and book["cover"] == Decimal("100")
    else:
        assert rows[0] == (1, [Decimal("100")]) and sent == [Decimal("100")]
        assert guard.triggered and _r14_open(sim, a_id) == ["canceled"]
        assert book["cover"] == Decimal("0")
        assert unverified_after_restore  # no read had settled A since the 404
    assert book["held"] == Decimal("100")
    assert book["exit_filled"] == ([] if listing == "working_control" else [Decimal("0")])


def _r16_supervise_straddle(
    tmp_path: Path, side: str, *, scenario: str, timing: str
) -> dict[str, Any]:
    """One breach deferred to owner stop A50 on 100 held (owner L50 working), then fills.

    ``limit_fill``: A is cancelled unfilled, L50 really fills, and the owner works B20 and L30 on
    the 50 left. ``mixed``: L fills 20, then A fills 10 and its remainder is cancelled, and the
    owner works B40 next to L's 30 on the 70 left. The coverage timer reads A by ID (``*404``: a
    404 with a complete page; ``truthful``: A's cancelled snapshot). ``late``: the delayed fill
    notice (L's for ``limit_fill``, A's for ``mixed``) is queued only after the timer, before the
    first of four rebounds at 100; ``late_warm`` adds a warm restore first; ``early`` queues every
    notice before the timer. ``mixed`` always queues L's notice before the timer.
    """
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH", auto_fill=False)
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 * sign, "100")
    order_a = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50))
    limit = sim.submit_order(_owner_limit(side, 50))
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    out: dict[str, Any] = {}
    notices: dict[str, tuple[str, Any, int]] = {}

    def emit(ctx: SimpleNamespace, key: str) -> None:
        event, order, held = notices[key]
        _emit_r7_trade_update(
            ctx, event, order, position_qty=held * sign, execution_id=f"r16-{key}"
        )

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.advance(2)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def breach_and_fills(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        guard.child = execution._normalize_broker_stop_child(
            sim.inspect_order(order_a.id), symbol="NVDA", exit_side="sell" if sign > 0 else "buy"
        )
        sim.reset_call_log()
        tick(ctx, "94")
        out["deferred"] = guard.deferred_breach_child_id == str(order_a.id)
        out["breach_mutations"] = len(sim.calls(kind="mutating"))
        if scenario == "mixed":
            sim.fill_partial(limit.id, 20, price=px("103"))
            notices["L"] = ("partial_fill", sim.inspect_order(limit.id), 80)
            sim.fill_partial(order_a.id, 10, price=px("99.90"))
            notices["A"] = ("partial_fill", sim.inspect_order(order_a.id), 70)
            sim.external_cancel(order_a.id)
            owner_b = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=40))
            out["owner"] = {"B": owner_b.id, "L": limit.id}
            emit(ctx, "L")
            if timing == "early_404":
                emit(ctx, "A")
        else:
            sim.external_cancel(order_a.id)
            sim.fill(limit.id, price=px("103"))
            notices["L"] = ("fill", sim.inspect_order(limit.id), 50)
            owner_b = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=20))
            owner_l30 = sim.submit_order(_owner_limit(side, 30))
            out["owner"] = {"B": owner_b.id, "L30": owner_l30.id}
            if timing == "early_404":
                emit(ctx, "L")
        if timing != "truthful":
            sim.fail_next("get_order_by_id", 404)
        sim.reset_call_log()

    def rebounds(ctx: SimpleNamespace) -> None:
        out["timer_by_id_a"] = [
            c.outcome
            for c in sim.calls("get_order_by_id")
            if c.path.rsplit("/", 1)[-1] == str(order_a.id)
        ]
        if timing == "late_warm_404":
            live = ctx.guards  # the supervisor's own dict; the patched restore rebinds ctx's
            restored = execution.restore_guards(
                ctx.farm, _broker_positions(sim), existing_guards=live
            )
            assert restored["NVDA"] is not live["NVDA"]
            live["NVDA"] = restored["NVDA"]
            ctx.guards = live
            out["warm_kept"] = (
                restored["NVDA"].deferred_breach_child_id == str(order_a.id),
                # R17: the carried breach is latched (gone) or still pending its stop's own
                # evidence; either way the restore keeps it.
                restored["NVDA"].deferred_breach_stop_gone
                or restored["NVDA"].deferred_breach_owner_pending,
            )
        if timing != "early_404":
            emit(ctx, "A" if scenario == "mixed" else "L")
        names = {str(v): k for k, v in out["owner"].items()}
        rows = []
        for _ in range(4):
            sim.reset_call_log()
            tick(ctx, "100")
            rows.append(
                (
                    _r16_sent(sim),
                    [
                        names.get(c.path.rsplit("/", 1)[-1], "?")
                        for c in sim.calls("cancel_order_by_id")
                        if c.outcome == "ok"
                    ],
                )
            )
        out["rows"] = rows
        out["triggered"] = ctx.guards["NVDA"].triggered
        out["owner_end"] = {k: _r14_open(sim, v)[0] for k, v in out["owner"].items()}
        out.update(_r16_book(sim))

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach_and_fills, 2: rebounds},
    )
    assert out["deferred"] is True and out["breach_mutations"] == 0
    assert out["timer_by_id_a"] == ["ok" if timing == "truthful" else "fault:404"]
    return out


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("timing", ["late_404", "late_warm_404", "early_404", "truthful"])
def test_supervisor_r16_p1_2_late_owner_limit_notice_never_releases_owner_orders(
    tmp_path: Path, side: str, timing: str
) -> None:
    # R16 P1-2: A50 is cancelled unfilled and the owner's L50 fills; B20 and L30 then work on
    # the 50 left. The timer sees A missing by ID with 50 held before L's notice arrives, which
    # comes only before the first rebound (with or without a warm restore in between). L's 50
    # explains the whole fall, so the inference that A filled is withdrawn: four rebounds cancel
    # nothing and submit nothing, and B20/L30 stay working. Controls: L's notice before the
    # timer, or A's truthful cancelled zero-fill snapshot, give the same.
    out = _r16_supervise_straddle(tmp_path, side, scenario="limit_fill", timing=timing)
    assert out["rows"] == [([], [])] * 4 and out["triggered"] is False
    assert out["owner_end"] == {"B": "new", "L30": "new"}
    assert out["held"] == Decimal("50") and out["cover"] == Decimal("20")
    assert out["exit_filled"] == []
    if timing == "late_warm_404":  # the restore carried the inference, L's notice withdrew it
        assert out["warm_kept"] == (True, True)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("timing", ["late_404", "late_warm_404", "early_404", "truthful"])
def test_supervisor_r16_p1_3_partial_stop_fill_beside_a_foreign_fill_keeps_the_breach(
    tmp_path: Path, side: str, timing: str
) -> None:
    # R16 P1-3: L fills 20 (80 held), then A fills 10 (70 held) and its remainder is cancelled;
    # the owner works B40 beside L's 30. L's notice reaches the timer, A's (``late*``) only before
    # the first rebound. L's 20 explains only part of the 30-share fall, so A keeps its breach
    # (and A's late notice confirms it): the first rebound cancels B40, the second L30 and submits
    # one market 70 (not filled). Controls: both notices before the timer, or A's truthful
    # cancelled snapshot with filled_qty 10, give the same.
    out = _r16_supervise_straddle(tmp_path, side, scenario="mixed", timing=timing)
    assert out["triggered"] is True
    assert out["rows"] == [([Decimal("30")], ["L"]), ([], []), ([], []), ([], [])]
    assert out["owner_end"] == {"B": "new", "L": "canceled"}
    assert out["held"] == Decimal("70") and out["cover"] == Decimal("40")
    assert out["exit_filled"] == [Decimal("0")]  # submitted, not filled
    if timing == "late_warm_404":  # the restore carried the ended stop's breach
        assert out["warm_kept"] == (True, True)


# R17 (independent review of a87cbf00, three P1s). LONG prices; a SHORT mirrors them at 100.
# One breach at 94 defers to owner stop A50 (owner limit L50 working); then real fills, a timer
# pass whose by-ID read of A is a 404 (or A's truthful snapshot), queued notices and four rebounds
# at 100. Per rebound the simulator's own state is recorded separately: exits submitted, owner
# orders cancelled, exit shares filled (auto-fill is off), whole shares held and working stop cover.

_R17_CASES = {
    # P1-1 (50 held): A cancelled unfilled, L50 fills, owner B20 + L30 work on the 50 left.
    "limit_after_one": "limit",  # L's notice after the first rebound, before the second
    "limit_before_one": "limit",  # control: L's notice before the first rebound
    "limit_truth": "limit",  # control: A's truthful cancelled zero-fill snapshot, late notice
    # P1-2 (65 held): L filled 20 before the breach (80 held); after it L fills 5 more (one
    # cumulative 25), A fills 10 and is cancelled; owner B40 works beside L's 25.
    "span": "span",  # L's cumulative notice before the timer, A's before the first rebound
    "span_new_limit": "span",  # control: a fresh limit ID for the 30, so its notice states 5
    "span_truth": "span",  # control: A's truthful cancelled snapshot stating filled_qty 10
    "span_confirmed": "span",  # control: A's own notice already queued at the timer
    # P1-3 (70 held): L fills 20 (80), A fills 10 (70) and is cancelled; owner B40 beside L30.
    "old_notice_first": "mixed",  # both notices after the timer, in fill order: L (80), then A
    "own_notice_first": "mixed",  # control: A's notice first, then L's
    "same_notice_twice": "mixed",  # control: L's notice twice before the timer, A's after it
}


def _r17_supervise_fill_window(tmp_path: Path, side: str, case: str) -> dict[str, Any]:
    kind = _R17_CASES[case]
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH", auto_fill=False)
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 * sign, "100")
    orders: dict[str, Any] = {
        "A": sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=50)),
        "L": sim.submit_order(_owner_limit(side, 50)),
    }
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    if kind == "span":
        sim.fill_partial(orders["L"].id, 20, price=px("103"))
        if case == "span_new_limit":
            sim.external_cancel(orders["L"].id)
            orders["L"] = sim.submit_order(_owner_limit(side, 30))
    held = {"limit": 50, "span": 65, "mixed": 70}[kind]
    out: dict[str, Any] = {"breach_whole": 80 if kind == "span" else 100, "rows": []}
    notices: dict[str, tuple[str, Any, int]] = {}

    def emit(ctx: SimpleNamespace, key: str) -> None:
        event, order, position = notices[key]
        _emit_r7_trade_update(
            ctx, event, order, position_qty=position * sign, execution_id=f"r17-{key}"
        )

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        target = px(raw)
        sim.advance(2)
        sim.set_price("NVDA", target)
        ctx.guards["NVDA"].last_exit_check = 0.0
        ctx.sip.deliver("NVDA", target)

    def names() -> dict[str, str]:
        return {str(o.id): k for k, o in orders.items()}

    def sample(ctx: SimpleNamespace) -> dict[str, Any]:
        tags = names()
        row = {
            "sent": _r16_sent(sim),
            "cancelled": [
                tags.get(c.path.rsplit("/", 1)[-1], "?")
                for c in sim.calls("cancel_order_by_id")
                if c.outcome == "ok"
            ],
            "by_id_a": len(
                [
                    c
                    for c in sim.calls("get_order_by_id")
                    if c.path.rsplit("/", 1)[-1] == str(orders["A"].id)
                ]
            ),
            "triggered": ctx.guards["NVDA"].triggered,
        }
        row.update(_r16_book(sim))
        sim.reset_call_log()
        return row

    def breach_and_fills(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        sim.reset_call_log()
        tick(ctx, "94")
        out["deferred"] = guard.deferred_breach_child_id == str(orders["A"].id)
        out["deferred_whole"] = guard.deferred_breach_position_qty
        out["breach"] = sample(ctx)
        if kind == "limit":
            sim.external_cancel(orders["A"].id)
            sim.fill(orders["L"].id, price=px("103"))
            notices["L"] = ("fill", sim.inspect_order(orders["L"].id), 50)
            orders["B"] = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=20))
            orders["L30"] = sim.submit_order(_owner_limit(side, 30))
        else:
            sim.fill_partial(orders["L"].id, 5 if kind == "span" else 20, price=px("103"))
            notices["L"] = ("partial_fill", sim.inspect_order(orders["L"].id), held + 10)
            sim.fill_partial(orders["A"].id, 10, price=px("99.90"))
            notices["A"] = ("partial_fill", sim.inspect_order(orders["A"].id), held)
            sim.external_cancel(orders["A"].id)
            orders["B"] = sim.submit_order(_owner_stop("NVDA", side, px("99.90"), qty=40))
            if kind == "span" or case == "same_notice_twice":
                emit(ctx, "L")
            if case == "span_confirmed":
                emit(ctx, "A")
            if case == "same_notice_twice":
                emit(ctx, "L")
        if not case.endswith("_truth"):
            sim.fail_next("get_order_by_id", 404)
        sim.reset_call_log()

    def rebounds(ctx: SimpleNamespace) -> None:
        out["timer_by_id_a"] = [
            c.outcome
            for c in sim.calls("get_order_by_id")
            if c.path.rsplit("/", 1)[-1] == str(orders["A"].id)
        ]
        out["timer"] = sample(ctx)
        if case == "limit_before_one":
            emit(ctx, "L")
        elif case == "own_notice_first":
            emit(ctx, "A")
            emit(ctx, "L")
        elif case == "old_notice_first":
            emit(ctx, "L")
            emit(ctx, "A")
        elif kind != "limit" and case != "span_confirmed":
            emit(ctx, "A")
        for i in range(4):
            if i == 1 and case in ("limit_after_one", "limit_truth"):
                emit(ctx, "L")
            tick(ctx, "100")
            out["rows"].append(sample(ctx))
        out["owner_end"] = {
            k: sim.inspect_order(o.id).status.value for k, o in orders.items() if k != "A"
        }

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach_and_fills, 2: rebounds},
    )
    assert out["deferred"] is True and out["deferred_whole"] == out["breach_whole"]
    assert out["breach"]["sent"] == [] and out["breach"]["cancelled"] == []
    assert out["timer_by_id_a"] == ["ok" if case.endswith("_truth") else "fault:404"]
    assert out["timer"]["sent"] == [] and out["timer"]["cancelled"] == []
    return out


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", ["limit_after_one", "limit_before_one", "limit_truth"])
def test_supervisor_r17_p1_1_owner_orders_survive_a_late_limit_notice_after_a_rebound(
    tmp_path: Path, side: str, case: str
) -> None:
    # R17 P1-1: A50 is cancelled unfilled and L50 fills; B20 and L30 work on the 50 left. The
    # timer sees A missing by ID with 50 held before any notice. That is not A's fill: the first
    # rebound re-reads A (cancelled, nothing filled) and drops the breach, so no rebound cancels
    # B20 or L30 or submits an exit, whether L's notice comes after the first rebound, before it,
    # or (control) A's truthful zero-fill snapshot reaches the timer.
    out = _r17_supervise_fill_window(tmp_path, side, case)
    rows = out["rows"]
    assert (out["timer"]["held"], out["timer"]["cover"]) == (Decimal("50"), Decimal("20"))
    assert [r["sent"] for r in rows] == [[], [], [], []]
    assert [r["cancelled"] for r in rows] == [[], [], [], []]
    assert not any(r["triggered"] for r in rows)
    assert out["owner_end"] == {"L": "filled", "B": "new", "L30": "new"}
    assert [(r["held"], r["cover"]) for r in rows] == [(Decimal("50"), Decimal("20"))] * 4
    assert rows[-1]["exit_filled"] == []
    if case == "limit_after_one":
        # The first rebound's only order effect is one by-ID read of A (cancelled, no fill).
        assert [r["by_id_a"] for r in rows] == [1, 0, 0, 0]


# R18 (independent review of 4c03d3c5, three P1s). LONG prices; a SHORT mirrors them at 100.
# One breach at 94 defers to owner stop A50 on 100 held (owner limit L50 working). Per sample the
# simulator's own state is recorded separately: seconds since the timer (the supervisor's clock),
# exits submitted, owner orders cancelled, exit shares filled (auto-fill off), whole shares held
# and working stop cover. A limit reserves shares but is not stop cover.

_R18_PENDING_CASES = {
    # P1-1: A really fills 50; every by-ID read of A answers 404 and its notice never comes.
    "zero_cover": "a_fill",  # L50 stays working: 50 held, no stop cover
    "partial_cover": "a_fill",  # L cancelled; owner B20 + limit R30 on the 50 left
    "full_cover": "a_fill",  # control: L cancelled; owner B50 covers all 50
    "owner_limit": "l_fill",  # control: A cancelled unfilled, L50 fills (notice), B20 + R30
    "recovered_read": "a_fill",  # control: the by-ID service recovers before rebound 9
    # P1-2: A is replaced by S50 (settled link), S really fills 50; A's timer read is a 404.
    "chain_read_only": "s_fill",  # later reads of A answer replaced (replaced_by S); no notice
    "chain_notice_after_read": "s_fill",  # ... and S's notice comes after the first reread
    "chain_notice_first": "s_fill",  # control: S's notice before the first reread
    "chain_no_fill": "s_cancel",  # control: S cancelled unfilled, L50 fills, B20 + R30
}


def _r18_adopt(tmp_path: Path, side: str) -> tuple[FaultInjectingAlpacaSim, dict[str, Any]]:
    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH", auto_fill=False)
    sim.set_price("NVDA", "100")
    sim.open_position("NVDA", 100 if side == "LONG" else -100, "100")
    orders: dict[str, Any] = {
        "A": sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), qty=50)),
        "L": sim.submit_order(_owner_limit(side, 50)),
    }
    farm, _lane = _live_farm(manifest_dir, sim)
    execution.adopt_unmanaged_broker_positions(farm, {}, session="RTH")
    return sim, orders


def _r18_sampler(
    sim: FaultInjectingAlpacaSim, orders: dict[str, Any], clock: _PrintClock, rows: list[Any]
) -> Callable[[SimpleNamespace, str], dict[str, Any]]:
    start = [clock.now]

    def sample(ctx: SimpleNamespace, label: str) -> dict[str, Any]:
        tags = {str(o.id): k for k, o in orders.items()}
        guard = ctx.guards["NVDA"]
        if label == "timer":
            start[0] = clock.now
        row = {
            "label": label,
            "t": round(clock.now - start[0], 1),
            "sent": _r16_sent(sim),
            "cancelled": [
                tags.get(c.path.rsplit("/", 1)[-1], "?")
                for c in sim.calls("cancel_order_by_id")
                if c.outcome == "ok"
            ],
            "triggered": guard.triggered,
            "pending": guard.deferred_breach_owner_pending,
        }
        row.update(_r16_book(sim))
        rows.append(row)
        sim.reset_call_log()
        return row

    return sample


def _r18_supervise_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> dict[str, Any]:
    kind = _R18_PENDING_CASES[case]
    sign = 1 if side == "LONG" else -1
    sim, orders = _r18_adopt(tmp_path, side)
    clock = _PrintClock(monkeypatch)
    real_by_id = sim.get_order_by_id
    unreadable = {"A": False}

    def by_id(order_id: Any) -> Any:
        if unreadable["A"] and str(order_id) == str(orders["A"].id):
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    monkeypatch.setattr(sim, "get_order_by_id", by_id)
    rows: list[dict[str, Any]] = []
    sample = _r18_sampler(sim, orders, clock, rows)
    notices: dict[str, tuple[str, Any, int]] = {}

    def emit(ctx: SimpleNamespace, key: str) -> None:
        event, order, held = notices[key]
        _emit_r7_trade_update(ctx, event, order, position_qty=held * sign, execution_id=key)

    def tick(ctx: SimpleNamespace, raw: str, seconds: float) -> None:
        clock.advance(sim, seconds)
        target = _mirrored(raw, side)
        sim.set_price("NVDA", target)
        ctx.sip.deliver("NVDA", target)

    def breach_and_fills(ctx: SimpleNamespace) -> None:
        sim.reset_call_log()
        tick(ctx, "94", 2)
        out["deferred"] = ctx.guards["NVDA"].deferred_breach_child_id == str(orders["A"].id)
        sample(ctx, "breach")
        if kind in ("s_fill", "s_cancel"):
            orders["S"] = sim.replace_order_by_id(
                orders["A"].id, ReplaceOrderRequest(qty=50, client_order_id="owner-r18-S")
            )
            sim.complete_replace(orders["A"].id)
            out["linked"] = str(sim.inspect_order(orders["A"].id).replaced_by) == str(
                orders["S"].id
            )
        if kind == "a_fill":
            sim.fill(orders["A"].id, price=_mirrored("99.90", side))
            if case in ("partial_cover", "full_cover"):
                sim.external_cancel(orders["L"].id)
                qty = 20 if case == "partial_cover" else 50
                orders["B"] = sim.submit_order(
                    _owner_stop("NVDA", side, _mirrored("99.90", side), qty=qty)
                )
                if qty < 50:
                    orders["R"] = sim.submit_order(_owner_limit(side, 50 - qty))
        elif kind == "s_fill":
            sim.fill(orders["S"].id, price=_mirrored("99.90", side))
            notices["S"] = ("fill", sim.inspect_order(orders["S"].id), 50)
        else:  # l_fill, s_cancel: the stop ends unfilled and the owner's limit fills
            sim.external_cancel(orders["S" if kind == "s_cancel" else "A"].id)
            sim.fill(orders["L"].id, price=_mirrored("103", side))
            notices["L"] = ("fill", sim.inspect_order(orders["L"].id), 50)
            orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
            orders["R"] = sim.submit_order(_owner_limit(side, 30))
        unreadable["A"] = True
        sim.reset_call_log()

    def rebounds(ctx: SimpleNamespace) -> None:
        sample(ctx, "timer")
        if kind in ("l_fill", "s_cancel"):
            emit(ctx, "L")
        if case == "chain_notice_first":
            emit(ctx, "S")
        if kind in ("s_fill", "s_cancel") and case != "chain_notice_first":
            unreadable["A"] = False  # A now reads truthfully: replaced by S, nothing filled
        for i in range(16):
            if i == 1 and case == "chain_notice_after_read":
                emit(ctx, "S")
            if i == 8 and case == "recovered_read":
                unreadable["A"] = False
            tick(ctx, "100", 0.2 if i < 12 else 2)
            sample(ctx, f"rebound{i + 1}")

    out: dict[str, Any] = {"rows": rows}
    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach_and_fills, 2: rebounds},
    )
    assert out["deferred"] is True and rows[0]["sent"] == [] and rows[0]["cancelled"] == []
    assert out.get("linked", True) is True
    assert rows[1]["sent"] == [] and rows[1]["cancelled"] == []  # the timer itself acts on nothing
    out["sent"] = [(r["label"], q) for r in rows for q in r["sent"]]
    out["cancelled"] = [(r["label"], name) for r in rows for name in r["cancelled"]]
    return out


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(
    "case", ["zero_cover", "partial_cover", "full_cover", "owner_limit", "recovered_read"]
)
def test_supervisor_r18_p1_1_an_unreadable_filled_stop_never_strands_an_uncovered_residual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R18 P1-1: A really fills 50 after the breach; every by-ID read of A answers 404 and its
    # notice never comes. After three paced (1/s) unanswered reads, the 50 held without full
    # working stop cover (none, or B20 beside limit R30) are exited: one market 50 (not filled).
    # Controls: an owner B50 covering all 50 keeps every order and sends nothing; when A was
    # cancelled unfilled and L's notice explains the fall, nothing is sent and no owner order is
    # cancelled; a by-ID service that recovers reads A's fill and sends the same market 50.
    out = _r18_supervise_pending(tmp_path, monkeypatch, side, case)
    rows = out["rows"]
    last = rows[-1]
    assert last["held"] == Decimal("50")
    if case in ("full_cover", "owner_limit"):
        assert out["sent"] == [] and out["cancelled"] == []
        assert last["cover"] == (Decimal("50") if case == "full_cover" else Decimal("20"))
        assert last["exit_filled"] == []
        return
    expected_cover = Decimal("20") if case == "partial_cover" else Decimal("0")
    assert [q for _, q in out["sent"]] == [Decimal("50") - expected_cover]
    assert last["exit_filled"] == [Decimal("0")]  # submitted, not filled
    assert last["cover"] == expected_cover and last["triggered"] is True
    latched_at = next(r for r in rows if r["triggered"])
    if case != "recovered_read":
        # The third unanswered read (1/s after the timer) latches the breach by 2.5 s; the exit
        # ladder then releases the owner's orders before the market exit.
        assert latched_at["t"] <= 2.5, latched_at


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize(
    "case", ["chain_read_only", "chain_notice_after_read", "chain_notice_first", "chain_no_fill"]
)
def test_supervisor_r18_p1_2_a_replaced_predecessor_hands_its_breach_to_the_successor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R18 P1-2: A is genuinely replaced by S50, which really fills 50. The timer's read of A is a
    # 404; later reads truthfully answer replaced, nothing filled, replaced_by S. The breach
    # follows the lineage to S: S's fill (read, or its later notice) exits the 50 left with one
    # market 50 (not filled) after cancelling L. Controls: S's notice before the first reread;
    # and S cancelled unfilled while L50 filled, which sends nothing and cancels nothing.
    out = _r18_supervise_pending(tmp_path, monkeypatch, side, case)
    last = out["rows"][-1]
    assert last["held"] == Decimal("50")
    if case == "chain_no_fill":
        assert out["sent"] == [] and out["cancelled"] == []
        assert last["cover"] == Decimal("20") and last["exit_filled"] == []
        return
    assert [q for _, q in out["sent"]] == [Decimal("50")]
    assert [name for _, name in out["cancelled"]] == ["L"]
    assert last["exit_filled"] == [Decimal("0")]  # submitted, not filled
    assert last["cover"] == Decimal("0") and last["triggered"] is True


_R18_SECOND_BREACH_CASES = (
    "repeat_then_fill",  # a second 94 print (A still 404), then A's partial-fill notice
    "fill_then_repeat",  # control: A's notice before the second breach
    "rebound_then_fill",  # control: a rebound instead of the second breach, then A's notice
    "repeat_direct_read",  # control: the second breach reads A truthfully (filled 10)
    "repeat_owner_limit",  # control: A cancelled unfilled, L50 fills (notice), B20 + R30
)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", _R18_SECOND_BREACH_CASES)
def test_supervisor_r18_p1_3_a_second_breach_never_moves_a_pending_obligation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R18 P1-3: A50 really fills 10 and its remainder is cancelled: 90 held, owner B40 beside L50.
    # The timer sees A missing by ID and tracks B, holding A's breach pending. A second breached
    # print (A again 404) must not move the obligation to B: A's own partial-fill notice then
    # settles it, the next rebounds cancel B40 and L50 and submit one market 90 (not filled).
    # Controls: the notice before the second breach, a rebound instead of it, or a truthful read
    # of A on it give the same; an owner-limit fill with A cancelled unfilled sends nothing.
    sign = 1 if side == "LONG" else -1
    sim, orders = _r18_adopt(tmp_path, side)
    clock = _PrintClock(monkeypatch)
    real_by_id = sim.get_order_by_id
    unreadable = [False]

    def by_id(order_id: Any) -> Any:
        if unreadable[0] and str(order_id) == str(orders["A"].id):
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    monkeypatch.setattr(sim, "get_order_by_id", by_id)
    rows: list[dict[str, Any]] = []
    sample = _r18_sampler(sim, orders, clock, rows)
    notice: list[Any] = []

    def emit(ctx: SimpleNamespace) -> None:
        key, event, order, held = notice
        _emit_r7_trade_update(ctx, event, order, position_qty=held * sign, execution_id=key)

    def tick(ctx: SimpleNamespace, raw: str) -> None:
        clock.advance(sim, 2)
        target = _mirrored(raw, side)
        sim.set_price("NVDA", target)
        ctx.sip.deliver("NVDA", target)

    def breach_and_fills(ctx: SimpleNamespace) -> None:
        sim.reset_call_log()
        tick(ctx, "94")
        sample(ctx, "breach")
        if case == "repeat_owner_limit":
            sim.external_cancel(orders["A"].id)
            sim.fill(orders["L"].id, price=_mirrored("103", side))
            notice.extend(["L", "fill", sim.inspect_order(orders["L"].id), 50])
            orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
            orders["R"] = sim.submit_order(_owner_limit(side, 30))
        else:
            sim.fill_partial(orders["A"].id, 10, price=_mirrored("99.90", side))
            notice.extend(["A", "partial_fill", sim.inspect_order(orders["A"].id), 90])
            sim.external_cancel(orders["A"].id)
            orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 40))
        unreadable[0] = True
        sim.reset_call_log()

    deferred_after_second: list[bool] = []

    def second_and_rebounds(ctx: SimpleNamespace) -> None:
        sample(ctx, "timer")
        assert ctx.guards["NVDA"].deferred_breach_child_id == str(orders["A"].id)
        if case == "fill_then_repeat":
            emit(ctx)
        if case == "repeat_direct_read":
            unreadable[0] = False
        tick(ctx, "100" if case == "rebound_then_fill" else "94")
        sample(ctx, "second_print")
        deferred_after_second.append(
            ctx.guards["NVDA"].deferred_breach_child_id == str(orders["A"].id)
            or ctx.guards["NVDA"].triggered
        )
        if case != "fill_then_repeat":
            emit(ctx)
        for i in range(5):
            tick(ctx, "100")
            sample(ctx, f"rebound{i + 1}")

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach_and_fills, 2: second_and_rebounds},
    )
    sent = [q for r in rows for q in r["sent"]]
    cancelled = [name for r in rows for name in r["cancelled"]]
    last = rows[-1]
    if case == "repeat_owner_limit":
        assert sent == [] and cancelled == []
        assert (last["held"], last["cover"]) == (Decimal("50"), Decimal("20"))
        assert last["exit_filled"] == []
        return
    assert sent == [Decimal("50")]
    assert cancelled == ["L"]
    assert (last["held"], last["cover"]) == (Decimal("90"), Decimal("40"))
    assert last["exit_filled"] == [Decimal("0")]  # submitted, not filled
    assert deferred_after_second == [True]  # the second print kept A's obligation


# R19 (independent review of 186d4a04, two P1s). LONG prices; a SHORT mirrors them at 100.
# A pending deferred stop is settled only by its own per-order evidence: its fill notice, a
# by-ID read, or the broker's FILL activities for its lineage beyond the baseline at the breach.
# A position fall, a complete page and another order's cumulative fill never decide ownership.
# Samples record (separately): seconds since the timer, exits submitted, owner orders
# cancelled, exit shares filled (auto-fill off), whole shares held and working stop cover.


def _r19_supervise_origin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    *,
    filled: str,
    cover: int,
    notice: str = "absent",
    page: str = "complete",
    transition: str = "",
) -> dict[str, Any]:
    """One breach defers to A50 (L50 working); then ``filled`` (A or L) really fills 50.

    The other order is cancelled unfilled, owner B``cover`` and limit R``50 - cover`` work on the
    50 left, and every by-ID read of A answers 404. ``notice``: the filled order's notice is
    ``absent``, ``early`` (before print 3), ``late`` (before print 12) or ``verylate`` (print 16);
    ``recover_late`` restores A's by-ID service before print 16. ``page``: ``complete``,
    ``saturated`` throughout, or ``recover`` (complete from print 14). ``transition``:
    ``keep_full``/``release_full`` replace B/R with an owner F50 after the timer, and
    ``release_full`` swaps F50 for a limit Q50 before print 14. 18 prints follow at 100.
    """
    sign = 1 if side == "LONG" else -1
    sim, orders = _r18_adopt(tmp_path, side)
    clock = _PrintClock(monkeypatch)
    real_by_id, real_page = sim.get_order_by_id, sim.get_orders
    ctl = {"missing": False, "saturated": False}

    def by_id(order_id: Any) -> Any:
        if ctl["missing"] and str(order_id) == str(orders["A"].id):
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    def listing(*args: Any, **kwargs: Any) -> Any:
        result = real_page(*args, **kwargs)
        return _r11_saturated_open_orders(list(result)) if ctl["saturated"] else result

    monkeypatch.setattr(sim, "get_order_by_id", by_id)
    monkeypatch.setattr(sim, "get_orders", listing)
    rows: list[dict[str, Any]] = []
    sample = _r18_sampler(sim, orders, clock, rows)
    out: dict[str, Any] = {"rows": rows}

    def tick(ctx: SimpleNamespace, raw: str, seconds: float) -> None:
        clock.advance(sim, seconds)
        target = _mirrored(raw, side)
        sim.set_price("NVDA", target)
        ctx.sip.deliver("NVDA", target)

    def emit(ctx: SimpleNamespace) -> None:
        _emit_r7_trade_update(
            ctx,
            "fill",
            sim.inspect_order(orders[filled].id),
            position_qty=50 * sign,
            execution_id=f"r19-{filled}",
        )

    def breach_and_fill(ctx: SimpleNamespace) -> None:
        sim.reset_call_log()
        tick(ctx, "94", 2)
        out["deferred"] = ctx.guards["NVDA"].deferred_breach_child_id == str(orders["A"].id)
        sample(ctx, "breach")
        sim.external_cancel(orders["L" if filled == "A" else "A"].id)
        sim.fill(orders[filled].id, price=_mirrored("99.90" if filled == "A" else "103", side))
        if cover:
            orders["B"] = sim.submit_order(
                _owner_stop("NVDA", side, _mirrored("99.90", side), qty=cover)
            )
        if cover < 50:
            orders["R"] = sim.submit_order(_owner_limit(side, 50 - cover))
        ctl["missing"] = True
        sim.reset_call_log()

    def prints(ctx: SimpleNamespace) -> None:
        sample(ctx, "timer")
        out["pending_at_timer"] = ctx.guards["NVDA"].deferred_breach_owner_pending
        if transition:
            for key in ("B", "R"):
                if key in orders:
                    sim.external_cancel(orders[key].id)
            orders["F"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 50))
            sim.reset_call_log()
        ctl["saturated"] = page != "complete"
        for i in range(18):
            if transition == "release_full" and i == 13:
                sim.external_cancel(orders["F"].id)
                orders["Q"] = sim.submit_order(_owner_limit(side, 50))
                sim.reset_call_log()
            if (notice, i) in {("early", 2), ("late", 11), ("verylate", 15)}:
                emit(ctx)
            if notice == "recover_late" and i == 15:
                ctl["missing"] = False
            if page == "recover" and i == 13:
                ctl["saturated"] = False
            tick(ctx, "100", 0.2 if i < 12 else 2)
            sample(ctx, f"print{i + 1}")

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach_and_fill, 2: prints},
    )
    assert out["deferred"] is True
    # With an owner stop covering all 50 from the start, the coverage pass adopts it and no
    # pending obligation arises; otherwise the timer leaves A pending.
    assert out["pending_at_timer"] is (cover < 50)
    assert rows[1]["sent"] == [] and rows[1]["cancelled"] == []  # the timer itself acts on nothing
    out["sent"] = [(r["label"], r["t"], q) for r in rows for q in r["sent"]]
    out["cancelled"] = [(r["label"], r["t"], name) for r in rows for name in r["cancelled"]]
    return out


_R19_FOREIGN_CASES = {
    # (cover, notice, page, transition); all with L really filling 50 and A cancelled unfilled
    "zero_cover_no_notice": (0, "absent", "complete", ""),
    "partial_cover_no_notice": (20, "absent", "complete", ""),
    "partial_cover_late_notice": (20, "late", "complete", ""),
    "partial_cover_very_late_notice": (20, "verylate", "complete", ""),
    "partial_cover_read_recovers_late": (20, "recover_late", "complete", ""),
    "partial_cover_page_recovers": (20, "absent", "recover", ""),
    "full_cover_released_later": (20, "absent", "complete", "release_full"),
    "partial_cover_early_notice": (20, "early", "complete", ""),  # control
    "full_cover_kept": (20, "absent", "complete", "keep_full"),  # control
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R19_FOREIGN_CASES))
def test_supervisor_r19_p1_1_an_unrelated_limit_fill_never_releases_owner_protection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R19 P1-1: A50 is cancelled unfilled and the unrelated owner limit L50 really fills; A's
    # by-ID reads keep answering 404 and L's notice is absent or late. The 50-share fall, a
    # complete page and a working-stop shortfall are the same as for a genuine A fill, but none
    # names the order that filled. A's own FILL activities show nothing, so 18 prints cancel no
    # owner order and submit no exit, whatever the cover, notice timing, page or read recovery.
    cover, notice, page, transition = _R19_FOREIGN_CASES[case]
    out = _r19_supervise_origin(
        tmp_path,
        monkeypatch,
        side,
        filled="L",
        cover=cover,
        notice=notice,
        page=page,
        transition=transition,
    )
    last = out["rows"][-1]
    assert out["sent"] == [] and out["cancelled"] == []
    assert last["held"] == Decimal("50") and last["exit_filled"] == []
    expected_cover = {"keep_full": 50, "release_full": 0}.get(transition, cover)
    assert last["cover"] == Decimal(expected_cover)


_R19_GENUINE_CASES = {
    # (cover, page, transition, exit expected); A really fills 50, L cancelled, A reads 404
    "zero_cover": (0, "complete", "", True),
    "partial_cover": (20, "complete", "", True),
    "partial_cover_page_recovers": (20, "recover", "", True),
    "full_cover_released_later": (20, "complete", "release_full", True),
    "full_cover": (50, "complete", "", False),
    "full_cover_kept": (20, "complete", "keep_full", False),
    "partial_cover_page_saturated": (20, "saturated", "", False),
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R19_GENUINE_CASES))
def test_supervisor_r19_p1_1_a_genuine_unreadable_stop_fill_still_exits_the_uncovered_residual(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R19 P1-1 paired controls: A50 really fills 50 and every by-ID read of A answers 404, with
    # no notice. A's own FILL activity (cumulative 50 beyond its 0 at the breach) confirms the
    # fill on the first paced read; the 50 held then exit with one market 50 (not filled) when
    # working stops cover less than 50 on a complete page (at once, or once full cover is
    # withdrawn or the page becomes complete). Full working stop cover, or a page that never
    # shows the cover, keeps every order.
    cover, page, transition, needed = _R19_GENUINE_CASES[case]
    out = _r19_supervise_origin(
        tmp_path, monkeypatch, side, filled="A", cover=cover, page=page, transition=transition
    )
    last = out["rows"][-1]
    assert last["held"] == Decimal("50")
    if not needed:
        assert out["sent"] == [] and out["cancelled"] == []
        assert last["exit_filled"] == []
        return
    expected_cover = Decimal("0") if transition == "release_full" else Decimal(cover)
    assert [q for _, _, q in out["sent"]] == [Decimal("50") - expected_cover]
    assert last["exit_filled"] == [Decimal("0")]  # submitted, not filled
    assert last["cover"] == expected_cover and last["triggered"] is True
    first_cancel_t = out["cancelled"][0][1] if out["cancelled"] else out["sent"][0][1]
    if case in ("zero_cover", "partial_cover"):
        # Within the paced reads after the timer (R19 settles on the first, at 0.2 s).
        assert first_cancel_t <= 2.2
    else:
        assert first_cancel_t >= 6.4  # not before the page or the cover change allows it


_R19_MIXED_CASES = {
    # (L before the breach, A after it, L after it, A's read recovers at print 16)
    "pre10_stop10_limit5": (10, 10, 5, False),
    "pre10_stop10_limit5_read_recovers": (10, 10, 5, True),
    "pre0_stop10_limit5": (0, 10, 5, False),  # control
    "pre10_stop0_limit15": (10, 0, 15, False),  # control: no stop fill
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R19_MIXED_CASES))
def test_supervisor_r19_p1_2_a_cumulative_limit_notice_never_hides_the_stops_fill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R19 P1-2: L filled 10 before the breach (90 held at it). After it A fills 10 and its rest
    # is cancelled, and L fills 5 more; its notice states a cumulative 15 (75 held). Owner B20
    # and limit R55 work. A's by-ID reads answer 404. L's 15 is never set against the 15-share
    # fall: A's own FILL activity (cumulative 10) settles the breach, B20 then R55 are
    # cancelled and one market 75 is submitted (not filled). Controls: no pre-breach L fill
    # (market 85), A's read recovering at print 16, and no A fill at all (nothing sent).
    pre, stop_part, limit_part, recovery = _R19_MIXED_CASES[case]
    sign = 1 if side == "LONG" else -1
    sim, orders = _r18_adopt(tmp_path, side)
    clock = _PrintClock(monkeypatch)
    if pre:
        sim.fill_partial(orders["L"].id, pre, price=_mirrored("103", side))
    before = 100 - pre
    held = before - stop_part - limit_part
    real_by_id = sim.get_order_by_id
    missing = [False]

    def by_id(order_id: Any) -> Any:
        if missing[0] and str(order_id) == str(orders["A"].id):
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    monkeypatch.setattr(sim, "get_order_by_id", by_id)
    rows: list[dict[str, Any]] = []
    sample = _r18_sampler(sim, orders, clock, rows)
    limit_snapshot: list[Any] = []
    out: dict[str, Any] = {}

    def tick(ctx: SimpleNamespace, raw: str, seconds: float) -> None:
        clock.advance(sim, seconds)
        target = _mirrored(raw, side)
        sim.set_price("NVDA", target)
        ctx.sip.deliver("NVDA", target)

    def breach_and_fills(ctx: SimpleNamespace) -> None:
        sim.reset_call_log()
        tick(ctx, "94", 2)
        out["baseline"] = ctx.guards["NVDA"].deferred_breach_position_qty
        sample(ctx, "breach")
        if stop_part:
            sim.fill_partial(orders["A"].id, stop_part, price=_mirrored("99.90", side))
        sim.external_cancel(orders["A"].id)
        sim.fill_partial(orders["L"].id, limit_part, price=_mirrored("103", side))
        limit_snapshot.append(sim.inspect_order(orders["L"].id))
        sim.external_cancel(orders["L"].id)
        orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
        orders["R"] = sim.submit_order(_owner_limit(side, held - 20))
        missing[0] = True
        sim.reset_call_log()

    def prints(ctx: SimpleNamespace) -> None:
        sample(ctx, "timer")
        out["limit_cumulative"] = Decimal(str(limit_snapshot[0].filled_qty))
        _emit_r7_trade_update(
            ctx,
            "partial_fill",
            limit_snapshot[0],
            position_qty=held * sign,
            execution_id="r19-limit",
        )
        for i in range(18):
            if i == 15 and recovery:
                missing[0] = False
            tick(ctx, "100", 0.2 if i < 12 else 2)
            sample(ctx, f"print{i + 1}")

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach_and_fills, 2: prints},
    )
    assert out["baseline"] == Decimal(before)
    assert out["limit_cumulative"] == Decimal(pre + limit_part)
    sent = [q for r in rows for q in r["sent"]]
    cancelled = [name for r in rows for name in r["cancelled"]]
    last = rows[-1]
    assert last["held"] == Decimal(held)
    if not stop_part:
        assert sent == [] and cancelled == []
        assert last["cover"] == Decimal("20") and last["exit_filled"] == []
        return
    assert sent == [Decimal(held - 20)]
    assert cancelled == ["R"]
    assert last["cover"] == Decimal("20") and last["exit_filled"] == [Decimal("0")]


def _r20_sampler(
    sim: FaultInjectingAlpacaSim, orders: dict[str, Any], clock: _PrintClock, rows: list[Any]
) -> Callable[[SimpleNamespace, str], dict[str, Any]]:
    """Per observed callback: market exits submitted and accepted, their actual executions,
    the shares still held, the executable working stop cover and each owner order's status."""
    start = [clock.now]

    def sample(ctx: SimpleNamespace, label: str) -> dict[str, Any]:
        tags = {str(o.id): k for k, o in orders.items()}
        guard = ctx.guards["NVDA"]
        if label == "timer":
            start[0] = clock.now
        exits = [
            c
            for c in sim.calls("submit_order")
            if str(c.payload.get("client_order_id", "")).startswith(execution._HARNESS_EXIT_PREFIX)
        ]
        row = {
            "label": label,
            "t": round(clock.now - start[0], 1),
            "sent": [Decimal(str(c.payload["qty"])) for c in exits],
            "accepted": [Decimal(str(c.payload["qty"])) for c in exits if c.outcome == "ok"],
            "cancelled": [
                tags.get(c.path.rsplit("/", 1)[-1], "?")
                for c in sim.calls("cancel_order_by_id")
                if c.outcome == "ok"
            ],
            "triggered": guard.triggered,
            "pending": guard.deferred_breach_owner_pending,
            "owner": {k: sim.inspect_order(o.id).status.value for k, o in orders.items()},
        }
        row.update(_r16_book(sim))
        rows.append(row)
        sim.reset_call_log()
        return row

    return sample


def _r20_tick(
    ctx: SimpleNamespace,
    sim: FaultInjectingAlpacaSim,
    clock: _PrintClock,
    side: str,
    raw: str,
    seconds: float,
) -> None:
    clock.advance(sim, seconds)
    target = _mirrored(raw, side)
    sim.set_price("NVDA", target)
    ctx.sip.deliver("NVDA", target)


_R20_BASELINE_CASES = {
    # (A's execution before the breach, A's execution after it)
    "pre": (10, 0),
    "post": (0, 10),  # control: the genuine post-breach fill
    "pre_and_post": (10, 10),  # control: a genuine fill behind an earlier one
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("channel", ["activities", "terminal", "notice"])
@pytest.mark.parametrize("case", list(_R20_BASELINE_CASES))
def test_supervisor_r20_p1_1_a_pre_breach_stop_fill_never_counts_as_the_breachs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, channel: str, case: str
) -> None:
    # R20 P1-1: the guard caches A50 at 0 filled; A then really executes 10 before the first
    # breached print (``pre``), so the breach's baseline is stale. After the breach A is
    # cancelled, L fills 10 and is cancelled, and owner B20 and limit R60 work on the 80 held.
    # A's by-ID reads answer 404; its evidence is its FILL activities, its terminal by-ID
    # snapshot from the timer (``terminal``) or its partial-fill notice with no activities
    # (``notice``). A's only execution precedes the breach, so 16 prints cancel nothing and
    # submit no exit: B20 and R60 stay working on all 80. Controls: a genuine A fill of 10
    # after the breach, alone or behind the stale pre-breach 10, cancels B and R and submits one
    # market exit for every share held (accepted, not filled). The refreshed-baseline control
    # is ``test_supervisor_r20_p1_1_a_refreshed_baseline_exits_at_the_breach``.
    pre, post = _R20_BASELINE_CASES[case]
    sign = 1 if side == "LONG" else -1
    held = 100 - pre - post - 10
    sim, orders = _r18_adopt(tmp_path, side)
    clock = _PrintClock(monkeypatch)
    real_by_id, real_get = sim.get_order_by_id, sim.get
    ctl = {"missing": False}

    def by_id(order_id: Any) -> Any:
        if ctl["missing"] and str(order_id) == str(orders["A"].id):
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    def get(path: str, data: Any = None, *args: Any, **kwargs: Any) -> Any:
        result = real_get(path, data, *args, **kwargs)
        return [] if path == "/account/activities/FILL" and channel == "notice" else result

    monkeypatch.setattr(sim, "get_order_by_id", by_id)
    monkeypatch.setattr(sim, "get", get)
    rows: list[dict[str, Any]] = []
    sample = _r20_sampler(sim, orders, clock, rows)
    notices: list[Any] = []
    out: dict[str, Any] = {}

    def breach_and_fills(ctx: SimpleNamespace) -> None:
        sim.reset_call_log()
        if pre:
            clock.advance(sim, 0.1)
            sim.fill_partial(orders["A"].id, pre, price=_mirrored("99.90", side))
            notices.append(sim.inspect_order(orders["A"].id))
        _r20_tick(ctx, sim, clock, side, "94", 2)
        guard = ctx.guards["NVDA"]
        out["deferred"] = guard.deferred_breach_child_id == str(orders["A"].id)
        out["baseline"] = guard.deferred_lineage_filled.get(str(orders["A"].id))
        sample(ctx, "breach")
        clock.advance(sim, 0.1)
        if post:
            sim.fill_partial(orders["A"].id, post, price=_mirrored("99.90", side))
            notices.append(sim.inspect_order(orders["A"].id))
        sim.external_cancel(orders["A"].id)
        sim.fill_partial(orders["L"].id, 10, price=_mirrored("103", side))
        sim.external_cancel(orders["L"].id)
        orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
        orders["R"] = sim.submit_order(_owner_limit(side, held - 20))
        ctl["missing"] = True
        sample(ctx, "after_fills")

    def prints(ctx: SimpleNamespace) -> None:
        sample(ctx, "timer")
        if channel == "terminal":
            ctl["missing"] = False
        if channel == "notice":
            _emit_r7_trade_update(
                ctx, "partial_fill", notices[-1], position_qty=held * sign, execution_id="r20-a"
            )
            sample(ctx, "notice")
        for i in range(16):
            _r20_tick(ctx, sim, clock, side, "100", 0.2 if i < 12 else 2)
            sample(ctx, f"print{i + 1}")

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach_and_fills, 2: prints},
    )
    assert out["deferred"] is True
    assert out["baseline"] == Decimal("0")  # stale: A's pre-breach 10 is not in the cache
    sent = [q for r in rows for q in r["sent"]]
    accepted = [q for r in rows for q in r["accepted"]]
    cancelled = [name for r in rows for name in r["cancelled"]]
    assert all(r["held"] == Decimal(held) for r in rows[1:])  # no exit ever executes
    last = rows[-1]
    if not post:
        assert (sent, cancelled) == ([], [])
        assert all(r["cover"] == Decimal("20") for r in rows[1:])
        assert last["owner"]["B"] in ("new", "accepted") and last["owner"]["R"] in (
            "new",
            "accepted",
        )
        assert last["exit_filled"] == [] and last["triggered"] is False
        return
    assert sent == accepted == [Decimal(held - 20)]
    assert cancelled == ["R"]
    assert last["cover"] == Decimal("20") and last["exit_filled"] == [Decimal("0")]
    assert last["triggered"] is True


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_supervisor_r20_p1_1_a_refreshed_baseline_exits_at_the_breach(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    # R20 P1-1 refreshed-baseline control: the same pre-breach A execution of 10, but the guard
    # reads A again before the breach. A then covers 40 of the 90 held, so the breach is never
    # deferred: it cancels the owner's A and L and submits one market 90 (accepted, not filled).
    sim, orders = _r18_adopt(tmp_path, side)
    clock = _PrintClock(monkeypatch)
    rows: list[dict[str, Any]] = []
    sample = _r20_sampler(sim, orders, clock, rows)
    out: dict[str, Any] = {}

    def refresh_and_breach(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        clock.advance(sim, 0.1)
        sim.fill_partial(orders["A"].id, 10, price=_mirrored("99.90", side))
        guard.fetch()
        out["cached"] = Decimal(str(guard.child.filled_qty))
        sim.reset_call_log()
        _r20_tick(ctx, sim, clock, side, "94", 2)
        out["deferred"] = guard.deferred_breach_child_id
        sample(ctx, "breach")

    def prints(ctx: SimpleNamespace) -> None:
        sample(ctx, "timer")
        for i in range(8):
            _r20_tick(ctx, sim, clock, side, "100", 2)
            sample(ctx, f"print{i + 1}")

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: refresh_and_breach, 2: prints},
    )
    assert out["cached"] == Decimal("10") and out["deferred"] is None
    assert rows[0]["triggered"] is True
    assert [q for r in rows for q in r["sent"]] == [Decimal("90")]
    assert [q for r in rows for q in r["accepted"]] == [Decimal("90")]
    assert sorted(name for r in rows for name in r["cancelled"]) == ["A", "L"]
    assert rows[-1]["held"] == Decimal("90") and rows[-1]["exit_filled"] == [Decimal("0")]
    assert rows[-1]["cover"] == Decimal("0")


_R20_RANK_CASES = {
    # (the order that really fills 50, newer account executions, A's activity service)
    "stop_rank_501": ("A", 500, "visible"),
    "stop_rank_500": ("A", 499, "visible"),  # control: the old boundary
    "stop_rank_1001": ("A", 1000, "visible"),
    "stop_rank_501_page2_down": ("A", 500, "page2_down"),
    "stop_rank_501_delayed": ("A", 500, "delayed"),
    "stop_delayed": ("A", 0, "delayed"),
    "stop_missing": ("A", 0, "missing"),  # limitation: genuinely missing evidence
    "stop_rank_501_missing": ("A", 500, "missing"),  # limitation, with a long feed
    "limit_rank_501": ("L", 500, "visible"),  # owner control
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R20_RANK_CASES))
def test_supervisor_r20_p1_2_the_stops_own_execution_is_reached_behind_newer_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R20 P1-2: after the breach defers to A50, A really fills 50 (L cancelled) and ``newer``
    # unrelated executions follow, so newest first A is at rank ``newer + 1``. A's by-ID reads
    # answer 404; B20 and R30 work on the 50 held. The guard reads the FILL feed oldest first
    # from the breach and resumes after the last row it read, so A's execution is found on the
    # first paced read at any rank (500, 501, 1001), even when every later page fails: B and R
    # are cancelled and one market 50 is submitted (accepted, not filled). Delayed evidence
    # settles once it appears, even behind 500 newer rows. Genuinely missing evidence settles
    # nothing: the breach stays pending and no order is touched. Every paced cycle reads at most
    # five pages. Owner control: L's fill with A cancelled unfilled releases nothing.
    owner, newer, service = _R20_RANK_CASES[case]
    sim, orders = _r18_adopt(tmp_path, side)
    clock = _PrintClock(monkeypatch)
    ids = {k: str(o.id) for k, o in orders.items()}
    real_by_id, real_get = sim.get_order_by_id, sim.get
    ctl = {"missing": False, "hidden": service in ("missing", "delayed")}
    pages: list[dict[str, Any]] = []
    cycle = ["setup"]

    def by_id(order_id: Any) -> Any:
        if ctl["missing"] and str(order_id) == ids["A"]:
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    def get(path: str, data: Any = None, *args: Any, **kwargs: Any) -> Any:
        if path != "/account/activities/FILL":
            return real_get(path, data, *args, **kwargs)
        params = dict(data or {})
        if service == "page2_down" and "page_token" in params:
            sim.fail_next("get_account_activities", 500)
        try:
            raw = real_get(path, data, *args, **kwargs)
        except Exception:
            pages.append({"cycle": cycle[0], "params": params, "rows": None})
            raise
        rows = [r for r in raw if r["order_id"] != ids["A"]] if ctl["hidden"] else raw
        pages.append({"cycle": cycle[0], "params": params, "rows": [r["id"] for r in rows]})
        return rows

    monkeypatch.setattr(sim, "get_order_by_id", by_id)
    monkeypatch.setattr(sim, "get", get)
    rows: list[dict[str, Any]] = []
    sample = _r20_sampler(sim, orders, clock, rows)
    out: dict[str, Any] = {}

    def breach_and_fill(ctx: SimpleNamespace) -> None:
        if newer % 2:
            sim.open_position("SPY", -1, 100)
        sim.reset_call_log()
        _r20_tick(ctx, sim, clock, side, "94", 2)
        out["deferred"] = ctx.guards["NVDA"].deferred_breach_child_id == ids["A"]
        sample(ctx, "breach")
        sim.external_cancel(orders["L" if owner == "A" else "A"].id)
        clock.advance(sim, 0.01)
        sim.fill(orders[owner].id, price=_mirrored("99.90" if owner == "A" else "103", side))
        clock.advance(sim, 0.01)
        for i in range(newer):
            sim.open_position("SPY", 1 if i % 2 == 0 else -1, 100)
        assert sim.inspect_position("SPY") is None
        # Independent truth, newest first and unbounded; never shown to the guard.
        rank, params = 0, {"direction": "desc", "page_size": "100"}
        while "rank" not in out:
            page = real_get("/account/activities/FILL", dict(params))
            for act in page:
                rank += 1
                if act["order_id"] == ids[owner]:
                    out["rank"] = rank
                    break
            params["page_token"] = page[-1]["id"]
        orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
        orders["R"] = sim.submit_order(_owner_limit(side, 30))
        ctl["missing"] = True
        sample(ctx, "after_fill")

    def prints(ctx: SimpleNamespace) -> None:
        sample(ctx, "timer")
        out["pending_at_timer"] = ctx.guards["NVDA"].deferred_breach_owner_pending
        for i in range(18):
            if i == 8 and service == "delayed":
                ctl["hidden"] = False
                out["visible_t"] = rows[-1]["t"]
            cycle[0] = f"print{i + 1}"
            _r20_tick(ctx, sim, clock, side, "100", 0.2 if i < 12 else 2)
            sample(ctx, f"print{i + 1}")
        out["pending_end"] = ctx.guards["NVDA"].deferred_breach_owner_pending

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach_and_fill, 2: prints},
    )
    assert out["deferred"] is True and out["pending_at_timer"] is True
    assert out["rank"] == newer + 1
    per_cycle = Counter(p["cycle"] for p in pages)
    sent = [(r["t"], q) for r in rows for q in r["sent"]]
    accepted = [q for r in rows for q in r["accepted"]]
    cancelled = [name for r in rows for name in r["cancelled"]]
    assert all(r["held"] == Decimal("50") for r in rows[1:])
    last = rows[-1]
    if owner == "L" or service == "missing":
        assert (sent, cancelled) == ([], [])
        assert all(r["cover"] == Decimal("20") for r in rows[1:])
        assert last["exit_filled"] == [] and last["triggered"] is False
        assert out["pending_end"] is True  # nothing of A's own settles it
        assert max(per_cycle.values(), default=0) <= 5  # bounded: five pages per paced cycle
        return
    assert [q for _, q in sent] == accepted == [Decimal("30")]
    assert cancelled == ["R"]
    assert last["cover"] == Decimal("20") and last["exit_filled"] == [Decimal("0")]
    if service == "delayed":
        assert sent[0][0] > out["visible_t"]  # never before the evidence appears
    else:
        assert sent[0][0] <= 2.2  # within the first paced reads after the timer
    assert max(per_cycle.values(), default=0) <= 5  # bounded: five pages per paced cycle


_R20_NOTICE_CASES = {
    # (A's notice, owner book after the timer, open-order page)
    "notice_first_full": ("first", "full", "complete"),
    "notice_late_full": ("late", "full", "complete"),
    "notice_first_full_saturated": ("first", "full", "saturated"),
    "notice_late_full_saturated": ("late", "full", "saturated"),
    "activities_full": ("none", "full", "complete"),  # paired activity-read control
    "notice_first_partial": ("first", "partial", "complete"),  # control: B20 + R30 kept
    "activities_partial": ("none", "partial", "complete"),  # control
    "notice_late_full_released": ("late", "released", "complete"),  # control
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R20_NOTICE_CASES))
def test_supervisor_r20_p1_3_a_delayed_own_notice_keeps_full_working_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R20 P1-3: after the breach defers to A50, A really fills 50 (L cancelled); B20 and R30
    # work and A's by-ID reads answer 404. After the timer the owner replaces B and R with a
    # stop F50 covering all 50 held. A's own fill notice arrives before the first paced read
    # (``first``) or after three prints (``late``), or never (the paired activity read). Notice
    # and activity confirm the same way, through the working-cover check: with F50 working
    # (or a page that cannot show it), no callback cancels an order or submits an exit, and
    # every row after the timer shows 50 held under 50 shares of working stops. Controls: with
    # B20 + R30 kept, B and R are cancelled and one market 50 is submitted (accepted, not
    # filled); once the owner withdraws F50 for a limit Q50, Q is cancelled and the market 50
    # follows, never before the withdrawal.
    notice, book, page = _R20_NOTICE_CASES[case]
    sign = 1 if side == "LONG" else -1
    sim, orders = _r18_adopt(tmp_path, side)
    clock = _PrintClock(monkeypatch)
    real_by_id, real_page = sim.get_order_by_id, sim.get_orders
    ctl = {"missing": False, "saturated": False}

    def by_id(order_id: Any) -> Any:
        if ctl["missing"] and str(order_id) == str(orders["A"].id):
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    def listing(*args: Any, **kwargs: Any) -> Any:
        result = real_page(*args, **kwargs)
        return _r11_saturated_open_orders(list(result)) if ctl["saturated"] else result

    monkeypatch.setattr(sim, "get_order_by_id", by_id)
    monkeypatch.setattr(sim, "get_orders", listing)
    rows: list[dict[str, Any]] = []
    sample = _r20_sampler(sim, orders, clock, rows)
    out: dict[str, Any] = {}

    def emit(ctx: SimpleNamespace) -> None:
        _emit_r7_trade_update(
            ctx,
            "fill",
            sim.inspect_order(orders["A"].id),
            position_qty=50 * sign,
            execution_id="r20-a",
        )
        sample(ctx, "notice")

    def breach_and_fill(ctx: SimpleNamespace) -> None:
        sim.reset_call_log()
        _r20_tick(ctx, sim, clock, side, "94", 2)
        out["deferred"] = ctx.guards["NVDA"].deferred_breach_child_id == str(orders["A"].id)
        sample(ctx, "breach")
        sim.external_cancel(orders["L"].id)
        sim.fill(orders["A"].id, price=_mirrored("99.90", side))
        orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
        orders["R"] = sim.submit_order(_owner_limit(side, 30))
        ctl["missing"] = True
        sample(ctx, "after_fill")

    def prints(ctx: SimpleNamespace) -> None:
        sample(ctx, "timer")
        out["pending_at_timer"] = ctx.guards["NVDA"].deferred_breach_owner_pending
        if book != "partial":
            sim.external_cancel(orders["B"].id)
            sim.external_cancel(orders["R"].id)
            orders["F"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 50))
            sample(ctx, "owner_full_cover")
        ctl["saturated"] = page == "saturated"
        for i in range(18):
            if (notice, i) in {("first", 0), ("late", 3)}:
                emit(ctx)
            if book == "released" and i == 13:
                out["released_t"] = rows[-1]["t"]
                if sim.inspect_order(orders["F"].id).status.value in ("new", "accepted"):
                    sim.external_cancel(orders["F"].id)
                    orders["Q"] = sim.submit_order(_owner_limit(side, 50))
                    sample(ctx, "owner_released")
            _r20_tick(ctx, sim, clock, side, "100", 0.2 if i < 12 else 2)
            sample(ctx, f"print{i + 1}")

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach_and_fill, 2: prints},
    )
    assert out["deferred"] is True and out["pending_at_timer"] is True
    sent = [(r["label"], r["t"], q) for r in rows for q in r["sent"]]
    accepted = [q for r in rows for q in r["accepted"]]
    cancelled = [name for r in rows for name in r["cancelled"]]
    assert all(r["held"] == Decimal("50") for r in rows[1:])  # no exit ever executes
    last = rows[-1]
    if book == "full":
        assert (sent, cancelled) == ([], [])
        covered = rows[rows.index(next(r for r in rows if r["label"] == "owner_full_cover")) :]
        assert all(r["cover"] == Decimal("50") and r["accepted"] == [] for r in covered)
        assert last["owner"]["F"] in ("new", "accepted") and last["exit_filled"] == []
        return
    expected_cover = Decimal("20") if book == "partial" else Decimal("0")
    assert [q for _, _, q in sent] == accepted == [Decimal("50") - expected_cover]
    assert last["cover"] == expected_cover and last["exit_filled"] == [Decimal("0")]
    assert last["triggered"] is True
    if book == "partial":
        assert cancelled == ["R"]
        assert sent[0][1] <= 2.2
        return
    assert cancelled == ["Q"]
    assert sent[0][1] > out["released_t"]  # never while F50 covered every share


def _r21_sampler(
    sim: FaultInjectingAlpacaSim, orders: dict[str, Any], clock: _PrintClock, rows: list[Any]
) -> Callable[[SimpleNamespace, str], dict[str, Any]]:
    """The R20 per-callback ledger plus the guard's pending state and its protection fault."""
    sample = _r20_sampler(sim, orders, clock, rows)

    def record(ctx: SimpleNamespace, label: str) -> dict[str, Any]:
        row = sample(ctx, label)
        guard = ctx.guards["NVDA"]
        row["confirmed"] = guard.deferred_owner_fill_confirmed
        row["fault"] = guard.protection_fault_code
        return row

    return record


def _r21_outcome(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Submitted, accepted and actually filled exits, cancellations in order, end holdings."""
    return {
        "sent": [(r["label"], q) for r in rows for q in r["sent"]],
        "accepted": [q for r in rows for q in r["accepted"]],
        "cancelled": [name for r in rows for name in r["cancelled"]],
        "held": rows[-1]["held"],
        "cover": rows[-1]["cover"],
        "exit_filled": rows[-1]["exit_filled"],
    }


def _r21_supervise(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    setup: Callable[..., None],
    after_timer: Callable[..., None] | None = None,
    *,
    prints: int = 18,
    sampler: Callable[..., Callable[[SimpleNamespace, str], dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """A50 (stop) and L50 (limit) on 100 held; ``setup`` runs at the breach, then the timer.

    ``setup(ctx, sim, orders, clock, ctl, sample, out)`` and ``after_timer(i, ctx, sim, orders,
    clock, ctl, sample, out)`` (before print ``i + 1``; ``i == -1`` right after the timer) script
    the broker. ``ctl``: ``missing`` (A's by-ID reads answer 404), ``hide`` (A's FILL rows are
    withheld) and ``empty`` (the FILL feed returns nothing).
    """
    sim, orders = _r18_adopt(tmp_path, side)
    clock = _PrintClock(monkeypatch)
    real_by_id, real_get, real_page = sim.get_order_by_id, sim.get, sim.get_orders
    ctl = {"missing": False, "hide": False, "empty": False, "saturated": False}

    def by_id(order_id: Any) -> Any:
        if ctl["missing"] and str(order_id) == str(orders["A"].id):
            sim.fail_next("get_order_by_id", 404)
        return real_by_id(order_id)

    def get(path: str, data: Any = None, *args: Any, **kwargs: Any) -> Any:
        result = real_get(path, data, *args, **kwargs)
        if path != "/account/activities/FILL":
            return result
        if ctl["empty"]:
            return []
        if ctl["hide"]:
            return [r for r in result if r["order_id"] != str(orders["A"].id)]
        return result

    def listing(*args: Any, **kwargs: Any) -> Any:
        result = real_page(*args, **kwargs)
        return _r11_saturated_open_orders(list(result)) if ctl["saturated"] else result

    monkeypatch.setattr(sim, "get_order_by_id", by_id)
    monkeypatch.setattr(sim, "get", get)
    monkeypatch.setattr(sim, "get_orders", listing)
    rows: list[dict[str, Any]] = []
    sample = (sampler or _r21_sampler)(sim, orders, clock, rows)
    out: dict[str, Any] = {}

    def breach(ctx: SimpleNamespace) -> None:
        sim.reset_call_log()
        setup(ctx, sim, orders, clock, ctl, sample, out)

    def timer(ctx: SimpleNamespace) -> None:
        sample(ctx, "timer")
        out["pending_at_timer"] = ctx.guards["NVDA"].deferred_breach_owner_pending
        if after_timer is not None:
            after_timer(-1, ctx, sim, orders, clock, ctl, sample, out)
        for i in range(prints):
            if after_timer is not None:
                after_timer(i, ctx, sim, orders, clock, ctl, sample, out)
            _r20_tick(ctx, sim, clock, side, "100", 0.2 if i < 12 else 2)
            sample(ctx, f"print{i + 1}")

    _run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        ticks=3,
        cadence=0.0,
        trade_updates=True,
        script={1: breach, 2: timer},
    )
    return rows, out


def _r21_notice(
    ctx: SimpleNamespace, snapshot: Any, held: int, side: str, event: str, execution_id: str
) -> None:
    _emit_r7_trade_update(
        ctx,
        event,
        snapshot,
        position_qty=held * (1 if side == "LONG" else -1),
        execution_id=execution_id,
    )


_R21_BY_ID_CASES = {
    # (A's fill, A's FILL row withheld until print 9, its notice at print 9, row never shown)
    "partial_row_delayed": ("partial", True, False, False),
    "partial_row_delayed_notice": ("partial", True, True, False),
    "partial_row_never": ("partial", True, False, True),  # adverse: unreconciled, held
    "partial_row_normal": ("partial", False, False, False),  # control
    "full_row_delayed": ("full", True, False, False),
    "full_row_delayed_notice": ("full", True, True, False),
    "full_row_normal": ("full", False, False, False),  # control
    "stale_pre_breach_partial": ("pre", False, False, False),  # adverse: proven history
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R21_BY_ID_CASES))
def test_supervisor_r21_p1_1_a_by_id_fill_before_its_activity_survives_until_reconciled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R21 P1-1: A's truthful by-ID snapshot states a fill above the breach baseline before the
    # FILL feed publishes it. ``partial``: A fills 10 after the breach and is cancelled, L fills
    # 10 and is cancelled, B20 + R60 work on 80. ``full``: A fills 50 (L cancelled), B20 + R30
    # work on 50, and A reads 404 at the timer, then truthfully (``filled_at`` after the breach)
    # from print 1. The snapshot never drops the breach: a completing fill is timed by its own
    # ``filled_at`` (exit at once); a partial waits, pending under
    # ``DEFERRED_STOP_FILL_UNRECONCILED`` with B and R working, until A's row appears (exit
    # then, never before). A row that never appears holds it pending with no order touched.
    # Adverse control: A's only 10 filled before the breach (stale baseline); the newest FILL
    # row before the breach states the same cumulative 10, so it is history: no exit, B20 and
    # R60 stay working.
    fill, delayed, notice, never = _R21_BY_ID_CASES[case]
    held = 50 if fill == "full" else 80

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        if fill == "pre":
            clock.advance(sim, 0.1)
            sim.fill_partial(orders["A"].id, 10, price=_mirrored("99.90", side))
        _r20_tick(ctx, sim, clock, side, "94", 2)
        sample(ctx, "breach")
        clock.advance(sim, 0.1)
        if fill == "full":
            sim.external_cancel(orders["L"].id)
            sim.fill(orders["A"].id, price=_mirrored("99.90", side))
            ctl["missing"] = True
        else:
            if fill == "partial":
                sim.fill_partial(orders["A"].id, 10, price=_mirrored("99.90", side))
            sim.external_cancel(orders["A"].id)
            sim.fill_partial(orders["L"].id, 10, price=_mirrored("103", side))
            sim.external_cancel(orders["L"].id)
        orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
        orders["R"] = sim.submit_order(_owner_limit(side, held - 20))
        ctl["hide"] = delayed
        sample(ctx, "after_fills")

    def after_timer(i, ctx, sim, orders, clock, ctl, sample, out) -> None:
        if i == -1:
            ctl["missing"] = False  # A reads truthfully from here on
        if i == 8 and delayed and not never:
            ctl["hide"] = False
            out["visible_t"] = sample(ctx, "row_published")["t"]
        if i == 8 and notice:
            event = "fill" if fill == "full" else "partial_fill"
            _r21_notice(ctx, sim.inspect_order(orders["A"].id), held, side, event, "r21-a")
            sample(ctx, "notice")

    rows, out = _r21_supervise(tmp_path, monkeypatch, side, setup, after_timer)
    got = _r21_outcome(rows)
    assert all(r["held"] == Decimal(held) for r in rows[1:])  # no exit ever executes
    if fill == "pre" or never:
        assert (got["sent"], got["cancelled"]) == ([], [])
        assert all(r["cover"] == Decimal("20") for r in rows[1:])
        assert rows[-1]["owner"]["B"] == "new" and rows[-1]["owner"]["R"] == "new"
        if never:  # held pending, never dropped, and the fault says why
            assert rows[-1]["pending"] is True
            assert rows[-1]["fault"] == "DEFERRED_STOP_FILL_UNRECONCILED"
        else:
            assert rows[-1]["pending"] is False
            assert rows[-1]["fault"] == "DEFERRED_STOP_ENDED_UNFILLED"
        return
    assert [q for _, q in got["sent"]] == got["accepted"] == [Decimal(held - 20)]
    assert sorted(got["cancelled"]) == ["R"]
    assert got["cover"] == Decimal("20") and got["exit_filled"] == [Decimal("0")]
    first_action = next(r for r in rows if r["cancelled"] or r["sent"])
    if fill == "partial" and delayed:
        before = rows[: rows.index(first_action)]
        assert any(r["fault"] == "DEFERRED_STOP_FILL_UNRECONCILED" for r in before)
        assert all(r["pending"] for r in before if r["label"].startswith("print"))
        assert first_action["t"] >= out["visible_t"]  # never before the row appears
    else:
        assert first_action["label"] == "print1"  # timed by A's own snapshot or row at once


_R21_NOTICE_ORDER_CASES = {
    # (notices after the timer, before print 1, in this order; owner book after the timer)
    "pre_then_post": (("pre", "post"), "partial"),
    "post_then_pre": (("post", "pre"), "partial"),
    "post_only": (("post",), "partial"),  # control
    "pre_only": (("pre",), "partial"),  # adverse: history alone settles nothing
    "pre_then_post_full_cover": (("pre", "post"), "full"),  # adverse: F50 kept
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R21_NOTICE_ORDER_CASES))
def test_supervisor_r21_p1_2_a_delayed_pre_breach_notice_never_hides_a_later_genuine_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R21 P1-2: A filled 10 before the breach (the cache still says 0) and its other 40 after
    # it; L is cancelled, B20 + R30 work on 50, A reads 404 and the FILL feed is empty, so A's
    # notices are the only evidence. Both arrive in the same callback before print 1. Whatever
    # their order, the post-breach notice confirms A's fill: B and R are cancelled and one market
    # 50 is accepted (not filled). Adverse: the pre-breach notice alone confirms nothing (held
    # pending, B and R working); with owner F50 replacing B and R, both notices keep F50.
    notices, book = _R21_NOTICE_ORDER_CASES[case]
    snaps: dict[str, Any] = {}

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        clock.advance(sim, 0.1)
        sim.fill_partial(orders["A"].id, 10, price=_mirrored("99.90", side))
        snaps["pre"] = sim.inspect_order(orders["A"].id)
        _r20_tick(ctx, sim, clock, side, "94", 2)
        sample(ctx, "breach")
        sim.external_cancel(orders["L"].id)
        clock.advance(sim, 0.1)
        sim.fill(orders["A"].id, price=_mirrored("99.90", side))
        snaps["post"] = sim.inspect_order(orders["A"].id)
        orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
        orders["R"] = sim.submit_order(_owner_limit(side, 30))
        ctl["missing"] = ctl["empty"] = True
        sample(ctx, "after_fills")

    def after_timer(i, ctx, sim, orders, clock, ctl, sample, out) -> None:
        if i != -1:
            return
        if book == "full":
            sim.external_cancel(orders["B"].id)
            sim.external_cancel(orders["R"].id)
            orders["F"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 50))
            sample(ctx, "owner_full_cover")
        for which in notices:
            event = "partial_fill" if which == "pre" else "fill"
            held = 90 if which == "pre" else 50
            _r21_notice(ctx, snaps[which], held, side, event, f"r21-{which}")
        sample(ctx, "notices")

    rows, out = _r21_supervise(tmp_path, monkeypatch, side, setup, after_timer, prints=16)
    got = _r21_outcome(rows)
    assert out["pending_at_timer"] is True
    assert all(r["held"] == Decimal("50") for r in rows[1:])
    if "post" not in notices or book == "full":
        assert (got["sent"], got["cancelled"]) == ([], [])
        assert got["exit_filled"] == []
        assert got["cover"] == Decimal("50" if book == "full" else "20")
        assert rows[-1]["pending"] is True
        return
    assert [q for _, q in got["sent"]] == got["accepted"] == [Decimal("30")]
    assert got["cancelled"] == ["R"]
    assert got["cover"] == Decimal("20") and got["exit_filled"] == [Decimal("0")]
    # B20 kept intact; R cancelled and market 30 sent at print 1.
    assert got["sent"][0][0] == "print1"


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("when", ["pre", "post"])
@pytest.mark.parametrize("timing", ["before_timer", "after_timer"])
def test_supervisor_r21_p1_3_a_late_pre_breach_notice_before_the_timer_keeps_owner_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, when: str, timing: str
) -> None:
    # R21 P1-3: A fills 10 before (``pre``) or after (``post``) the breach and is cancelled; L
    # fills 10 and is cancelled; B20 + R60 work on 80. A's partial-fill notice arrives while the
    # guard still tracks A (before the timer), or after the timer. A reads 404 and the FILL feed
    # is empty. The notice is timed against the breach either way: the pre-breach one is history
    # (no exit, B and R working, held pending); the post-breach one confirms and, with 20 of 80
    # under working stops, B then R are cancelled and one market 80 is accepted (not filled).
    snaps: dict[str, Any] = {}

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        clock.advance(sim, 0.1)
        if when == "pre":
            sim.fill_partial(orders["A"].id, 10, price=_mirrored("99.90", side))
            snaps["A"] = sim.inspect_order(orders["A"].id)
        _r20_tick(ctx, sim, clock, side, "94", 2)
        sample(ctx, "breach")
        clock.advance(sim, 0.1)
        if when == "post":
            sim.fill_partial(orders["A"].id, 10, price=_mirrored("99.90", side))
            snaps["A"] = sim.inspect_order(orders["A"].id)
        sim.external_cancel(orders["A"].id)
        sim.fill_partial(orders["L"].id, 10, price=_mirrored("103", side))
        sim.external_cancel(orders["L"].id)
        orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
        orders["R"] = sim.submit_order(_owner_limit(side, 60))
        ctl["empty"] = True
        if timing == "before_timer":
            _r21_notice(ctx, snaps["A"], 90 if when == "pre" else 80, side, "partial_fill", "r21")
            out["in_chain"] = str(ctx.guards["NVDA"].child.id) == str(orders["A"].id)
        ctl["missing"] = True
        sample(ctx, "after_fills")

    def after_timer(i, ctx, sim, orders, clock, ctl, sample, out) -> None:
        if i == -1 and timing == "after_timer":
            _r21_notice(ctx, snaps["A"], 90 if when == "pre" else 80, side, "partial_fill", "r21")
            sample(ctx, "notice")

    rows, out = _r21_supervise(tmp_path, monkeypatch, side, setup, after_timer, prints=16)
    got = _r21_outcome(rows)
    if timing == "before_timer":
        assert out["in_chain"] is True  # the guard still tracked A when the notice arrived
    assert all(r["held"] == Decimal("80") for r in rows[1:])
    if when == "pre":
        assert (got["sent"], got["cancelled"]) == ([], [])
        assert all(r["cover"] == Decimal("20") for r in rows[1:])
        assert rows[-1]["owner"]["B"] == "new" and rows[-1]["owner"]["R"] == "new"
        assert rows[-1]["triggered"] is False and rows[-1]["pending"] is True
        return
    assert [q for _, q in got["sent"]] == got["accepted"] == [Decimal("60")]
    assert got["cancelled"] == ["R"]
    assert got["cover"] == Decimal("20") and got["exit_filled"] == [Decimal("0")]


_R21_COVER_CASES = {
    # (A's notice timing, owner book after A's fill)
    "before_timer_full": ("before_timer", "full"),
    "after_timer_full": ("after_timer", "full"),  # control (R20)
    "before_timer_full_saturated": ("before_timer", "full_saturated"),
    "before_timer_partial": ("before_timer", "partial"),  # control: B20 + R30
    "after_timer_partial": ("after_timer", "partial"),  # control
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R21_COVER_CASES))
def test_supervisor_r21_p1_4_a_fill_notice_before_the_timer_respects_full_replacement_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R21 P1-4: after the breach A really fills 50 (L cancelled) and the owner at once installs
    # stop F50 covering all 50 held (or B20 + R30). A's fill notice arrives before the timer,
    # while the guard still tracks A, or after it; A then reads 404. With F50 working (or a page
    # that cannot show it), no callback cancels F50 or submits an exit: every row from the fill
    # shows 50 held under 50 shares of working stops. Controls: with B20 + R30, B and R are
    # cancelled and one market 50 is accepted (not filled), before or after the timer.
    timing, book = _R21_COVER_CASES[case]

    def notice(ctx, sim, orders, side) -> None:
        _r21_notice(ctx, sim.inspect_order(orders["A"].id), 50, side, "fill", "r21-a")

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        _r20_tick(ctx, sim, clock, side, "94", 2)
        sample(ctx, "breach")
        sim.external_cancel(orders["L"].id)
        clock.advance(sim, 0.01)
        sim.fill(orders["A"].id, price=_mirrored("99.90", side))
        if book == "partial":
            orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
            orders["R"] = sim.submit_order(_owner_limit(side, 30))
        else:
            orders["F"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 50))
        if timing == "before_timer":
            notice(ctx, sim, orders, side)
            out["in_chain"] = str(ctx.guards["NVDA"].child.id) == str(orders["A"].id)
        ctl["missing"] = True
        ctl["saturated"] = book == "full_saturated"
        sample(ctx, "fill_and_owner_cover")

    def after_timer(i, ctx, sim, orders, clock, ctl, sample, out) -> None:
        if i == -1 and timing == "after_timer":
            notice(ctx, sim, orders, side)
            sample(ctx, "notice")

    rows, out = _r21_supervise(tmp_path, monkeypatch, side, setup, after_timer, prints=16)
    got = _r21_outcome(rows)
    if timing == "before_timer":
        assert out["in_chain"] is True
    assert all(r["held"] == Decimal("50") for r in rows[1:])
    if book in ("full", "full_saturated"):
        assert (got["sent"], got["cancelled"]) == ([], [])
        assert all(r["cover"] == Decimal("50") and r["accepted"] == [] for r in rows[1:])
        assert rows[-1]["owner"]["F"] == "new" and got["exit_filled"] == []
        assert rows[-1]["triggered"] is False
        return
    assert [q for _, q in got["sent"]] == got["accepted"] == [Decimal("30")]
    assert got["cover"] == Decimal("20") and got["exit_filled"] == [Decimal("0")]
    assert got["cancelled"] == ["R"]


def _r22_sampler(
    sim: FaultInjectingAlpacaSim, orders: dict[str, Any], clock: _PrintClock, rows: list[Any]
) -> Callable[[SimpleNamespace, str], dict[str, Any]]:
    """The R21 ledger plus each working stop by name and remaining quantity."""
    sample = _r21_sampler(sim, orders, clock, rows)

    def record(ctx: SimpleNamespace, label: str) -> dict[str, Any]:
        row = sample(ctx, label)
        tags = {str(o.id): k for k, o in orders.items()}
        row["stops"] = sorted(
            (tags.get(str(o.id), "?"), Decimal(str(o.qty)) - Decimal(str(o.filled_qty)))
            for o in sim.inspect_orders("open", "NVDA")
            if o.type is OrderType.STOP
        )
        return row

    return record


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("when", ["pre", "post"])
@pytest.mark.parametrize("prints_before_timer", [1, 3])
def test_supervisor_r22_p1_1_a_late_notice_then_a_print_before_the_timer_keeps_owner_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, when: str, prints_before_timer: int
) -> None:
    # R22 P1-1 (signed R21 probe A): A50 is cached working at 0 filled; A fills 10 and is
    # cancelled, and owner stop B40 replaces it, before (``pre``) or after (``post``) the
    # breach. After the breach L fills 10 (80 held, B40 and L40 working). A's partial-fill
    # notice arrives while the guard still tracks A, then one or three ordinary prints at 100
    # (breaching nothing) arrive before the coverage timer; A reads 404 and the FILL feed is
    # empty. The fill event is placed against the breach before anything latches: the
    # pre-breach one is history (no cancel, no exit, B40 and L40 working, held pending); the
    # post-breach one confirms and, with 40 of 80 under working stops, B and L are cancelled
    # and one market 80 is accepted (not filled).
    snaps: dict[str, Any] = {}

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        def a_fills_and_b_replaces() -> None:
            sim.fill_partial(orders["A"].id, 10, price=_mirrored("99.90", side))
            snaps["A"] = sim.inspect_order(orders["A"].id)
            sim.external_cancel(orders["A"].id)
            orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 40))

        clock.advance(sim, 0.1)
        if when == "pre":
            a_fills_and_b_replaces()
        _r20_tick(ctx, sim, clock, side, "94", 2)
        out["deferred"] = ctx.guards["NVDA"].deferred_breach_child_id == str(orders["A"].id)
        sample(ctx, "breach")
        clock.advance(sim, 0.1)
        if when == "post":
            a_fills_and_b_replaces()
        sim.fill_partial(orders["L"].id, 10, price=_mirrored("103", side))
        ctl["empty"] = True
        _r21_notice(ctx, snaps["A"], 90, side, "partial_fill", f"r22-a-{when}")
        out["in_chain"] = str(ctx.guards["NVDA"].child.id) == str(orders["A"].id)
        ctl["missing"] = True
        sample(ctx, "notice_before_timer")
        for i in range(prints_before_timer):
            _r20_tick(ctx, sim, clock, side, "100", 0.2)
            sample(ctx, f"rebound_before_timer{i + 1}")

    rows, out = _r21_supervise(tmp_path, monkeypatch, side, setup, prints=12, sampler=_r22_sampler)
    got = _r21_outcome(rows)
    assert out["deferred"] is True and out["in_chain"] is True
    assert all(r["held"] == Decimal("80") for r in rows[1:])  # no exit ever executes
    if when == "pre":
        assert (got["sent"], got["cancelled"]) == ([], [])
        assert all(r["stops"] == [("B", Decimal("40"))] for r in rows[1:])
        assert rows[-1]["owner"]["B"] == "new" and rows[-1]["owner"]["L"] == "partially_filled"
        assert rows[-1]["triggered"] is False and rows[-1]["pending"] is True
        assert rows[-1]["exit_filled"] == []
        return
    assert [q for _, q in got["sent"]] == got["accepted"] == [Decimal("80")]
    assert sorted(got["cancelled"]) == ["B", "L"]
    assert got["cover"] == Decimal("0") and got["exit_filled"] == [Decimal("0")]


_R22_SPLIT_CASES = {
    # (owner stops after A's fill, A's notice timing)
    "split_full_before_timer": ((30, 20), "before_timer"),
    "split_full_after_timer": ((30, 20), "after_timer"),  # control (signed)
    "split_three_full_before_timer": ((20, 20, 10), "before_timer"),
    "split_short_before_timer": ((30, 10), "before_timer"),  # positive: 10 uncovered
    "split_short_after_timer": ((30, 10), "after_timer"),  # positive control
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R22_SPLIT_CASES))
def test_supervisor_r22_p1_2_a_pre_timer_fill_notice_respects_split_full_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R22 P1-2 (signed R21 probe B): after the breach A really fills 50 (L cancelled) and the
    # owner at once splits protection across working stops F30 + G20 (or F20 + G20 + H10)
    # covering all 50 held. A's fill notice arrives before the timer (in chain) or after it,
    # then A reads 404. Every working stop counts, as in the complete-page cover check: no
    # callback cancels a stop or submits an exit, and every row from the fill shows 50 held
    # under 50 shares of working stops. Positive: with F30 + G10 (40 of 50), F and G are
    # cancelled and one market 50 is accepted (not filled), before or after the timer.
    sizes, timing = _R22_SPLIT_CASES[case]
    names = ("F", "G", "H")[: len(sizes)]
    covered = sum(sizes) >= 50

    def notice(ctx, sim, orders) -> None:
        _r21_notice(ctx, sim.inspect_order(orders["A"].id), 50, side, "fill", "r22-a")

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        _r20_tick(ctx, sim, clock, side, "94", 2)
        sample(ctx, "breach")
        sim.external_cancel(orders["L"].id)
        clock.advance(sim, 0.01)
        sim.fill(orders["A"].id, price=_mirrored("99.90", side))
        for name, qty in zip(names, sizes, strict=True):
            orders[name] = sim.submit_order(
                _owner_stop("NVDA", side, _mirrored("99.90", side), qty)
            )
        if timing == "before_timer":
            notice(ctx, sim, orders)
            out["in_chain"] = str(ctx.guards["NVDA"].child.id) == str(orders["A"].id)
        ctl["missing"] = True
        sample(ctx, "fill_and_split_cover")

    def after_timer(i, ctx, sim, orders, clock, ctl, sample, out) -> None:
        if i == -1 and timing == "after_timer":
            notice(ctx, sim, orders)
            sample(ctx, "notice")

    rows, out = _r21_supervise(
        tmp_path, monkeypatch, side, setup, after_timer, prints=16, sampler=_r22_sampler
    )
    got = _r21_outcome(rows)
    if timing == "before_timer":
        assert out["in_chain"] is True
    assert all(r["held"] == Decimal("50") for r in rows[1:])
    if covered:
        expected = sorted((n, Decimal(q)) for n, q in zip(names, sizes, strict=True))
        assert (got["sent"], got["cancelled"]) == ([], [])
        assert all(r["stops"] == expected and r["accepted"] == [] for r in rows[1:])
        assert all(rows[-1]["owner"][n] == "new" for n in names)
        assert rows[-1]["triggered"] is False and got["exit_filled"] == []
        # Never latched against full cover: the cover check counts the 50 shares A's own fill
        # left (the broker's position on its notice), not the guard's older record of 100.
        assert all(r["fault"] != "DEFERRED_STOP_FILLED_UNCOVERED" for r in rows)
        assert rows[-1]["pending"] is (timing == "before_timer")
        return
    # Short cover (F30+G10=40 on 50 held): keep both working stops intact and exit only the 10
    # uncovered shares within the broker's quantity bound.
    assert [q for _, q in got["sent"]] == got["accepted"] == [Decimal("10")]
    assert got["cancelled"] == []
    assert got["cover"] == Decimal("40") and got["exit_filled"] == [Decimal("0")]
    assert all(rows[-1]["owner"][n] == "new" for n in names)


def _r23_sampler(
    sim: FaultInjectingAlpacaSim, orders: dict[str, Any], clock: _PrintClock, rows: list[Any]
) -> Callable[[SimpleNamespace, str], dict[str, Any]]:
    """The R22 ledger plus signed holdings, stop/market reservations, and coverage audit."""
    sample = _r22_sampler(sim, orders, clock, rows)

    def record(ctx: SimpleNamespace, label: str) -> dict[str, Any]:
        stops_sent = [
            Decimal(str(c.payload["qty"]))
            for c in sim.calls("submit_order")
            if str(c.payload.get("client_order_id", "")).startswith("stop-") and c.outcome == "ok"
        ]
        row = sample(ctx, label)
        guard = ctx.guards["NVDA"]
        tags = {str(o.id): k for k, o in orders.items()}
        open_orders = sim.inspect_orders("open", "NVDA")
        row["signed_held"] = _position_qty(sim, "NVDA")
        pos = sim.inspect_position("NVDA")
        row["qty_available"] = (
            Decimal("0")
            if pos is None or getattr(pos, "qty_available", None) in (None, "")
            else Decimal(str(pos.qty_available))
        )
        row["stops"] = sorted(
            (
                tags.get(
                    str(o.id),
                    "stop" if str(o.client_order_id or "").startswith("stop-") else "?",
                ),
                Decimal(str(o.qty)) - Decimal(str(o.filled_qty)),
            )
            for o in open_orders
            if o.type is OrderType.STOP
        )
        row["stop_prices"] = sorted(
            (
                tags.get(
                    str(o.id),
                    "stop" if str(o.client_order_id or "").startswith("stop-") else "?",
                ),
                Decimal(str(o.stop_price)),
            )
            for o in open_orders
            if o.type is OrderType.STOP and o.stop_price is not None
        )
        row["market_reserved"] = sum(
            (
                Decimal(str(o.qty)) - Decimal(str(o.filled_qty))
                for o in open_orders
                if o.type is OrderType.MARKET
            ),
            Decimal("0"),
        )
        row["stops_sent"] = stops_sent
        row["guard_stop"] = guard.stop
        cov_rows, gaps = execution._coverage_rows(
            ctx.farm,
            ctx.guards,
            _broker_positions(sim),
            {_LIVE_ACCOUNT: list(sim.inspect_orders("open"))},
            session="RTH",
            now_utc=sim.now,
        )
        row["cov"] = cov_rows[0] if cov_rows else None
        row["gaps"] = gaps
        row["child"] = tags.get(str(getattr(guard.child, "id", "") or ""), "")
        row["deferred"] = tags.get(
            str(guard.deferred_breach_child_id or ""),
            str(guard.deferred_breach_child_id or ""),
        )
        row["gone"] = guard.deferred_breach_stop_gone
        return row

    return record


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("when", ["pre", "post"])
@pytest.mark.parametrize("breach_prints", [1, 3])
def test_supervisor_r23_p1_1_breaching_print_before_timer_keeps_stale_pre_notice_orders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, when: str, breach_prints: int
) -> None:
    # R23 P1-1 Mode A (signed R22b probe 1): delayed pre-breach partial fill notice arrives while
    # guard.child is still A, followed by one or three continued BREACHING prints (94/106) before
    # the coverage timer. The cover-check hand-off must still hold pre-breach history without
    # bypassing on breached_pre and without subsequent breaching prints wiping pending state;
    # post-breach own fills still latch immediately (controls).
    sign = Decimal("1") if side == "LONG" else Decimal("-1")
    snaps: dict[str, Any] = {}

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        def a_fills_and_b_replaces() -> None:
            sim.fill_partial(orders["A"].id, 10, price=_mirrored("99.90", side))
            snaps["A"] = sim.inspect_order(orders["A"].id)
            sim.external_cancel(orders["A"].id)
            orders["B"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 40))

        clock.advance(sim, 0.1)
        if when == "pre":
            a_fills_and_b_replaces()
        _r20_tick(ctx, sim, clock, side, "94", 2)
        out["deferred"] = ctx.guards["NVDA"].deferred_breach_child_id == str(orders["A"].id)
        sample(ctx, "breach")
        clock.advance(sim, 0.1)
        if when == "post":
            a_fills_and_b_replaces()
        sim.fill_partial(orders["L"].id, 10, price=_mirrored("103", side))
        ctl["empty"] = True
        _r21_notice(ctx, snaps["A"], 90, side, "partial_fill", f"r23-a-{when}")
        out["in_chain"] = str(ctx.guards["NVDA"].child.id) == str(orders["A"].id)
        ctl["missing"] = True
        sample(ctx, "notice_before_timer")
        for i in range(breach_prints):
            _r20_tick(ctx, sim, clock, side, "94", 0.2)
            sample(ctx, f"breach_before_timer{i + 1}")

    rows, out = _r21_supervise(tmp_path, monkeypatch, side, setup, prints=12, sampler=_r23_sampler)
    got = _r21_outcome(rows)
    assert out["deferred"] is True and out["in_chain"] is True
    assert all(r["signed_held"] == sign * Decimal("80") for r in rows[1:])
    if when == "pre":
        assert (got["sent"], got["cancelled"]) == ([], [])
        assert all(r["stops"] == [("B", Decimal("40"))] for r in rows[1:])
        assert all(r["cover"] == Decimal("40") for r in rows[1:])
        assert rows[-1]["owner"]["B"] == "new" and rows[-1]["owner"]["L"] == "partially_filled"
        assert rows[-1]["triggered"] is False and rows[-1]["pending"] is True
        assert rows[-1]["exit_filled"] == []
        return
    assert [q for _, q in got["sent"]] == got["accepted"] == [Decimal("80")]
    assert sorted(got["cancelled"]) == ["B", "L"]
    assert got["cover"] == Decimal("0") and got["exit_filled"] == [Decimal("0")]


_R23_SPLIT_BREACH_CASES = {
    # (owner stops after A's fill, A's notice timing, breaching prints after timer)
    "split_full_before_timer": ((30, 20), "before_timer", 1),
    "split_full_after_timer": ((30, 20), "after_timer", 1),  # control
    "split_three_full_before_timer_two_breaches": ((20, 20, 10), "before_timer", 2),
    "split_short_before_timer": ((30, 10), "before_timer", 1),  # positive: 10 uncovered
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R23_SPLIT_BREACH_CASES))
def test_supervisor_r23_p1_1_breaching_print_after_timer_keeps_split_full_cover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R23 P1-1 Mode B (signed R22b probe 2b): A fills 50 after the breach and the owner installs
    # 100% split working stop cover (F30+G20 or F20+G20+H10). After the timer, the first print(s)
    # are true breaches (94/106). Full split cover must stay intact with zero cancels and zero
    # market exits (and deferred_breach_child_id restored to A); short cover (F30+G10) still exits.
    sign = Decimal("1") if side == "LONG" else Decimal("-1")
    sizes, timing, breach_prints = _R23_SPLIT_BREACH_CASES[case]
    names = ("F", "G", "H")[: len(sizes)]
    covered = sum(sizes) >= 50

    def notice(ctx, sim, orders) -> None:
        _r21_notice(ctx, sim.inspect_order(orders["A"].id), 50, side, "fill", "r23-split-breach")

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        _r20_tick(ctx, sim, clock, side, "94", 2)
        sample(ctx, "breach")
        sim.external_cancel(orders["L"].id)
        clock.advance(sim, 0.01)
        sim.fill(orders["A"].id, price=_mirrored("99.90", side))
        for name, qty in zip(names, sizes, strict=True):
            orders[name] = sim.submit_order(
                _owner_stop("NVDA", side, _mirrored("99.90", side), qty)
            )
        if timing == "before_timer":
            notice(ctx, sim, orders)
            out["in_chain"] = str(ctx.guards["NVDA"].child.id) == str(orders["A"].id)
        ctl["missing"] = True
        sample(ctx, "postfill_split_cover")

    def after_timer(i, ctx, sim, orders, clock, ctl, sample, out) -> None:
        if i == -1:
            if timing == "after_timer":
                notice(ctx, sim, orders)
                sample(ctx, "notice_after_timer")
            for k in range(breach_prints):
                _r20_tick(ctx, sim, clock, side, "94", 0.2)
                sample(ctx, f"breach_after_timer{k + 1}")

    rows, out = _r21_supervise(
        tmp_path, monkeypatch, side, setup, after_timer, prints=15, sampler=_r23_sampler
    )
    got = _r21_outcome(rows)
    if timing == "before_timer":
        assert out["in_chain"] is True
    assert all(r["signed_held"] == sign * Decimal("50") for r in rows[1:])
    if covered:
        expected = sorted((n, Decimal(q)) for n, q in zip(names, sizes, strict=True))
        assert (got["sent"], got["cancelled"]) == ([], [])
        assert all(r["stops"] == expected and r["accepted"] == [] for r in rows[1:])
        assert all(r["cover"] == Decimal("50") for r in rows[1:])
        assert all(rows[-1]["owner"][n] == "new" for n in names)
        assert rows[-1]["triggered"] is False and got["exit_filled"] == []
        assert all(r["fault"] != "DEFERRED_STOP_FILLED_UNCOVERED" for r in rows)
        assert rows[-1]["pending"] is (timing == "before_timer")
        if timing == "before_timer":
            assert rows[-1]["deferred"] == "A"
        return
    # Short cover (F30+G10=40 on 50 held): keep both working stops intact and exit only the 10
    # uncovered shares within the broker's quantity bound.
    assert [q for _, q in got["sent"]] == got["accepted"] == [Decimal("10")]
    assert got["cancelled"] == []
    assert got["cover"] == Decimal("40") and got["exit_filled"] == [Decimal("0")]
    assert all(rows[-1]["owner"][n] == "new" for n in names)


_R23_WITHDRAW_CASES = (
    "withdraw_G20_rebound",
    "withdraw_G20_after_breaching_print1",
    "withdraw_G20_after_warm_restore",
    "withdraw_F30_rebound",
    "keep_G20_control",
)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", _R23_WITHDRAW_CASES)
def test_supervisor_r23_p1_2_withdrawn_split_cover_leg_latches_corrective_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # R23 P1-2 (signed R22b probe 3): split full cover (F30+G20=50) is held by the cover-check
    # hand-off; when the owner later withdraws G20 (or F30), working stop cover drops below 50 and
    # the guard must latch deferred_stop_gone (not strand it dormant because deferred == child),
    # cancel the remaining working leg, and submit/accept market 50 (0 filled in simulator).
    sign = Decimal("1") if side == "LONG" else Decimal("-1")

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        _r20_tick(ctx, sim, clock, side, "94", 2)
        sample(ctx, "breach")
        sim.external_cancel(orders["L"].id)
        clock.advance(sim, 0.01)
        sim.fill(orders["A"].id, price=_mirrored("99.90", side))
        orders["F"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 30))
        orders["G"] = sim.submit_order(_owner_stop("NVDA", side, _mirrored("99.90", side), 20))
        _r21_notice(ctx, sim.inspect_order(orders["A"].id), 50, side, "fill", "r23-withdraw")
        out["in_chain"] = str(ctx.guards["NVDA"].child.id) == str(orders["A"].id)
        ctl["missing"] = True
        sample(ctx, "postfill_F30_G20")

    def after_timer(i, ctx, sim, orders, clock, ctl, sample, out) -> None:
        if i == -1 and case == "withdraw_G20_after_breaching_print1":
            _r20_tick(ctx, sim, clock, side, "94", 0.2)
            sample(ctx, "print1_breach94")
        if i == 2 and case == "withdraw_G20_after_warm_restore":
            existing = ctx.guards
            restored = execution.restore_guards(
                ctx.farm, _broker_positions(sim), existing_guards=existing
            )
            existing["NVDA"] = restored["NVDA"]
            ctx.guards = existing
            sample(ctx, "after_warm_restore")
        if i == 8 and case != "keep_G20_control":
            leg = "F" if case == "withdraw_F30_rebound" else "G"
            sim.external_cancel(orders[leg].id)
            sample(ctx, f"owner_cancels_{leg}")

    rows, out = _r21_supervise(
        tmp_path, monkeypatch, side, setup, after_timer, prints=18, sampler=_r23_sampler
    )
    got = _r21_outcome(rows)
    assert out["in_chain"] is True
    assert all(r["signed_held"] == sign * Decimal("50") for r in rows[1:])
    if case == "keep_G20_control":
        assert (got["sent"], got["cancelled"]) == ([], [])
        assert all(r["cover"] == Decimal("50") for r in rows[1:])
        assert rows[-1]["owner"]["F"] == "new" and rows[-1]["owner"]["G"] == "new"
        assert rows[-1]["triggered"] is False and rows[-1]["pending"] is True
        assert rows[-1]["deferred"] == "A"
        assert all(r["fault"] != "DEFERRED_STOP_FILLED_UNCOVERED" for r in rows)
        assert got["exit_filled"] == []
        return
    # Before the leg is withdrawn, neither stop is cancelled and no exit or stop attach runs.
    withdraw_idx = next(
        idx for idx, r in enumerate(rows) if r["label"].startswith("owner_cancels_")
    )
    assert all(
        r["cancelled"] == [] and r["sent"] == [] and r["stops_sent"] == []
        for r in rows[:withdraw_idx]
    )
    assert all(r["cover"] == Decimal("50") for r in rows[1:withdraw_idx])
    # After the leg is withdrawn at a clear/rebound price (100 vs 99.90/100.10), native
    # protective-stop reconciliation restores working GTC stop cover on the actually available
    # shares at the exact unchanged guard stop, keeping the surviving leg intact with zero market
    # exits or reservations.
    remaining_leg = "G" if case == "withdraw_F30_rebound" else "F"
    remaining_cover = Decimal("20") if remaining_leg == "G" else Decimal("30")
    restored_qty = Decimal("50") - remaining_cover
    owner_stop_px = _mirrored("99.90", side)
    guard_stop_px = rows[0]["guard_stop"]
    stops_sent = [q for r in rows for q in r["stops_sent"]]
    assert got["sent"] == [] and got["accepted"] == []
    assert got["cancelled"] == []
    assert stops_sent == [restored_qty]
    assert got["cover"] == Decimal("50") and got["exit_filled"] == []
    assert rows[-1]["owner"][remaining_leg] == "new"
    assert rows[-1]["stops"] == sorted([(remaining_leg, remaining_cover), ("stop", restored_qty)])
    assert rows[-1]["stop_prices"] == sorted(
        [(remaining_leg, owner_stop_px), ("stop", guard_stop_px)]
    )
    assert all(r["guard_stop"] == guard_stop_px for r in rows)
    assert all(r["market_reserved"] == Decimal("0") for r in rows[1:])
    assert all(r["cover"] >= remaining_cover for r in rows[withdraw_idx:])
    assert rows[-1]["triggered"] is False
    assert rows[-1]["fault"] is None
    assert rows[-1]["cov"] is not None
    assert rows[-1]["cov"]["natively_protected_shares"] == 50
    assert rows[-1]["cov"]["unprotected_shares_count"] == 0
    assert rows[-1]["gaps"] == []


_R23_BREACHED_LIFECYCLE_CASES = {
    # (withdrawn leg or None for control, market execution path)
    "withdraw_G20_breached_no_fill": ("G", "no_fill"),
    "withdraw_G20_breached_partial_7": ("G", "partial_7"),
    "withdraw_G20_breached_delayed_full": ("G", "delayed_full"),
    "withdraw_F30_breached_no_fill": ("F", "no_fill"),
    "withdraw_F30_breached_partial_7": ("F", "partial_7"),
    "withdraw_F30_breached_delayed_full": ("F", "delayed_full"),
    "keep_F30_G20_breached_control": (None, "control"),
}


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", list(_R23_BREACHED_LIFECYCLE_CASES))
def test_supervisor_r23_p1_3_withdrawn_split_cover_breached_and_market_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # Breached-price withdrawal & market execution lifecycle (no-fill, 7-share partial, delayed
    # full) for both G20 and F30 withdrawals plus genuine F30/G20 controls on LONG and SHORT.
    # At a breached price (94/106 vs 99.90/100.10), a native stop cannot legally be placed without
    # shifting the stop: surviving stop cover stays intact, one residual market exit is sent for
    # the uncovered shortfall, and accepted unfilled/partially-filled market reservations are
    # explicitly distinguished from working stop cover (retaining DEFERRED_STOP_FILLED_UNCOVERED
    # and the entry-hold gap until full execution leaves the surviving stop covering 100%).
    sign = Decimal("1") if side == "LONG" else Decimal("-1")
    leg, fill_path = _R23_BREACHED_LIFECYCLE_CASES[case]
    expected_stop_px = _mirrored("99.90", side)

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        _r20_tick(ctx, sim, clock, side, "94", 2)
        sample(ctx, "breach")
        sim.external_cancel(orders["L"].id)
        clock.advance(sim, 0.01)
        sim.fill(orders["A"].id, price=expected_stop_px)
        orders["F"] = sim.submit_order(_owner_stop("NVDA", side, expected_stop_px, 30))
        orders["G"] = sim.submit_order(_owner_stop("NVDA", side, expected_stop_px, 20))
        _r21_notice(ctx, sim.inspect_order(orders["A"].id), 50, side, "fill", "r23-breach-lc")
        ctl["missing"] = True
        sample(ctx, "postfill_F30_G20")

    def after_timer(i, ctx, sim, orders, clock, ctl, sample, out) -> None:
        if i == 8:
            if leg is not None:
                sim.external_cancel(orders[leg].id)
                sample(ctx, f"owner_cancels_{leg}")
            # Deliver breached prints (94/106) across the reconciliation check so stop attach
            # is legally blocked at guard.stop.
            for k in range(4):
                _r20_tick(ctx, sim, clock, side, "94", 0.3)
                sample(ctx, f"breach_after_cancel{k + 1}")
        if i == 13 and fill_path in {"partial_7", "delayed_full"}:
            exits = [
                o
                for o in sim.inspect_orders("open", "NVDA")
                if o.type is OrderType.MARKET
                and str(o.client_order_id or "").startswith(execution._HARNESS_EXIT_PREFIX)
            ]
            assert len(exits) == 1
            if fill_path == "partial_7":
                sim.fill_partial(exits[0].id, 7, price=_mirrored("95.00", side))
                sample(ctx, "market_partial_7")
            else:
                sim.fill(exits[0].id, price=_mirrored("95.00", side))
                sample(ctx, "market_delayed_full")

    rows, _out = _r21_supervise(
        tmp_path, monkeypatch, side, setup, after_timer, prints=18, sampler=_r23_sampler
    )
    got = _r21_outcome(rows)
    stops_sent = [q for r in rows for q in r["stops_sent"]]
    guard_stop_px = rows[0]["guard_stop"]
    allowed_stops = (
        {guard_stop_px, expected_stop_px} if fill_path == "delayed_full" else {guard_stop_px}
    )
    assert all(r["guard_stop"] in allowed_stops for r in rows)
    if fill_path == "delayed_full":
        fill_idx = next(idx for idx, r in enumerate(rows) if r["label"] == "market_delayed_full")
        assert all(r["guard_stop"] == guard_stop_px for r in rows[: fill_idx + 1])
    assert stops_sent == []  # never shifts stop or attaches an illegal crossed stop
    assert got["cancelled"] == []

    if leg is None:
        assert got["sent"] == [] and got["accepted"] == []
        assert all(r["signed_held"] == sign * Decimal("50") for r in rows[1:])
        assert all(r["cover"] == Decimal("50") for r in rows[1:])
        assert all(r["market_reserved"] == Decimal("0") for r in rows[1:])
        assert got["exit_filled"] == []
        assert rows[-1]["owner"]["F"] == "new" and rows[-1]["owner"]["G"] == "new"
        assert rows[-1]["triggered"] is False
        assert rows[-1]["cov"]["unprotected_shares_count"] == 0
        assert rows[-1]["gaps"] == []
        return

    remaining_leg = "G" if leg == "F" else "F"
    remaining_cover = Decimal("20") if remaining_leg == "G" else Decimal("30")
    uncovered_qty = Decimal("50") - remaining_cover
    # Exactly one residual market exit for the uncovered shares; never two competing exits.
    assert [q for _, q in got["sent"]] == got["accepted"] == [uncovered_qty]
    assert rows[-1]["owner"][remaining_leg] == "new"
    assert rows[-1]["stops"] == [(remaining_leg, remaining_cover)]
    assert rows[-1]["stop_prices"] == [(remaining_leg, expected_stop_px)]

    if fill_path == "no_fill":
        assert all(r["signed_held"] == sign * Decimal("50") for r in rows[1:])
        assert rows[-1]["market_reserved"] == uncovered_qty
        assert rows[-1]["qty_available"] == Decimal("0")
        assert got["exit_filled"] == [Decimal("0")]
        assert rows[-1]["triggered"] is True
        assert rows[-1]["fault"] == "DEFERRED_STOP_FILLED_UNCOVERED"
        assert rows[-1]["cov"]["natively_protected_shares"] == int(remaining_cover)
        assert rows[-1]["cov"]["exit_in_flight_shares"] == int(uncovered_qty)
        assert rows[-1]["cov"]["unprotected_shares_count"] == int(uncovered_qty)
        assert rows[-1]["cov"]["unprotected_reason"] == "DEFERRED_STOP_FILLED_UNCOVERED"
        assert rows[-1]["gaps"] == [f"{_LIVE_ACCOUNT}:NVDA"]
    elif fill_path == "partial_7":
        expected_rem = uncovered_qty - Decimal("7")
        assert rows[-1]["signed_held"] == sign * Decimal("43")
        assert rows[-1]["market_reserved"] == expected_rem
        assert rows[-1]["qty_available"] == Decimal("0")
        assert got["exit_filled"] == [Decimal("7")]
        assert rows[-1]["triggered"] is True
        assert rows[-1]["fault"] == "DEFERRED_STOP_FILLED_UNCOVERED"
        assert rows[-1]["cov"]["natively_protected_shares"] == int(remaining_cover)
        assert rows[-1]["cov"]["exit_in_flight_shares"] == int(expected_rem)
        assert rows[-1]["cov"]["unprotected_shares_count"] == int(expected_rem)
        assert rows[-1]["cov"]["unprotected_reason"] == "DEFERRED_STOP_FILLED_UNCOVERED"
        assert rows[-1]["gaps"] == [f"{_LIVE_ACCOUNT}:NVDA"]
    else:
        assert rows[-1]["signed_held"] == sign * remaining_cover
        assert rows[-1]["cover"] == remaining_cover
        assert rows[-1]["market_reserved"] == Decimal("0")
        assert got["exit_filled"] == [uncovered_qty]
        assert rows[-1]["triggered"] is False
        assert rows[-1]["fault"] is None
        assert rows[-1]["cov"]["natively_protected_shares"] == int(remaining_cover)
        assert rows[-1]["cov"]["exit_in_flight_shares"] == 0
        assert rows[-1]["cov"]["unprotected_shares_count"] == 0
        assert rows[-1]["gaps"] == []


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", ["partial_reservation_R10", "full_reservation_R20"])
def test_supervisor_r23_p1_4_withdrawn_split_cover_blocked_by_reservations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, case: str
) -> None:
    # When G20 is withdrawn at a clear price (100) while a non-stop owner limit reserves part
    # (R10 -> 10 free) or all (R20 -> 0 free) of the 20 uncovered shares:
    # - Native stop reconciliation exercises strictly on actually available shares (10 or 0) at
    #   the unchanged stop price;
    # - Non-stop reservation R is safely released without touching working stops (F30 + stop10),
    #   and one residual market exit covers only the remaining uncovered shortfall (10 or 20),
    #   retaining the uncovered fault and entry hold until delayed full execution resolves it.
    sign = Decimal("1") if side == "LONG" else Decimal("-1")
    expected_stop_px = _mirrored("99.90", side)
    reserved_qty = Decimal("10") if case == "partial_reservation_R10" else Decimal("20")
    free_qty = Decimal("20") - reserved_qty

    def setup(ctx, sim, orders, clock, ctl, sample, out) -> None:
        _r20_tick(ctx, sim, clock, side, "94", 2)
        sample(ctx, "breach")
        sim.external_cancel(orders["L"].id)
        clock.advance(sim, 0.01)
        sim.fill(orders["A"].id, price=expected_stop_px)
        orders["F"] = sim.submit_order(_owner_stop("NVDA", side, expected_stop_px, 30))
        orders["G"] = sim.submit_order(_owner_stop("NVDA", side, expected_stop_px, 20))
        _r21_notice(ctx, sim.inspect_order(orders["A"].id), 50, side, "fill", "r23-reserve")
        ctl["missing"] = True
        sample(ctx, "postfill_F30_G20")

    def after_timer(i, ctx, sim, orders, clock, ctl, sample, out) -> None:
        if i == 8:
            sim.external_cancel(orders["G"].id)
            orders["R"] = sim.submit_order(_owner_limit(side, int(reserved_qty)))
            sample(ctx, "owner_cancels_G_adds_R")
        if i == 14:
            exits = [
                o
                for o in sim.inspect_orders("open", "NVDA")
                if o.type is OrderType.MARKET
                and str(o.client_order_id or "").startswith(execution._HARNESS_EXIT_PREFIX)
            ]
            assert len(exits) == 1
            out["pre_fill_row"] = sample(ctx, "pre_fill")
            sim.fill(exits[0].id, price=_mirrored("100.00", side))
            sample(ctx, "market_delayed_full")

    rows, out = _r21_supervise(
        tmp_path, monkeypatch, side, setup, after_timer, prints=18, sampler=_r23_sampler
    )
    got = _r21_outcome(rows)
    stops_sent = [q for r in rows for q in r["stops_sent"]]
    expected_stop_cover = Decimal("30") + free_qty
    guard_stop_px = rows[0]["guard_stop"]
    fill_idx = next(idx for idx, r in enumerate(rows) if r["label"] == "market_delayed_full")
    assert all(r["guard_stop"] == guard_stop_px for r in rows[: fill_idx + 1])
    assert all(r["guard_stop"] in {guard_stop_px, expected_stop_px} for r in rows)
    assert stops_sent == ([free_qty] if free_qty > 0 else [])
    assert got["cancelled"] == ["R"]
    assert [q for _, q in got["sent"]] == got["accepted"] == [reserved_qty]
    # Before delayed full fill: unfilled market reservation keeps uncovered fault & entry hold.
    pre = out["pre_fill_row"]
    assert pre["signed_held"] == sign * Decimal("50")
    assert pre["cover"] == expected_stop_cover
    assert pre["market_reserved"] == reserved_qty
    assert pre["fault"] == "DEFERRED_STOP_FILLED_UNCOVERED"
    assert pre["cov"]["natively_protected_shares"] == int(expected_stop_cover)
    assert pre["cov"]["unprotected_shares_count"] == int(reserved_qty)
    assert pre["gaps"] == [f"{_LIVE_ACCOUNT}:NVDA"]
    # After delayed full execution: remaining shares are 100% covered by working stops, hold clears.
    assert rows[-1]["signed_held"] == sign * expected_stop_cover
    assert rows[-1]["cover"] == expected_stop_cover
    assert rows[-1]["market_reserved"] == Decimal("0")
    assert got["exit_filled"] == [reserved_qty]
    assert rows[-1]["owner"]["F"] == "new"
    assert rows[-1]["triggered"] is False
    assert rows[-1]["fault"] is None
    assert rows[-1]["cov"]["unprotected_shares_count"] == 0
    assert rows[-1]["gaps"] == []


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", ["span", "span_new_limit", "span_truth", "span_confirmed"])
def test_supervisor_r17_p1_2_pre_breach_limit_fills_never_hide_the_stops_fill(
    tmp_path: Path, side: str, case: str
) -> None:
    # R17 P1-2: L filled 20 before the breach (80 held at it). After it L fills 5 more (its
    # notice states a cumulative 25), A fills 10 and is cancelled: 65 held, B40 beside L's 25.
    # L's lifetime 25 is never set against the 15-share fall since the breach: A's own evidence
    # settles it, so the first rebound cancels B40, the second L and submits one market 65 (not
    # filled). Controls: a fresh limit ID (notice states 5), A's truthful snapshot stating 10,
    # or A's own notice already queued at the timer.
    out = _r17_supervise_fill_window(tmp_path, side, case)
    rows = out["rows"]
    assert (out["timer"]["held"], out["timer"]["cover"]) == (Decimal("65"), Decimal("40"))
    assert [r["cancelled"] for r in rows] == [["L"], [], [], []]
    assert [r["sent"] for r in rows] == [[Decimal("25")], [], [], []]
    assert rows[-1]["triggered"] is True
    assert out["owner_end"]["B"] == "new" and out["owner_end"]["L"] == "canceled"
    assert (rows[-1]["held"], rows[-1]["cover"]) == (Decimal("65"), Decimal("40"))
    assert rows[-1]["exit_filled"] == [Decimal("0")]  # submitted, not filled


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("case", ["old_notice_first", "own_notice_first", "same_notice_twice"])
def test_supervisor_r17_p1_3_an_earlier_queued_notice_never_erases_the_stops_fill(
    tmp_path: Path, side: str, case: str
) -> None:
    # R17 P1-3: L fills 20 (its notice states 80 held), then A fills 10 (70 held) and is
    # cancelled; B40 works beside L's 30. The timer sees A missing by ID before either notice.
    # Delivered together in fill order (L first), L's historical 80 never clears A's breach, and
    # A's notice then settles it: the first rebound cancels B40, the second L and submits one
    # market 70 (not filled). Controls: A's notice first, or L's notice twice before the timer.
    out = _r17_supervise_fill_window(tmp_path, side, case)
    rows = out["rows"]
    assert (out["timer"]["held"], out["timer"]["cover"]) == (Decimal("70"), Decimal("40"))
    assert [r["cancelled"] for r in rows] == [["L"], [], [], []]
    assert [r["sent"] for r in rows] == [[Decimal("30")], [], [], []]
    assert rows[-1]["triggered"] is True
    assert out["owner_end"]["B"] == "new" and out["owner_end"]["L"] == "canceled"
    assert (rows[-1]["held"], rows[-1]["cover"]) == (Decimal("70"), Decimal("40"))
    assert rows[-1]["exit_filled"] == [Decimal("0")]  # submitted, not filled


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
@pytest.mark.parametrize("mask_mode", ["none", "blank", "unmasked_control"])
@pytest.mark.parametrize("confirm_mode", ["confirmed_at_resize", "pending_until_ah"])
def test_supervisor_r12_p1_4_verified_full_size_resize_exits_after_hours_without_rth_print(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    side: str,
    mask_mode: str,
    confirm_mode: str,
) -> None:
    # R12 P1-4: coverage timer resizes a 50-share harness stop to full 100 at 99.90/100.10 while
    # the acknowledgment masks stop_price as None or "" and by-ID lookup succeeds. Transitioning
    # DIRECTLY into AFTER_HOURS without another clear RTH print must apply 99.90/100.10 to
    # synthetic protection (both when confirmed at resize and when pending_new settles before AH)
    # so 99.80/100.20 exits all 100 shares on the first breach.
    sign = 1 if side == "LONG" else -1

    def px(raw: str) -> Decimal:
        return _mirrored(raw, side)

    manifest_dir = tmp_path / "live" / "manifests"
    manifest_dir.mkdir(parents=True)
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", 100 * sign, "100.00")
    farm, lane = _live_farm(manifest_dir, sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert guard.child is not None
    sim.cancel_order_by_id(guard.child.id)
    half_stop = sim.submit_order(
        StopOrderRequest(
            symbol="NVDA",
            qty=50,
            side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
            stop_price=float(px("99.90")),
            time_in_force=TimeInForce.GTC,
            client_order_id=guard._next_stop_client_id(),
        )
    )
    guard.child = execution._normalize_broker_stop_child(
        half_stop, symbol="NVDA", exit_side="sell" if side == "LONG" else "buy", stop_price=None
    )
    guard.last_stop_replace_mono = 0.0
    sim.set_price("NVDA", px("100.05"))

    real_replace = sim.replace_order_by_id

    def masked_replace(*args: Any, **kwargs: Any) -> Any:
        ack = real_replace(*args, **kwargs)
        if confirm_mode == "confirmed_at_resize":
            sim.complete_replace()
        snap = sim.inspect_order(ack.id)
        if mask_mode != "unmasked_control":
            return snap.model_copy(update={"stop_price": None if mask_mode == "none" else ""})
        return snap

    monkeypatch.setattr(sim, "replace_order_by_id", masked_replace)
    sim.reset_call_log()
    actions = _cover(farm, guards, "RTH")
    assert any("STOP_RESIZED" in act for act in actions)
    assert execution.runner._positive_decimal(getattr(guard.child, "stop_price", None)) == px(
        "99.90"
    )
    if confirm_mode == "confirmed_at_resize":
        # Verified full-size stop MUST already be applied to guard.stop with ZERO extra RTH ticks!
        assert guard.stop == px("99.90")
    else:
        sim.complete_replace()

    # Move DIRECTLY into AFTER_HOURS without any intermediate clear RTH print!
    sim.set_session("AFTER_HOURS")
    sim.reset_call_log()
    for _ in range(8):
        sim.set_price("NVDA", px("99.80"))
        guard.checked = 0.0
        guard.last_exit_check = 0.0
        guard.on_price(px("99.80"), "AFTER_HOURS")
    assert guard.stop == px("99.90")
    assert guard.triggered is True
    assert _position_qty(sim, "NVDA") == 0
    assert [Decimal(str(c.payload["qty"])) for c in sim.calls("submit_order")] == [Decimal("100")]


def test_adoption_isolation_and_native_stop_upgrade(tmp_path: Path) -> None:
    # 1. Eligibility and isolation. Only US equities with a whole share and a tradable asset
    #    are adopted; the rest is reported. A refused stop costs no other position its guard.
    sim = _live_sim(session="RTH")
    sim.open_position("AMD", 10, "100.00")
    sim.open_position("FRAC", "0.5", "40.00")
    sim.open_position("HALF", "7.5", "20.00")
    sim.open_position("HALT", 4, "30.00")
    sim.set_asset("HALT", tradable=False)
    sim.open_position("NVDA", 5, "200.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    positions = _broker_positions(sim)
    positions[_LIVE_ACCOUNT]["BTCUSD"] = SimpleNamespace(
        symbol="BTCUSD",
        qty="0.25",
        side="long",
        avg_entry_price="60000",
        current_price="60000",
        asset_class="crypto",
    )
    guards: dict[str, execution.Guard] = {}
    skipped: dict[str, dict[str, Any]] = {}
    sim.fail_next("submit_order", 403)  # the first native stop (AMD) is refused
    adopted = execution.adopt_unmanaged_broker_positions(
        farm, guards, positions=positions, session="RTH", skipped=skipped
    )
    assert [guard.symbol for guard in adopted] == ["AMD", "HALF", "NVDA"] == list(guards)
    assert {key: value["reason"] for key, value in skipped.items()} == {
        f"{_LIVE_ACCOUNT}:FRAC": "FRACTIONAL_ONLY",
        f"{_LIVE_ACCOUNT}:HALT": "ASSET_NOT_TRADABLE",
        f"{_LIVE_ACCOUNT}:BTCUSD": "NOT_US_EQUITY",
    }
    assert [(call.payload["symbol"], call.outcome) for call in sim.calls("submit_order")] == [
        ("AMD", "fault:403"),
        ("HALF", "ok"),
        ("NVDA", "ok"),
    ]
    assert guards["AMD"].child is None and lane.counters["adoption_stop_attach_faults"] == 1
    # The whole-share part is stopped, the fractional remainder is reported.
    assert _stop_cover_qty(sim, "HALF") == 7 and guards["HALF"].fractional_remainder == Decimal(
        "0.5"
    )
    assert guards["HALF"].to_position_snapshot("RTH")["unprotected_fractional_qty"] == 0.5
    assert _stop_cover_qty(sim, "NVDA") == 5 and _open_ledger_rows(lane) == 3
    for guard in adopted:
        row = _tier_ledger_row(lane, guard.client_id)
        assert row is not None and row[0] == "OWNER_ADOPTED" and row[7] is None
    # The live ledger lives in the live directory only.
    assert lane.duckdb_path.parent == tmp_path / "live"

    # 2. Native stop upgrade: the guard left tick-supervised by the refusal is not retried on
    #    every pass, and gets its resting stop once the back-off is over.
    assert _cover(farm, guards, "RTH") == [
        f"{_LIVE_ACCOUNT}:AMD:BACKOFF",
        f"{_LIVE_ACCOUNT}:FRAC:UNMANAGED",
        f"{_LIVE_ACCOUNT}:HALT:UNMANAGED",
    ]
    assert len(sim.calls("submit_order")) == 3
    guards["AMD"].next_stop_attach_mono = 0.0
    assert f"{_LIVE_ACCOUNT}:AMD:STOP_ATTACHED" in _cover(farm, guards, "RTH")
    assert _stop_cover_qty(sim, "AMD") == 10 and guards["AMD"].child is not None
    sim.set_price("AMD", "104.00")
    guards["AMD"].on_price(Decimal("104.00"), "RTH")
    sim.complete_replace()
    guards["AMD"].fetch()
    (amd_stop,) = _resting_stops(sim, "AMD")
    assert Decimal(str(amd_stop.stop_price)) == guards["AMD"].stop > Decimal("100.00")
    assert lane.counters["stop_replaces"] == 1

    # 3. What counts as an existing stop: right side, a stop type, resting (GTC), and its
    #    quantity. Partial cover is topped up; cover that exists is never stacked upon.
    owned = _live_sim(session="RTH")
    for symbol, qty in (("MU", 10), ("ARM", 10), ("SOXL", 10), ("SOXS", 24), ("TQQQ", -5)):
        owned.open_position(symbol, qty, "100.00")
    owned.submit_order(  # a resting sell limit: not a stop, but it holds three shares
        LimitOrderRequest(
            symbol="MU",
            qty=3,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            limit_price=130.0,
        )
    )
    owned.submit_order(  # a DAY stop lapses at the close: not coverage
        StopOrderRequest(
            symbol="ARM",
            qty=10,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            stop_price=95.0,
        )
    )
    partial_stop = owned.submit_order(_sell_stop("SOXL", 4, 95.0))  # covers 4 of 10
    trailing = owned.submit_order(  # the owner's native trailing stop covers all 24
        TrailingStopOrderRequest(
            symbol="SOXS",
            qty=24,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            trail_percent=1.5,
        )
    )
    owned.submit_order(  # a sell stop under a short is the wrong side to be its cover
        StopOrderRequest(
            symbol="TQQQ",
            qty=1,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            stop_price=90.0,
        )
    )
    owned.reset_call_log()
    find = execution._find_open_broker_stop
    assert find(owned, "MU", "sell") is None and find(owned, "ARM", "sell") is None
    assert find(owned, "SOXS", "sell") is None and find(owned, "TQQQ", "buy") is None
    found = find(owned, "SOXL", "sell")
    assert found.id == str(partial_stop.id) and Decimal(found.qty) == 4

    owned_farm, owned_lane = _live_farm(tmp_path / "owned", owned)
    owned_guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(owned_farm, owned_guards, session="RTH")
    assert sorted(owned_guards) == ["ARM", "MU", "SOXL", "SOXS", "TQQQ"]
    assert [(call.payload["symbol"], call.outcome) for call in owned.calls("submit_order")] == [
        ("MU", "ok"),  # the seven shares the owner's limit leaves free
        ("SOXL", "ok"),  # the six shares the owner's stop leaves open
        ("TQQQ", "error:403"),  # blocked by the opposite-side stop
    ]
    assert _stop_cover_qty(owned, "MU") == 7 and _stop_cover_qty(owned, "SOXL") == 10
    assert (
        _stop_cover_qty(owned, "SOXS") == 24 and _resting_stops(owned, "SOXS")[0].id == trailing.id
    )
    assert owned_guards["SOXS"].child is None  # a trailing stop is cover, not a stop to re-price
    assert owned_lane.counters["stop_attach_blocked_opposite_side"] == 1
    assert owned_guards["TQQQ"].side == "SHORT" and owned_guards["TQQQ"].child is None
    actions = _cover(owned_farm, owned_guards, "RTH")
    assert f"{_LIVE_ACCOUNT}:ARM:UNCOVERED_NO_QTY_AVAILABLE" in actions
    assert f"{_LIVE_ACCOUNT}:MU:UNCOVERED_NO_QTY_AVAILABLE" in actions
    assert f"{_LIVE_ACCOUNT}:TQQQ:BACKOFF" in actions and len(owned.calls("submit_order")) == 3

    # After the close the DAY stop is gone: its shares are free and get their resting stop.
    owned.set_session("AFTER_HOURS")
    assert f"{_LIVE_ACCOUNT}:ARM:STOP_ATTACHED" in _cover(owned_farm, owned_guards, "AFTER_HOURS")
    assert _stop_cover_qty(owned, "ARM") == 10
    # Off-hours the tick supervision owns the exit of the trailing-covered position: it frees
    # the shares the trailing stop holds, then sells them with the collared limit.
    soxs = owned_guards["SOXS"]
    breach = soxs.stop - Decimal("0.20")
    owned.set_price("SOXS", str(breach))
    _tick(soxs, breach, "AFTER_HOURS")
    assert owned.inspect_order(trailing.id).status is OrderStatus.CANCELED
    _tick(soxs, breach, "AFTER_HOURS")
    assert owned.inspect_position("SOXS") is None

    # 4. Adoption needs no scanner file: a position opened by hand while the supervisor runs
    #    is adopted and stopped on the loop's own tick, and only the live directory is written.
    timer_sim = _live_sim(session="PRE_MARKET")
    run = _run_live_supervisor_on_timer(
        tmp_path / "timer",
        timer_sim,
        session="PRE_MARKET",
        script={2: lambda: timer_sim.open_position("PLTR", 6, "50.00")},
        ticks=3,
    )
    status = run.status
    assert status["managed_symbols"] == ["PLTR"] and status["entry_fault"] is True
    assert status["entry_hold"]["positions"] == [f"{_LIVE_ACCOUNT}:PLTR"]
    assert status["adopted_external_positions_count"] == 1 and status["last_trade_utc"] == {}
    assert status["paper_only"] is False and status["stop_coverage"]["reconcile_faults"] == 0
    (pltr_stop,) = _resting_stops(timer_sim, "PLTR")
    assert pltr_stop.status is OrderStatus.ACCEPTED and Decimal(str(pltr_stop.qty)) == 6
    assert run.lane.counters["adopted_external"] == 1 and _open_ledger_rows(run.lane) == 1
    assert run.account_refreshes == 1  # at start only: the timer path reads the broker itself
    assert list(run.shared_dir.iterdir()) == []
    assert run.lane.duckdb_path.parent == run.live_dir

    # A position that is gone from the account ends its lifecycle on the next tick as well:
    # the guard and its ledger row go, and an orphaned harness stop left resting after a race is
    # released (with nothing held it would open a short when it triggers).
    flat_sim = _live_sim(session="PRE_MARKET")
    flat_sim.open_position("PLTR", 6, "50.00")

    def close_with_raced_orphan_stop() -> None:
        (resting,) = _resting_stops(flat_sim, "PLTR")
        flat_sim.external_cancel(resting.id)
        flat_sim.open_position("PLTR", -6, "50.00")
        flat_sim.submit_order(
            StopOrderRequest(
                symbol="PLTR",
                qty=6,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC,
                stop_price=float(resting.stop_price),
                client_order_id=f"{resting.client_order_id}-raced",
            )
        )

    flat_run = _run_live_supervisor_on_timer(
        tmp_path / "flat",
        flat_sim,
        session="PRE_MARKET",
        script={2: close_with_raced_orphan_stop},
        ticks=3,
    )
    assert flat_sim.inspect_position("PLTR") is None
    assert flat_run.status["managed_symbols"] == [] and _open_ledger_rows(flat_run.lane) == 0
    assert flat_sim.inspect_orders("open", "PLTR") == []
    assert flat_run.lane.counters["stop_orphan_releases"] == 1
    assert flat_sim.calls(kind=MUTATING)[-1].name == "cancel_order_by_id"
    assert flat_run.status["stop_coverage"]["reconcile_faults"] == 0

    # One wrong position list (it shows nothing) does not cost a held position its stop: the
    # stop is released only once its guard is gone, and that takes a second read of the
    # positions by the rebuild.
    glitch_sim = _live_sim(session="PRE_MARKET")
    glitch_sim.open_position("PLTR", 6, "50.00")
    glitch_farm, _glitch_lane = _live_farm(tmp_path / "glitch", glitch_sim)
    glitch_guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(glitch_farm, glitch_guards, session="PRE_MARKET")
    assert _cover(glitch_farm, glitch_guards, "PRE_MARKET") == [
        f"{_LIVE_ACCOUNT}:PLTR:STOP_ATTACHED"
    ]
    with mock.patch.object(glitch_sim, "get_all_positions", return_value=[]):
        assert _cover(glitch_farm, glitch_guards, "PRE_MARKET") == [f"{_LIVE_ACCOUNT}:PLTR:FLAT"]
    assert _stop_cover_qty(glitch_sim, "PLTR") == 6
    assert _cover(glitch_farm, glitch_guards, "PRE_MARKET") == []
    assert [call.name for call in glitch_sim.calls(kind=MUTATING)] == ["submit_order"]

    # A reconcile that fails in a way nobody foresaw is counted and tried again on the next
    # tick. It neither stops the supervisor nor latches the entry fault, and the position the
    # failed tick should have covered is adopted and stopped one tick later.
    faulty_sim = _live_sim(session="PRE_MARKET")
    read_positions = faulty_sim.get_all_positions
    armed = {"fail": False}

    def positions_broken_once() -> list[Any]:
        if armed["fail"]:
            armed["fail"] = False
            raise RuntimeError("unforeseen broker client failure")
        return read_positions()

    def owner_buys_as_the_read_breaks() -> None:
        faulty_sim.open_position("PLTR", 6, "50.00")
        armed["fail"] = True

    with mock.patch.object(faulty_sim, "get_all_positions", positions_broken_once):
        faulty_run = _run_live_supervisor_on_timer(
            tmp_path / "faulty",
            faulty_sim,
            session="PRE_MARKET",
            script={2: owner_buys_as_the_read_breaks},
            ticks=4,
        )
    assert armed["fail"] is False
    assert faulty_run.status["stop_coverage"]["reconcile_faults"] == 1
    assert faulty_run.status["entry_hold"]["cause"] == "PROTECTION_GAP"
    assert faulty_run.status["entry_hold"]["positions"] == [f"{_LIVE_ACCOUNT}:PLTR"]
    assert faulty_run.status["managed_symbols"] == ["PLTR"]
    assert _stop_cover_qty(faulty_sim, "PLTR") == 6


# ---------- supervisor pass 3: data plane (R2), regime flip (R7), faults (R13), rate (R14),
# ---------- coverage record (R12) and event-driven adoption, against the simulator

_COVERAGE_MANIFEST = "lossless_coverage_manifest.json"
_PA1 = "ALPACA_PA1"


class _P3Stream:
    """Market-data stream of a ``_P3Drive``: silent unless a script step delivers a print.

    Its first ``drops`` runs raise, as a dropped socket would.
    """

    def __init__(self, drive: _P3Drive, drops: int, quits: bool = False) -> None:
        self.drive = drive
        self.drops = drops
        self.quits = quits  # run() returns at once, as upstream does without a subscription
        self.runs = 0
        self.callback: Callable[[Any], Any] | None = None

    def subscribe_trades(self, callback: Callable[[Any], Any], *symbols: str) -> None:
        self.callback = callback
        self.drive.ever_subscribed.update(symbols)

    def unsubscribe_trades(self, *symbols: str) -> None:
        del symbols

    def run(self) -> None:
        self.runs += 1
        if self.runs <= self.drops:
            raise ConnectionError("scripted socket drop")
        if self.quits:
            return
        assert self.drive.finished.wait(60), "the supervisor loop never finished its ticks"

    def stop(self) -> None:
        self.drive.finished.set()

    def deliver(self, symbol: str, price: Decimal | str, stamp: datetime | None = None) -> None:
        """One trade print, handed to the supervisor's own callback and processed before return."""
        assert self.callback is not None
        trade = SimpleNamespace(
            symbol=symbol, price=float(Decimal(str(price))), timestamp=stamp or datetime.now(UTC)
        )
        asyncio.run(self.callback(trade))


class _P3TradeUpdates:
    """Trade-update stream of a ``_P3Drive``; its first ``drops`` runs raise."""

    def __init__(self, drive: _P3Drive, drops: int) -> None:
        self.drive = drive
        self.drops = drops
        self.runs = 0
        self.handler: Callable[[Any], Any] | None = None
        self.restarted = threading.Event()
        if drops == 0:
            self.restarted.set()

    def subscribe_trade_updates(self, handler: Callable[[Any], Any]) -> None:
        self.handler = handler

    def run(self) -> None:
        self.runs += 1
        if self.runs <= self.drops:
            raise ConnectionError("scripted socket drop")
        self.restarted.set()
        assert self.drive.finished.wait(60), "the supervisor loop never finished its ticks"

    def stop(self) -> None:
        self.drive.finished.set()

    def emit(self, event: str, symbol: str) -> None:
        assert self.handler is not None
        asyncio.run(
            self.handler(SimpleNamespace(event=event, order=SimpleNamespace(symbol=symbol)))
        )


class _P3Drive:
    """Drives ``run_execution`` tick by tick; a script step plays the market, owner or broker.

    ``script[n]`` runs just before the loop's n-th tick, on the supervisor's own thread and
    outside its lock, and gets the run context (``drive``, ``sip``, ``guards``, ``farm``). The
    run ends after ``ticks`` ticks, or as soon as ``until`` holds (at the latest after
    ``deadline`` seconds). Every JSON document the supervisor writes is kept in ``docs``.
    """

    def __init__(
        self,
        script: dict[int, Callable[[SimpleNamespace], Any]],
        ticks: int,
        *,
        until: Callable[[], bool] | None = None,
        deadline: float = 10.0,
        socket_drops: dict[DataFeed, int] | None = None,
        update_drops: int = 0,
        quitting_feeds: tuple[DataFeed, ...] = (),
    ) -> None:
        self.script = script
        self.ticks = ticks
        self.until = until
        self.deadline = time.monotonic() + deadline
        self.loop_ticks = 0
        self.finished = threading.Event()
        self.ever_subscribed: set[str] = set()
        self.docs: dict[str, list[dict[str, Any]]] = {}
        drops = socket_drops or {}
        self.streams = {
            feed: _P3Stream(self, drops.get(feed, 0), feed in quitting_feeds)
            for feed in (DataFeed.SIP, DataFeed.BOATS)
        }
        self.trade_updates = _P3TradeUpdates(self, update_drops)
        self.ctx = SimpleNamespace(drive=self, sip=self.streams[DataFeed.SIP], guards={}, farm=None)

    def wait(self, futures: Any, timeout: float | None = None, return_when: str = "") -> Any:
        del timeout  # the supervisor's 1 s tick, shortened so that a drive takes milliseconds
        self.loop_ticks += 1
        step = self.script.get(self.loop_ticks)
        if step is not None:
            step(self.ctx)
        if self.until is None:
            done = self.loop_ticks > self.ticks
        else:
            done = self.until() or time.monotonic() > self.deadline
        if done:
            if self.trade_updates.handler is not None and self.trade_updates.drops > 0:
                self.trade_updates.restarted.wait(5.0)
            self.finished.set()
            return futures_wait(futures, timeout=30, return_when=return_when)
        return futures_wait(futures, timeout=0.005, return_when=return_when)

    def write_json(self, path: Path, payload: dict[str, Any]) -> None:
        self.docs.setdefault(path.name, []).append(json.loads(json.dumps(payload, default=str)))
        pf._atomic_write_json(path, payload)

    def statuses(self) -> list[str]:
        return [str(doc["status"]) for doc in self.docs.get(_EXECUTION_STATUS, [])]


def _run_p3_supervisor(
    root: Path,
    brokers: FaultInjectingAlpacaSim | dict[str, FaultInjectingAlpacaSim],
    *,
    session: str,
    ticks: int,
    script: dict[int, Callable[[SimpleNamespace], Any]] | None = None,
    host_session: str | None = None,
    data_client: Any = None,
    trade_updates: bool = False,
    scan_doc: dict[str, Any] | None = None,
    measure_skew: bool = False,
    cadence: float = 0.0,
    constants: dict[str, Any] | None = None,
    until: Callable[[], bool] | None = None,
    deadline: float = 10.0,
    socket_drops: dict[DataFeed, int] | None = None,
    update_drops: int = 0,
    quitting_feeds: tuple[DataFeed, ...] = (),
    now_utc: datetime | None = None,
) -> SimpleNamespace:
    """Run ``run_execution`` on the simulator: one live sim, or a dict of paper sims per account.

    ``host_session`` is what the host clock says (default ``session``); the simulator's own
    clock says ``session``. Without ``measure_skew`` the broker-clock comparison reads nothing
    (the simulator's virtual clock runs years ahead of the wall clock); with it, that gap is a
    host clock running behind. ``cadence`` is the stop-coverage timer in seconds, ``constants``
    patches further module constants, and ``scan_doc`` is written as the scanner manifest.
    """
    drive = _P3Drive(
        script or {},
        ticks,
        until=until,
        deadline=deadline,
        socket_drops=socket_drops,
        update_drops=update_drops,
        quitting_feeds=quitting_feeds,
    )
    ctx = drive.ctx
    data = _FreshQuotes(now_utc=now_utc) if data_client is None else data_client
    real_restore = execution.restore_guards

    def restore_guards(*args: Any, **kwargs: Any) -> dict[str, execution.Guard]:
        ctx.guards = real_restore(*args, **kwargs)  # adoption fills this same dict
        return ctx.guards

    patches: list[tuple[Any, str, Any]] = [
        (execution, "wait", drive.wait),
        (execution, "_atomic_write_json", drive.write_json),
        (execution, "_evaluate_promotion_apart", _key_a_here),
        (execution, "restore_guards", restore_guards),
        (execution, "STOP_COVERAGE_RECONCILE_SECS", cadence),
        (execution, "STREAM_RESTART_BACKOFF_BASE_SECS", 0.0),
    ]
    if now_utc is None or host_session is not None:
        patches.append(
            (
                execution.engine,
                "classify_us_equity_session_et",
                _session_classifier(host_session or session),
            )
        )
    patches += [(execution, name, value) for name, value in (constants or {}).items()]
    if not measure_skew:
        patches.append((execution, "_measure_broker_clock_skew", lambda _broker: None))
    live = isinstance(brokers, FaultInjectingAlpacaSim)
    shared_dir = root / "manifests"
    manifest_dir = root / "live" / "manifests" if live else shared_dir
    shared_dir.mkdir(parents=True, exist_ok=True)
    if scan_doc is not None:
        (shared_dir / _SCAN_MANIFEST).write_text(json.dumps(scan_doc), encoding="utf-8")

    with contextlib.ExitStack() as stack:
        if isinstance(brokers, FaultInjectingAlpacaSim):
            sim = brokers

            def build_coordinator(
                directory: Path, *, autonomous_opt_in: bool
            ) -> pf.AlpacaLiveVenueCoordinator:
                ctx.farm = pf.AlpacaLiveVenueCoordinator(
                    directory,
                    trading_client=sim,
                    data_client=data,
                    autonomous_opt_in=autonomous_opt_in,
                    market_streams=drive.streams,
                    trade_updates_stream=drive.trade_updates if trade_updates else None,
                )
                return ctx.farm

            def refresh_accounts(
                farm: pf.PaperFarmCoordinator, now: datetime, _session: str, **_kwargs: Any
            ) -> dict[str, dict[str, Any]]:
                # Stand-in for runner.refresh_accounts (it still demands the three paper accounts).
                inventory: dict[str, dict[str, Any]] = {}
                for acct, lane in farm.lanes.items():
                    broker = lane.trading_client
                    lane.start_equity = Decimal(str(broker.get_account().equity))
                    lane.equity_verified_at = now.timestamp()
                    inventory[acct] = {pos.symbol: pos for pos in broker.get_all_positions()}
                return inventory

            patches += [
                (execution, "build_live_venue_coordinator", build_coordinator),
                (execution, "refresh_accounts", refresh_accounts),
            ]
            stack.enter_context(
                mock.patch.object(
                    execution.runner, "verify_live_environment", lambda: False, create=True
                )
            )
        else:
            ctx.farm = pf.PaperFarmCoordinator(manifest_dir, alpaca_clients=brokers)
            # Never the coordinator's own streams: with paper keys in the environment those
            # would be real connections.
            update_streams = {_PA1: drive.trade_updates} if trade_updates else {}
            stack.enter_context(
                mock.patch.object(ctx.farm, "trade_update_streams", lambda: update_streams)
            )
            patches += [
                (execution, "verify_paper_environment", lambda: None),
                (execution, "resolve_alpaca_env_creds", lambda: ("", "")),
                (execution, "PaperFarmCoordinator", lambda _dir: ctx.farm),
                (execution, "StockDataStream", lambda *_args, feed: drive.streams[feed]),
                (
                    execution.ExtremeMoverScanner,
                    "from_env",
                    lambda: SimpleNamespace(data_client=data),
                ),
            ]
        if now_utc is not None:
            _anchor_execution_clock(stack, now_utc)
        for target, name, replacement in patches:
            stack.enter_context(mock.patch.object(target, name, replacement))
        if live:
            execution.run_execution(
                manifest_dir, venue_profile=LIVE_TIERED_VENUE_ID, shared_dir=shared_dir
            )
        else:
            execution.run_execution(manifest_dir)

    coverage_path = manifest_dir / _COVERAGE_MANIFEST
    return SimpleNamespace(
        farm=ctx.farm,
        drive=drive,
        ctx=ctx,
        status=json.loads((manifest_dir / _EXECUTION_STATUS).read_text("utf-8")),
        coverage=json.loads(coverage_path.read_text("utf-8")) if coverage_path.is_file() else None,
        manifest_dir=manifest_dir,
        shared_dir=shared_dir,
    )


def _paper_sims(
    session: Literal["RTH", "PRE_MARKET"] = "RTH",
) -> dict[str, FaultInjectingAlpacaSim]:
    return {acct: FaultInjectingAlpacaSim(session=session) for acct in pf.ALPACA_LANE_PROFILES}


def _entry_submits(sims: dict[str, FaultInjectingAlpacaSim], symbol: str) -> list[str]:
    """Outcome of every entry order (a limit buy) sent for ``symbol``, across the paper lanes."""
    return [
        call.outcome
        for sim in sims.values()
        for call in sim.calls("submit_order")
        if call.payload["symbol"] == symbol and call.payload["type"] == "limit"
    ]


def _scan_with_movers(*symbols: str) -> dict[str, Any]:
    """A fresh regular-session scan whose eligible long movers are ``symbols``."""
    doc, first, _side = _scan_with_one_mover("RTH", "LONG")
    template = doc["entries"][0]
    doc["entries"] = [template | {"symbol": symbol} for symbol in symbols]
    assert first == template["symbol"]
    return doc


class _LatestTrades:
    """Market-data client stand-in with a scriptable REST latest trade per symbol.

    It has no quote for the guard keepalive poll (a list of symbols), so the poll falls back to
    the latest trade scripted here. A single-symbol quote lookup gets a fresh quote.
    """

    def __init__(self) -> None:
        self.latest: dict[str, Any] = {}
        self.requests: list[Any] = []
        self.broken = False

    def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
        if not isinstance(request.symbol_or_symbols, str):
            return {}
        return _FreshQuotes().get_stock_latest_quote(request)

    def get_stock_latest_trade(self, request: Any) -> dict[str, Any]:
        self.requests.append(request)
        if self.broken:
            raise RuntimeError("market data REST is down")
        symbols = request.symbol_or_symbols
        wanted = [symbols] if isinstance(symbols, str) else list(symbols)
        return {symbol: self.latest[symbol] for symbol in wanted if symbol in self.latest}


def _contains_no_float(value: Any) -> bool:
    if isinstance(value, float):
        return False
    if isinstance(value, dict):
        return all(_contains_no_float(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_contains_no_float(item) for item in value)
    return True


def test_guard_acts_when_host_clock_behind(tmp_path: Path) -> None:
    # 1. The measurement: broker clock minus host clock, from the broker's own clock read.
    aligned = FaultInjectingAlpacaSim(paper=False, start=datetime.now(UTC))
    in_step = execution._measure_broker_clock_skew(aligned)
    assert in_step is not None and abs(in_step) < execution.CLOCK_SKEW_MAX_SECS
    aligned.advance(120)  # the broker is two minutes on: the host clock runs behind it
    behind = execution._measure_broker_clock_skew(aligned)
    assert behind is not None and Decimal("119") < behind < Decimal("121")
    aligned.fail_next("get_clock", 500)
    assert execution._measure_broker_clock_skew(aligned) is None
    no_stamp = SimpleNamespace(get_clock=lambda: SimpleNamespace(is_open=True))
    assert execution._measure_broker_clock_skew(no_stamp) is None
    assert [call.name for call in aligned.calls()] == ["get_clock"] * 3

    # 2. A guard orders prints by their exchange timestamp, never by the host clock.
    sim = _live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")
    farm, _lane = _live_farm(tmp_path / "direct", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")
    first_stop = guard.stop
    ahead = datetime.now(UTC) + timedelta(seconds=120)  # what a host 120 s behind is handed

    def feed(price: str, stamp: datetime) -> bool:
        return execution.drive_guard_price(guard, Decimal(price), "PRE_MARKET", trade_ts=stamp)

    assert feed("103.00", ahead) is True
    assert guard.stop > first_stop and guard.last_trade_ts == ahead
    ratcheted = guard.stop
    # An older print is out of order: it cannot trigger anything. One of the same instant counts.
    assert feed("90.00", ahead - timedelta(seconds=1)) is False
    assert guard.triggered is False and guard.stop == ratcheted
    assert feed("103.00", ahead) is True
    # One wrong timestamp cannot starve the guard: past the fallback window any print is taken.
    guard.last_price_mono -= execution.GUARD_PRICE_REST_FALLBACK_SECS + 1
    assert feed("103.10", ahead - timedelta(seconds=60)) is True
    assert guard.last_trade_ts == ahead - timedelta(seconds=60)
    assert sim.mutating_call_count == 0 and guard.protection_fault_code is None

    # 3. The supervisor on a host clock that runs behind. The simulator's clock is the true
    #    time, years ahead of the host, and the host clock alone would call the market closed.
    #    Sessions follow the broker clock and the guard exits on prints stamped "in the future".
    run_sim = _live_sim(session="PRE_MARKET")
    run_sim.open_position("NVDA", 10, "100.00")
    seen: dict[str, Any] = {"stamps": []}

    def breach_print(ctx: SimpleNamespace) -> None:
        if "price" not in seen:
            (resting,) = _resting_stops(run_sim, "NVDA")
            seen["price"] = Decimal(str(resting.stop_price)) - Decimal("0.50")
            run_sim.set_price("NVDA", str(seen["price"]))
        ctx.guards["NVDA"].last_exit_check = 0.0  # lift the one-second exit throttle
        seen["stamps"].append(run_sim.now)
        ctx.sip.deliver("NVDA", seen["price"], run_sim.now)

    run = _run_p3_supervisor(
        tmp_path / "behind",
        run_sim,
        session="PRE_MARKET",
        host_session="CLOSED",
        measure_skew=True,
        cadence=3600.0,
        ticks=4,
        script={2: breach_print, 3: breach_print},
    )
    assert len(seen["stamps"]) == 2
    assert all((stamp - datetime.now(UTC)).total_seconds() > 3600 for stamp in seen["stamps"])
    assert run_sim.inspect_position("NVDA") is None
    exit_order = run_sim.calls("submit_order")[-1].payload
    assert exit_order["type"] == "limit" and exit_order["extended_hours"] is True
    assert exit_order["side"] == "sell" and Decimal(str(exit_order["qty"])) == 10
    clock = run.status["clock_skew"]
    assert clock["status"] == "SKEWED" and clock["entries_blocked"] is True
    assert Decimal(clock["skew_secs"]) > 3600 and run.status["active_session"] == "PRE_MARKET"
    assert run.status["supervision_faults"]["process"] == 0
    assert run.status["last_trade_utc"] == {"sip": seen["stamps"][-1].isoformat()}

    # 4. Above one second of skew no entry goes out; with the clocks in step the same print
    #    does enter. Only entries are blocked: the guard above was not.
    for measured, submitted in ((True, []), (False, ["ok"])):
        sims = _paper_sims()
        scan_doc, symbol, _side = _scan_with_one_mover("RTH", "LONG")
        for paper_sim in sims.values():
            paper_sim.set_price(symbol, "100.00")
        paper = _run_p3_supervisor(
            tmp_path / f"entries-{measured}",
            sims,
            session="RTH",
            measure_skew=measured,
            cadence=3600.0,
            ticks=3,
            scan_doc=scan_doc,
            script={2: lambda ctx, symbol=symbol: ctx.sip.deliver(symbol, "100.00")},
        )
        assert _entry_submits(sims, symbol) == submitted
        assert paper.status["clock_skew"]["entries_blocked"] is measured
        assert paper.status["entry_fault"] is False


def test_feed_stall_falls_back_to_rest_and_exits(tmp_path: Path) -> None:
    # 1. No stream print ever arrives (and the SIP socket drops twice). The REST latest-trade
    #    poll drives the guard instead: it sees the breach and takes the position flat.
    sim = _live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")
    rest = _LatestTrades()
    rest.latest["NVDA"] = SimpleNamespace(price=100.0, timestamp=datetime.now(UTC))
    breach: dict[str, Decimal] = {}

    def price_falls_through_the_stop(_ctx: SimpleNamespace) -> None:
        (resting,) = _resting_stops(sim, "NVDA")
        breach["price"] = Decimal(str(resting.stop_price)) - Decimal("0.50")
        sim.set_price("NVDA", str(breach["price"]))
        rest.latest["NVDA"] = SimpleNamespace(
            price=float(breach["price"]), timestamp=datetime.now(UTC)
        )

    def lift_exit_throttle(ctx: SimpleNamespace) -> None:
        ctx.guards["NVDA"].last_exit_check = 0.0

    run = _run_p3_supervisor(
        tmp_path / "rest",
        sim,
        session="PRE_MARKET",
        data_client=rest,
        cadence=3600.0,
        ticks=5,
        socket_drops={DataFeed.SIP: 2},
        constants={"GUARD_PRICE_REST_FALLBACK_SECS": 0.0, "GUARD_REST_POLL_SECS": 0.0},
        script={2: price_falls_through_the_stop, 3: lift_exit_throttle, 4: lift_exit_throttle},
    )
    assert sim.inspect_position("NVDA") is None
    exit_order = sim.calls("submit_order")[-1].payload
    assert exit_order["type"] == "limit" and exit_order["extended_hours"] is True
    assert exit_order["side"] == "sell" and Decimal(str(exit_order["qty"])) == 10
    assert Decimal(str(exit_order["limit_price"])) < breach["price"]
    guard = run.ctx.guards["NVDA"]
    assert guard.last_price_source == "REST" and guard.lifecycle_closed is True
    # The same latest trade came back on later polls: it re-drove the guard only because its
    # exit was in progress, and no stream print was ever seen.
    assert run.status["last_trade_utc"] == {} and run.status["data_plane"]["rest_polls"] >= 3
    assert {tuple(request.symbol_or_symbols) for request in rest.requests} == {("NVDA",)}
    assert {request.feed for request in rest.requests} == {DataFeed.SIP}
    # The dropped socket did not end the supervisor: the stream was restarted and ran on.
    assert run.status["data_plane"]["stream_faults"] == {"market:sip": 2}
    assert run.drive.streams[DataFeed.SIP].runs == 3 and run.drive.loop_ticks == 6
    assert run.status["status"] == "STOPPED" and run.status["supervision_faults"]["rest_poll"] == 0
    # The poll is a market-data request: it took nothing from the trading rate budget.
    polls = run.status["data_plane"]["rest_polls"]
    assert polls == len(rest.requests)

    # 2. With the REST fallback down as well, the status says DATA_STALE and names the symbol.
    #    The resting native stop still covers the position. When data returns, the flag clears.
    stale_sim = _live_sim(session="PRE_MARKET")
    stale_sim.open_position("NVDA", 10, "100.00")
    down = _LatestTrades()
    down.broken = True

    def data_returns(_ctx: SimpleNamespace) -> None:
        down.broken = False
        down.latest["NVDA"] = SimpleNamespace(price=100.0, timestamp=datetime.now(UTC))

    stale_run = _run_p3_supervisor(
        tmp_path / "stale",
        stale_sim,
        session="PRE_MARKET",
        data_client=down,
        cadence=3600.0,
        ticks=4,
        constants={
            "GUARD_PRICE_REST_FALLBACK_SECS": 0.0,
            "GUARD_REST_POLL_SECS": 0.0,
            "GUARD_DATA_STALE_SECS": 0.5,
        },
        script={2: lambda _ctx: time.sleep(0.6), 3: data_returns},
    )
    statuses = stale_run.drive.statuses()
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    assert "DATA_STALE" in statuses
    stale_doc = next(
        doc for doc in stale_run.drive.docs[_EXECUTION_STATUS] if doc["status"] == "DATA_STALE"
    )
    assert stale_doc["data_plane"]["data_stale_symbols"] == ["NVDA"]
    assert stale_doc["active_positions"][0]["data_stale"] is True
    assert statuses[statuses.index("DATA_STALE") + 1] == "AWAITING_MARKET_DATA"
    assert stale_run.status["data_plane"]["data_stale_symbols"] == []
    assert stale_run.status["supervision_faults"]["rest_poll"] >= 1
    assert _stop_cover_qty(stale_sim, "NVDA") == 10 and _position_qty(stale_sim, "NVDA") == 10
    assert [call.name for call in stale_sim.calls(kind=MUTATING)] == ["submit_order"]

    # 3. One market stream ends on its own (upstream returns from run() when the subscription
    #    lacks the feed). Supervision goes on with the other: a position opened afterwards is
    #    still adopted and stopped, and the loop runs to its last tick.
    lone_sim = _live_sim(session="PRE_MARKET")
    lone = _run_p3_supervisor(
        tmp_path / "lone",
        lone_sim,
        session="PRE_MARKET",
        ticks=4,
        quitting_feeds=(DataFeed.BOATS,),
        constants={"STREAM_END_GRACE_SECS": 0.05},
        script={3: lambda _ctx: lone_sim.open_position("PLTR", 6, "50.00")},
    )
    assert lone.drive.streams[DataFeed.BOATS].runs == 1 and lone.drive.loop_ticks == 5
    assert lone.status["managed_symbols"] == ["PLTR"] and _stop_cover_qty(lone_sim, "PLTR") == 6
    assert "market:boats" in lone.status["data_plane"]["streams_ended"]
    assert lone.status["data_plane"]["stream_faults"] == {}


def test_live_regime_flip_requires_persistence_and_clears_on_revert(tmp_path: Path) -> None:
    assert (REGIME_FLIP_MIN_GENERATIONS, REGIME_FLIP_MIN_SECONDS) == (3, 180)
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    assert _stop_cover_qty(sim, "NVDA") == 10
    start = datetime.now(UTC)

    def scan(book: dict[str, execution.Guard], regime: int, seconds: int) -> list[str]:
        """One scan generation ``seconds`` after the first, with macro regime ``regime``."""
        return execution.apply_regime_flip_policy(
            book,
            market_regime=regime,
            rows={},
            session="RTH",
            generation_utc=start + timedelta(seconds=seconds),
        )

    # 1. Live: a regime against the long must stand for 3 generations AND 180 s. Three
    #    generations inside 120 s are not enough, and nothing is sent meanwhile.
    for seconds in (0, 60, 120):
        assert scan(guards, -1, seconds) == ["NVDA:REGIME_FLIP_PENDING"]
    assert guard.regime_flip_generations == 3 and guard.reverse_flatten is False
    # A revert starts the count over.
    assert scan(guards, 1, 150) == [] and guard.regime_flip_generations == 0
    assert guard.regime_flip_since is None
    # 180 s inside only two generations are not enough either.
    assert scan(guards, -1, 200) == ["NVDA:REGIME_FLIP_PENDING"]
    assert scan(guards, -1, 380) == ["NVDA:REGIME_FLIP_PENDING"]
    assert scan(guards, -1, 440) == ["NVDA:REGIME_FLIP_FLATTEN"]
    assert guard.reverse_flatten is True and guard.regime_flip_flatten is True
    assert sim.mutating_call_count == 1  # only the stop adoption placed

    # 2. The regime reverts before any print arrives: the flatten is withdrawn untouched.
    assert scan(guards, 1, 500) == ["NVDA:REGIME_FLIP_CLEARED"]
    assert guard.reverse_flatten is False and guard.regime_flip_flatten is False
    assert sim.mutating_call_count == 1 and _stop_cover_qty(sim, "NVDA") == 10

    # 3. It persists again and a print starts the exit: the guard frees its shares (the stop is
    #    cancelled) but has not sold yet. The revert withdraws the flatten and the trigger it
    #    caused; the reconciler puts the stop back and the next print sells nothing.
    for seconds in (600, 700, 800):
        scan(guards, -1, seconds)
    assert guard.reverse_flatten is True
    _tick(guard, "100.00", "RTH")
    assert guard.triggered is True and guard.trigger_cause == "REVERSE_FLATTEN"
    assert _stop_cover_qty(sim, "NVDA") == 0 and len(sim.calls("submit_order")) == 1
    assert scan(guards, 1, 860) == ["NVDA:REGIME_FLIP_CLEARED"]
    assert guard.reverse_flatten is False and guard.triggered is False
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        assert db.execute("SELECT exit_triggered FROM paper_entry_decisions").fetchall() == [
            (False,)
        ]
    assert _cover(farm, guards, "RTH") == [f"{_LIVE_ACCOUNT}:NVDA:STOP_ATTACHED"]
    _tick(guard, "100.00", "RTH")
    assert _position_qty(sim, "NVDA") == 10 and _stop_cover_qty(sim, "NVDA") == 10
    assert [call.payload["type"] for call in sim.calls("submit_order")] == ["stop", "stop"]

    # 4. Once the exit order is out, a revert no longer withdraws anything.
    for seconds in (900, 1000, 1100):
        scan(guards, -1, seconds)
    _tick(guard, "100.00", "RTH")
    _tick(guard, "100.00", "RTH")
    assert sim.calls("submit_order")[-1].payload["type"] == "market"
    assert sim.inspect_position("NVDA") is None
    assert scan(guards, 1, 1160) == ["NVDA:REGIME_REVERTED_EXIT_ALREADY_SENT"]
    assert guard.reverse_flatten is True

    # 5. A flatten that came from the stop or the peak-climax reverse is never withdrawn here.
    stop_sim = _live_sim(session="RTH")
    stop_sim.open_position("AMD", 10, "100.00")
    stop_farm, _stop_lane = _live_farm(tmp_path / "stop", stop_sim)
    stop_guards: dict[str, execution.Guard] = {}
    (stopped,) = execution.adopt_unmanaged_broker_positions(stop_farm, stop_guards, session="RTH")
    stopped.reverse_flatten = True  # as flatten_first_climax_reverse sets it
    assert scan(stop_guards, 1, 0) == [] and stopped.reverse_flatten is True

    # 6. Live, a leveraged long and its inverse held together (the owner's pair): no regime
    #    reading flattens either leg, however long it stands.
    pair_sim = _live_sim(session="RTH")
    pair_sim.open_position("SOXL", 82, "20.00")
    pair_sim.open_position("SOXS", 24, "30.00")
    pair_farm, _pair_lane = _live_farm(tmp_path / "pair", pair_sim)
    pair: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(pair_farm, pair, session="RTH")
    for seconds in (0, 100, 200, 300):
        assert scan(pair, 1, seconds) == ["SOXS:REGIME_FLIP_HELD_OPPOSING_PAIR"]
        assert scan(pair, -1, seconds) == ["SOXL:REGIME_FLIP_HELD_OPPOSING_PAIR"]
    assert not pair["SOXL"].reverse_flatten and not pair["SOXS"].reverse_flatten
    # Held alone, the inverse leg does flatten once a bullish regime has stood long enough.
    pair_sim.external_cancel(pair["SOXL"].child.id)
    pair_sim.open_position("SOXL", -82, "20.00")
    del pair["SOXL"]
    assert [scan(pair, 1, seconds) for seconds in (400, 500, 600)][-1] == [
        "SOXS:REGIME_FLIP_FLATTEN"
    ]

    # 7. Paper keeps flipping on the first generation, and a revert clears it there too.
    sims = _paper_sims()
    sims[_PA1].open_position("NVDA", 10, "100.00")
    paper_farm = pf.PaperFarmCoordinator(tmp_path / "paper", alpaca_clients=sims)
    paper_guards: dict[str, execution.Guard] = {}
    (paper_guard,) = execution.adopt_unmanaged_broker_positions(
        paper_farm, paper_guards, session="RTH"
    )
    assert scan(paper_guards, -1, 0) == ["NVDA:REGIME_FLIP_FLATTEN"]
    assert paper_guard.reverse_flatten is True
    assert scan(paper_guards, 1, 60) == ["NVDA:REGIME_FLIP_CLEARED"]
    assert paper_guard.reverse_flatten is False


def test_trade_update_flag_triggers_reconcile_without_scan_manifest(tmp_path: Path) -> None:
    # The stop-coverage timer is an hour away, so only the trade-update flag can reconcile.
    # A fill event (also a partial one) adopts and stops the new position on the next loop
    # tick; any other event, or none, does not. The stream's socket drops once and is restarted.
    outcomes: dict[str, tuple[list[str], Decimal, int]] = {}
    for label, update_event in (
        ("fill", "fill"),
        ("partial", "partial_fill"),
        ("accepted", "new"),
        ("silent", None),
    ):
        sim = _live_sim(session="PRE_MARKET")

        def owner_buys(
            ctx: SimpleNamespace,
            sim: FaultInjectingAlpacaSim = sim,
            update_event: str | None = update_event,
        ) -> None:
            sim.open_position("PLTR", 6, "50.00")
            if update_event is not None:
                ctx.drive.trade_updates.emit(update_event, "PLTR")

        run = _run_p3_supervisor(
            tmp_path / label,
            sim,
            session="PRE_MARKET",
            trade_updates=True,
            cadence=3600.0,
            ticks=3,
            update_drops=1,
            script={2: owner_buys},
        )
        plane = run.status["data_plane"]
        outcomes[label] = (
            run.status["managed_symbols"],
            _stop_cover_qty(sim, "PLTR"),
            plane["trade_update_fill_events"],
        )
        # No scanner manifest exists anywhere, and none was needed.
        assert list(run.shared_dir.iterdir()) == []
        assert not (run.manifest_dir / _SCAN_MANIFEST).exists()
        assert plane["trade_update_streams"] == [_LIVE_ACCOUNT]
        assert plane["stream_faults"] == {f"trade_updates:{_LIVE_ACCOUNT}": 1}
        assert run.drive.trade_updates.runs == 2 and run.drive.loop_ticks == 4
        assert run.status["stop_coverage"]["reconcile_faults"] == 0
        assert run.status["status"] == "STOPPED"
    assert outcomes["fill"] == (["PLTR"], Decimal("6"), 1) == outcomes["partial"]
    assert outcomes["accepted"] == ([], Decimal("0"), 0) == outcomes["silent"]

    # The paper farm consumes the same flag from its own trade-update stream.
    sims = _paper_sims("PRE_MARKET")

    def paper_fill(ctx: SimpleNamespace) -> None:
        sims[_PA1].open_position("PLTR", 6, "50.00")
        ctx.drive.trade_updates.emit("fill", "PLTR")

    paper = _run_p3_supervisor(
        tmp_path / "paper",
        sims,
        session="PRE_MARKET",
        trade_updates=True,
        cadence=3600.0,
        ticks=3,
        script={2: paper_fill},
    )
    assert paper.status["managed_symbols"] == ["PLTR"] and paper.status["paper_only"] is True
    assert _stop_cover_qty(sims[_PA1], "PLTR") == 6
    assert not (paper.manifest_dir / _SCAN_MANIFEST).exists()


def test_hand_opened_position_adopted_within_5s_without_scanner(tmp_path: Path) -> None:
    # The time-based fallback alone, on its real two-second cadence: no trade-update stream,
    # no trade print and no scanner manifest. A position opened by hand has its resting stop
    # within the five-second objective.
    assert execution.STOP_COVERAGE_RECONCILE_SECS <= 2.0
    sim = _live_sim(session="PRE_MARKET")
    marks: dict[str, float] = {}

    def owner_buys(_ctx: SimpleNamespace) -> None:
        sim.open_position("PLTR", 6, "50.00")
        marks["opened"] = time.monotonic()

    def protected() -> bool:
        if "opened" in marks and "protected" not in marks and _stop_cover_qty(sim, "PLTR") == 6:
            marks["protected"] = time.monotonic()
        return "protected" in marks

    run = _run_p3_supervisor(
        tmp_path / "slo",
        sim,
        session="PRE_MARKET",
        cadence=execution.STOP_COVERAGE_RECONCILE_SECS,
        ticks=0,
        until=protected,
        deadline=9.0,
        script={3: owner_buys},
    )
    assert "protected" in marks, "no resting stop within the deadline"
    assert marks["protected"] - marks["opened"] <= 5.0
    (stop,) = _resting_stops(sim, "PLTR")
    assert stop.time_in_force is TimeInForce.GTC and Decimal(str(stop.qty)) == 6
    assert stop.client_order_id.startswith("stop-adopted-")
    assert run.status["managed_symbols"] == ["PLTR"]
    assert run.status["adopted_external_positions_count"] == 1
    plane = run.status["data_plane"]
    assert plane["trade_update_streams"] == [] and plane["trade_update_fill_events"] == 0
    assert run.status["last_trade_utc"] == {} and list(run.shared_dir.iterdir()) == []
    assert run.status["stop_coverage"]["reconcile_faults"] == 0
    # The timer's reads were budgeted, outside the exit reserve (R14): two per reconcile.
    lane = run.farm.lanes[_LIVE_ACCOUNT]
    assert lane.counters.get("reads_deferred_total", 0) == 0
    assert _budget_slots_used(lane) >= 3


def test_lossless_coverage_record_schema_and_counts(tmp_path: Path) -> None:
    sim = _live_sim(session="PRE_MARKET")
    for symbol, qty in (
        ("AAA", "10"),
        ("BBB", "10"),
        ("CCC", "7"),
        ("EEE", "2.5"),
        ("FFF", "8"),
        ("GGG", "0.4"),
    ):
        sim.open_position(symbol, qty, "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")
    assert sorted(guards) == ["AAA", "BBB", "CCC", "EEE", "FFF"] and sim.mutating_call_count == 0
    # The account as the owner left it: a full GTC stop, a partial one, a DAY stop (not cover),
    # a native trailing stop, a position with a fractional part, and one opened after adoption.
    sim.submit_order(_sell_stop("AAA", 10, 95.0))
    sim.submit_order(_sell_stop("BBB", 4, 95.0))
    sim.submit_order(
        StopOrderRequest(
            symbol="CCC", qty=7, side=OrderSide.SELL, time_in_force=TimeInForce.DAY, stop_price=95.0
        )
    )
    sim.submit_order(
        TrailingStopOrderRequest(
            symbol="FFF",
            qty=8,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.GTC,
            trail_percent=1.5,
        )
    )
    sim.open_position("DDD", 5, "100.00")
    # A guard for a symbol the broker does not hold must add nothing: counts are broker truth.
    phantom = guards["AAA"]
    guards["ZZZ"] = phantom
    now = datetime(2026, 11, 27, 13, tzinfo=UTC)  # premarket
    for symbol in ("AAA", "BBB", "CCC", "EEE", "FFF"):
        stamp = now - timedelta(minutes=1) if symbol == "CCC" else now
        execution.drive_guard_price(guards[symbol], Decimal("100"), "PRE_MARKET", trade_ts=stamp)

    def record(session: str = "PRE_MARKET") -> dict[str, Any]:
        return execution.build_lossless_coverage_record(
            farm,
            guards,
            _broker_positions(sim),
            session=session,
            now_utc=now,
            last_feed_trade={DataFeed.SIP: datetime(2026, 11, 27, 15, 0, tzinfo=UTC)},
        )

    sim.reset_call_log()
    doc = record()
    # Two broker reads, positions and open orders; nothing else and nothing mutating.
    assert [call.name for call in sim.calls()] == ["get_all_positions", "get_orders"]
    assert doc["schema_version"] == "tier0.lossless-coverage.v1"
    assert doc["generator"] == "tier0_sota.live.execution.build_lossless_coverage_record"
    for key in (
        "generated_at_utc",
        "inputs_hash",
        "all_shares_protected",
        "share_protection_table",
        "ledger_broker_delta",
        "rate_budget",
        "natively_protected_shares",
        "synthetically_supervised_shares",
        "unprotected_shares_count",
    ):
        assert key in doc, key
    assert doc["environment"] == "LIVE" and doc["paper_only"] is False
    assert doc["live_execution_enabled"] is False and doc["session"] == "PRE_MARKET"
    assert _contains_no_float(doc) and json.loads(json.dumps(doc)) == doc
    table = {row["symbol"]: row for row in doc["share_protection_table"]}
    assert sorted(table) == ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
    counts = {
        symbol: (
            row["mode"],
            row["whole_shares"],
            row["natively_protected_shares"],
            row["synthetically_supervised_shares"],
            row["unprotected_shares_count"],
        )
        for symbol, row in table.items()
    }
    assert counts == {
        "AAA": ("SYNTHETIC_TICK_SUPERVISED", 10, 0, 10, 0),
        "BBB": ("SYNTHETIC_TICK_SUPERVISED", 10, 0, 10, 0),
        "CCC": ("UNPROTECTED:PROCESS_ONLY_DATA_STALE", 7, 0, 0, 7),
        "DDD": ("UNPROTECTED:NO_GUARD", 5, 0, 0, 5),
        "EEE": ("SYNTHETIC_TICK_SUPERVISED", 2, 0, 2, 0),
        "FFF": ("SYNTHETIC_TICK_SUPERVISED", 8, 0, 8, 0),
        "GGG": ("UNPROTECTED:FRACTIONAL_ONLY", 0, 0, 0, 0),
    }
    assert table["EEE"]["position_qty"] == "2.5"
    assert table["EEE"]["fractional_unprotected_qty"] == "0.5"
    assert table["DDD"]["guard_client_order_id"] is None
    assert table["AAA"]["guard_client_order_id"] == guards["AAA"].client_id
    assert len(table["FFF"]["native_stop_order_ids"]) == 1
    assert (doc["position_shares_total"], doc["natively_protected_shares"]) == (42, 0)
    assert (doc["synthetically_supervised_shares"], doc["unprotected_shares_count"]) == (30, 12)
    assert table["AAA"]["resting_stop_shares"] == 10
    assert table["BBB"]["resting_stop_shares"] == 4
    assert doc["fractional_unprotected_qty"] == "0.9" and doc["all_shares_protected"] is False
    # What holds entries (R13): no guard, or neither full native cover nor an exit in flight.
    # Less than one share (GGG) cannot carry a stop and holds nothing.
    assert doc["entry_hold_positions"] == [
        f"{_LIVE_ACCOUNT}:{symbol}" for symbol in ("BBB", "CCC", "DDD", "EEE")
    ]
    delta = doc["ledger_broker_delta"][_LIVE_ACCOUNT]
    assert delta["broker_position_not_in_ledger"] == ["DDD", "GGG"]
    assert delta["ledger_readable"] is True
    assert delta["ledger_open_not_at_broker"] == [] and delta["side_mismatch"] == []
    budget = doc["rate_budget"][_LIVE_ACCOUNT]
    assert (budget["max_rpm"], budget["entry_modify_rpm_budget"], budget["exit_reserve_rpm"]) == (
        1000,
        900,
        100,
    )
    assert budget["used_rpm_60s"] == _budget_slots_used(lane)
    assert doc["last_feed_trade_utc"] == {"sip": "2026-11-27T15:00:00+00:00"}
    assert "next regular open" in doc["offhours_exit_note"]

    # The hash names the inputs: the same account gives the same hash, a changed one another.
    assert record()["inputs_hash"] == doc["inputs_hash"]
    (aaa_stop,) = _resting_stops(sim, "AAA")
    sim.external_cancel(aaa_stop.id)
    after_cancel = record()
    assert after_cancel["inputs_hash"] != doc["inputs_hash"]
    row = next(r for r in after_cancel["share_protection_table"] if r["symbol"] == "AAA")
    # The guard still believes nothing about that stop that the record would repeat: with the
    # stop gone at the broker the shares are tick-supervised, not natively protected.
    assert (row["mode"], row["natively_protected_shares"]) == ("SYNTHETIC_TICK_SUPERVISED", 0)
    # With the market closed nothing can execute, so tick supervision protects nothing.
    closed = {r["symbol"]: r["mode"] for r in record("CLOSED")["share_protection_table"]}
    assert closed["AAA"] == closed["FFF"] == "UNPROTECTED:MARKET_CLOSED"
    # A position adoption cannot take (here: named as such) is reported but holds no entries.
    skipped = execution.build_lossless_coverage_record(
        farm,
        guards,
        _broker_positions(sim),
        session="PRE_MARKET",
        now_utc=now,
        last_feed_trade={},
        ineligible={f"{_LIVE_ACCOUNT}:DDD": {"reason": "ASSET_NOT_TRADABLE"}},
    )
    assert f"{_LIVE_ACCOUNT}:DDD" not in skipped["entry_hold_positions"]
    assert skipped["unprotected_shares_count"] == 12

    # The paper farm gets the same record, per lane.
    sims = _paper_sims("PRE_MARKET")
    sims[_PA1].open_position("NVDA", 10, "100.00")
    paper_farm = pf.PaperFarmCoordinator(tmp_path / "paper", alpaca_clients=sims)
    paper_guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(paper_farm, paper_guards, session="PRE_MARKET")
    _cover(paper_farm, paper_guards, "PRE_MARKET")
    execution.drive_guard_price(paper_guards["NVDA"], Decimal("100"), "PRE_MARKET", trade_ts=now)
    paper_doc = execution.build_lossless_coverage_record(
        paper_farm,
        paper_guards,
        {acct: {p.symbol: p for p in s.get_all_positions()} for acct, s in sims.items()},
        session="PRE_MARKET",
        now_utc=now,
        last_feed_trade={},
    )
    assert paper_doc["environment"] == "PAPER" and paper_doc["paper_only"] is True
    assert paper_doc["all_shares_protected"] is True and paper_doc["unprotected_shares_count"] == 0
    assert [row["mode"] for row in paper_doc["share_protection_table"]] == [
        "SYNTHETIC_TICK_SUPERVISED"
    ]
    assert sorted(paper_doc["rate_budget"]) == sorted(pf.ALPACA_LANE_PROFILES)
    assert paper_doc["rate_budget"][_PA1]["exit_reserve_rpm"] == 20

    # The supervisor writes it on its own cycle, for live and for paper, into its own directory.
    for label, brokers in (("live", _live_sim(session="PRE_MARKET")), ("paper", sims)):
        if isinstance(brokers, FaultInjectingAlpacaSim):
            brokers.open_position("NVDA", 10, "100.00")
        run = _run_p3_supervisor(
            tmp_path / f"run-{label}",
            brokers,
            session="PRE_MARKET",
            ticks=3,
            script={2: lambda ctx: ctx.sip.deliver("NVDA", "100")},
        )
        written = run.coverage
        assert written is not None and written["schema_version"] == "tier0.lossless-coverage.v1"
        assert written["complete"] is True and written["accounts_not_read"] == []
        assert written["all_shares_protected"] is True and written["position_shares_total"] == 10
        assert written["paper_only"] is (label == "paper") and _contains_no_float(written)
        assert written["entry_hold"]["held"] is False
        summary = run.status["lossless_coverage"]
        assert summary["manifest"] == _COVERAGE_MANIFEST
        assert summary["inputs_hash"] == written["inputs_hash"]
        assert summary["unprotected_shares_count"] == 0
        assert len(run.drive.docs[_COVERAGE_MANIFEST]) >= 1


def test_overnight_coverage_requires_current_eligible_supervision(tmp_path: Path) -> None:
    sim = _live_sim(session="OVERNIGHT")
    sim.open_position("AMD", 10, "100.00")
    sim.set_asset("AMD", attributes=["overnight_tradable"])
    farm, _lane = _live_farm(tmp_path, sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="OVERNIGHT")
    _cover(farm, guards, "OVERNIGHT")
    now = datetime(2026, 11, 30, 1, 0, 1, tzinfo=UTC)

    def row() -> dict[str, Any]:
        doc = execution.build_lossless_coverage_record(
            farm,
            guards,
            _broker_positions(sim),
            session="OVERNIGHT",
            now_utc=now,
            last_feed_trade={DataFeed.BOATS: now},
        )
        return doc["share_protection_table"][0]

    assert row()["resting_stop_shares"] == 10
    assert (row()["unprotected_reason"], row()["unprotected_shares_count"]) == (
        "NO_CONFIRMED_PRICE",
        10,
    )
    # A recent receipt of yesterday's trade and a print just before the session opened
    # are both insufficient. A poll that returns an old print cannot refresh its timestamp.
    prior = now - timedelta(days=1)
    execution.drive_guard_price(guard, Decimal("100"), "OVERNIGHT", trade_ts=prior)
    execution.drive_guard_price(guard, Decimal("100"), "OVERNIGHT", trade_ts=prior, source="REST")
    assert row()["unprotected_reason"] == "PROCESS_ONLY_DATA_STALE"
    execution.drive_guard_price(
        guard, Decimal("100"), "OVERNIGHT", trade_ts=now - timedelta(seconds=2)
    )
    assert row()["unprotected_reason"] == "PROCESS_ONLY_PRICE_OUTSIDE_SESSION"
    assert row()["unprotected_shares_count"] == 10
    execution.drive_guard_price(guard, Decimal("100"), "OVERNIGHT", trade_ts=now)
    assert (
        row()["synthetically_supervised_shares"] == 10 and row()["natively_protected_shares"] == 0
    )
    sim.set_asset("AMD", attributes=["overnight_tradable", "overnight_halted"])
    assert row()["unprotected_reason"] == "ASSET_NOT_OVERNIGHT_TRADABLE"
    assert row()["unprotected_shares_count"] == 10


@pytest.mark.parametrize(("qty", "through"), [("10", "97.00"), ("-10", "103.00")])
def test_crossed_stop_waits_for_executable_price_without_loosening(
    tmp_path: Path, qty: str, through: str
) -> None:
    sim = _live_sim(session="OVERNIGHT")
    sim.set_asset("AMD", attributes=["overnight_tradable"])
    sim.open_position("AMD", qty, "100.00")
    farm, _lane = _live_farm(tmp_path, sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="OVERNIGHT")
    floor = guard.stop
    sim.set_price("AMD", through)
    sim.reset_call_log()
    assert _cover(farm, guards, "CLOSED") == [
        f"{_LIVE_ACCOUNT}:AMD:STOP_AT_OR_THROUGH_BROKER_PRICE"
    ]
    assert guard.stop == floor and sim.mutating_call_count == 0
    # The broker's position mark cannot sell during closure. A subsequent BOATS print
    # drives the existing protective limit exit at the stored floor.
    _tick(guard, through, "OVERNIGHT")
    assert guard.stop == floor and sim.inspect_position("AMD") is None
    sent = sim.calls("submit_order")
    assert len(sent) == 1 and sent[0].payload["type"] == "limit"
    assert sent[0].payload["extended_hours"] is True


def _crossed_native_stop_error() -> APIError:
    return APIError(
        json.dumps(
            {
                "code": 42210000,
                "market_price": "103.00",
                "stop_price": "104.00",
                "message": "stop price must be less than current price",
            }
        ),
        SimpleNamespace(response=SimpleNamespace(status_code=422)),
    )


def test_native_stop_422_waits_for_fresh_evidence_when_position_mark_disagrees(
    tmp_path: Path,
) -> None:
    sim = _live_sim(session="OVERNIGHT")
    sim.set_asset("AMD", attributes=["overnight_tradable"])
    sim.open_position("AMD", 1, "104.50")
    farm, _lane = _live_farm(tmp_path, sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="OVERNIGHT")
    guard.stop = Decimal("104.00")
    sim.fail_next("submit_order", _crossed_native_stop_error())
    tag = f"{_LIVE_ACCOUNT}:AMD:STOP_AT_OR_THROUGH_BROKER_PRICE"
    assert _cover(farm, guards, "CLOSED") == [tag]
    assert (guard.stop_attach_fault_count, guard.next_stop_attach_mono) == (1, 0.0)
    # The position continues to show 104.50. No price tick arrived while the market was
    # closed. Reconciliation and a rebuild must not re-submit the rejected 104.00 stop.
    guards = execution.restore_guards(farm, _broker_positions(sim), existing_guards=guards)
    sim.reset_call_log()
    assert _cover(farm, guards, "CLOSED") == [tag] and sim.mutating_call_count == 0
    guard = guards["AMD"]
    now = datetime(2026, 11, 30, 1, 1, tzinfo=UTC)
    execution.drive_guard_price(
        guard, Decimal("104.50"), "OVERNIGHT", trade_ts=now - timedelta(minutes=1), now_utc=now
    )
    assert guard.native_stop_waiting_for_price
    execution.drive_guard_price(guard, Decimal("104.50"), "OVERNIGHT", trade_ts=now, now_utc=now)
    assert not guard.native_stop_waiting_for_price
    assert _cover(farm, guards, "OVERNIGHT") == [f"{_LIVE_ACCOUNT}:AMD:STOP_ATTACHED"]
    assert guard.stop == Decimal("104.00")


@pytest.mark.parametrize("breach", [False, True], ids=["reattach", "synthetic-exit"])
def test_repeated_native_stop_422_backs_off_overnight_mutations_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, breach: bool
) -> None:
    sims = {acct: FaultInjectingAlpacaSim(session="OVERNIGHT") for acct in pf.ALPACA_LANE_PROFILES}
    sim = sims["ALPACA_PA2"]
    sim.set_asset("NVDA", attributes=["overnight_tradable"])
    sim.open_position("NVDA", 1, "104.50")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="OVERNIGHT")
    guard.stop = Decimal("104.00")

    now = datetime(2026, 11, 30, 1, 1, tzinfo=UTC)
    mono = 1000.0
    monkeypatch.setattr(execution, "time", mock.Mock(wraps=time, monotonic=lambda: mono))
    tag = "ALPACA_PA2:NVDA:"

    def boats_tick(price: Decimal = Decimal("104.50")) -> None:
        nonlocal mono, now
        mono += 2.0
        now += timedelta(seconds=2)
        assert execution.drive_guard_price(guard, price, "OVERNIGHT", trade_ts=now, now_utc=now)

    def cover() -> list[str]:
        return execution.ensure_native_protective_stops(
            farm, guards, session="OVERNIGHT", now_utc=now
        )

    delays = (0, 2, 4, 8, 16, 32, 60, 60)
    for refusals, delay in enumerate(delays, start=1):
        boats_tick()
        assert not guard.native_stop_waiting_for_price
        sim.fail_next("submit_order", _crossed_native_stop_error())
        assert cover() == [tag + "STOP_AT_OR_THROUGH_BROKER_PRICE"]
        assert guard.native_stop_waiting_for_price
        assert guard.next_stop_attach_mono == (mono + delay if delay else 0.0)
        assert guard.stop_attach_fault_count == refusals
        assert len(sim.calls("submit_order")) == refusals
        # The second refusal expires at the next print. Longer delays skip intervening
        # native submissions without suppressing the guard's synthetic exit.
        for _ in range(2, delay, 2):
            if breach:
                assert mono + 2 < guard.next_stop_attach_mono
                boats_tick(guard.stop)
                assert guard.triggered and sim.inspect_position("NVDA") is None
                exit_order = sim.calls("submit_order")[-1].payload
                assert exit_order["type"] == "limit" and exit_order["extended_hours"]
                return
            boats_tick()
            assert not guard.native_stop_waiting_for_price
            assert cover() == [tag + "BACKOFF"]
            assert len(sim.calls("submit_order")) == refusals

    boats_tick()
    assert cover() == [tag + "STOP_ATTACHED"]
    assert _stop_cover_qty(sim, "NVDA") == 1
    assert (guard.stop_attach_fault_count, guard.next_stop_attach_mono) == (0, 0.0)
    assert len(sim.calls("submit_order")) == len(delays) + 1


@pytest.mark.parametrize("client_id", ["owner-stop", "stop-harness"])
def test_existing_native_cover_clears_stop_attach_backoff(tmp_path: Path, client_id: str) -> None:
    sim = _live_sim(session="OVERNIGHT")
    sim.open_position("AMD", 1, "104.50")
    farm, _lane = _live_farm(tmp_path, sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="OVERNIGHT")
    sim.fail_next("submit_order", 500)
    assert _cover(farm, guards, "OVERNIGHT") == [f"{_LIVE_ACCOUNT}:AMD:FAULT_HTTP_500"]
    assert guard.stop_attach_fault_count == 1 and guard.next_stop_attach_mono > 0

    # Coverage appeared at the broker while the guard was backing off.
    stop = _sell_stop("AMD", 1, float(guard.stop))
    stop.client_order_id = client_id
    sim.submit_order(stop)
    sim.reset_call_log()
    assert _cover(farm, guards, "OVERNIGHT") == []
    assert (guard.stop_attach_fault_count, guard.next_stop_attach_mono) == (0, 0.0)
    assert sim.mutating_call_count == 0


def test_closed_session_counts_dormant_stops_but_holds_only_the_missing_cover(
    tmp_path: Path,
) -> None:
    sims = _paper_sims()
    sims[_PA1].open_position("SOXL", 66_667, "36.50")
    sims["ALPACA_PA3"].open_position("SNDK", 1, "85.30")
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="CLOSED")
    sims["ALPACA_PA3"].submit_order(_sell_stop("SNDK", 1, 85))
    record = execution.build_lossless_coverage_record(
        farm,
        guards,
        {acct: {p.symbol: p for p in sim.get_all_positions()} for acct, sim in sims.items()},
        session="CLOSED",
        now_utc=datetime(2026, 11, 29, 17, tzinfo=UTC),
        last_feed_trade={},
    )
    assert record["unprotected_shares_count"] == 66_668
    assert record["entry_hold_positions"] == [f"{_PA1}:SOXL"]
    assert [
        (r["symbol"], r["resting_stop_shares"], r["mode"]) for r in record["share_protection_table"]
    ] == [("SOXL", 0, "UNPROTECTED:MARKET_CLOSED"), ("SNDK", 1, "UNPROTECTED:MARKET_CLOSED")]


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("status", [403, 422, 500])
def test_guarded_entry_journals_broker_outcome_without_scanner(
    tmp_path: Path, status: int, batched: bool
) -> None:
    # Direct and reverse dispatches do not go through the scanner's exception handler.
    sims = _paper_sims()
    farm = pf.PaperFarmCoordinator(tmp_path, alpaca_clients=sims)
    lane = farm.lanes[_PA1]
    sims[_PA1].fail_next("submit_order", status)
    with (
        lane.batch_ledger_conn() if batched else contextlib.nullcontext(),
        pytest.raises(APIError),
    ):
        lane.submit_guarded_entry(
            symbol="SOXS",
            side="LONG",
            ref_price=Decimal("55"),
            client_order_id="noesis-refused",
        )
    # Before restore: HTTP 500 is not a confirmed reject, so the ledger row stays open and locked.
    if status == 500:
        assert execution._ledger_broker_delta(lane, {})["ledger_open_not_at_broker"] == ["SOXS"]
        with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
            (pre_row,) = db.execute(
                "SELECT closed_at IS NOT NULL, close_cause FROM paper_entry_decisions"
            ).fetchall()
        assert pre_row == (False, None)
        assert lane.symbol_lock.snapshot() == {"SOXS": lane.account}
        assert lane.counters.get("entry_rejected_total", 0) == 0
    # Restart against complete flat paper broker snapshots (Item 1228 Case 1):
    # a 404 parent is still never treated as ENTRY_REJECTED_HTTP_500, and on PAPER it is
    # quarantined with LEDGER_ENTRY_ORDER_NOT_AT_BROKER so the symbol is not silently wedged.
    assert execution.restore_guards(farm, {acct: {} for acct in sims}) == {}
    assert execution._ledger_broker_delta(lane, {})["ledger_open_not_at_broker"] == []
    with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
        rows = db.execute(
            "SELECT closed_at IS NOT NULL, close_cause FROM paper_entry_decisions"
        ).fetchall()
        q_rows = (
            db.execute(
                "SELECT client_order_id, quarantine_reason FROM paper_entry_decisions_quarantine"
            ).fetchall()
            if ("paper_entry_decisions_quarantine",) in db.execute("SHOW TABLES").fetchall()
            else []
        )
    if status == 500:
        assert rows == []
        assert q_rows == [("noesis-refused", "LEDGER_ENTRY_ORDER_NOT_AT_BROKER")]
        assert lane.counters.get("ledger_ghost_rows_quarantined", 0) == 1
        assert lane.counters.get("entry_rejected_total", 0) == 0
        assert lane.symbol_lock.snapshot() == {"SOXS": lane.account}
    else:
        assert rows == [(True, f"ENTRY_REJECTED_HTTP_{status}")]
        assert q_rows == []
        assert lane.symbol_lock.snapshot() == {}
        assert lane.counters["entry_rejected_total"] == 1


def test_duplicate_client_id_is_not_a_flat_or_rejected_lifecycle(tmp_path: Path) -> None:
    sim = FaultInjectingAlpacaSim()
    lane = _paper_lane(tmp_path, sim)
    request = LimitOrderRequest(
        symbol="SOXS",
        qty=1,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
        limit_price=55,
        client_order_id="already-at-broker",
    )
    sim.submit_order(request)
    with pytest.raises(APIError, match="client_order_id must be unique"):
        lane.submit_guarded_entry(
            symbol="SOXS",
            side="LONG",
            ref_price=Decimal("55"),
            client_order_id="already-at-broker",
        )
    assert _open_ledger_rows(lane) == 1
    assert lane.symbol_lock.snapshot() == {"SOXS": lane.account}


def test_entry_rejection_closes_row_and_does_not_hold_entries(tmp_path: Path) -> None:
    # Paper farm: the broker refuses the first entry (HTTP 403, as for insufficient buying
    # power). That is the outcome of that one order: its row is closed with the code, its
    # symbol released, and the next candidate enters as if nothing had happened.
    sims = _paper_sims()
    for sim in sims.values():
        sim.set_price("NVDA", "100.00")
        sim.set_price("AMD", "100.00")
        sim.fail_next("submit_order", 403)

    def first_candidate(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("NVDA", "100.00")

    def second_candidate(ctx: SimpleNamespace) -> None:
        for sim in sims.values():
            sim.clear_faults()
        ctx.sip.deliver("AMD", "100.00")

    run = _run_p3_supervisor(
        tmp_path / "paper",
        sims,
        session="RTH",
        cadence=3600.0,
        ticks=4,
        scan_doc=_scan_with_movers("NVDA", "AMD"),
        script={2: first_candidate, 3: second_candidate},
    )
    assert _entry_submits(sims, "NVDA") == ["fault:403"]
    assert _entry_submits(sims, "AMD") == ["ok"]
    statuses = run.drive.statuses()
    assert "ENTRY_HELD" not in statuses and "ORDER_ACKNOWLEDGED" in statuses
    assert run.status["entry_fault"] is False and run.status["entry_hold"]["held"] is False
    assert run.status["entry_hold"]["holds_total"] == 0
    assert run.status["entry_rejected_total"] == {"403": 1}
    assert run.status["entry_holds"] == {"NVDA": "HTTP_403"}
    assert run.status["entry_hold_changes_total"] == {"HTTP_403": 1}
    assert run.status["supervision_faults"]["process"] == 0
    rows: list[tuple[Any, ...]] = []
    rejected_lanes = []
    for lane in run.farm.lanes.values():
        if not lane.duckdb_path.is_file():
            continue
        with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
            if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
                continue
            rows += db.execute(
                "SELECT symbol, closed_at IS NOT NULL, close_cause FROM paper_entry_decisions"
            ).fetchall()
        if lane.counters.get("entry_rejected_total"):
            rejected_lanes.append(lane)
    assert sorted(rows) == [("AMD", False, None), ("NVDA", True, "ENTRY_REJECTED_HTTP_403")]
    (rejected_lane,) = rejected_lanes
    assert rejected_lane.counters["entry_rejected_http_403"] == 1
    assert set(run.farm.symbol_lock.snapshot()) == {"AMD"}
    assert run.status["managed_symbols"] == ["AMD"]

    # A refused entry is not a round trip: the next candidate in that symbol is a first entry.
    # After a real closed round trip it is a re-entry (and on live that would be owner lineage).
    for close_cause, origin in (
        ("ENTRY_REJECTED_HTTP_422", "TREND_ALIGNED_LONG"),
        (None, "TREND_ALIGNED_LONG_REENTRY"),
    ):
        root = tmp_path / f"after-{close_cause}"
        later_sims = _paper_sims()
        for sim in later_sims.values():
            sim.set_price("NVDA", "100.00")
        seeded = pf.PaperFarmCoordinator(root / "manifests", alpaca_clients=later_sims)
        _seed_closed_round_trip(seeded.lanes[_PA1], "NVDA", "LONG")
        with duckdb.connect(str(seeded.lanes[_PA1].duckdb_path)) as db:
            db.execute("UPDATE paper_entry_decisions SET close_cause=?", [close_cause])
        later = _run_p3_supervisor(
            root,
            later_sims,
            session="RTH",
            cadence=3600.0,
            ticks=3,
            scan_doc=_scan_with_movers("NVDA"),
            script={2: first_candidate},
        )
        assert _entry_submits(later_sims, "NVDA") == ["ok"]
        origins: list[str] = []
        for lane in later.farm.lanes.values():
            with duckdb.connect(str(lane.duckdb_path), read_only=True) as db:
                if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
                    continue
                origins += [
                    str(row[0])
                    for row in db.execute(
                        "SELECT origin FROM paper_entry_decisions WHERE closed_at IS NULL"
                    ).fetchall()
                ]
        assert origins == [origin]

    # Live lane: the same function closes the row with its code and releases the symbol.
    live_sim = _live_sim(session="RTH")
    live_farm, live_lane = _live_farm(tmp_path / "live", live_sim)
    live_lane.equity_verified_at = time.time()
    live_sim.fail_next("submit_order", 422)
    with pytest.raises(APIError):
        live_lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("100"),
            entry_authority="OWNER_LINEAGE",
            client_order_id="noesis-refused",
        )
    assert live_farm.symbol_lock.snapshot() == {}
    assert _open_ledger_rows(live_lane) == 0 and live_sim.inspect_orders("all") == []
    assert live_lane.counters["entry_rejected_total"] == 1
    assert execution._collect_open_symbol_sides(live_farm) == {}

    # An entry that fails in any other way (here the broker answers 500, so the order may or
    # may not exist) is that attempt's fault: counted, its symbol kept reserved, and no hold.
    # The next candidate still enters.
    flaky = _paper_sims()
    for sim in flaky.values():
        sim.set_price("NVDA", "100.00")
        sim.set_price("AMD", "100.00")
        sim.fail_next("submit_order", 500)

    def after_the_error(ctx: SimpleNamespace) -> None:
        for sim in flaky.values():
            sim.clear_faults()
        ctx.sip.deliver("AMD", "100.00")

    errored = _run_p3_supervisor(
        tmp_path / "flaky",
        flaky,
        session="RTH",
        cadence=3600.0,
        ticks=4,
        scan_doc=_scan_with_movers("NVDA", "AMD"),
        script={2: first_candidate, 3: after_the_error},
    )
    assert _entry_submits(flaky, "NVDA") == ["fault:500"]
    assert _entry_submits(flaky, "AMD") == ["ok"]
    assert errored.status["supervision_faults"]["process"] == 1
    assert errored.status["entry_rejected_total"] == {}
    assert "ENTRY_HELD" not in errored.drive.statuses()
    assert errored.status["entry_fault"] is False
    assert errored.status["entry_hold"]["holds_total"] == 0
    # The row of the order that may exist stays open (it reserves the symbol), beside AMD's.
    assert sum(_open_ledger_rows(lane) for lane in errored.farm.lanes.values()) == 2


def test_single_guard_fault_does_not_stop_other_symbols(tmp_path: Path) -> None:
    # Paper farm, regular session: two guarded positions and one scanner candidate. The broker
    # fails every stop replace of NVDA's guard (HTTP 500). That is NVDA's protection fault with
    # a consecutive count. AMD's stop is still ratcheted, the candidate still enters, and when
    # the broker answers again NVDA's fault is gone.
    sims = _paper_sims()
    holder = sims[_PA1]
    for symbol in ("NVDA", "AMD"):
        holder.open_position(symbol, 10, "100.00")
    for sim in sims.values():
        sim.set_price("MU", "100.00")
    seen: dict[str, Any] = {}

    def nvda_replace_fails_twice(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        seen["nvda_stop"], seen["amd_stop"] = guard.stop, ctx.guards["AMD"].stop
        holder.set_price("NVDA", "104.00")
        faults = []
        for _ in range(2):
            holder.fail_next("replace_order_by_id", 500)
            guard.last_stop_replace_mono = 0.0  # lift the one-second replace throttle (R14)
            ctx.sip.deliver("NVDA", "104.00")
            faults.append((guard.protection_fault_code, guard.protection_fault_count))
        seen["faults"] = faults

    def others_carry_on(ctx: SimpleNamespace) -> None:
        holder.set_price("AMD", "104.00")
        ctx.sip.deliver("AMD", "104.00")
        holder.complete_replace()
        ctx.guards["AMD"].fetch()
        ctx.sip.deliver("MU", "100.00")
        seen["nvda_fault_while_others_ran"] = ctx.guards["NVDA"].protection_fault_code

    def broker_answers_again(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        guard.last_stop_replace_mono = 0.0
        ctx.sip.deliver("NVDA", "104.00")
        holder.complete_replace()
        guard.fetch()
        seen["after"] = (guard.protection_fault_code, guard.protection_fault_count, guard.stop)

    run = _run_p3_supervisor(
        tmp_path / "paper",
        sims,
        session="RTH",
        cadence=3600.0,
        ticks=5,
        scan_doc=_scan_with_movers("MU"),
        script={2: nvda_replace_fails_twice, 3: others_carry_on, 4: broker_answers_again},
    )
    assert seen["faults"] == [("SUPERVISION_ERROR_APIERROR", 1), ("SUPERVISION_ERROR_APIERROR", 2)]
    assert seen["nvda_fault_while_others_ran"] == "SUPERVISION_ERROR_APIERROR"
    assert run.ctx.guards["AMD"].stop > seen["amd_stop"]
    assert _entry_submits(sims, "MU") == ["ok"]
    assert seen["after"][:2] == (None, 0) and seen["after"][2] > seen["nvda_stop"]
    assert [call.outcome for call in holder.calls("replace_order_by_id")] == [
        "fault:500",
        "fault:500",
        "ok",
        "ok",
    ]
    statuses = run.drive.statuses()
    assert "ENTRY_HELD" not in statuses and run.status["entry_fault"] is False
    # A guard's fault is the guard's: it is not even a fault of the print-processing path.
    assert run.status["supervision_faults"]["process"] == 0
    assert run.status["protection_faults"] == {}
    assert sorted(run.status["managed_symbols"]) == ["AMD", "MU", "NVDA"]

    # Live lane, directly: the fault stays with its guard and is reported with its count.
    live_sim = _live_sim(session="RTH")
    for symbol in ("NVDA", "AMD"):
        live_sim.open_position(symbol, 10, "100.00")
    live_farm, live_lane = _live_farm(tmp_path / "live", live_sim)
    live_guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(live_farm, live_guards, session="RTH")
    for symbol in ("NVDA", "AMD"):
        live_sim.set_price(symbol, "104.00")
    stamp = datetime.now(UTC)
    for expected in (1, 2, 3):
        live_sim.fail_next("replace_order_by_id", 500)
        live_guards["NVDA"].last_stop_replace_mono = 0.0
        assert (
            execution.drive_guard_price(
                live_guards["NVDA"], Decimal("104.00"), "RTH", trade_ts=stamp
            )
            is False
        )
        assert live_guards["NVDA"].protection_fault_count == expected
    assert live_guards["NVDA"].protection_fault_count >= execution.PROTECTION_FAULT_ALERT_COUNT
    assert live_lane.counters["protection_faults"] == 3
    assert execution.drive_guard_price(live_guards["AMD"], Decimal("104.00"), "RTH", trade_ts=stamp)
    live_sim.complete_replace()
    live_guards["AMD"].fetch()
    assert live_guards["AMD"].protection_fault_code is None
    snapshot = live_guards["NVDA"].to_position_snapshot("RTH")
    assert snapshot["protection_fault_code"] == "SUPERVISION_ERROR_APIERROR"
    assert snapshot["protection_fault_count"] == 3
    # Three in a row alert; a spent exit ladder alerts at once (nothing is left to try).
    assert execution.protection_fault_alerts("SUPERVISION_ERROR_APIERROR", 2) is False
    assert execution.protection_fault_alerts("SUPERVISION_ERROR_APIERROR", 3) is True
    assert execution.protection_fault_alerts("EXIT_LADDER_EXHAUSTED", 1) is True
    assert execution.protection_fault_alerts(None, 9) is False
    # The native stops of both positions rest untouched by the fault.
    assert _stop_cover_qty(live_sim, "NVDA") == 10 == _stop_cover_qty(live_sim, "AMD")


def test_protection_gap_holds_entries_and_self_clears(tmp_path: Path) -> None:
    record_path = tmp_path / "paper" / "manifests" / execution.ENTRY_HOLD_RECORDS_FILENAME
    record_path.mkdir(parents=True)
    # Paper farm. The stop of a held position is cancelled from outside. The next reconcile
    # finds a broker position without a working protective order: entries are held, with cause
    # and time, while that same reconcile puts the stop back. The reconcile after that finds
    # every position protected and the hold clears itself; the held candidate then enters.
    sims = _paper_sims()
    holder = sims[_PA1]
    holder.open_position("NVDA", 10, "100.00")
    for sim in sims.values():
        sim.set_price("MU", "100.00")
    seen: dict[str, Any] = {}

    def stop_cancelled_from_outside(_ctx: SimpleNamespace) -> None:
        (resting,) = _resting_stops(holder, "NVDA")
        holder.external_cancel(resting.id)

    def candidate_during_the_hold(ctx: SimpleNamespace) -> None:
        seen["held_doc"] = ctx.drive.docs[_EXECUTION_STATUS][-1]
        ctx.sip.deliver("MU", "100.00")
        seen["submits_while_held"] = _entry_submits(sims, "MU")

    def candidate_after_the_hold(ctx: SimpleNamespace) -> None:
        seen["cleared_doc"] = ctx.drive.docs[_EXECUTION_STATUS][-1]
        record_path.rmdir()
        ctx.sip.deliver("MU", "100.00")

    run = _run_p3_supervisor(
        tmp_path / "paper",
        sims,
        session="RTH",
        ticks=5,
        scan_doc=_scan_with_movers("MU"),
        script={
            2: stop_cancelled_from_outside,
            3: candidate_during_the_hold,
            4: candidate_after_the_hold,
        },
    )
    held = seen["held_doc"]
    assert held["status"] == "ENTRY_HELD" and held["entry_fault"] is True
    assert held["entry_hold"]["held"] is True and held["entry_hold"]["cause"] == "PROTECTION_GAP"
    assert held["entry_hold"]["positions"] == [f"{_PA1}:NVDA"]
    assert held["entry_hold"]["since_utc"] is not None
    assert seen["submits_while_held"] == []
    cleared = seen["cleared_doc"]
    assert cleared["status"] != "ENTRY_HELD" and cleared["entry_fault"] is False
    assert cleared["entry_hold"]["held"] is False and cleared["entry_hold"]["positions"] == []
    assert cleared["entry_hold"]["last_cleared_utc"] is not None
    assert _entry_submits(sims, "MU") == ["ok"]
    assert _stop_cover_qty(holder, "NVDA") == 10
    assert run.status["entry_fault"] is False and run.status["entry_hold"]["holds_total"] == 1
    statuses = run.drive.statuses()
    assert statuses.count("ENTRY_HELD") == 1
    # The coverage manifest of the paper farm recorded the gap and its end.
    gaps = [doc["entry_hold_positions"] for doc in run.drive.docs[_COVERAGE_MANIFEST]]
    assert [f"{_PA1}:NVDA"] in gaps and gaps[-1] == []

    assert len(record_path.read_text().splitlines()) == 1

    # Live lane: the same check and the same self-clearing hold, written to the live directory.
    live_sim = _live_sim(session="PRE_MARKET")
    live_sim.open_position("NVDA", 10, "100.00")

    def live_stop_cancelled(_ctx: SimpleNamespace) -> None:
        _ctx.sip.deliver("NVDA", "100")
        (resting,) = _resting_stops(live_sim, "NVDA")
        live_sim.external_cancel(resting.id)

    live = _run_p3_supervisor(
        tmp_path / "live", live_sim, session="PRE_MARKET", ticks=4, script={2: live_stop_cancelled}
    )
    live_docs = live.drive.docs[_EXECUTION_STATUS]
    assert [doc["entry_fault"] for doc in live_docs if doc["status"] == "ENTRY_HELD"] == [True]
    assert live.status["entry_fault"] is False and live.status["entry_hold"]["holds_total"] == 1
    assert live.status["paper_only"] is False and _stop_cover_qty(live_sim, "NVDA") == 10
    assert live.coverage["all_shares_protected"] is True
    assert live.coverage["entry_hold"]["held"] is False

    # A position adoption cannot take (no whole share) never holds entries.
    odd_sim = _live_sim(session="PRE_MARKET")
    odd_sim.open_position("NVDA", "0.4", "100.00")
    odd = _run_p3_supervisor(tmp_path / "odd", odd_sim, session="PRE_MARKET", ticks=3)
    assert "ENTRY_HELD" not in odd.drive.statuses() and odd.status["entry_fault"] is False
    assert odd.coverage["fractional_unprotected_qty"] == "0.4"
    assert odd.coverage["unprotected_shares_count"] == 0


def test_stale_entry_fault_in_status_file_is_cleared_on_start(tmp_path: Path) -> None:
    stale = {
        "status": "ENTRY_HELD",
        "entry_fault": True,
        "generated_at_utc": "2026-11-27T15:32:00Z",
    }

    # Paper farm: the status file of the earlier process says entries are held. The new process
    # does not read that back: its first report already says otherwise, and the candidate enters.
    sims = _paper_sims()
    for sim in sims.values():
        sim.set_price("NVDA", "100.00")
    paper_dir = tmp_path / "paper" / "manifests"
    paper_dir.mkdir(parents=True)
    (paper_dir / _EXECUTION_STATUS).write_text(json.dumps(stale), encoding="utf-8")
    run = _run_p3_supervisor(
        tmp_path / "paper",
        sims,
        session="RTH",
        cadence=3600.0,
        ticks=3,
        scan_doc=_scan_with_movers("NVDA"),
        script={2: lambda ctx: ctx.sip.deliver("NVDA", "100.00")},
    )
    assert run.manifest_dir == paper_dir
    first = run.drive.docs[_EXECUTION_STATUS][0]
    assert first["status"] == "AWAITING_MARKET_DATA" and first["entry_fault"] is False
    assert all(doc["entry_fault"] is False for doc in run.drive.docs[_EXECUTION_STATUS])
    assert "ENTRY_HELD" not in run.drive.statuses()
    assert _entry_submits(sims, "NVDA") == ["ok"]
    assert run.status["entry_fault"] is False and run.status["entry_hold"]["holds_total"] == 0

    # Live lane: the same stale file in the live directory is overwritten the same way.
    live_sim = _live_sim(session="PRE_MARKET")
    live_sim.open_position("NVDA", 10, "100.00")
    live_dir = tmp_path / "live" / "live" / "manifests"
    live_dir.mkdir(parents=True)
    (live_dir / _EXECUTION_STATUS).write_text(json.dumps(stale), encoding="utf-8")
    live = _run_p3_supervisor(
        tmp_path / "live",
        live_sim,
        session="PRE_MARKET",
        ticks=3,
        script={1: lambda ctx: ctx.sip.deliver("NVDA", "100")},
    )
    assert live.manifest_dir == live_dir
    assert [doc["entry_fault"] for doc in live.drive.docs[_EXECUTION_STATUS]] == [False] * len(
        live.drive.docs[_EXECUTION_STATUS]
    )
    assert live.status["entry_fault"] is False and live.status["managed_symbols"] == ["NVDA"]
    assert _stop_cover_qty(live_sim, "NVDA") == 10


def test_stop_replaces_are_throttled_and_reads_spare_the_exit_reserve(tmp_path: Path) -> None:
    # R14, replaces: at most one stop replace per guard and second, also for a rising price.
    sim = _live_sim(session="RTH")
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    sim.set_price("NVDA", "104.00")
    guard.on_price(Decimal("104.00"), "RTH")
    sim.complete_replace()
    guard.fetch()
    first = guard.stop
    assert len(sim.calls("replace_order_by_id")) == 1
    sim.set_price("NVDA", "108.00")
    guard.on_price(Decimal("108.00"), "RTH")  # inside the same second: nothing is sent
    assert guard.stop == first and len(sim.calls("replace_order_by_id")) == 1
    guard.last_stop_replace_mono -= 1.5
    guard.on_price(Decimal("108.00"), "RTH")
    sim.complete_replace()
    guard.fetch()
    assert guard.stop > first and len(sim.calls("replace_order_by_id")) == 2
    assert lane.counters["stop_replaces"] == 2
    (resting,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(resting.stop_price)) == guard.stop

    # R14, reads: a broker read takes a slot outside the exit reserve, or it is deferred and
    # counted. With the entry/modify part of the budget spent, the snapshot of the timer makes
    # no request at all and the whole reserve is still there for protective orders.
    read_sim = _live_sim(session="PRE_MARKET")
    read_sim.open_position("NVDA", 10, "100.00")
    read_farm, read_lane = _live_farm(tmp_path / "reads", read_sim)
    read_guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(read_farm, read_guards, session="PRE_MARKET")
    now = datetime.now(UTC)
    # With budget: exactly two read slots per lane, and the reconciler reuses those reads.
    read_sim.reset_call_log()
    snapshots, tags = execution._read_broker_snapshots(read_farm, now.timestamp())
    assert tags == [] and list(snapshots) == [_LIVE_ACCOUNT]
    assert [call.name for call in read_sim.calls()] == ["get_all_positions", "get_orders"]
    assert _budget_slots_used(read_lane) == 2
    read_sim.reset_call_log()
    assert execution.ensure_native_protective_stops(
        read_farm, read_guards, session="PRE_MARKET", now_utc=now, snapshots=snapshots
    ) == [f"{_LIVE_ACCOUNT}:NVDA:STOP_ATTACHED"]
    assert [call.name for call in read_sim.calls()] == ["submit_order"]
    # An account that was not read this cycle is left alone.
    unread = execution.ensure_native_protective_stops(
        read_farm, read_guards, session="PRE_MARKET", now_utc=now, snapshots={}
    )
    assert unread == []
    # Entry/modify budget spent: reads are deferred, counted, and send nothing.
    budget = read_lane.rate_budget
    spare = budget.max_rpm - budget.exit_reserve_rpm - _budget_slots_used(read_lane)
    for _ in range(spare):
        assert budget.try_consume(now.timestamp(), is_exit=False) is True
    read_sim.reset_call_log()
    assert execution._consume_read_slot(read_lane, now.timestamp()) is False
    assert execution._read_broker_snapshots(read_farm, now.timestamp()) == (
        {},
        [f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"],
    )
    assert read_sim.calls() == [] and read_lane.counters["reads_deferred_total"] == 2
    assert _budget_slots_used(read_lane) == budget.max_rpm - budget.exit_reserve_rpm
    for _ in range(budget.exit_reserve_rpm):
        assert budget.try_consume(now.timestamp(), is_exit=True) is True
    assert budget.try_consume(now.timestamp(), is_exit=True) is False

    # The timer of the supervisor with the entry/modify budget spent: its reads are deferred,
    # so the reconcile and the audit leave that lane alone, say so, and attest nothing. No
    # request goes out and nothing is held on a guess.
    starved_sim = _live_sim(session="PRE_MARKET")
    starved_sim.open_position("NVDA", 10, "100.00")

    def spend_the_entry_budget(ctx: SimpleNamespace) -> None:
        starved = ctx.farm.lanes[_LIVE_ACCOUNT].rate_budget
        for _ in range(starved.max_rpm):
            starved.try_consume(time.time(), is_exit=False)
        starved_sim.reset_call_log()

    starved_run = _run_p3_supervisor(
        tmp_path / "starved",
        starved_sim,
        session="PRE_MARKET",
        ticks=3,
        script={1: spend_the_entry_budget},
    )
    deferred = [f"{_LIVE_ACCOUNT}:*:READ_DEFERRED"]
    assert starved_run.status["stop_coverage"]["last_actions"] == deferred
    assert starved_run.status["stop_coverage"]["reconcile_faults"] == 0
    assert starved_run.coverage["complete"] is False
    assert starved_run.coverage["accounts_not_read"] == [_LIVE_ACCOUNT]
    assert starved_run.coverage["all_shares_protected"] is False
    assert starved_run.status["entry_fault"] is False
    assert starved_run.status["entry_hold"]["holds_total"] == 0
    starved_lane = starved_run.farm.lanes[_LIVE_ACCOUNT]
    assert starved_lane.counters["reads_deferred_total"] >= 3
    assert starved_sim.calls() == [] and _stop_cover_qty(starved_sim, "NVDA") == 10


def test_pending_replace_in_transit_does_not_double_count_or_cancel_stop(tmp_path: Path) -> None:
    """In-transit pending_replace/pending_new stops are never cancelled or double-counted."""
    sim = FaultInjectingAlpacaSim(paper=False, session="RTH", replace_pending="until_completed")
    sim.open_position("NVDA", 10, "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")
    confirmed_stop = guard.stop

    sim.set_price("NVDA", "105.00")
    guard.last_stop_replace_mono = 0.0
    guard.on_price(Decimal("105.00"), "RTH")
    # Replacement is in transit (pending_new): guard.stop stays at the confirmed broker price.
    assert guard.stop == confirmed_stop
    assert lane.counters["stop_replaces"] == 1

    # Reconciler waits quietly instead of cancelling the in-transit replacement.
    assert _cover(farm, guards, "RTH") == []
    assert sim.calls("cancel_order_by_id") == []

    # Coverage auditor counts exactly 10 covered shares (does not double-count pending_new).
    now = datetime.now(UTC)
    cov = execution.build_lossless_coverage_record(
        farm,
        guards,
        _broker_positions(sim),
        session="RTH",
        now_utc=now,
        last_feed_trade={DataFeed.SIP: now},
        open_orders={_LIVE_ACCOUNT: list(sim.inspect_orders("open"))},
    )
    assert _contains_no_float(cov)
    assert cov["all_shares_protected"] is True and cov["unprotected_shares_count"] == 0
    assert cov["natively_protected_shares"] == 10
    assert cov["share_protection_table"][0]["natively_protected_shares"] == 10

    # Asynchronous rejection of the pending_new successor re-links to the surviving open stop.
    pending_successor = next(
        o for o in sim.inspect_orders("open", "NVDA") if o.status is OrderStatus.PENDING_NEW
    )
    sim.reject_order(pending_successor.id)
    guard.fetch()
    assert guard.stop == confirmed_stop
    assert guard.child is not None and _stop_cover_qty(sim, "NVDA") == 10

    # A subsequent ratchet completes cleanly once the broker confirms the replace.
    sim.set_price("NVDA", "106.00")
    guard.last_stop_replace_mono = 0.0
    guard.on_price(Decimal("106.00"), "RTH")
    sim.complete_replace()
    guard.fetch()
    assert guard.stop > confirmed_stop
    (resting,) = _resting_stops(sim, "NVDA")
    assert Decimal(str(resting.stop_price)) == guard.stop and Decimal(str(resting.qty)) == 10


def test_tier1_owner_lineage_auto_reverse_and_60s_reentry_on_live(tmp_path: Path) -> None:
    """Tier 1 permits owner-lineage reverse & 60s re-entry on live while Tier 3 stays off."""
    assert pf.LIVE_LINEAGE_ENTRIES_ENABLED is True
    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100.00")
    sim.set_price("AMD", "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    assert lane.live_execution_enabled is False
    lane.equity_verified_at = time.time()

    # Seed an OWNER_ADOPTED closed round trip for NVDA and an unattributed closed row for AMD.
    lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(lane.duckdb_path)) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, decision_price, "
            "arrival_price, session, origin, annual_rate, initial_stop, natr_pct, "
            "entry_authority, closed_at) "
            "VALUES ('adopt-nvda-1', 'NVDA', 'LONG', 100, 100, 'RTH', 'ADOPTED_EXTERNAL', "
            "0, 98, 0.012, 'OWNER_ADOPTED', now() - INTERVAL '2 minutes')"
        )
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id, symbol, side, decision_price, "
            "arrival_price, session, origin, annual_rate, initial_stop, natr_pct, closed_at) "
            "VALUES ('scan-amd-1', 'AMD', 'LONG', 100, 100, 'RTH', 'TREND_ALIGNED_LONG', "
            "0, 98, 0.012, now() - INTERVAL '2 minutes')"
        )
    assert execution._symbol_has_owner_lineage(lane, "NVDA") is True
    assert execution._symbol_has_owner_lineage(lane, "AMD") is False

    # Tier 3 autonomous entry remains refused (live_execution_enabled=False).
    held = lane.submit_guarded_entry(
        symbol="AMD",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        now_s=time.time(),
        client_order_id="live-t3-refused-amd",
        entry_authority="AUTONOMOUS",
        leg_merit=False,
        max_qty=5,
    )
    assert held is None and lane.counters.get("entry_holds", 0) >= 1
    assert sim.mutating_call_count == 0

    # Tier 1 owner-lineage flatten-first auto-reverse (SHORT) succeeds without Tier-3 opt-in.
    rev = lane.submit_guarded_entry(
        symbol="NVDA",
        side="SHORT",
        ref_price=Decimal("100.00"),
        session="RTH",
        now_s=time.time(),
        client_order_id="live-t1-lineage-reverse-nvda",
        origin="AUTO_REVERSE_FROM_LONG",
        entry_authority="OWNER_LINEAGE",
        max_qty=5,
    )
    assert rev is not None and rev["side"] == "SHORT" and rev["broker_order_id"]
    rev_row = _tier_ledger_row(lane, "live-t1-lineage-reverse-nvda")
    assert rev_row is not None and rev_row[0] == "OWNER_LINEAGE"

    # Close the reverse position and prove 60s rapid re-entry on the same owner lineage succeeds.
    (rev_stop,) = _resting_stops(sim, "NVDA")
    sim.external_cancel(rev_stop.id)
    sim.open_position("NVDA", int(abs(_position_qty(sim, "NVDA"))), "100.00")
    farm.symbol_lock.release("NVDA", _LIVE_ACCOUNT)
    reentry = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        now_s=time.time(),
        client_order_id="live-t1-lineage-reentry-nvda",
        origin="RAPID_REENTRY_60S",
        entry_authority="OWNER_LINEAGE",
        max_qty=5,
    )
    assert reentry is not None and reentry["side"] == "LONG" and reentry["broker_order_id"]
    reentry_row = _tier_ledger_row(lane, "live-t1-lineage-reentry-nvda")
    assert reentry_row is not None and reentry_row[0] == "OWNER_LINEAGE"


def test_tier2_confirmed_tv_preset_live_4_session_presets_and_fail_closed(
    tmp_path: Path,
    subtests: pytest.Subtests,
) -> None:
    """Tier 2 TV confirmation rides 4-session lossless presets on live and fails closed."""
    shared_dir = tmp_path / "shared"
    live_dir = tmp_path / "live" / "manifests"
    shared_dir.mkdir(parents=True)
    (shared_dir / _TCA_MANIFEST).write_text(json.dumps(_MEASURED_TCA_RECEIPT), encoding="utf-8")

    def _write_staged(
        *,
        symbol: str = "NVDA",
        side: str = "BUY",
        session: str = "RTH",
        semi_auto_confirmed: bool = False,
        venue_profile: str = LIVE_TIERED_VENUE_ID,
        staged_at: datetime | None = None,
    ) -> str:
        is_rth = session == "RTH"
        stop_px = 98.5 if side == "BUY" else 101.5
        collar_bps = 0.0 if is_rth else (50.0 if session == "OVERNIGHT" else 35.0)
        doc = {
            "schema_version": "tier0.staged-tv-presets.v1",
            "presets": [
                {
                    "schema_version": "tier0.tv-alert.v1",
                    "ts_utc_ms": int(datetime.now(UTC).timestamp() * 1000),
                    "bar_confirmed": True,
                    "symbol": symbol,
                    "side": side,
                    "session": session,
                    "order_type": "STOP_MARKET" if is_rth else "STOP_LIMIT",
                    "trigger_price": 100.0,
                    "stop_price": stop_px,
                    "limit_collar_bps": collar_bps,
                    "natr_pct": 0.015,
                    "trailing_schedule": "tight_near_lossless",
                    "auto_reverse": True,
                    "auto_reentry": True,
                    "reentry_cooldown_secs": 60,
                    "strategy_id": "tier0-tv-v6-live-t2",
                    "data_source": "alpaca_sip",
                    "venue_profile": venue_profile,
                    "qty": 1,
                    "semi_auto_confirmed": False,
                }
            ],
        }
        from tier0_sota.tv.bridge import staged_contract, validate_tv_alert_payload

        row = validate_tv_alert_payload(doc["presets"][0], venue=venue_profile.split("_")[0])
        if staged_at is None:
            row.pop("staged_at_utc")
        else:
            row["staged_at_utc"] = staged_at.isoformat()
        doc["presets"] = [row]
        doc["preset_contracts_by_alert_id"] = {
            row["alert_id"]: staged_contract(row, origin=PresetOrigin.SCAN)
        }
        row["semi_auto_confirmed"] = semi_auto_confirmed
        (shared_dir / "staged_tv_presets.json").write_text(json.dumps(doc), encoding="utf-8")

        return row["alert_id"]

    def _quotes_at(moment: datetime) -> Any:
        class _Quotes:
            def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
                raw = req.symbol_or_symbols
                syms = [raw] if isinstance(raw, str) else list(raw)
                return {
                    str(s): SimpleNamespace(bid_price=99.98, ask_price=100.02, timestamp=moment)
                    for s in syms
                }

        return _Quotes()

    # 1. Dry-run submits zero broker orders and returns OPERATOR_CONFIRMED preview.
    today = datetime(2026, 12, 2, 15, tzinfo=UTC)
    for stamp in (datetime(2026, 12, 1, 20, 55, tzinfo=UTC), None, today + timedelta(seconds=1)):
        with (
            subtests.test(stamp=stamp),
            mock.patch.object(execution.runner, "verify_live_environment", return_value=False),
            mock.patch.object(
                execution, "cost_calibration_allows_entry", return_value=False
            ) as cost,
        ):
            expired_id = _write_staged(staged_at=stamp)
            with pytest.raises(
                PermissionError, match="display only" if stamp is None else "expired"
            ):
                execution.submit_confirmed_tv_preset_live(
                    shared_dir,
                    alert_id=expired_id,
                    live_manifest_dir=live_dir,
                    now_utc=today,
                    dry_run=True,
                )
            cost.assert_not_called()

    dry_sim = _live_sim(session="RTH")
    dry_id = _write_staged(session="RTH", staged_at=dry_sim.now)
    dry_sim.set_price("NVDA", "100.00")
    dry_farm, _ = _live_farm(live_dir, dry_sim)
    with mock.patch.object(execution.runner, "verify_live_environment", lambda: False):
        dry_res = execution.submit_confirmed_tv_preset_live(
            shared_dir,
            alert_id=dry_id,
            live_manifest_dir=live_dir,
            qty=2,
            dry_run=True,
            now_utc=dry_sim.now,
            farm=dry_farm,
            data_client=_quotes_at(dry_sim.now),
        )
    assert dry_res["ok"] is True and dry_res["dry_run"] is True and dry_res["would_submit"] is True
    assert dry_res["environment"] == "LIVE" and dry_res["entry_authority"] == "OPERATOR_CONFIRMED"
    assert dry_res["venue_profile"] == LIVE_TIERED_VENUE_ID
    assert dry_sim.mutating_call_count == 0

    # The funded confirmation must still read the strict shared policy before submission.
    from tier0_sota.live.compounding_feedback import COMPOUNDING_FEEDBACK_MANIFEST_FILENAME

    invalid = shared_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
    invalid.write_text("{")
    with (
        mock.patch.object(execution.runner, "verify_live_environment", lambda: False),
        pytest.raises(PermissionError, match="COMPOUNDING_BLEED_QUARANTINE"),
    ):
        execution.submit_confirmed_tv_preset_live(
            shared_dir,
            alert_id=dry_id,
            live_manifest_dir=live_dir,
            qty=2,
            dry_run=True,
            now_utc=dry_sim.now,
            farm=dry_farm,
            data_client=_quotes_at(dry_sim.now),
        )
    assert dry_sim.mutating_call_count == 0
    invalid.unlink()

    # 2. All 4 sessions ride their exact lossless preset mode and collar on the live venue.
    session_cases = [
        ("RTH", "STOP_MARKET", False, 0.0, "NVDA"),
        ("PRE_MARKET", "STOP_LIMIT", True, 35.0, "AMD"),
        ("AFTER_HOURS", "STOP_LIMIT", True, 35.0, "PLTR"),
        ("OVERNIGHT", "STOP_LIMIT", True, 50.0, "SOXL"),
    ]
    for sess, exp_mode, exp_outside, exp_collar, sym in session_cases:
        sess_sim = _live_sim(session=sess)
        alert_id = _write_staged(symbol=sym, side="BUY", session=sess, staged_at=sess_sim.now)
        shared_before = _dir_bytes(shared_dir)
        sess_dir = tmp_path / f"live-{sess.lower()}"
        sess_sim.set_price(sym, "100.00")
        sess_sim.set_asset(sym, attributes=["overnight_tradable"])
        sess_farm, sess_lane = _live_farm(sess_dir, sess_sim)
        with mock.patch.object(execution.runner, "verify_live_environment", lambda: False):
            res = execution.submit_confirmed_tv_preset_live(
                shared_dir,
                alert_id=alert_id,
                live_manifest_dir=sess_dir,
                qty=2,
                dry_run=False,
                now_utc=sess_sim.now,
                farm=sess_farm,
                data_client=_quotes_at(sess_sim.now),
            )
        assert res["ok"] is True and res["submitted"] is True and res["qty"] == 2
        assert res["session"] == sess and res["order_type"] == exp_mode
        assert res["outside_rth"] is exp_outside and float(res["collar_bps"]) == exp_collar
        assert res["entry_authority"] == "OPERATOR_CONFIRMED"
        assert _dir_bytes(shared_dir) == shared_before  # shared_dir is strictly read-only
        row = _tier_ledger_row(sess_lane, res["client_order_id"])
        assert row is not None and row[0] == "OPERATOR_CONFIRMED"
        if sess != "RTH":
            assert len(sess_lane.supervised_stops) == 1

    # 3. Fail-closed checks: semi_auto_confirmed=True, unwired venue, OVERNIGHT SELL, invalid qty.
    ov_sim = _live_sim(session="OVERNIGHT")
    with mock.patch.object(execution.runner, "verify_live_environment", lambda: False):
        alert_id = _write_staged(semi_auto_confirmed=True, staged_at=dry_sim.now)
        with pytest.raises(PermissionError, match="TradingView presets"):
            execution.submit_confirmed_tv_preset_live(
                shared_dir,
                alert_id=alert_id,
                live_manifest_dir=live_dir,
                now_utc=dry_sim.now,
                farm=dry_farm,
            )
        alert_id = _write_staged(venue_profile="IBKR_LIVE_3000", staged_at=dry_sim.now)
        with pytest.raises(PermissionError, match="Refused live profile"):
            execution.submit_confirmed_tv_preset_live(
                shared_dir,
                alert_id=alert_id,
                live_manifest_dir=live_dir,
                now_utc=dry_sim.now,
                farm=dry_farm,
            )
        with pytest.raises(ValueError, match="ALPACA overnight SHORT unsupported"):
            _write_staged(side="SELL", session="OVERNIGHT")
        alert_id = _write_staged(side="SELL", session="RTH", staged_at=dry_sim.now)
        with pytest.raises(PermissionError, match="expired"):
            execution.submit_confirmed_tv_preset_live(
                shared_dir,
                alert_id=alert_id,
                live_manifest_dir=live_dir,
                now_utc=ov_sim.now,
                farm=dry_farm,
            )
        with pytest.raises(ValueError, match="positive integer"):
            execution.submit_confirmed_tv_preset_live(
                shared_dir,
                alert_id=dry_id,
                live_manifest_dir=live_dir,
                qty=0,
                now_utc=dry_sim.now,
                farm=dry_farm,
            )


def test_tier3_merit_wiring_and_automatic_decay_demotion(tmp_path: Path) -> None:
    """Tier 3 Key A merit wiring fails closed, grants when earned, and latches decay demotion."""
    from tests import test_live_merit as merit_fixtures

    from tier0_sota.live import merit as live_merit
    from tier0_sota.live import runner as live_runner

    now = merit_fixtures.NOW
    small = merit_fixtures.SMALL

    # 1. Empty evidence fails closed: leg_merit=False and no leg promoted.
    empty_ev = tmp_path / "empty" / "manifests"
    empty_live = tmp_path / "empty" / "live" / "manifests"
    empty_ev.mkdir(parents=True)
    empty_live.mkdir(parents=True)
    ok_empty, detail_empty = execution.evaluate_live_tier3_leg_merit(
        empty_ev, empty_live, "LONG", now_utc=now, thresholds=small
    )
    assert ok_empty is False
    assert detail_empty["state"]["legs"]["LONG"]["status"] != "PROMOTED"

    # 2. Real passing evidence with initialized promotion state earns Key A merit on LONG.
    plan = merit_fixtures._base_plan(before=now)
    plan["dossier"] = merit_fixtures._dossier(long_pass=True, short_pass=False)
    evidence_dir = merit_fixtures._write_plan(tmp_path / "earned", plan, now=now)
    live_dir = tmp_path / "earned" / "live" / "manifests"
    init_state = live_merit.initial_promotion_state(now_utc=now - timedelta(days=30))
    (live_dir / execution.LIVE_PROMOTION_STATE_FILENAME).write_text(
        json.dumps(init_state), encoding="utf-8"
    )
    (live_dir / execution.LIVE_PROMOTION_EVIDENCE_FILENAME).write_text(
        json.dumps({**merit_fixtures.QUIET, "as_of_utc": now.isoformat()}), encoding="utf-8"
    )
    ok_long, detail_long = execution.evaluate_live_tier3_leg_merit(
        evidence_dir, live_dir, "LONG", now_utc=now, thresholds=small
    )
    ok_short, _ = execution.evaluate_live_tier3_leg_merit(
        evidence_dir, live_dir, "SHORT", now_utc=now, thresholds=small
    )
    assert ok_long is True and detail_long["state"]["legs"]["LONG"]["status"] == "PROMOTED"
    assert ok_short is False

    # Key B (autonomous_opt_in) is still mandatory alongside Key A (leg_merit=True).
    with pytest.raises(PermissionError, match="Refused live profile"):
        validate_venue_order_capability(
            LIVE_TIERED_VENUE_ID,
            intent="AUTONOMOUS_ENTRY",
            autonomous_opt_in=False,
            leg_merit=ok_long,
        )
    assert (
        validate_venue_order_capability(
            LIVE_TIERED_VENUE_ID,
            intent="AUTONOMOUS_ENTRY",
            autonomous_opt_in=True,
            leg_merit=ok_long,
        ).venue_id
        == LIVE_TIERED_VENUE_ID
    )

    # 3. Persist PROMOTED state, then decay LONG's dossier: demotes automatically & persists latch.
    (live_dir / execution.LIVE_PROMOTION_STATE_FILENAME).write_text(
        json.dumps(detail_long["state"]), encoding="utf-8"
    )
    decayed_dossier = merit_fixtures._dossier(long_pass=False, short_pass=False)
    decayed_dossier["generated_at_utc"] = (now - timedelta(hours=1)).isoformat()
    (evidence_dir / live_merit.DOSSIER_FILE).write_text(
        json.dumps(decayed_dossier, indent=2) + "\n", encoding="utf-8"
    )
    ok_decayed, detail_decayed = execution.evaluate_live_tier3_leg_merit(
        evidence_dir, live_dir, "LONG", now_utc=now, thresholds=small
    )
    assert ok_decayed is False
    assert detail_decayed["state"]["legs"]["LONG"]["status"] == "DEMOTED"
    persisted = json.loads(
        (live_dir / execution.LIVE_PROMOTION_STATE_FILENAME).read_text(encoding="utf-8")
    )
    assert persisted["legs"]["LONG"]["status"] == "DEMOTED"

    # 4. Read-only Tier-3 status CLI helper reflects the demoted posture and fail-closed Key B.
    status_doc = live_runner.run_live_tier3_status(live_dir, shared_dir=evidence_dir, now_utc=now)
    assert status_doc["schema_version"] == live_runner.LIVE_TIER3_STATUS_SCHEMA
    assert status_doc["mode"] == "READ_ONLY"
    assert status_doc["live_execution_enabled"] is False
    assert status_doc["legs"]["LONG"]["status"] == "DEMOTED"
    assert status_doc["legs"]["LONG"]["effective_tier3_granted"] is False


def test_fractional_share_explicit_policy_and_rth_day_close(tmp_path: Path) -> None:
    """Coverage manifest declares zero-float fractional policy and RTH DAY close helper."""
    sim = _live_sim(session="RTH")
    sim.open_position("HALF", "7.5", "20.00")
    sim.open_position("FRAC", "0.4", "40.00")
    sim.set_asset("FRAC", fractionable=False)
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    execution.adopt_unmanaged_broker_positions(farm, guards, session="RTH")

    now = datetime.now(UTC)
    cov = execution.build_lossless_coverage_record(
        farm,
        guards,
        _broker_positions(sim),
        session="RTH",
        now_utc=now,
        last_feed_trade={DataFeed.SIP: now},
        open_orders={_LIVE_ACCOUNT: list(sim.inspect_orders("open"))},
    )
    assert _contains_no_float(cov)
    policy = cov["fractional_protection_policy"]
    assert policy["mode"] == "EXPLICIT_FRACTIONAL_GUARD_RTH_DAY_CLOSE"
    assert policy["has_unprotected_fractional"] is True
    assert len(policy["fractional_positions_summary"]) == 2
    assert cov["fractional_unprotected_qty"] == "0.9"
    assert cov["unprotected_shares_count"] == 0

    # Off-hours refuses fractional close fail-closed (zero broker orders).
    off_res = execution.close_fractional_remainder_rth(
        lane, "HALF", side="LONG", qty=Decimal("0.5"), session="AFTER_HOURS"
    )
    assert off_res["ok"] is False and off_res["reason"] == "FRACTIONAL_REQUIRES_RTH_DAY"

    # Non-fractionable asset refuses fail-closed.
    nonfrac_res = execution.close_fractional_remainder_rth(
        lane, "FRAC", side="LONG", qty=Decimal("0.4"), session="RTH"
    )
    assert nonfrac_res["ok"] is False and nonfrac_res["reason"] == "ASSET_NOT_FRACTIONABLE"

    # In RTH on a fractionable asset, closes the 0.5 remainder via intent='PROTECTIVE' DAY market.
    close_res = execution.close_fractional_remainder_rth(
        lane, "HALF", side="LONG", qty=Decimal("0.5"), session="RTH"
    )
    assert close_res["ok"] is True and close_res["submitted"] is True
    assert _position_qty(sim, "HALF") == Decimal("7")
    assert _stop_cover_qty(sim, "HALF") == Decimal("7")


@pytest.mark.parametrize("session", ["OVERNIGHT", "RTH"])
@pytest.mark.parametrize("refusal_detail", ["documented", "forum"])
def test_protective_exit_auto_cancels_blocking_opposite_side_order(
    tmp_path: Path,
    session: Literal["OVERNIGHT", "RTH"],
    refusal_detail: Literal["documented", "forum"],
) -> None:
    from alpaca.trading.requests import StopOrderRequest

    sim = FaultInjectingAlpacaSim(
        paper=False,
        session=session,
        auto_fill=False,
        wash_trade_protection=True,
        wash_trade_model="documented",
        refusal_detail=refusal_detail,
    )
    sim.set_asset("SOXL", attributes=["overnight_tradable"])
    sim.open_position("SOXL", 1, "38.45")
    sim.set_price("SOXL", "38.50")
    # Owner submits a resting GTC BUY STOP above market (Wash-Trade 403 blocks protective SELL).
    blocking = sim.submit_order(
        StopOrderRequest(
            symbol="SOXL",
            qty=1,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.GTC,
            stop_price=38.60,
        )
    )
    assert blocking.status in {OrderStatus.ACCEPTED, OrderStatus.NEW}
    farm, lane = _live_farm(tmp_path / "live", sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session=session)
    sim.reset_call_log()

    breach = guard.stop - Decimal("0.20")
    sim.set_price("SOXL", str(breach))
    _tick(guard, breach, session)
    assert sim.inspect_order(blocking.id).status is OrderStatus.CANCELED
    assert lane.counters["exit_preempted_opposite_side_cancels"] == 1
    assert guard.protection_fault_count == 0 and guard.exit_refusal_count == 0
    assert sim.inspect_position("SOXL") is not None

    # Next tick submits the protective exit without backoff and flattens to 0.
    sim.auto_fill = True
    _tick(guard, breach, session)
    assert sim.inspect_position("SOXL") is None
    _tick(guard, breach, session)
    assert guard.lifecycle_closed is True
    assert guard.protection_fault_count == 0


def test_micro_live_1share_defaults_false_and_enforces_qty1_choke_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TIER0_LIVE_MICRO_1SHARE_ENABLED defaults False and hard-enforces qty == 1 at choke point."""
    assert pf.TIER0_LIVE_MICRO_1SHARE_ENABLED is False
    monkeypatch.delenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", raising=False)
    assert pf.is_live_micro_1share_enabled() is False

    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100.00")
    sim.set_price("AMD", "100.00")
    farm, lane = _live_farm(tmp_path / "live", sim)
    assert lane.live_execution_enabled is False
    lane.equity_verified_at = time.time()

    # 1. Default False: micro-live requests are held quietly and broker_submit refuses.
    held = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        now_s=time.time(),
        client_order_id="micro-default-off",
        origin="OWNER_1SHARE_MICRO_LIVE_TREND_ALIGNED_LONG",
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=1,
    )
    assert held is None and sim.call_log == [] and lane.counters["orders_submitted"] == 0

    req_qty1 = LimitOrderRequest(
        symbol="NVDA",
        qty=1,
        side=OrderSide.BUY,
        limit_price=100.05,
        time_in_force=TimeInForce.DAY,
    )
    with pytest.raises(PermissionError, match="TIER0_LIVE_MICRO_1SHARE_ENABLED=false"):
        lane.broker_submit(
            req_qty1,
            intent="OPERATOR_CONFIRMED_ENTRY",
            micro_live_1share=True,
            entry_origin="OWNER_1SHARE_MICRO_LIVE_ENTRY",
        )
    assert sim.call_log == []

    # 2. Enabled: qty >= 2 at choke point or submit_guarded_entry raises PermissionError;
    #    autonomous qty >= 2 remains strictly refused behind LIVE_EXECUTION_ENABLED=false.
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    assert pf.is_live_micro_1share_enabled() is True

    req_qty2 = LimitOrderRequest(
        symbol="NVDA",
        qty=2,
        side=OrderSide.BUY,
        limit_price=100.05,
        time_in_force=TimeInForce.DAY,
    )
    with pytest.raises(PermissionError, match="qty must equal 1"):
        lane.broker_submit(
            req_qty2,
            intent="OPERATOR_CONFIRMED_ENTRY",
            micro_live_1share=True,
        )
    with pytest.raises(PermissionError, match="qty must equal 1"):
        lane.broker_submit(
            req_qty2,
            intent="OPERATOR_CONFIRMED_ENTRY",
            entry_origin="OWNER_1SHARE_MICRO_LIVE_ENTRY",
        )
    with pytest.raises(PermissionError, match="max_qty must be 1"):
        lane.submit_guarded_entry(
            symbol="NVDA",
            side="LONG",
            ref_price=Decimal("100.00"),
            session="RTH",
            now_s=time.time(),
            client_order_id="micro-bad-max-qty",
            origin="OWNER_1SHARE_MICRO_LIVE_ENTRY",
            entry_authority="OPERATOR_CONFIRMED",
            max_qty=2,
        )
    assert sim.mutating_call_count == 0

    auto_held = lane.submit_guarded_entry(
        symbol="AMD",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        now_s=time.time(),
        client_order_id="auto-qty5-held",
        origin="TREND_ALIGNED_LONG",
        entry_authority="AUTONOMOUS",
        leg_merit=False,
        max_qty=5,
    )
    assert auto_held is None and sim.mutating_call_count == 0

    # 3. Valid 1-share micro-live entry executes with qty == 1 and zero unprotected shares.
    res = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        now_s=time.time(),
        client_order_id="micro-live-ok-1",
        origin="OWNER_1SHARE_MICRO_LIVE_EARLY_EP",
        entry_authority="OPERATOR_CONFIRMED",
        max_qty=1,
    )
    assert res is not None and res["qty"] == 1
    assert lane.counters["micro_live_1share_entries"] == 1
    row = _tier_ledger_row(lane, "micro-live-ok-1")
    assert row is not None and row[0] == "OPERATOR_CONFIRMED" and row[4] == Decimal("1")
    guards: dict[str, execution.Guard] = {}
    execution.restore_guards(farm, _broker_positions(sim), existing_guards=guards)
    rec = execution.build_lossless_coverage_record(
        farm, guards, _broker_positions(sim), session="RTH", now_utc=sim.now, last_feed_trade={}
    )
    assert rec["all_shares_protected"] is True and rec["unprotected_shares_count"] == 0


def test_micro_live_1share_e2e_entry_reentry_reverse_and_zero_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Micro-live 1-share runs scanner entry, climax reverse, and 60s re-entry with 0 gaps."""
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    shared_dir = tmp_path / "manifests"
    live_dir = tmp_path / "live" / "manifests"
    shared_dir.mkdir(parents=True)
    live_dir.mkdir(parents=True)
    fixed_now = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    scan_doc, symbol, _side = _scan_with_one_mover("OVERNIGHT", "LONG", now_utc=fixed_now)
    (shared_dir / _SCAN_MANIFEST).write_text(json.dumps(scan_doc), encoding="utf-8")
    (shared_dir / _TCA_MANIFEST).write_text(json.dumps(_MEASURED_TCA_RECEIPT), encoding="utf-8")

    sim = _live_sim(session="OVERNIGHT")
    sim.set_price(symbol, "100.00")
    sim.set_asset(symbol, attributes=["overnight_tradable"])
    sim.set_price("NVDS", "25.00")
    sim.set_asset("NVDS", attributes=["overnight_tradable"])
    drive = _SupervisorDrive(DataFeed.BOATS, (symbol,), now_utc=fixed_now)
    built: list[pf.AlpacaLiveVenueCoordinator] = []

    def refresh_accounts(
        farm: pf.PaperFarmCoordinator, now: datetime, _session: str, **_kwargs: Any
    ) -> dict[str, dict[str, Any]]:
        inventory: dict[str, dict[str, Any]] = {}
        owners: dict[str, str] = {}
        for acct, lane in farm.lanes.items():
            broker = lane.trading_client
            account = broker.get_account()
            positions = broker.get_all_positions()
            orders = broker.get_orders(GetOrdersRequest(limit=500))
            inventory[acct] = {pos.symbol: pos for pos in positions}
            owners.update(dict.fromkeys({item.symbol for item in [*positions, *orders]}, acct))
            lane.start_equity = Decimal(str(account.equity))
            lane.equity_verified_at = now.timestamp()
        farm.symbol_lock.reconcile(owners)
        return inventory

    def build_coordinator(
        manifest_dir: Path, *, autonomous_opt_in: bool
    ) -> pf.AlpacaLiveVenueCoordinator:
        farm = pf.AlpacaLiveVenueCoordinator(
            manifest_dir,
            trading_client=sim,
            data_client=_FreshQuotes(now_utc=fixed_now),
            autonomous_opt_in=autonomous_opt_in,
            market_streams=drive.streams,
        )
        built.append(farm)
        return farm

    with contextlib.ExitStack() as stack:
        for target, name, replacement in (
            (execution, "build_live_venue_coordinator", build_coordinator),
            (execution, "refresh_accounts", refresh_accounts),
            (execution, "wait", drive.wait),
            (execution, "_atomic_write_json", drive.write_json),
            (execution, "_measure_broker_clock_skew", lambda _broker: None),
        ):
            stack.enter_context(mock.patch.object(target, name, replacement))
        stack.enter_context(
            mock.patch.object(
                execution.runner, "verify_live_environment", lambda: False, create=True
            )
        )
        with contextlib.ExitStack() as clock_stack:
            _anchor_execution_clock(clock_stack, fixed_now)
            execution.run_execution(
                live_dir, venue_profile=LIVE_TIERED_VENUE_ID, shared_dir=shared_dir
            )

        (farm,) = built
        lane = farm.lanes[_LIVE_ACCOUNT]
        assert lane.live_execution_enabled is False
        status = json.loads((live_dir / _EXECUTION_STATUS).read_text("utf-8"))
        assert status["micro_live_1share_enabled"] is True
        assert status["live_execution_enabled"] is False
        assert status["micro_live_1share_entries_total"] == 1
        assert _position_qty(sim, symbol) == Decimal("1")
        assert _stop_cover_qty(sim, symbol) == Decimal("1")

        # Stage 2: Verify 0 unprotected shares under OVERNIGHT BOATS synthetic protection,
        # then trigger climax peak -> flatten-first auto-reverse to SOXS at qty == 1.
        guards = execution.restore_guards(farm, _broker_positions(sim))
        guard = guards[symbol]
        assert execution.drive_guard_price(
            guard, Decimal("100.00"), "OVERNIGHT", trade_ts=sim.now, now_utc=sim.now
        )
        rec_entry = execution.build_lossless_coverage_record(
            farm,
            guards,
            _broker_positions(sim),
            session="OVERNIGHT",
            now_utc=sim.now,
            last_feed_trade={},
        )
        assert (
            rec_entry["all_shares_protected"] is True and rec_entry["unprotected_shares_count"] == 0
        )
        assert pf.is_micro_live_origin(guard.entry_origin)
        sim.set_price(symbol, "105.00")
        guard.flatten_first_climax_reverse(Decimal("105.00"), "OVERNIGHT", now_utc=sim.now)
        _tick(guard, "105.00", "OVERNIGHT")
        _tick(guard, "105.00", "OVERNIGHT")
        assert sim.inspect_position(symbol) is None

        pending_reverses: dict[str, execution.PendingReverseCandidate] = {}
        reentry_cooldowns: dict[str, execution.RapidReentryCooldown] = {}
        rec_close = execution.reconcile_closed_guards_for_reverse_and_reentry(
            farm,
            prev_guards={symbol: guard},
            active_guards={},
            positions=_broker_positions(sim),
            pending_reverses=pending_reverses,
            reentry_cooldowns=reentry_cooldowns,
            session="OVERNIGHT",
            now_utc=sim.now,
        )
        assert rec_close["enqueued_reverses"] == ["NVDS"]
        assert pending_reverses["NVDS"].entry_authority == "OPERATOR_CONFIRMED"
        assert pf.is_micro_live_origin(pending_reverses["NVDS"].reverse_origin)

        sim.set_price("NVDS", "100.00")
        rev_quotes = SimpleNamespace(
            get_stock_latest_quote=lambda req: {
                str(req.symbol_or_symbols): SimpleNamespace(
                    bid_price=99.98, ask_price=100.02, timestamp=sim.now
                )
            }
        )
        scan_doc["generated_at_utc"] = sim.now.isoformat()
        (shared_dir / _SCAN_MANIFEST).write_text(json.dumps(scan_doc))
        ok_rev, reason_rev = execution.admit_pending_reverse_on_tick(
            farm=farm,
            manifest_dir=shared_dir,
            data=rev_quotes,
            trade=SimpleNamespace(symbol="NVDS", price=100.00, timestamp=sim.now),
            feed=DataFeed.BOATS,
            session="OVERNIGHT",
            guards={},
            pending_reverses=pending_reverses,
            reentry_cooldowns=reentry_cooldowns,
            now_utc=sim.now,
        )
        assert ok_rev is True and reason_rev == "AUTO_REVERSE_DISPATCHED", reason_rev
        assert _position_qty(sim, "NVDS") == Decimal("1")

        # Stage 3: 60s rapid re-entry blocked before 60s, permitted at qty == 1 after 60s.
        ready_early, reason_early = execution.is_rapid_reentry_ready_for_lane(
            lane, reentry_cooldowns[symbol], side="LONG", now_utc=sim.now + timedelta(seconds=10)
        )
        assert ready_early is False and reason_early == "REENTRY_COOLDOWN_ACTIVE"
        ready_ok, _ = execution.is_rapid_reentry_ready_for_lane(
            lane, reentry_cooldowns[symbol], side="LONG", now_utc=sim.now + timedelta(seconds=61)
        )
        assert ready_ok is True
        sim.set_price(symbol, "100.00")
        reentry = lane.submit_guarded_entry(
            symbol=symbol,
            side="LONG",
            ref_price=Decimal("100.00"),
            session="OVERNIGHT",
            now_s=sim.now.timestamp() + 61,
            client_order_id="micro-reentry-1",
            origin="OWNER_1SHARE_MICRO_LIVE_TREND_ALIGNED_LONG_REENTRY",
            entry_authority="OPERATOR_CONFIRMED",
            overnight_tradable=True,
            max_qty=1,
        )
        assert reentry is not None and reentry["qty"] == 1
        assert _position_qty(sim, symbol) == Decimal("1")


def test_wave9_nbbo_quote_keepalive_and_synthetic_coverage_gap(tmp_path: Path) -> None:
    """Proactive 1,000 RPM NBBO quote keepalive, trade fallback, and fail-closed DATA_STALE."""
    assert execution.GUARD_PRICE_REST_FALLBACK_SECS == 2.0
    assert execution.GUARD_REST_POLL_SECS == 1.0
    assert execution.GUARD_DATA_STALE_SECS == 30.0
    assert execution.SYNTHETIC_PRICE_AGE_MAX_SECS == 5.0

    class _LatestQuotesAndTrades:
        def __init__(self) -> None:
            self.quote_requests: list[Any] = []
            self.trade_requests: list[Any] = []
            self.quotes: dict[str, Any] = {}
            self.trades: dict[str, Any] = {}
            self.broken = False

        def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
            self.quote_requests.append(request)
            if self.broken:
                raise RuntimeError("quote REST down")
            return {
                sym: self.quotes[sym] for sym in request.symbol_or_symbols if sym in self.quotes
            }

        def get_stock_latest_trade(self, request: Any) -> dict[str, Any]:
            self.trade_requests.append(request)
            if self.broken:
                raise RuntimeError("trade REST down")
            return {
                sym: self.trades[sym] for sym in request.symbol_or_symbols if sym in self.trades
            }

    sim = _live_sim(session="OVERNIGHT")
    sim.open_position("NVDA", 10, "100.00")
    sim.open_position("AMD", -10, "100.00")
    sim.open_position("META", 10, "100.00")
    for sym in ("NVDA", "AMD", "META"):
        sim.set_asset(sym, attributes=["overnight_tradable"])

    t_breach = _PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    now_q = t_breach - timedelta(seconds=1)
    data = _LatestQuotesAndTrades()
    # Idle initial quotes inside initial protective bands:
    data.quotes = {
        "NVDA": SimpleNamespace(bid_price=100.10, ask_price=100.30, timestamp=now_q),
        "AMD": SimpleNamespace(bid_price=99.70, ask_price=99.90, timestamp=now_q),
        # Crossed quote forces trade fallback for META:
        "META": SimpleNamespace(bid_price=101.00, ask_price=100.00, timestamp=now_q),
    }
    data.trades = {"META": SimpleNamespace(price=100.05, timestamp=now_q)}

    def drive_breach_marks(_ctx: SimpleNamespace) -> None:
        sim.set_price("NVDA", "97.00")
        sim.set_price("AMD", "103.00")
        sim.set_price("META", "96.50")
        data.quotes["NVDA"] = SimpleNamespace(bid_price=97.00, ask_price=99.80, timestamp=t_breach)
        data.quotes["AMD"] = SimpleNamespace(bid_price=100.20, ask_price=103.00, timestamp=t_breach)
        data.trades["META"] = SimpleNamespace(price=96.50, timestamp=t_breach)

    def lift_exit_throttles(ctx: SimpleNamespace) -> None:
        for guard in ctx.guards.values():
            guard.last_exit_check = 0.0

    run = _run_p3_supervisor(
        tmp_path / "nbbo",
        sim,
        session="OVERNIGHT",
        data_client=data,
        cadence=3600.0,
        ticks=5,
        constants={"GUARD_PRICE_REST_FALLBACK_SECS": 0.0, "GUARD_REST_POLL_SECS": 0.0},
        script={2: drive_breach_marks, 3: lift_exit_throttles, 4: lift_exit_throttles},
        now_utc=t_breach,
    )
    assert data.quote_requests and all(req.feed == DataFeed.BOATS for req in data.quote_requests)
    assert data.trade_requests and {
        tuple(req.symbol_or_symbols) for req in data.trade_requests
    } == {("META",)}
    assert run.ctx.guards["NVDA"].last_price_source == "REST_QUOTE"
    assert run.ctx.guards["AMD"].last_price_source == "REST_QUOTE"
    assert run.ctx.guards["META"].last_price_source == "REST"
    # LONG NVDA used bid (97.00 <= stop), SHORT AMD used ask (103.00 >= stop), META used trade:
    for sym in ("NVDA", "AMD", "META"):
        assert sim.inspect_position(sym) is None, f"{sym} should exit flat from NBBO/trade mark"

    # Direct _synthetic_coverage_gap / lossless coverage audit checks:
    cov_sim = _live_sim(session="OVERNIGHT")
    cov_sim.open_position("AAPL", 10, "100.00")
    cov_sim.set_asset("AAPL", attributes=["overnight_tradable"])
    cov_farm, _ = _live_farm(tmp_path / "cov", cov_sim)
    cov_guards: dict[str, execution.Guard] = {}
    (cov_guard,) = execution.adopt_unmanaged_broker_positions(
        cov_farm, cov_guards, session="OVERNIGHT"
    )
    _cover(cov_farm, cov_guards, "OVERNIGHT")
    now_cov = datetime(2026, 11, 30, 1, 5, 0, tzinfo=UTC)

    def cov_row() -> dict[str, Any]:
        return execution.build_lossless_coverage_record(
            cov_farm,
            cov_guards,
            _broker_positions(cov_sim),
            session="OVERNIGHT",
            now_utc=now_cov,
            last_feed_trade={DataFeed.BOATS: now_cov},
        )["share_protection_table"][0]

    # 20s old same-session exchange print confirmed <= 5s via REST_QUOTE is covered (cap = 30s).
    execution.drive_guard_price(
        cov_guard,
        Decimal("100.00"),
        "OVERNIGHT",
        trade_ts=now_cov - timedelta(seconds=20),
        source="REST_QUOTE",
    )
    assert cov_row()["unprotected_reason"] is None
    assert cov_row()["synthetically_supervised_shares"] == 10

    # Same 20s old exchange print via STREAM (not REST) stays DATA_STALE (> 5s).
    cov_guard.last_price_source = "STREAM"
    assert cov_row()["unprotected_reason"] == "PROCESS_ONLY_DATA_STALE"

    # REST_QUOTE > 30s exchange age stays fail-closed DATA_STALE even with fresh mono tick.
    execution.drive_guard_price(
        cov_guard,
        Decimal("100.00"),
        "OVERNIGHT",
        trade_ts=now_cov - timedelta(seconds=31),
        source="REST_QUOTE",
    )
    assert cov_row()["unprotected_reason"] == "PROCESS_ONLY_DATA_STALE"

    # Both stream and REST failing (> 5s monotonic age) stays strict DATA_STALE.
    execution.drive_guard_price(
        cov_guard,
        Decimal("100.00"),
        "OVERNIGHT",
        trade_ts=now_cov - timedelta(seconds=10),
        source="REST_QUOTE",
    )
    cov_guard.last_price_mono -= 6.0
    assert cov_row()["unprotected_reason"] == "PROCESS_ONLY_DATA_STALE"


def test_wave9_live1_preserves_60s_cooldown_and_1share_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ALPACA_LIVE1 keeps 60s cooldown and micro cap; S1a floors actual cadence at 1.5s."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    live_prof = pf.ALPACA_LIVE_LANE_PROFILES[_LIVE_ACCOUNT]
    assert live_prof["reentry_cooldown_secs"] == 60.0
    assert live_prof["trailing_modify_cadence_secs"] == 1.0

    sim = _live_sim(session="OVERNIGHT")
    sim.set_asset("NVDA", attributes=["overnight_tradable"])
    sim.set_price("NVDA", "100.00")
    farm, lane = _live_farm(tmp_path / "live60", sim)
    lane.start_equity = Decimal("100000")
    lane.equity_verified_at = sim.now.timestamp()
    assert execution._lane_reentry_cooldown_secs(lane) == 60.0
    assert execution._lane_trailing_modify_cadence_secs(lane) == 1.5
    spec = lane.order_handle_spec(session="RTH")
    assert spec["reentry_cooldown_secs"] == 60.0
    assert spec["trailing_modify_cadence_secs"] == 1.0

    entry = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="OVERNIGHT",
        now_s=sim.now.timestamp(),
        client_order_id="live-micro-60s-check",
        origin="OWNER_1SHARE_MICRO_LIVE_TREND_ALIGNED_LONG",
        entry_authority="OPERATOR_CONFIRMED",
        overnight_tradable=True,
        max_qty=1,
    )
    assert entry is not None and entry["qty"] == 1

    # Simulate guard flat and confirm LIVE1 cooldown stays 60.0s (not 25/30/45s).
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="OVERNIGHT")
    sim.set_price("NVDA", "105.00")
    guard.flatten_first_climax_reverse(Decimal("105.00"), "OVERNIGHT", now_utc=sim.now)
    _tick(guard, "105.00", "OVERNIGHT")
    _tick(guard, "105.00", "OVERNIGHT")
    assert sim.inspect_position("NVDA") is None
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"NVDA": guard},
        active_guards={},
        positions=_broker_positions(sim),
        pending_reverses={},
        reentry_cooldowns=cooldowns,
        session="OVERNIGHT",
        now_utc=sim.now,
    )
    cd = cooldowns["NVDA"]
    assert cd.is_ready(sim.now + timedelta(seconds=59)) is False
    assert cd.is_ready(sim.now + timedelta(seconds=60)) is True


def test_wave10_asymmetric_winner_loser_cooldowns_and_live1_micro_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asymmetric cooldowns with sub-second PAPER trailing and pinned LIVE trailing."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")

    # 1. ALPACA_PA1/PA2/PA3 winner vs loser cooldowns and sub-second trailing cadences.
    clients = {acct: FaultInjectingAlpacaSim(session="RTH") for acct in pf.ALPACA_LANE_PROFILES}
    farm = pf.PaperFarmCoordinator(tmp_path / "asym_paper", alpaca_clients=clients)
    now = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)
    expected_paper = {
        "ALPACA_PA1": (10.0, 30.0, 0.50),
        "ALPACA_PA2": (20.0, 45.0, 0.75),
        "ALPACA_PA3": (10.0, 25.0, 0.40),
    }
    for acct, (win_cd, loss_cd, trail_s) in expected_paper.items():
        lane = farm.lanes[acct]
        assert execution._lane_trailing_modify_cadence_secs(lane) == trail_s
        assert execution._lane_reentry_cooldown_secs(lane, exit_in_profit=True) == win_cd
        assert execution._lane_reentry_cooldown_secs(lane, exit_in_profit=False) == loss_cd

        win_guard = execution.Guard(
            lane=lane,
            client_id=f"win-{acct}",
            symbol="NVDA",
            side="LONG",
            initial=Decimal("98.00"),
            stop=Decimal("101.00"),
            natr=Decimal("0.015"),
            entered_session="RTH",
            triggered=True,
            lock_tier=1,
            parent=SimpleNamespace(
                id=f"pw-{acct}",
                status=SimpleNamespace(value="filled"),
                filled_qty="10",
                filled_avg_price="100.00",
            ),
            child=SimpleNamespace(
                id=f"cw-{acct}", status=SimpleNamespace(value="filled"), stop_price="101.00"
            ),
        )
        win_cd_map: dict[str, execution.RapidReentryCooldown] = {}
        execution.reconcile_closed_guards_for_reverse_and_reentry(
            farm,
            prev_guards={"NVDA": win_guard},
            active_guards={},
            positions={a: {} for a in pf.ALPACA_LANE_PROFILES},
            pending_reverses={},
            reentry_cooldowns=win_cd_map,
            session="RTH",
            now_utc=now,
        )
        assert win_cd_map["NVDA"].exit_in_profit is True
        assert win_cd_map["NVDA"].is_ready(now + timedelta(seconds=win_cd - 1)) is False
        assert win_cd_map["NVDA"].is_ready(now + timedelta(seconds=win_cd)) is True

        loss_guard = execution.Guard(
            lane=lane,
            client_id=f"loss-{acct}",
            symbol="AMD",
            side="LONG",
            initial=Decimal("98.00"),
            stop=Decimal("99.50"),
            natr=Decimal("0.015"),
            entered_session="RTH",
            triggered=True,
            adverse_below_entry_cut=True,
            trigger_cause="ADVERSE_BELOW_ENTRY_CUT",
            parent=SimpleNamespace(
                id=f"pl-{acct}",
                status=SimpleNamespace(value="filled"),
                filled_qty="10",
                filled_avg_price="100.00",
            ),
            child=SimpleNamespace(
                id=f"cl-{acct}", status=SimpleNamespace(value="filled"), stop_price="99.50"
            ),
        )
        loss_cd_map: dict[str, execution.RapidReentryCooldown] = {}
        execution.reconcile_closed_guards_for_reverse_and_reentry(
            farm,
            prev_guards={"AMD": loss_guard},
            active_guards={},
            positions={a: {} for a in pf.ALPACA_LANE_PROFILES},
            pending_reverses={},
            reentry_cooldowns=loss_cd_map,
            session="RTH",
            now_utc=now,
        )
        assert loss_cd_map["AMD"].exit_in_profit is False
        assert loss_cd_map["AMD"].is_ready(now + timedelta(seconds=loss_cd - 1)) is False
        assert loss_cd_map["AMD"].is_ready(now + timedelta(seconds=loss_cd)) is True

    # Micro sizing changes winner cooldown but never accelerates LIVE stop modifications.
    live_sim = _live_sim(session="RTH")
    live_farm, live_lane = _live_farm(tmp_path / "asym_live", live_sim)
    assert (live_lane.rate_budget.max_rpm, live_lane.rate_budget.exit_reserve_rpm) == (1000, 100)
    assert execution._lane_reentry_cooldown_secs(live_lane, exit_in_profit=True, qty=1) == 15.0
    assert execution._lane_reentry_cooldown_secs(live_lane, exit_in_profit=False, qty=1) == 60.0
    assert execution._lane_reentry_cooldown_secs(live_lane, exit_in_profit=True, qty=10) == 60.0
    assert execution._lane_trailing_modify_cadence_secs(live_lane, qty=1) == 1.5
    assert execution._lane_trailing_modify_cadence_secs(live_lane, qty=10) == 1.5

    with monkeypatch.context() as m_off:
        m_off.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "false")
        assert execution._lane_reentry_cooldown_secs(live_lane, exit_in_profit=True, qty=1) == 60.0
        assert execution._lane_trailing_modify_cadence_secs(live_lane, qty=1) == 1.5


def test_wave10_passive_entry_repegger_and_rpm_activity_breakdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1,000 RPM passive-first limit re-pegger (max 3 @ 1.0s) & rolling 60s RPM breakdown."""
    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    sim = FaultInjectingAlpacaSim(session="RTH")
    sim.set_asset("NVDA", attributes=["overnight_tradable"])
    sim.set_price("NVDA", "100.40")
    farm = pf.PaperFarmCoordinator(
        tmp_path / "repeg",
        alpaca_clients={
            a: sim if a == "ALPACA_PA1" else FaultInjectingAlpacaSim(session="RTH")
            for a in pf.ALPACA_LANE_PROFILES
        },
    )
    lane = farm.lanes["ALPACA_PA1"]
    assert execution.unused_entry_modify_rpm_headroom(lane) == 900

    # Spread 100.00 x 100.40 -> midpoint 100.20 -> passive OVERNIGHT collar min(10, 50 bps)
    # = 100.30 vs hard session collar 100.40 * 1.0050 = 100.90.
    ovn_passive, ovn_hard, ovn_collar = execution.compute_passive_first_entry_limit(
        Decimal("100.00"), Decimal("100.40"), side="LONG", session="OVERNIGHT"
    )
    assert ovn_collar == Decimal("0.0010")
    assert ovn_passive == Decimal("100.30")
    assert ovn_hard == Decimal("100.90")

    # RTH spread 100.00 x 100.40 -> passive 100.25 (< ask 100.40, hard_lim 100.45).
    passive_lim, hard_lim, rth_collar = execution.compute_passive_first_entry_limit(
        Decimal("100.00"), Decimal("100.40"), side="LONG", session="RTH"
    )
    assert rth_collar == Decimal("0.0005")
    assert passive_lim == Decimal("100.25")
    assert hard_lim == Decimal("100.45")

    # Submit a resting working RTH limit entry at passive_lim (< sim price 100.46 -> "new").
    sim.set_price("NVDA", "100.46")
    res = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.40"),
        session="RTH",
        origin="TREND_ALIGNED_LONG",
        client_order_id="cid-repeg-1",
        overnight_tradable=True,
        entry_limit_override=passive_lim,
    )
    assert res is not None and Decimal(str(res["limit_price"])) == Decimal("100.25")
    # OTO stop is anchored to hard_lim (100.45) so worst-case fill after re-peg stays <= 2.00%!
    assert (hard_lim - Decimal(str(res["stop_price"]))) / hard_lim <= Decimal("0.02")
    assert lane.rpm_activity_counts()["entries"] == 1

    repeg = execution.PendingEntryRepeg(
        lane=lane,
        symbol="NVDA",
        side="LONG",
        client_order_id="cid-repeg-1",
        broker_order_id=res["broker_order_id"],
        session="RTH",
        initial_limit_price=passive_lim,
        current_limit_price=passive_lim,
        hard_limit_price=hard_lim,
        qty=res["qty"],
        last_repeg_mono=0.0,
    )
    data = SimpleNamespace(
        get_stock_latest_quote=lambda req: {
            "NVDA": SimpleNamespace(bid_price=100.00, ask_price=100.40, timestamp=sim.now)
        }
    )
    # Cadence block when elapsed < 1.0s:
    repeg.last_repeg_mono = time.monotonic()
    assert (
        execution.reconcile_pending_entry_repeg(repeg, data=data, feed=DataFeed.SIP)
        == "CADENCE_WAIT"
    )
    # Step 1, Step 2, Step 3 bounded within hard_lim; exit reserve (100 RPM) remains untouched!
    for step in (1, 2, 3):
        repeg.last_repeg_mono = time.monotonic() - 2.0
        outcome = execution.reconcile_pending_entry_repeg(repeg, data=data, feed=DataFeed.SIP)
        assert outcome == "REPEGGED"
        sim.complete_replace()
        assert repeg.repeg_count == step
        assert repeg.current_limit_price <= hard_lim
    assert repeg.completed is True and repeg.current_limit_price == hard_lim
    assert lane.counters["entry_repegs"] == 3
    assert lane.rpm_activity_counts()["entry_repegs"] == 3

    # Refuse when entry headroom < 200 RPM (leaving 100 RPM exit reserve completely intact).
    now_ep = time.time()
    for _ in range(701):
        lane.rate_budget.try_consume(now_ep, is_exit=False)
    assert execution.unused_entry_modify_rpm_headroom(lane, now_s=now_ep) < 200
    repeg_low = execution.PendingEntryRepeg(
        lane=lane,
        symbol="NVDA",
        side="LONG",
        client_order_id="cid-low",
        broker_order_id=res["broker_order_id"],
        session="OVERNIGHT",
        initial_limit_price=Decimal("100.30"),
        current_limit_price=Decimal("100.30"),
        hard_limit_price=Decimal("100.90"),
        qty=1,
        last_repeg_mono=0.0,
    )
    assert (
        execution.reconcile_pending_entry_repeg(
            repeg_low, data=data, feed=DataFeed.BOATS, now_s=now_ep
        )
        == "LOW_HEADROOM"
    )
    # LIVE1 qty != 1 and TIER0_LIVE_MICRO_1SHARE_ENABLED=false both refused cleanly.
    live_sim = _live_sim(session="RTH")
    _, live_lane = _live_farm(tmp_path / "live_repeg_guard", live_sim)
    repeg_micro_off = execution.PendingEntryRepeg(
        lane=live_lane,
        symbol="NVDA",
        side="LONG",
        client_order_id="cid-micro-off",
        broker_order_id="ord-off",
        session="RTH",
        initial_limit_price=Decimal("100.00"),
        current_limit_price=Decimal("100.00"),
        hard_limit_price=Decimal("100.05"),
        qty=1,
    )
    with monkeypatch.context() as m_off:
        m_off.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "false")
        assert (
            execution.reconcile_pending_entry_repeg(repeg_micro_off, data=data, feed=DataFeed.SIP)
            == "LIVE_MICRO_DISABLED"
        )
    with monkeypatch.context() as m_on:
        m_on.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
        repeg_bad_qty = execution.PendingEntryRepeg(
            lane=live_lane,
            symbol="NVDA",
            side="LONG",
            client_order_id="cid-bad-qty",
            broker_order_id="ord-bad",
            session="RTH",
            initial_limit_price=Decimal("100.00"),
            current_limit_price=Decimal("100.00"),
            hard_limit_price=Decimal("100.05"),
            qty=2,
        )
        assert (
            execution.reconcile_pending_entry_repeg(repeg_bad_qty, data=data, feed=DataFeed.SIP)
            == "LIVE_QTY_CAP_REFUSED"
        )

    # Guard.fetch() chases parent replaced_by (new order UUID after Alpaca entry re-peg) and
    # raises RuntimeError on cyclic replacement chains.
    old_child = SimpleNamespace(
        id="chi-old",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        stop_price="98.45",
        status=SimpleNamespace(value="held"),
        replaced_by=None,
    )
    new_child = SimpleNamespace(
        id="chi-new",
        symbol="NVDA",
        side=SimpleNamespace(value="sell"),
        stop_price="98.45",
        status=SimpleNamespace(value="new"),
        replaced_by=None,
    )
    old_parent = SimpleNamespace(
        id="par-old",
        status=SimpleNamespace(value="replaced"),
        replaced_by="par-new",
        filled_qty="0",
        filled_avg_price=None,
        legs=[old_child],
    )
    new_parent = SimpleNamespace(
        id="par-new",
        status=SimpleNamespace(value="filled"),
        replaced_by=None,
        filled_qty="5",
        filled_avg_price="100.35",
        legs=[new_child],
    )
    fetch_orders = {"par-old": old_parent, "par-new": new_parent}
    fetch_lane = pf.AlpacaPaperLane(
        "ALPACA_PA1",
        tmp_path / "fetch_rep",
        SimpleNamespace(get_order_by_id=lambda oid, *_a: fetch_orders[oid]),
        pf.CrossLaneSymbolLock(),
    )
    fetch_guard = execution.Guard(
        lane=fetch_lane,
        client_id="cid-rep",
        symbol="NVDA",
        side="LONG",
        initial=Decimal("98.45"),
        stop=Decimal("98.45"),
        natr=Decimal("0.015"),
        entered_session="RTH",
        triggered=False,
        parent=old_parent,
        child=old_child,
    )
    fetch_guard.fetch()
    assert fetch_guard.parent.id == "par-new"
    assert fetch_guard.child.id == "chi-new"
    assert fetch_guard._filled_entry_price() == Decimal("100.35")

    cyc_a = SimpleNamespace(id="cyc-a", replaced_by="cyc-b", legs=[])
    cyc_b = SimpleNamespace(id="cyc-b", replaced_by="cyc-a", legs=[])
    fetch_orders.update({"cyc-a": cyc_a, "cyc-b": cyc_b})
    fetch_guard.parent = cyc_a
    with pytest.raises(RuntimeError, match="Cyclic broker replacement chain"):
        fetch_guard.fetch()

    # Full run_execution emission check for rpm_activity_breakdown_60s & entry_repegs_total.
    exec_dir = tmp_path / "status_rpm"
    exec_sim = _live_sim(session="OVERNIGHT")
    exec_sim.open_position("NVDA", 1, "100.00")
    exec_sim.set_asset("NVDA", attributes=["overnight_tradable"])
    rest = SimpleNamespace(
        get_stock_latest_quote=lambda req: {
            "NVDA": SimpleNamespace(bid_price=100.10, ask_price=100.30, timestamp=datetime.now(UTC))
        },
        get_stock_latest_trade=lambda req: {
            "NVDA": SimpleNamespace(price=100.15, timestamp=datetime.now(UTC))
        },
    )
    run = _run_p3_supervisor(
        exec_dir,
        exec_sim,
        session="OVERNIGHT",
        data_client=rest,
        cadence=3600.0,
        ticks=3,
        constants={"GUARD_PRICE_REST_FALLBACK_SECS": 0.0, "GUARD_REST_POLL_SECS": 0.0},
    )
    breakdown = run.status["rpm_activity_breakdown_60s"]
    assert set(breakdown) == {
        "entries_60s",
        "exits_60s",
        "stop_ratchets_60s",
        "entry_repegs_60s",
        "nbbo_keepalive_polls_60s",
        "exit_reserve_rpm_remaining",
    }
    assert breakdown["nbbo_keepalive_polls_60s"] >= 1
    assert breakdown["exit_reserve_rpm_remaining"] == 100
    assert run.status["entry_repegs_total"] == 0
    assert run.status["passive_entry_fills_total"] == 0


def test_wave12_live_dynamic_confidence_sizing_defaults_false_and_enforces_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 12 live confidence sizing defaults False, caps TIER_3=1, and bounds TIER_1/TIER_2."""
    assert pf.TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED is False
    monkeypatch.delenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", raising=False)
    assert pf.is_live_dynamic_confidence_sizing_enabled() is False

    sim = _live_sim(session="RTH")
    sim.set_price("NVDA", "100.00")
    sim.set_price("IONQ", "25.00")
    _, lane = _live_farm(tmp_path / "live_w12", sim)
    assert lane.live_execution_enabled is False
    lane.equity_verified_at = time.time()

    # 1. Default False: confidence-scaled origin held silently and refused at broker_submit.
    held = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        now_s=time.time(),
        client_order_id="conf-default-off",
        origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
        entry_authority="OPERATOR_CONFIRMED",
        confidence_risk_pct=Decimal("0.0050"),
        confidence_notional_pct=Decimal("0.18"),
        symbol_quality_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
    )
    assert held is None and sim.mutating_call_count == 0

    req_10 = LimitOrderRequest(
        symbol="NVDA",
        qty=10,
        side=OrderSide.BUY,
        limit_price=100.05,
        time_in_force=TimeInForce.DAY,
    )
    with pytest.raises(PermissionError, match="TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED=false"):
        lane.broker_submit(
            req_10,
            intent="OPERATOR_CONFIRMED_ENTRY",
            entry_origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
            entry_price=Decimal("100.05"),
            symbol_quality_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
        )

    # 2. Opt-in enabled: TIER_3 strictly capped qty == 1; MICRO_LIVE origin remains qty == 1;
    #    over-notional at broker_submit fails closed; valid TIER_1 x DECISIVE_TIER_S scales > 1.
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    assert pf.is_live_dynamic_confidence_sizing_enabled() is True

    with pytest.raises(PermissionError, match="TIER_3_SMALL_CAP_OR_WIDE_SPREAD requires qty == 1"):
        lane.broker_submit(
            req_10,
            intent="OPERATOR_CONFIRMED_ENTRY",
            entry_origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
            entry_price=Decimal("25.00"),
            symbol_quality_tier="TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
        )

    # Over-notional (> 20% equity = $20,000 on $100,000 equity) fails closed at choke point.
    req_oversized = LimitOrderRequest(
        symbol="NVDA",
        qty=250,
        side=OrderSide.BUY,
        limit_price=100.05,
        time_in_force=TimeInForce.DAY,
    )
    with pytest.raises(PermissionError, match="exceeds"):
        lane.broker_submit(
            req_oversized,
            intent="OPERATOR_CONFIRMED_ENTRY",
            entry_origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
            entry_price=Decimal("100.05"),
            stop_price=Decimal("98.55"),
            live_max_notional_pct=Decimal("0.18"),
            symbol_quality_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
        )

    # Missing price or stop_price for qty > 1 on LIVE fails closed at broker_submit.
    req_mkt_no_price = MarketOrderRequest(
        symbol="NVDA",
        qty=5,
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,
    )
    with pytest.raises(PermissionError, match="positive entry_price and equity required"):
        lane.broker_submit(
            req_mkt_no_price,
            intent="OPERATOR_CONFIRMED_ENTRY",
            entry_origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
            symbol_quality_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
        )
    with pytest.raises(PermissionError, match="stop_price required"):
        lane.broker_submit(
            req_10,
            intent="OPERATOR_CONFIRMED_ENTRY",
            entry_origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
            entry_price=Decimal("100.05"),
            symbol_quality_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
        )

    t3_res = lane.submit_guarded_entry(
        symbol="IONQ",
        side="LONG",
        ref_price=Decimal("25.00"),
        session="RTH",
        now_s=time.time(),
        client_order_id="conf-t3-cap1",
        origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
        entry_authority="OPERATOR_CONFIRMED",
        confidence_risk_pct=Decimal("0.0025"),
        confidence_notional_pct=Decimal("0.05"),
        symbol_quality_tier="TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
    )
    assert t3_res is not None and t3_res["qty"] == 1

    t1_res = lane.submit_guarded_entry(
        symbol="NVDA",
        side="LONG",
        ref_price=Decimal("100.00"),
        session="RTH",
        now_s=time.time(),
        client_order_id="conf-t1-scaled",
        origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
        entry_authority="OPERATOR_CONFIRMED",
        confidence_risk_pct=Decimal("0.0050"),
        confidence_notional_pct=Decimal("0.18"),
        symbol_quality_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
    )
    assert t1_res is not None and 1 < t1_res["qty"] <= 180
    assert Decimal(str(t1_res["qty"])) * Decimal("100.05") <= Decimal("0.20") * lane.start_equity
    assert lane.counters["confidence_scaled_live_entries"] == 2

    # Re-peg supports confidence-scaled qty > 1 for TIER_1, refuses TIER_3 or over-notional.
    repeg_data = SimpleNamespace(
        get_stock_latest_quote=lambda req: {
            "NVDA": SimpleNamespace(bid_price=100.00, ask_price=100.08, timestamp=datetime.now(UTC))
        }
    )
    t1_repeg = execution.PendingEntryRepeg(
        lane=lane,
        symbol="NVDA",
        side="LONG",
        client_order_id="conf-t1-scaled",
        broker_order_id=str(t1_res["broker_order_id"]),
        session="RTH",
        initial_limit_price=Decimal(str(t1_res["limit_price"])),
        current_limit_price=Decimal(str(t1_res["limit_price"])),
        hard_limit_price=Decimal(str(t1_res["limit_price"])),
        qty=int(t1_res["qty"]),
        last_repeg_mono=0.0,
        entry_origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
        symbol_quality_tier="TIER_1_MEGA_FLAGSHIP_LIQUID",
    )
    t1_repeg_out = execution.reconcile_pending_entry_repeg(
        t1_repeg, data=repeg_data, feed=DataFeed.SIP, now_mono=100.0, now_s=time.time()
    )
    assert t1_repeg_out not in {"LIVE_QTY_CAP_REFUSED", "LIVE_MICRO_DISABLED"}
    t3_repeg = execution.PendingEntryRepeg(
        lane=lane,
        symbol="IONQ",
        side="LONG",
        client_order_id="repeg-t3-cid",
        broker_order_id=str(t3_res["broker_order_id"]),
        session="RTH",
        initial_limit_price=Decimal("25.00"),
        current_limit_price=Decimal("25.00"),
        hard_limit_price=Decimal("25.05"),
        qty=5,
        last_repeg_mono=0.0,
        entry_origin=f"{pf.CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}EARLY_EP",
        symbol_quality_tier="TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
    )
    assert (
        execution.reconcile_pending_entry_repeg(
            t3_repeg, data=repeg_data, feed=DataFeed.SIP, now_mono=100.0, now_s=time.time()
        )
        == "LIVE_QTY_CAP_REFUSED"
    )

    # 3. Micro-live origin still hard-enforces qty == 1 even when confidence sizing is True.
    req_micro_2 = LimitOrderRequest(
        symbol="NVDA",
        qty=2,
        side=OrderSide.BUY,
        limit_price=100.05,
        time_in_force=TimeInForce.DAY,
    )
    with pytest.raises(PermissionError, match="qty must equal 1"):
        lane.broker_submit(
            req_micro_2,
            intent="OPERATOR_CONFIRMED_ENTRY",
            micro_live_1share=True,
            entry_origin=f"{pf.MICRO_LIVE_ORIGIN_PREFIX}EARLY_EP",
        )

    # 4. Decision engine + portfolio notional cap check on LIVE.
    tier_s = {
        "admitted": True,
        "decisive_confidence_score": Decimal("92"),
        "confidence_tier": "DECISIVE_TIER_S",
        "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID",
    }
    capped_res = pf.resolve_dynamic_confidence_sizing(
        tier_s,
        environment="LIVE",
        lane_profile=lane.profile,
        equity=Decimal("100000"),
        current_open_notional_usd=Decimal("55000"),
    )
    assert capped_res["admitted"] is True
    assert capped_res["max_notional_pct"] == Decimal("0.05")
    full_res = pf.resolve_dynamic_confidence_sizing(
        tier_s,
        environment="LIVE",
        lane_profile=lane.profile,
        equity=Decimal("100000"),
        current_open_notional_usd=Decimal("60000"),
    )
    assert full_res["admitted"] is False
    assert "LIVE_PORTFOLIO_NOTIONAL_CAP_REACHED" in full_res["disarm_reasons"]

    # 5. Live supervisor systemd unit keeps LIVE_EXECUTION_ENABLED=false. During the live E2E
    #    stage confidence-scaled sizing stays off, so scanner entries take the 1-share micro path.
    unit = (
        Path(__file__).resolve().parents[1] / "docker" / "systemd" / "tier0-live-supervisor.service"
    ).read_text(encoding="utf-8")
    assert "LIVE_EXECUTION_ENABLED=false" in unit
    from tests import live_launch_flags as llf

    assert f"{llf.DYNAMIC}={llf.STAGES[llf.manifest().stage].flags[llf.DYNAMIC]}" in unit
    assert "TIER0_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT=0.60" in unit


def test_wave12e_dynamic_lossless_profit_stop_fast_sell_reentry_and_adaptive_ratchet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact Decimal stepped profit lock, 5s/8s fast-sell cooldowns, and RPM-guarded ratchets."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("TIER0_ALPACA_RPM", "1000")
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")

    # 1. Exact Decimal stepped profit lock for LONG & SHORT (+0.30%, +0.60%, +2.00%, +6.80%).
    entry = Decimal("100.00")
    s0 = Decimal("98.50")
    assert (
        pf.compute_dynamic_lossless_profit_stop(
            entry_price=entry,
            side="LONG",
            favorable_extreme=Decimal("100.15"),
            current_stop=s0,
            profit_lock_mid=Decimal("0.55"),
            profit_lock_high=Decimal("0.70"),
        )
        == s0
    )
    be_stop = pf.compute_dynamic_lossless_profit_stop(
        entry_price=entry,
        side="LONG",
        favorable_extreme=Decimal("100.30"),
        current_stop=s0,
        profit_lock_mid=Decimal("0.55"),
        profit_lock_high=Decimal("0.70"),
    )
    assert be_stop >= Decimal("100.10")
    mid_stop = pf.compute_dynamic_lossless_profit_stop(
        entry_price=entry,
        side="LONG",
        favorable_extreme=Decimal("100.60"),
        current_stop=be_stop,
        profit_lock_mid=Decimal("0.55"),
        profit_lock_high=Decimal("0.70"),
    )
    assert mid_stop == Decimal("100.33")
    high_stop = pf.compute_dynamic_lossless_profit_stop(
        entry_price=entry,
        side="LONG",
        favorable_extreme=Decimal("102.00"),
        current_stop=mid_stop,
        profit_lock_mid=Decimal("0.55"),
        profit_lock_high=Decimal("0.70"),
    )
    assert high_stop == Decimal("101.40")
    climax_stop = pf.compute_dynamic_lossless_profit_stop(
        entry_price=entry,
        side="LONG",
        favorable_extreme=Decimal("106.80"),
        current_stop=high_stop,
        profit_lock_mid=Decimal("0.55"),
        profit_lock_high=Decimal("0.70"),
        profit_lock_climax=Decimal("0.82"),
    )
    assert climax_stop == Decimal("105.58")
    # Monotonic: pullback extreme must NEVER loosen current_stop.
    assert (
        pf.compute_dynamic_lossless_profit_stop(
            entry_price=entry,
            side="LONG",
            favorable_extreme=Decimal("101.00"),
            current_stop=climax_stop,
            profit_lock_mid=Decimal("0.55"),
            profit_lock_high=Decimal("0.70"),
            profit_lock_climax=Decimal("0.82"),
        )
        == climax_stop
    )
    short_climax = pf.compute_dynamic_lossless_profit_stop(
        entry_price=entry,
        side="SHORT",
        favorable_extreme=Decimal("93.20"),
        current_stop=Decimal("101.50"),
        profit_lock_mid=Decimal("0.60"),
        profit_lock_high=Decimal("0.75"),
        profit_lock_climax=Decimal("0.85"),
    )
    assert short_climax <= Decimal("94.22")

    # 2. Lane profiles + order_handle_spec fast-sell & climax defaults, asymmetric cooldowns & RPM.
    clients = {acct: FaultInjectingAlpacaSim(session="RTH") for acct in pf.ALPACA_LANE_PROFILES}
    farm = pf.PaperFarmCoordinator(tmp_path / "w12e_paper", alpaca_clients=clients)
    expected_paper = {
        "ALPACA_PA1": (5.0, 30.0, 0.35),
        "ALPACA_PA2": (8.0, 45.0, 0.35),
        "ALPACA_PA3": (5.0, 25.0, 0.35),
    }
    for acct, (fs_cd, loss_cd, fast_cadence) in expected_paper.items():
        lane = farm.lanes[acct]
        spec = lane.order_handle_spec(session="RTH")
        assert spec["fast_sell_reentry_cooldown_secs"] == fs_cd
        assert spec["fast_gain_protect_cadence_secs"] == fast_cadence
        assert (
            execution._lane_reentry_cooldown_secs(lane, exit_in_profit=True, fast_sell_exit=True)
            == fs_cd
        )
        assert (
            execution._lane_reentry_cooldown_secs(lane, exit_in_profit=False, fast_sell_exit=True)
            == loss_cd
        )
        assert (
            execution._lane_trailing_modify_cadence_secs(
                lane, fast_sell_armed=True, remaining_rpm=800
            )
            == fast_cadence
        )
        assert (
            execution._lane_trailing_modify_cadence_secs(
                lane, fast_sell_armed=True, remaining_rpm=399
            )
            == 1.0
        )

    # LIVE1: micro and dynamic sizing keep their fast-sell cooldown but not a faster ratchet.
    live_sim = _live_sim(session="RTH")
    _, live_lane = _live_farm(tmp_path / "w12e_live", live_sim)
    live_spec = live_lane.order_handle_spec(session="RTH")
    assert live_spec["fast_sell_reentry_cooldown_secs"] == 8.0
    assert live_spec["fast_gain_protect_cadence_secs"] == 0.40
    assert (
        execution._lane_reentry_cooldown_secs(
            live_lane, exit_in_profit=True, qty=1, fast_sell_exit=True
        )
        == 8.0
    )
    assert (
        execution._lane_reentry_cooldown_secs(
            live_lane, exit_in_profit=False, qty=1, fast_sell_exit=True
        )
        == 60.0
    )
    assert (
        execution._lane_trailing_modify_cadence_secs(
            live_lane, qty=1, fast_sell_armed=True, remaining_rpm=700
        )
        == 1.5
    )
    assert (
        execution._lane_trailing_modify_cadence_secs(
            live_lane, qty=1, fast_sell_armed=True, remaining_rpm=350
        )
        == 1.5
    )

    with monkeypatch.context() as m_dyn:
        m_dyn.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true")
        assert (
            execution._lane_reentry_cooldown_secs(
                live_lane, exit_in_profit=True, qty=10, fast_sell_exit=True
            )
            == 8.0
        )
        assert (
            execution._lane_reentry_cooldown_secs(
                live_lane, exit_in_profit=True, qty=10, fast_sell_exit=False
            )
            == 15.0
        )
        assert (
            execution._lane_reentry_cooldown_secs(
                live_lane, exit_in_profit=False, qty=10, fast_sell_exit=True
            )
            == 60.0
        )
        assert (
            execution._lane_trailing_modify_cadence_secs(
                live_lane, qty=10, fast_sell_armed=True, remaining_rpm=700
            )
            == 1.5
        )
        assert (
            execution._lane_trailing_modify_cadence_secs(
                live_lane, qty=10, fast_sell_armed=True, remaining_rpm=399
            )
            == 1.5
        )


def test_wave12_p0_live_reverse_htb_reroute_origin_and_disarmer_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live HTB/session reroutes preserve origin and hold disarmed or unscored targets."""
    monkeypatch.setenv("LIVE_EXECUTION_ENABLED", "false")
    monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    monkeypatch.setenv("TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED", "true")

    # 1. Origin prefix preservation helper never strips confidence-scaled / micro / owner prefixes.
    assert (
        execution._format_live_reverse_origin(
            "INVERSE_HEDGE_SQQQ",
            is_micro_live_rev=False,
            is_conf_scaled_live_rev=True,
        )
        == "OWNER_CONFIDENCE_SCALED_LIVE_INVERSE_HEDGE_SQQQ"
    )
    assert (
        execution._format_live_reverse_origin(
            "INVERSE_HEDGE_NVDS",
            is_micro_live_rev=True,
            is_conf_scaled_live_rev=False,
        )
        == "OWNER_1SHARE_MICRO_LIVE_INVERSE_HEDGE_NVDS"
    )
    assert (
        execution._format_live_reverse_origin(
            "INVERSE_HEDGE_SQQQ",
            is_micro_live_rev=False,
            is_conf_scaled_live_rev=False,
            source_origin="OWNER_LINEAGE_DIRECT_SHORT_ETB",
        )
        == "OWNER_LINEAGE_INVERSE_HEDGE_SQQQ"
    )

    sim = _live_sim(session="RTH")
    sim.set_asset("TQQQ", shortable=False, easy_to_borrow=False, attributes=["overnight_tradable"])
    sim.set_asset("SQQQ", shortable=True, easy_to_borrow=True, attributes=["overnight_tradable"])
    sim.set_asset("NVDA", shortable=True, easy_to_borrow=True, attributes=["overnight_tradable"])
    sim.set_asset("NVDS", shortable=True, easy_to_borrow=True, attributes=["overnight_tradable"])
    sim.set_price("TQQQ", "50.00")
    sim.set_price("SQQQ", "44.00")
    sim.set_price("NVDA", "140.00")
    sim.set_price("NVDS", "22.00")

    manifest_dir = tmp_path / "live_rev_p0"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / _TCA_MANIFEST).write_text(
        json.dumps(_MEASURED_TCA_RECEIPT),
        encoding="utf-8",
    )
    farm, lane = _live_farm(manifest_dir, sim)
    lane.start_equity = Decimal("238000")
    lane.equity_verified_at = sim.now.timestamp()

    quotes = SimpleNamespace(
        get_stock_latest_quote=lambda req: {
            str(req.symbol_or_symbols): SimpleNamespace(
                bid_price=43.99
                if str(req.symbol_or_symbols) == "SQQQ"
                else (139.98 if str(req.symbol_or_symbols) == "NVDA" else 21.99),
                ask_price=44.01
                if str(req.symbol_or_symbols) == "SQQQ"
                else (140.02 if str(req.symbol_or_symbols) == "NVDA" else 22.01),
                timestamp=sim.now,
            )
        }
    )

    (manifest_dir / _SCAN_MANIFEST).write_text(
        json.dumps({"generated_at_utc": sim.now.isoformat()})
    )
    # 2. HTB reroute (TQQQ SHORT -> SQQQ LONG) preserves OWNER_CONFIDENCE_SCALED_LIVE_ prefix.
    pending_htb: dict[str, execution.PendingReverseCandidate] = {
        "TQQQ": execution.PendingReverseCandidate(
            source_symbol="TQQQ",
            source_side="LONG",
            source_client_id="cid-tqqq-1",
            reverse_symbol="TQQQ",
            reverse_side="SHORT",
            reverse_origin="OWNER_CONFIDENCE_SCALED_LIVE_TREND_ALIGNED_LONG_AUTO_REVERSE",
            fallback_inverse_symbol="SQQQ",
            session="RTH",
            natr_pct=Decimal("0.025"),
            spread_bps=Decimal("4"),
            trigger_px=Decimal("50.00"),
            armed_at_utc=sim.now.isoformat(),
            enqueued_at_utc=sim.now.isoformat(),
            preferred_account=_LIVE_ACCOUNT,
            paper_only=False,
            live_execution_enabled=False,
            flatten_first=True,
            entry_authority="OPERATOR_CONFIRMED",
        )
    }
    ok_htb, reason_htb = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=manifest_dir,
        data=quotes,
        trade=SimpleNamespace(symbol="TQQQ", price=50.00, timestamp=sim.now),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=pending_htb,
        reentry_cooldowns={},
        now_utc=sim.now,
        unprotected_shares_count=0,
    )
    assert ok_htb is False and reason_htb == "HTB_REROUTED_TO_SQQQ"
    assert "SQQQ" in pending_htb
    assert pf.is_confidence_scaled_live_origin(pending_htb["SQQQ"].reverse_origin)

    # 3. Disarmed/TIER_3 SQQQ in movers manifest blocks both dynamic & OWNER_LINEAGE!
    (manifest_dir / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": sim.now.isoformat(),
                "market_indicator_mtf_sync": {
                    "block_countertrend_inverse": True,
                    "benchmark_daily_pct": {"SPY": 1.4, "QQQ": 2.9, "SOXX": 3.1},
                },
                "entries": [
                    {
                        "symbol": "SQQQ",
                        "side": "BUY",
                        "last_price": 44.00,
                        "dollar_vol": 200_000_000,
                        "spread_bps": 4.0,
                        "tod_rvol": 2.5,
                        "vol_buildup_ratio": 2.0,
                        "symbol_quality_tier": "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
                        "decisive_setup_mode": "DISARMED_FALSE_ALARM",
                        "decisive_confidence_score": 62.0,
                        "disarm_reasons": ["COUNTER_REGIME_NO_EDGE"],
                        "historical_context": {"historical_edge_tier": "NEGATIVE_PREWALL_EDGE"},
                    },
                    {
                        "symbol": "NVDA",
                        "side": "SELL",
                        "last_price": 140.00,
                        "dollar_vol": 500_000_000,
                        "spread_bps": 4.0,
                        "tod_rvol": 3.2,
                        "vol_buildup_ratio": 2.1,
                        "hidden_volume_ratio": 2.0,
                        "darkpool_trf_ratio": 0.42,
                        "peak_confirmed": True,
                        "historical_context": {"historical_edge_tier": "PROVEN_POSITIVE_EDGE"},
                        "mtf_summary": {
                            "intervals_aligned_short": 5,
                            "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    ok_sqqq_dyn, reason_sqqq_dyn = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=manifest_dir,
        data=quotes,
        trade=SimpleNamespace(symbol="SQQQ", price=44.00, timestamp=sim.now),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=pending_htb,
        reentry_cooldowns={},
        now_utc=sim.now,
        unprotected_shares_count=0,
    )
    assert ok_sqqq_dyn is False and reason_sqqq_dyn == "MTF_LOW_CONFIDENCE_DISARMED"

    pending_lineage = {
        "SQQQ": execution.PendingReverseCandidate(
            source_symbol="TQQQ",
            source_side="LONG",
            source_client_id="cid-tqqq-lin",
            reverse_symbol="SQQQ",
            reverse_side="LONG",
            reverse_origin="OWNER_LINEAGE_INVERSE_HEDGE_SQQQ",
            fallback_inverse_symbol="SQQQ",
            session="RTH",
            natr_pct=Decimal("0.025"),
            spread_bps=Decimal("4"),
            trigger_px=Decimal("50.00"),
            armed_at_utc=sim.now.isoformat(),
            enqueued_at_utc=sim.now.isoformat(),
            preferred_account=_LIVE_ACCOUNT,
            paper_only=False,
            live_execution_enabled=False,
            flatten_first=True,
            entry_authority="OWNER_LINEAGE",
        )
    }
    ok_sqqq_lin, reason_sqqq_lin = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=manifest_dir,
        data=quotes,
        trade=SimpleNamespace(symbol="SQQQ", price=44.00, timestamp=sim.now),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=pending_lineage,
        reentry_cooldowns={},
        now_utc=sim.now,
        unprotected_shares_count=0,
    )
    assert ok_sqqq_lin is False and reason_sqqq_lin == "MTF_LOW_CONFIDENCE_DISARMED"

    # 4. A reverse target absent from the manifest has no evidence for even one share.
    pending_unscored = {
        "NVDS": execution.PendingReverseCandidate(
            source_symbol="NVDA",
            source_side="LONG",
            source_client_id="cid-nvda-unsc",
            reverse_symbol="NVDS",
            reverse_side="LONG",
            reverse_origin="OWNER_CONFIDENCE_SCALED_LIVE_INVERSE_HEDGE_NVDS",
            fallback_inverse_symbol="NVDS",
            session="RTH",
            natr_pct=Decimal("0.020"),
            spread_bps=Decimal("4"),
            trigger_px=Decimal("140.00"),
            armed_at_utc=sim.now.isoformat(),
            enqueued_at_utc=sim.now.isoformat(),
            preferred_account=_LIVE_ACCOUNT,
            paper_only=False,
            live_execution_enabled=False,
            flatten_first=True,
            entry_authority="OPERATOR_CONFIRMED",
        )
    }
    ok_unsc, reason_unsc = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=manifest_dir,
        data=quotes,
        trade=SimpleNamespace(symbol="NVDS", price=22.00, timestamp=sim.now),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=pending_unscored,
        reentry_cooldowns={},
        now_utc=sim.now,
        unprotected_shares_count=0,
    )
    assert not ok_unsc and reason_unsc == "HOLD_SPARSE_EVIDENCE"
    assert not sim.calls("submit_order")

    # 5. Live qty > 1 reverse MUST be blocked when unprotected_shares_count != 0.
    pending_tier1 = {
        "NVDA": execution.PendingReverseCandidate(
            source_symbol="NVDA",
            source_side="LONG",
            source_client_id="cid-nvda-t1",
            reverse_symbol="NVDA",
            reverse_side="SHORT",
            reverse_origin="OWNER_CONFIDENCE_SCALED_LIVE_DIRECT_SHORT_ETB",
            fallback_inverse_symbol="NVDS",
            session="RTH",
            natr_pct=Decimal("0.020"),
            spread_bps=Decimal("4"),
            trigger_px=Decimal("140.00"),
            armed_at_utc=sim.now.isoformat(),
            enqueued_at_utc=sim.now.isoformat(),
            preferred_account=_LIVE_ACCOUNT,
            paper_only=False,
            live_execution_enabled=False,
            flatten_first=True,
            entry_authority="OPERATOR_CONFIRMED",
        )
    }
    ok_unprot, reason_unprot = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=manifest_dir,
        data=quotes,
        trade=SimpleNamespace(symbol="NVDA", price=140.00, timestamp=sim.now),
        feed=DataFeed.SIP,
        session="RTH",
        guards={},
        pending_reverses=pending_tier1,
        reentry_cooldowns={},
        now_utc=sim.now,
        unprotected_shares_count=1,
    )
    assert ok_unprot is False and reason_unprot == "UNPROTECTED_SHARES_PRESENT"
