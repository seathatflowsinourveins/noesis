"""Item 960 A3. A tranche never buys an opportunity by dropping an existing stop."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import call, patch

import pytest
from alpaca.common.exceptions import APIError
from alpaca.common.rest import RESTClient
from alpaca.trading.enums import OrderSide, OrderStatus
from requests import Response
from requests.exceptions import ReadTimeout
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.test_item960_coverage_admission import _flat
from tests.test_live_tiers import (
    _FAKE_KEY_VALUE,
    _FAKE_LIVE_KEY_ID,
    _FAKE_PAPER_KEY_ID,
    _position_qty,
    _resting_stops,
    _run_p3_supervisor,
    _scan_with_movers,
    _stop_cover_qty,
    _tick,
)

from tier0_sota import conviction
from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import runner

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_NOW = datetime(2026, 10, 12, 15, 0, tzinfo=UTC)
_SYM = "NVDA"


def _covered(
    root: Path, *, live: bool = True, documented: bool = False, short: bool = False
) -> tuple[pf.PaperFarmCoordinator, ex.Guard, FaultInjectingAlpacaSim]:
    # The documented venue rejects a crossing add. Model a venue allowing it separately.
    sim = FaultInjectingAlpacaSim(
        paper=not live,
        start=_NOW,
        session="RTH",
        wash_trade_protection=documented,
        replace_pending="never",
    )
    sim.set_account(equity="100000", last_equity="100000", multiplier="4")
    sim.set_asset(_SYM, marginable=True, shortable=True, margin_requirement_long="25")
    sim.set_price(_SYM, "100")
    sim.open_position(_SYM, -1000 if short else 1000, "100")
    farm: pf.PaperFarmCoordinator
    if live:
        farm = pf.AlpacaLiveVenueCoordinator(root, trading_client=sim)
    else:
        farm = pf.PaperFarmCoordinator(
            root,
            alpaca_clients={
                acct: sim if acct == "ALPACA_PA1" else FaultInjectingAlpacaSim(start=_NOW)
                for acct in pf.ALPACA_LANE_PROFILES
            },
        )
    runner.refresh_accounts(farm, sim.now, "RTH", publish=False)
    (guard,) = ex.adopt_unmanaged_broker_positions(farm, {}, session="RTH", now_utc=sim.now)
    px = Decimal("95" if short else "105")
    sim.set_price(_SYM, px)
    ex.drive_guard_price(guard, px, "RTH", trade_ts=sim.now, now_utc=sim.now)
    guard.fetch()
    assert guard.lock_tier >= 1 and _stop_cover_qty(sim, _SYM) == 1000
    sim.reset_call_log()
    return farm, guard, sim


def _add(guard: ex.Guard) -> dict[str, Any]:
    guard.last_stop_replace_mono = guard.last_pyramid_mono = 0
    long = guard.side == "LONG"
    return ex.execute_house_money_pyramid_tranche(
        guard.lane,
        guard,
        session="RTH",
        now_utc=_NOW,
        quote_price=Decimal("105" if long else "95"),
        spread_bps=Decimal("2"),
        macro_regime=1 if long else -1,
        conviction_score=Decimal("90"),
        realized_vol_annual=Decimal("0.15"),
        stress_vix_level=Decimal("16"),
        entry_authority=guard.entry_authority,
        coverage_snapshot=(
            _flat(_NOW) | {"observed_mono": ex.time.monotonic()}
            if guard.lane.environment == "LIVE"
            else None
        ),
    )


def _partial(sim: FaultInjectingAlpacaSim, *, lose_stop: bool = False) -> Any:
    after_submit = sim._after_submit

    def fill(order: Any) -> None:
        if order.time_in_force == "ioc":
            # Lose the original reservation to an external cancel racing the IOC.
            if lose_stop:
                for stop in _resting_stops(sim, _SYM):
                    sim.external_cancel(stop.id)
            with patch.object(sim, "auto_fill", False):
                sim.fill_partial(order.id, 7)
                after_submit(order)
        else:
            after_submit(order)

    return patch.object(sim, "_after_submit", fill)


@pytest.mark.parametrize("failure", ["http", "timeout", "throttled", "rejected"])
@pytest.mark.parametrize("lose_stop", [False, True])
@pytest.mark.parametrize("short", [False, True])
def test_partial_ioc_double_refusal_exits_only_free_inventory(
    tmp_path: Path, failure: str, lose_stop: bool, short: bool
) -> None:
    farm, guard, sim = _covered(tmp_path, short=short)
    original = guard.stop
    real_add = guard.lane.submit_house_money_pyramid_entry

    def refuse_cover(*args: Any, **kwargs: Any) -> Any:
        order = real_add(*args, **kwargs)
        if failure != "rejected":
            status = {"http": 403, "timeout": 504, "throttled": 429}[failure]
            if not lose_stop:
                sim.fail_next("replace_order_by_id", status)
            sim.fail_next("submit_order", status, times=2 if lose_stop else 1)
        else:
            sim.reject_next_order(times=2)
        return order

    with (
        _partial(sim, lose_stop=lose_stop),
        patch.object(guard.lane, "submit_house_money_pyramid_entry", refuse_cover),
    ):
        result = _add(guard)
    assert not result["ok"]
    assert guard.stop <= original if short else guard.stop >= original
    assert not guard.lane.counters.get("house_money_pyramids")
    if failure in {"http", "rejected"}:
        assert guard.lane.counters["protection_faults"] == 2
        assert guard.lane.counters["pyramid_stop_attach_refused_total"] == 2
    exits = [c.payload for c in sim.calls("submit_order") if c.payload["type"] == "market"]
    if failure in {"timeout", "throttled"}:
        # W-1650: nobody refused the stop, so nothing is sold. The next pass places it.
        assert not exits and result["protection_pending"]
        lost = guard.pyramid_protective_cid
        sim.clear_faults()
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
        assert _stop_cover_qty(sim, _SYM) == abs(_position_qty(sim, _SYM)) == 1007
        assert lost in {stop.client_order_id for stop in _resting_stops(sim, _SYM)}
        return
    assert len(exits) == 1 and exits[0]["side"] == ("buy" if short else "sell")
    assert Decimal(str(exits[0]["qty"])) == (1007 if lose_stop else 7)
    residual = 0 if lose_stop else 1000
    assert _position_qty(sim, _SYM) == (-residual if short else residual)
    assert _stop_cover_qty(sim, _SYM) == residual
    assert result["protection_pending"]
    assert _add(guard)["reason"] == "PYRAMID_PROTECTION_PENDING"
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert len([c for c in sim.calls("submit_order") if c.payload["type"] == "market"]) == 1


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("write", ["patch", "stop", "sale"])
def test_tranche_follows_the_id_its_write_went_out_under(
    tmp_path: Path, live: bool, write: str
) -> None:
    """An order of the same kind was lost before, so the write of the tranche goes under its id."""
    farm, guard, sim = _covered(tmp_path, live=live)
    lane = guard.lane
    sale = write == "sale"
    lost = f"exit-regt-trim-{guard._order_id_stem()}-0a1b2c3d" if sale else "stop-lost"
    (prior,) = _resting_stops(sim, _SYM)
    key = str(prior.id) if write == "patch" else (_SYM, OrderSide.SELL, not sale)
    # The shares of the tranche are there and free, as after its fill.
    guard.pyramid_pending_cid = ""
    guard.pyramid_start_qty = Decimal(1000)
    sim.open_position(_SYM, 7, "105")
    guard.last_stop_replace_mono = 0
    ended = ex.time.monotonic() - pf.ORDER_ARRIVAL_SECS
    tries = (pf.SaleTry("market", Decimal(7), None, held=Decimal(1007)),) if sale else ()
    lane.unsettled_orders[key] = pf.LostOrder(lost, ended, tries)
    if write != "patch":
        sim.fail_next("replace_order_by_id", 403)
    if sale:
        sim.fail_next("submit_order", 403)
    sim.reset_call_log()
    tracked = []
    save = guard._save_pyramid_protective_intent

    def saved() -> None:
        tracked.append(guard.pyramid_protective_cid)
        save()

    with patch.object(guard, "_save_pyramid_protective_intent", saved):
        for _ in range(3):
            ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    sent = sim.calls("replace_order_by_id") + sim.calls("submit_order")
    assert sent[-1].payload["client_order_id"] == lost and lost in tracked
    assert len([c for c in sent if c.outcome == "ok"]) == 1
    assert not lane.unsettled_orders and guard.pyramid_protective_cid is None
    held = 1000 if sale else 1007
    assert _position_qty(sim, _SYM) == _stop_cover_qty(sim, _SYM) == held


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("short", [True, False])
def test_covered_add_preserves_stop_and_verifies_pooled_quantity(
    tmp_path: Path, live: bool, short: bool
) -> None:
    _, guard, sim = _covered(tmp_path, live=live, short=short)
    prior = guard.stop
    result = _add(guard)
    assert not sim.calls("cancel_order_by_id")
    assert result["ok"], result["reason"]
    assert _stop_cover_qty(sim, _SYM) == abs(_position_qty(sim, _SYM)) > 1000
    (stop,) = _resting_stops(sim, _SYM)
    assert str(stop.id) == str(guard.child.id)
    assert Decimal(str(stop.stop_price)) == guard.stop
    assert guard.stop <= prior if short else guard.stop >= prior


def test_documented_wash_refusal_keeps_old_stop_and_protective_exit(tmp_path: Path) -> None:
    _, guard, sim = _covered(tmp_path, documented=True)
    sim.advertise_covered_ioc = True  # Unexpected 403 on a supposedly supported venue.
    (old,) = _resting_stops(sim, _SYM)
    result = _add(guard)
    assert not result["ok"] and result["reason"] == "PYRAMID_ENTRY_REFUSED_HTTP_403"
    assert not sim.calls("cancel_order_by_id")
    assert _resting_stops(sim, _SYM)[0].id == old.id
    guard.flatten_first_climax_reverse(Decimal("105"), "RTH", now_utc=sim.now)
    for _ in range(2):
        _tick(guard, "105", "RTH")
    assert sim.inspect_position(_SYM) is None


def test_coverage_expiring_during_pending_save_never_sends_ioc(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    (old,) = _resting_stops(sim, _SYM)
    save = ex.Guard.save
    monotonic = ex.time.monotonic
    delay = 0.0

    def delayed_save(current: ex.Guard) -> None:
        nonlocal delay
        save(current)
        if current.pyramid_pending_cid:
            delay = ex.COVERAGE_MAX_AGE_SECS + 1

    with (
        patch.object(ex.Guard, "save", delayed_save),
        patch.object(ex.time, "monotonic", lambda: monotonic() + delay),
    ):
        result = _add(guard)
    assert result["reason"] == "COVERAGE_UNKNOWN"
    assert not sim.calls("submit_order") and not sim.calls("cancel_order_by_id")
    assert _resting_stops(sim, _SYM)[0].id == old.id
    assert guard.pyramid_pending_cid is None
    positions = {guard.lane.account: {_SYM: sim.get_open_position(_SYM)}}
    assert ex.restore_guards(farm, positions)[_SYM].pyramid_pending_cid is None


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("pending", [None, "", "noesis-pyr-stuck-00000000"])
@pytest.mark.parametrize("unreadable", ["_available_qty", "_pyramid_book"])
def test_lost_stop_repair_with_pending(
    tmp_path: Path, live: bool, pending: str | None, unreadable: str
) -> None:
    farm, guard, sim = _covered(tmp_path, live=live)
    guard.pyramid_pending_cid = pending
    guard.pyramid_start_qty = Decimal(1000) if pending else None
    (stop,) = _resting_stops(sim, _SYM)
    sim.external_cancel(stop.id)
    assert _stop_cover_qty(sim, _SYM) == 0
    with patch.object(ex, unreadable, return_value=None):
        actions = ex.ensure_native_protective_stops(
            farm, {_SYM: guard}, session="RTH", now_utc=_NOW
        )
    assert _stop_cover_qty(sim, _SYM) == 1000
    assert f"{guard.lane.account}:{_SYM}:STOP_ATTACHED" in actions
    assert len(sim.calls("submit_order")) == 1
    assert guard.pyramid_pending_cid == pending


def test_unsent_intent_after_crash_clears(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    guard.pyramid_pending_cid = "noesis-pyr-never-sent-00000000"
    guard.pyramid_start_qty = Decimal(1000)
    guard.save()
    positions = {guard.lane.account: {_SYM: sim.get_open_position(_SYM)}}
    restored = ex.restore_guards(farm, positions)[_SYM]

    def gaps() -> list[str]:
        return ex._coverage_rows(
            farm,
            {_SYM: restored},
            positions,
            {guard.lane.account: sim.get_orders()},
            session="RTH",
            now_utc=_NOW,
        )[1]

    assert gaps() == [f"{guard.lane.account}:{_SYM}"]
    sim.fail_next("get_order_by_client_id", 503)
    actions = ex.ensure_native_protective_stops(farm, {_SYM: restored}, session="RTH", now_utc=_NOW)
    assert any(a.endswith(":PYRAMID_IOC_UNRESOLVED") for a in actions)
    assert restored.pyramid_pending_cid and gaps()
    ex.ensure_native_protective_stops(farm, {_SYM: restored}, session="RTH", now_utc=_NOW)
    assert not gaps()
    assert restored.pyramid_pending_cid is None and restored.pyramid_start_qty is None
    assert ex.restore_guards(farm, positions)[_SYM].pyramid_pending_cid is None
    assert not sim.calls("submit_order") and _stop_cover_qty(sim, _SYM) == 1000


@pytest.mark.parametrize("conflict", ["inventory", "visible_id", "incomplete"])
def test_ioc_404_needs_corroboration(tmp_path: Path, conflict: str) -> None:
    _, guard, sim = _covered(tmp_path)
    guard.pyramid_pending_cid = "noesis-pyr-uncertain"
    guard.pyramid_start_qty = Decimal(999 if conflict == "inventory" else 1000)
    orders = sim.get_orders()
    if conflict == "visible_id":
        orders[0].client_order_id = guard.pyramid_pending_cid
    with patch.object(ex, "_read_open_order_book", return_value=(orders, conflict != "incomplete")):
        _, reason = ex._pyramid_reconcile(guard, _NOW)
    assert reason == (
        "PYRAMID_BOOK_UNREADABLE" if conflict == "incomplete" else "PYRAMID_IOC_UNRESOLVED"
    )
    assert guard.pyramid_pending_cid == "noesis-pyr-uncertain"
    assert not sim.calls("submit_order")


def test_unsent_timeout_resolves_on_initial_404_and_unchanged_book(tmp_path: Path) -> None:
    _, guard, sim = _covered(tmp_path)
    with patch.object(guard.lane, "submit_house_money_pyramid_entry", side_effect=TimeoutError):
        result = _add(guard)
    assert not result["ok"] and not result["protection_pending"]
    assert guard.pyramid_pending_cid is None
    assert len(sim.calls("get_order_by_client_id")) == 1
    assert not sim.calls("submit_order") and _stop_cover_qty(sim, _SYM) == 1000


@pytest.mark.parametrize("lookup_fail", [False, True])
def test_pending_clears_after_residual_exit(tmp_path: Path, lookup_fail: bool) -> None:
    farm, guard, sim = _covered(tmp_path)
    submit = guard.lane.submit_house_money_pyramid_entry

    def refuse_cover(*args: Any, **kwargs: Any) -> Any:
        order = submit(*args, **kwargs)
        sim.fail_next("replace_order_by_id", 403)
        sim.fail_next("submit_order", 403)
        if lookup_fail:
            sim.fail_next("get_order_by_client_id", 503, times=2)
        return order

    with _partial(sim), patch.object(guard.lane, "submit_house_money_pyramid_entry", refuse_cover):
        result = _add(guard)
    assert result["reason"] == "PYRAMID_PROTECTIVE_EXIT" and result["protection_pending"]
    assert bool(guard.pyramid_pending_cid) == lookup_fail
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1000
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.pyramid_pending_cid is None and guard.pyramid_protective_cid is None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1000
    exits = [c.payload for c in sim.calls("submit_order") if c.payload["type"] == "market"]
    assert len(exits) == 1 and Decimal(str(exits[0]["qty"])) == 7


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("unexpected_403", [True, False])
def test_repeated_eligible_prints_do_not_retry_wash_trade(
    tmp_path: Path, live: bool, unexpected_403: bool
) -> None:
    _, guard, sim = _covered(tmp_path, live=live, documented=True)
    # Model a venue that advertises support but actually enforces the documented 403.
    sim.advertise_covered_ioc = unexpected_403
    (stop,) = _resting_stops(sim, _SYM)
    first = _add(guard)
    calls = len(sim.calls())
    reasons = [_add(guard)["reason"] for _ in range(4)]
    assert len(sim.calls()) == calls
    assert not first["ok"] and not sim.calls("cancel_order_by_id")
    assert _resting_stops(sim, _SYM)[0].id == stop.id
    if unexpected_403:
        assert first["reason"] == "PYRAMID_ENTRY_REFUSED_HTTP_403"
        assert reasons == ["PYRAMID_ENTRY_403_BACKOFF"] * 4
        assert guard.lane.counters["pyramid_entry_http_403_total"] == 1
        assert len(sim.calls("submit_order")) == 1
    else:
        assert first["reason"] == "PYRAMID_DECLINED_WASH_TRADE"
        assert reasons == [first["reason"]] * 4
        assert guard.lane.counters["pyramid_wash_trade_declined_total"] == 1
        assert not sim.calls("submit_order")


def test_paper_coverage_expiring_during_pending_save_does_not_hold(tmp_path: Path) -> None:
    _, guard, sim = _covered(tmp_path, live=False)
    save = ex.Guard.save
    monotonic = ex.time.monotonic
    delay = 0.0

    def delayed_save(current: ex.Guard) -> None:
        nonlocal delay
        save(current)
        if current.pyramid_pending_cid:
            delay = ex.COVERAGE_MAX_AGE_SECS + 1

    with (
        patch.object(ex.Guard, "save", delayed_save),
        patch.object(ex.time, "monotonic", lambda: monotonic() + delay),
    ):
        result = _add(guard)
    assert delay > ex.COVERAGE_MAX_AGE_SECS and result["ok"]
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) > 1000
    assert not sim.calls("cancel_order_by_id")


@pytest.mark.parametrize("live", [False, True])
def test_fractional_inventory_keeps_remainder_visible(tmp_path: Path, live: bool) -> None:
    farm, guard, sim = _covered(tmp_path, live=live)
    sim.open_position(_SYM, "0.25", "100")
    result = _add(guard)
    if live:
        assert result["reason"] == "PYRAMID_STOP_UNVERIFIED"
        assert not sim.calls("submit_order")
    else:
        assert sim.calls("submit_order") and not result["protection_pending"]
        assert result["reason"] == "PYRAMID_PAPER_FRACTIONAL_REMAINDER"
        assert guard.fractional_remainder == Decimal("0.25")
        assert guard.pyramid_pending_cid is None
    held = sim.get_open_position(_SYM)
    assert Decimal(str(held.qty)) == _stop_cover_qty(sim, _SYM) + Decimal("0.25")
    rows, _ = ex._coverage_rows(
        farm,
        {_SYM: guard},
        {guard.lane.account: {_SYM: held}},
        {guard.lane.account: sim.get_orders()},
        session="RTH",
        now_utc=_NOW,
    )
    assert Decimal(rows[0]["fractional_unprotected_qty"]) == Decimal("0.25")


def test_lost_verification_after_tranche_repair_does_not_resubmit(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    guard.pyramid_pending_cid = ""
    (stop,) = _resting_stops(sim, _SYM)
    sim.external_cancel(stop.id)
    submit = guard.lane.broker_submit

    def lose_verification(*args: Any, **kwargs: Any) -> Any:
        order = submit(*args, **kwargs)
        sim.fail_next("get_orders", 503, times=2)
        return order

    with (
        patch.object(guard.lane, "broker_submit", lose_verification),
        patch.object(
            ex, "_ensure_guard_stop_coverage", wraps=ex._ensure_guard_stop_coverage
        ) as repair,
    ):
        actions = ex.ensure_native_protective_stops(
            farm, {_SYM: guard}, session="RTH", now_utc=_NOW
        )
    assert f"{guard.lane.account}:{_SYM}:PYRAMID_PROTECTION_PENDING" in actions
    repair.assert_not_called()
    assert len(sim.calls("submit_order")) == 1
    assert guard.pyramid_protective_cid
    assert _stop_cover_qty(sim, _SYM) == 1000
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.pyramid_pending_cid is None
    assert len(sim.calls("submit_order")) == 1


@pytest.mark.parametrize("delayed_lookup", [False, True])
def test_terminal_ioc_waits_for_both_lagging_positions(
    tmp_path: Path, delayed_lookup: bool
) -> None:
    farm, guard, sim = _covered(tmp_path)
    old = sim.get_open_position(_SYM)
    account = guard.lane.account
    if delayed_lookup:
        sim.fail_next("get_order_by_client_id", 503, times=2)
    with (
        patch.object(sim, "get_open_position", return_value=old),
        patch.object(sim, "get_all_positions", return_value=[old]),
    ):
        result = _add(guard)
        assert result["protection_pending"]
        actions = ex.ensure_native_protective_stops(
            farm, {_SYM: guard}, session="RTH", now_utc=_NOW
        )
        _, gaps = ex._coverage_rows(
            farm,
            {_SYM: guard},
            {account: {_SYM: old}},
            {account: sim.get_orders()},
            session="RTH",
            now_utc=_NOW,
        )
        second = _add(guard)
        iocs = [c for c in sim.calls("submit_order") if c.payload["time_in_force"] == "ioc"]
        assert len(iocs) == 1
        assert second["reason"] == "PYRAMID_PROTECTION_PENDING"
        assert gaps == [f"{account}:{_SYM}"]
        assert f"{account}:{_SYM}:PYRAMID_POSITION_UNCONFIRMED" in actions
        cid = guard.pyramid_pending_cid
        assert cid == iocs[0].payload["client_order_id"]
        # A subsequent 404 after a restart cannot turn a witnessed fill into an unsent intent.
        guard = ex.restore_guards(farm, {account: {_SYM: old}})[_SYM]
        sim.fail_next("get_order_by_client_id", 404)
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
        assert guard.pyramid_pending_cid == cid
    assert _position_qty(sim, _SYM) > _stop_cover_qty(sim, _SYM) == 1000
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.pyramid_pending_cid is None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) > 1000
    _, gaps = ex._coverage_rows(
        farm,
        {_SYM: guard},
        {account: {_SYM: sim.get_open_position(_SYM)}},
        {account: sim.get_orders()},
        session="RTH",
        now_utc=_NOW,
    )
    assert not gaps


def _timeout_tranche_exit(
    guard: ex.Guard, sim: FaultInjectingAlpacaSim, *, lose_stop: bool = False
) -> Any:
    add = guard.lane.submit_house_money_pyramid_entry
    submit = guard.lane.broker_submit
    exits = []

    def refuse_cover(*args: Any, **kwargs: Any) -> Any:
        order = add(*args, **kwargs)
        if not lose_stop:
            sim.fail_next("replace_order_by_id", 403)
        sim.fail_next("submit_order", 403, times=2 if lose_stop else 1)
        return order

    def timeout(req: Any, *args: Any, **kwargs: Any) -> Any:
        if req.client_order_id.startswith("exit-pyr-"):
            exits.append(req)
            raise TimeoutError("unknown whether the venue received the exit")
        return submit(req, *args, **kwargs)

    with (
        _partial(sim, lose_stop=lose_stop),
        patch.object(guard.lane, "submit_house_money_pyramid_entry", refuse_cover),
        patch.object(guard.lane, "broker_submit", timeout),
    ):
        result = _add(guard)
    assert result["reason"] == "PYRAMID_EXIT_UNCONFIRMED" and result["protection_pending"]
    (request,) = exits
    assert guard.pyramid_protective_cid == request.client_order_id
    return request


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize("lose_stop", [False, True])
def test_unsent_exit_repairs_cover_and_requires_corroboration(
    tmp_path: Path, live: bool, lose_stop: bool
) -> None:
    farm, guard, sim = _covered(tmp_path, live=live)
    request = _timeout_tranche_exit(guard, sim, lose_stop=lose_stop)
    actions = ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1007
    if not lose_stop:
        # A resting exit-side stop disallows negative proof, even after repair.
        assert f"{guard.lane.account}:{_SYM}:PYRAMID_EXIT_UNRESOLVED" in actions
        assert guard.pyramid_protective_cid == request.client_order_id
        if live:
            assert _add(guard)["reason"] == "PYRAMID_PROTECTION_PENDING"
        for stop in _resting_stops(sim, _SYM):
            sim.external_cancel(stop.id)
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.pyramid_protective_cid is None and guard.pyramid_pending_cid is None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1007
    assert not any(c.payload["type"] == "market" for c in sim.calls("submit_order"))


@pytest.mark.parametrize("conflict", ["incomplete", "different_qty", "unsettled", "lookup_503"])
def test_timed_out_exit_stays_pending_on_conflicting_reads(tmp_path: Path, conflict: str) -> None:
    farm, guard, sim = _covered(tmp_path)
    old = sim.get_open_position(_SYM)
    request = _timeout_tranche_exit(guard, sim, lose_stop=True)
    if conflict == "lookup_503":
        sim.fail_next("get_order_by_client_id", 503)
    current = sim.get_open_position(_SYM)
    if conflict == "unsettled":
        current.qty_available = "1000"
    with (
        patch.object(
            sim, "get_open_position", return_value=old if conflict == "different_qty" else current
        ),
        patch.object(ex, "_read_open_order_book", return_value=([], conflict != "incomplete")),
    ):
        actions = ex.ensure_native_protective_stops(
            farm, {_SYM: guard}, session="RTH", now_utc=_NOW
        )
    assert f"{guard.lane.account}:{_SYM}:PYRAMID_EXIT_UNRESOLVED" in actions
    assert guard.pyramid_protective_cid == request.client_order_id
    assert guard.pyramid_pending_cid is not None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1007


@pytest.mark.parametrize("live", [True, False])
def test_late_exit_is_not_repeated_and_only_free_shares_are_repaired(
    tmp_path: Path, live: bool
) -> None:
    farm, guard, sim = _covered(tmp_path, live=live)
    request = _timeout_tranche_exit(guard, sim)
    # The original request arrives late, after its caller saw a timeout. The
    # lookup still reports 404 while the open orders page shows the reservation.
    with patch.object(sim, "auto_fill", False):
        late = sim.submit_order(request)
        (stop,) = _resting_stops(sim, _SYM)
        sim.external_cancel(stop.id)
        sim.fail_next("get_order_by_client_id", 404)
        actions = ex.ensure_native_protective_stops(
            farm, {_SYM: guard}, session="RTH", now_utc=_NOW
        )
        assert guard.pyramid_protective_cid == request.client_order_id
        assert f"{guard.lane.account}:{_SYM}:PYRAMID_EXIT_UNRESOLVED" in actions
        assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) - 7 == 1000
        sim.fill(late.id)
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.pyramid_protective_cid is None and guard.pyramid_pending_cid is None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1000
    exits = [c for c in sim.calls("submit_order") if c.payload["type"] == "market"]
    assert len(exits) == 1 and Decimal(str(exits[0].payload["qty"])) == 7


def test_late_exit_fill_precedes_both_position_reads(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    request = _timeout_tranche_exit(guard, sim)
    old = sim.get_open_position(_SYM)
    sim.submit_order(request)
    assert _position_qty(sim, _SYM) == 1000
    sim.reset_call_log()
    with (
        patch.object(sim, "get_all_positions", return_value=[old]),
        patch.object(sim, "get_open_position", return_value=old),
    ):
        actions = ex.ensure_native_protective_stops(
            farm, {_SYM: guard}, session="RTH", now_utc=_NOW
        )
        assert f"{guard.lane.account}:{_SYM}:PYRAMID_EXIT_UNRESOLVED" in actions
        assert guard.pyramid_protective_cid == request.client_order_id
        assert not sim.calls("replace_order_by_id") and not sim.calls("submit_order")
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.pyramid_protective_cid is None and guard.pyramid_pending_cid is None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1000


def test_exit_retry_after_corroborated_absence_reuses_id(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    request = _timeout_tranche_exit(guard, sim, lose_stop=True)
    sim.fail_next("submit_order", 403, times=2)
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    (exit_order,) = [c.payload for c in sim.calls("submit_order") if c.payload["type"] == "market"]
    assert exit_order["client_order_id"] == request.client_order_id
    assert Decimal(str(exit_order["qty"])) == 1007
    assert _position_qty(sim, _SYM) == 0


def test_exit_404_cannot_override_visible_supervisor_order(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    request = _timeout_tranche_exit(guard, sim, lose_stop=True)
    before = sim.get_open_position(_SYM)
    with patch.object(sim, "auto_fill", False):
        late = sim.submit_order(request)
        snapshot = {guard.lane.account: (sim.get_all_positions(), sim.get_orders())}
        sim.fail_next("get_order_by_client_id", 404)
        with (
            patch.object(ex, "_read_open_order_book", return_value=([], True)),
            patch.object(sim, "get_open_position", return_value=before),
        ):
            ex.ensure_native_protective_stops(
                farm, {_SYM: guard}, session="RTH", now_utc=_NOW, snapshots=snapshot
            )
        assert guard.pyramid_protective_cid == request.client_order_id
        assert not any(
            c.payload["type"] == "stop" and c.outcome == "ok" for c in sim.calls("submit_order")
        )
        sim.fill(late.id)
    assert _position_qty(sim, _SYM) == 0
    assert len([c for c in sim.calls("submit_order") if c.payload["type"] == "market"]) == 1


@pytest.mark.parametrize("applied", [True, False])
def test_supervisor_exit_timeout_uses_post_submit_book_for_repair(
    tmp_path: Path, applied: bool
) -> None:
    farm, guard, sim = _covered(tmp_path)
    guard.pyramid_pending_cid = ""
    (stop,) = _resting_stops(sim, _SYM)
    sim.external_cancel(stop.id)
    sim.fail_next("submit_order", 403, times=2)
    sim.fail_next("submit_order", "timeout", applied=applied)
    actions = ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.pyramid_protective_cid
    assert _position_qty(sim, _SYM) == _stop_cover_qty(sim, _SYM) == (0 if applied else 1000)
    assert len(sim.calls("submit_order")) == (3 if applied else 4)
    if not applied:
        assert f"{guard.lane.account}:{_SYM}:PYRAMID_EXIT_UNRESOLVED" in actions


def test_ioc_404_retains_id_on_listed_position_disagreement(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    old = sim.get_open_position(_SYM)
    sim.fail_next("get_order_by_client_id", 503, times=2)
    with patch.object(sim, "get_open_position", return_value=old):
        assert _add(guard)["protection_pending"]
        cid = guard.pyramid_pending_cid
        assert cid and _position_qty(sim, _SYM) > 1000
        sim.fail_next("get_order_by_client_id", 404)
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
        assert guard.pyramid_pending_cid == cid
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.pyramid_pending_cid is None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) > 1000


@pytest.mark.parametrize("live", [True, False])
def test_adapter_trading_client_retry_defaults(tmp_path: Path, live: bool) -> None:
    with patch.object(pf.at, "TradingClient", wraps=pf.at.TradingClient) as constructor:
        if live:
            client = pf.build_alpaca_live_clients(_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE).trading
            constructor.assert_called_once_with(_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE, paper=False)
        else:
            with patch(
                "tier0_sota.live.scanner.resolve_alpaca_env_creds",
                return_value=(_FAKE_PAPER_KEY_ID, _FAKE_KEY_VALUE),
            ):
                paper = pf.PaperFarmCoordinator(tmp_path)
            client = paper.lanes["ALPACA_PA1"].trading_client
            assert constructor.call_args_list == [
                call(_FAKE_PAPER_KEY_ID, _FAKE_KEY_VALUE, paper=True)
            ] * len(pf.ALPACA_LANE_PROFILES)
    assert (client._retry, client._retry_wait, client._retry_codes) == (0, 3, [429, 504])


@pytest.mark.parametrize(
    ("outcome", "wires"),
    [
        ("rejected", 1),
        ("accepted_504", 1),
        ("late_fill_504", 1),
        ("before_send", 0),
        ("lost_response", 1),
        ("throttled", 1),
    ],
)
def test_exit_sdk_transport_outcomes(tmp_path: Path, outcome: str, wires: int) -> None:
    """One application submit is one request, with the real SDK above an offline transport."""
    farm, guard, sim = _covered(tmp_path)
    client = pf.build_alpaca_live_clients(_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE).trading
    guard.pyramid_pending_cid = ""
    guard.pyramid_start_qty = Decimal(1000)
    # The setup just ratcheted the original stop. Allow its existing cadence
    # to elapse before the independent residual arrives, as on an eligible print.
    sim.open_position(_SYM, 7, "105")
    eligible = ex.time.monotonic() + 5
    sim.fail_next("replace_order_by_id", 403)
    sim.fail_next("submit_order", 403)
    submit = sim.submit_order
    exit_requests = []
    wire_ids = []
    accepted = outcome in {"accepted_504", "lost_response", "late_fill_504"}

    def route(request: Any) -> Any:
        if not request.client_order_id.startswith("exit-pyr-"):
            return submit(request)
        exit_requests.append(request)
        if outcome not in ("rejected", "throttled"):
            sim.fail_next("get_order_by_client_id", 503)  # the look-up gets no answer either
        return client.submit_order(request)

    def wire(prepared: Any, **kwargs: Any) -> Response:
        assert prepared.method == "POST" and prepared.url.endswith("/v2/orders")
        wire_ids.append(json.loads(prepared.body)["client_order_id"])
        if accepted:
            submit(exit_requests[0])
        if outcome == "lost_response":
            raise ReadTimeout("response lost after acceptance")
        response = Response()
        response.status_code = {"rejected": 403, "throttled": 429}.get(outcome, 504)
        response._content = b'{"code": 1, "message": "offline refusal"}'
        return response

    with (
        patch.object(sim, "auto_fill", outcome != "late_fill_504"),
        patch.object(ex.time, "monotonic", return_value=eligible),
        patch.object(sim, "submit_order", route),
        patch.object(client._session, "send", side_effect=wire) as transport,
        patch.object(
            client._session, "prepare_request", wraps=client._session.prepare_request
        ) as prepare,
        patch("alpaca.common.rest.time") as sdk_clock,
    ):
        if outcome == "before_send":
            prepare.side_effect = OSError("could not prepare the request")
        actions = ex.ensure_native_protective_stops(
            farm, {_SYM: guard}, session="RTH", now_utc=_NOW
        )
        (request,) = exit_requests
        assert prepare.call_count == max(wires, 1)
        assert transport.call_count == wires
        assert wire_ids == [request.client_order_id] * wires
        sdk_clock.sleep.assert_not_called()
        assert bool(guard.lane.counters.get("order_call_rate_refused_submit")) == (
            outcome == "throttled"
        )
        if outcome == "late_fill_504":
            assert _position_qty(sim, _SYM) == 1007 and _stop_cover_qty(sim, _SYM) == 1000
        else:
            assert (
                _stop_cover_qty(sim, _SYM)
                == _position_qty(sim, _SYM)
                == (1000 if accepted else 1007)
            )
        if outcome == "rejected":
            assert guard.pyramid_protective_cid is None
        else:
            assert f"{guard.lane.account}:{_SYM}:PYRAMID_EXIT_UNRESOLVED" in actions
            sim.fail_next("get_order_by_client_id", 404)
            ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
            assert guard.pyramid_protective_cid == request.client_order_id
            assert _add(guard)["reason"] == "PYRAMID_PROTECTION_PENDING"
            if outcome == "late_fill_504":
                sim.fill(sim.get_order_by_client_id(request.client_order_id).id)
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
        assert (
            _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == (1000 if accepted else 1007)
        )
        assert len(exit_requests) == 1 and transport.call_count == wires
        assert (guard.pyramid_pending_cid is None) == (accepted or outcome == "rejected")
        assert len([c for c in sim.calls("submit_order") if c.payload["type"] == "market"]) == int(
            accepted
        )


def test_sdk_zero_or_empty_retry_arguments_keep_defaults() -> None:
    client = RESTClient(
        "https://fixture.invalid",
        api_key=_FAKE_PAPER_KEY_ID,
        secret_key=_FAKE_KEY_VALUE,
        retry_attempts=0,
        retry_wait_seconds=0,
        retry_exception_codes=[],
    )
    assert (client._retry, client._retry_wait, client._retry_codes) == (3, 3, [429, 504])


@pytest.mark.parametrize("verb", ["PATCH", "DELETE"])
@pytest.mark.parametrize("outcome", ["accepted_504", "late_fill_504", "throttled", "before_send"])
def test_stop_sdk_transport_outcomes(tmp_path: Path, verb: str, outcome: str) -> None:
    """The SDK sends each write once, including a separate caller's cancel."""
    farm, guard, sim = _covered(tmp_path)
    client = pf.build_alpaca_live_clients(_FAKE_LIVE_KEY_ID, _FAKE_KEY_VALUE).trading
    (prior,) = _resting_stops(sim, _SYM)
    guard.pyramid_pending_cid = ""
    patching = verb == "PATCH"
    accepted = outcome in {"accepted_504", "late_fill_504"}
    if patching:
        sim.open_position(_SYM, 7, "105")
    else:
        sim.defer_cancels(show_pending_cancel=True)
    method = "replace_order_by_id" if patching else "cancel_order_by_id"
    venue = getattr(sim, method)
    requests = []
    wire_targets = []
    wires = 0 if outcome == "before_send" else 1

    def route(*args: Any) -> Any:
        requests.append(args)
        return getattr(client, method)(*args)

    def wire(prepared: Any, **kwargs: Any) -> Response:
        assert prepared.method == verb and prepared.url.endswith(f"/v2/orders/{prior.id}")
        wire_targets.append((prepared.url, prepared.body))
        if accepted:
            venue(*requests[0])
        response = Response()
        response.status_code = 429 if outcome == "throttled" else 504
        response._content = b'{"code": 1, "message": "offline unresolved write"}'
        return response

    with (
        patch.object(sim, method, route),
        patch.object(client._session, "send", side_effect=wire) as transport,
        patch.object(
            client._session, "prepare_request", wraps=client._session.prepare_request
        ) as prepare,
        patch("alpaca.common.rest.time") as sdk_clock,
    ):
        if outcome == "before_send":
            prepare.side_effect = OSError("failed before delivery")
        if patching:
            # The first read can see only the old order. The post-PATCH lookup
            # fails, and the pass ends there.
            get_orders = sim.get_orders

            def read(*args: Any, **kwargs: Any) -> Any:
                if requests:
                    raise TimeoutError("order book unavailable")
                return get_orders(*args, **kwargs)

            if outcome != "throttled":
                sim.fail_next("get_order_by_client_id", 503)
            with patch.object(sim, "get_orders", read):
                actions = ex.ensure_native_protective_stops(
                    farm, {_SYM: guard}, session="RTH", now_utc=_NOW
                )
            original_id = guard.pyramid_protective_cid
            assert original_id and original_id == requests[0][1].client_order_id
            if wires:
                assert json.loads(wire_targets[0][1])["client_order_id"] == original_id
            assert any(a.endswith(":PYRAMID_STOP_ATTACH_UNCONFIRMED") for a in actions), actions
        else:
            # The tranche never cancels. Exercise the existing lane adapter
            # while a tranche needs verification, keeping the prior stop id.
            if outcome != "throttled":
                sim.fail_next("get_order_by_id", 503)
            with pytest.raises(OSError if not wires else APIError) as error:
                guard.lane.broker_cancel(prior.id)
            code = {"throttled": 429, "before_send": None}.get(outcome, 504)
            assert getattr(error.value, "status_code", None) == code
            original_id = prior.client_order_id
            with patch.object(ex, "_pyramid_book", return_value=None):
                actions = ex.ensure_native_protective_stops(
                    farm, {_SYM: guard}, session="RTH", now_utc=_NOW
                )
            assert any(a.endswith(":PYRAMID_BOOK_UNREADABLE") for a in actions)
            assert sim.get_order_by_client_id(original_id).id == prior.id
        assert len(requests) == 1 and requests[0][0] == prior.id
        assert prepare.call_count == max(wires, 1)
        assert transport.call_count == wires and len(set(wire_targets)) == int(wires > 0)
        sdk_clock.sleep.assert_not_called()
        counter = (
            "order_call_rate_refused_replace" if patching else "order_call_rate_refused_cancel"
        )
        assert bool(guard.lane.counters.get(counter)) == (outcome == "throttled")
        assert _add(guard)["reason"] == "PYRAMID_PROTECTION_PENDING"
        assert not sim.calls("submit_order")
        if accepted:
            order = sim.get_order_by_client_id(original_id)
            if outcome == "late_fill_504":
                sim.fill_partial(order.id, 7)
            if not patching:
                sim.complete_cancel()
        elif patching:
            # A failed lookup gives neither success nor permission to retry.
            sim.fail_next("get_order_by_client_id", 503)
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
        assert len(requests) == 1 and transport.call_count == wires
        if patching and not accepted:
            assert guard.pyramid_protective_cid == original_id
            assert not sim.calls("submit_order")
        else:
            assert guard.pyramid_pending_cid is None
            assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) > 0


@pytest.mark.parametrize("live", [True, False])
@pytest.mark.parametrize(
    "increase", ["tranche", "external_small", "external_equal", "external_large"]
)
def test_prior_exit_never_caps_later_cover(tmp_path: Path, live: bool, increase: str) -> None:
    farm, guard, sim = _covered(tmp_path, live=live)
    submit = guard.lane.submit_house_money_pyramid_entry

    def refuse_cover(*args: Any, **kwargs: Any) -> Any:
        order = submit(*args, **kwargs)
        sim.fail_next("replace_order_by_id", 403)
        sim.fail_next("submit_order", 403)
        return order

    with _partial(sim), patch.object(guard.lane, "submit_house_money_pyramid_entry", refuse_cover):
        result = _add(guard)
    assert result["reason"] == "PYRAMID_PROTECTIVE_EXIT"
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1000
    if increase == "tranche":
        if live:
            assert _add(guard)["reason"] == "PYRAMID_PROTECTION_PENDING"
            ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
        result = _add(guard)
        assert result["ok"], result["reason"]
    else:
        sim.open_position(
            _SYM, {"external_small": 3, "external_equal": 7, "external_large": 19}[increase], "105"
        )
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) > 1000
    assert (
        guard.pyramid_protective_cid
        is guard.pyramid_exit_fill_qty
        is guard.pyramid_exit_from_qty
        is None
    )
    assert guard.pyramid_pending_cid is None
    rows, _ = ex._coverage_rows(
        farm,
        {_SYM: guard},
        {guard.lane.account: {_SYM: sim.get_open_position(_SYM)}},
        {guard.lane.account: sim.get_orders()},
        session="RTH",
        now_utc=_NOW,
    )
    assert rows[0]["unprotected_shares_count"] == 0
    assert len([c for c in sim.calls("submit_order") if c.payload["type"] == "market"]) == 1


@pytest.mark.parametrize("live", [False, True])
def test_delayed_terminal_exit_does_not_limit_new_inventory(tmp_path: Path, live: bool) -> None:
    farm, guard, sim = _covered(tmp_path, live=live)
    request = _timeout_tranche_exit(guard, sim)
    sim.submit_order(request)
    assert guard.pyramid_protective_cid == request.client_order_id
    if live:
        sim.open_position(_SYM, 25, "105")
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    else:
        assert _add(guard)["ok"]
    assert (
        guard.pyramid_protective_cid
        is guard.pyramid_exit_from_qty
        is guard.pyramid_exit_fill_qty
        is None
    )
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) > 1000


@pytest.mark.parametrize("mutation", ["replace", "attach", "exit"])
def test_protective_intent_survives_crash_before_send(tmp_path: Path, mutation: str) -> None:
    farm, guard, sim = _covered(tmp_path)
    guard.pyramid_pending_cid = ""
    guard.pyramid_start_qty = Decimal(1000)
    guard.save()
    sim.open_position(_SYM, 7, "105")
    if mutation != "replace":
        (stop,) = _resting_stops(sim, _SYM)
        sim.external_cancel(stop.id)
    if mutation == "exit":
        sim.fail_next("submit_order", 403, times=2)

    class PowerLoss(BaseException):
        pass

    submit = guard.lane.broker_submit
    intercepted = []

    def crash(*args: Any, **kwargs: Any) -> Any:
        request = args[-1]
        cid = request.client_order_id
        if mutation == "exit" and not cid.startswith("exit-pyr-"):
            return submit(*args, **kwargs)
        intercepted.append(cid)
        raise PowerLoss

    method = "broker_replace" if mutation == "replace" else "broker_submit"
    with patch.object(guard.lane, method, crash), pytest.raises(PowerLoss):
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    (cid,) = intercepted
    assert not any(c.payload.get("client_order_id") == cid for c in sim.calls())
    positions = {guard.lane.account: {_SYM: sim.get_open_position(_SYM)}}
    restored = ex.restore_guards(farm, positions)[_SYM]
    assert restored.pyramid_protective_cid == cid
    if mutation == "exit":
        assert restored.pyramid_exit_from_qty == 1007
    ex.ensure_native_protective_stops(farm, {_SYM: restored}, session="RTH", now_utc=_NOW)
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1007
    assert restored.pyramid_pending_cid is None
    if mutation != "exit":
        assert _resting_stops(sim, _SYM)[0].client_order_id == cid
    assert not any(c.payload["type"] == "market" for c in sim.calls("submit_order"))


def test_protective_journal_fault_does_not_block_repair(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    guard.pyramid_pending_cid = ""
    sim.external_cancel(_resting_stops(sim, _SYM)[0].id)
    save = ex.Guard.save

    def fail_intent_save(current: ex.Guard) -> None:
        if current.pyramid_protective_cid:
            raise OSError("invented storage failure")
        save(current)

    with patch.object(ex.Guard, "save", fail_intent_save):
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.lane.counters["protection_faults"] == 1
    assert guard.pyramid_pending_cid is None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1000


@pytest.mark.parametrize("status", [404, 503])
def test_exit_position_read_failure_retains_identity(tmp_path: Path, status: int) -> None:
    farm, guard, sim = _covered(tmp_path)
    request = _timeout_tranche_exit(guard, sim)
    sim.fail_next("get_open_position", status, times=2)
    actions = ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    expected = (
        "PYRAMID_POSITION_NOT_FOUND_404"
        if status == 404
        else "PYRAMID_POSITION_UNREADABLE_HTTP_503"
    )
    assert f"{guard.lane.account}:{_SYM}:{expected}" in actions
    assert f"{guard.lane.account}:{_SYM}:PYRAMID_EXIT_UNRESOLVED" in actions
    assert guard.pyramid_protective_cid == request.client_order_id
    assert guard.pyramid_pending_cid is not None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1007
    assert not any(c.payload["type"] == "market" for c in sim.calls("submit_order"))


@pytest.mark.parametrize("conflict", ["pending_cancel", "entry"])
def test_ioc_absence_normalizes_order_symbols(tmp_path: Path, conflict: str) -> None:
    _, guard, sim = _covered(tmp_path)
    guard.pyramid_pending_cid = "noesis-pyr-unresolved"
    guard.pyramid_start_qty = Decimal(1000)
    orders = sim.get_orders()
    orders[0].symbol = " nvDa "
    if conflict == "pending_cancel":
        orders[0].status = OrderStatus.PENDING_CANCEL
    else:
        entry = orders[0].model_copy(
            update={"side": OrderSide.BUY, "client_order_id": "different-entry"}
        )
        orders.append(entry)
    with patch.object(ex, "_read_open_order_book", return_value=(orders, True)):
        book = ex._pyramid_book(guard, sim)
    assert book is not None and not book.ioc_absent_at_start


def test_zero_fill_never_releases_cover(tmp_path: Path) -> None:
    _, guard, sim = _covered(tmp_path)
    (old,) = _resting_stops(sim, _SYM)
    with patch.object(sim, "auto_fill", False):
        result = _add(guard)
    assert not result["ok"] and result["reason"] == "PYRAMID_IOC_UNFILLED"
    assert not sim.calls("cancel_order_by_id")
    assert _resting_stops(sim, _SYM)[0].id == old.id


def test_delayed_cancel_reconciles_before_next_add(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    sim.defer_cancels(show_pending_cancel=True)
    sim.cancel_order_by_id(guard.child.id)
    result = _add(guard)
    assert not result["ok"] and not sim.calls("submit_order")
    assert result["protection_pending"]
    assert _add(guard)["reason"] == "PYRAMID_PROTECTION_PENDING"
    sim.complete_cancel()
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert _stop_cover_qty(sim, _SYM) == 1000
    assert guard.pyramid_pending_cid is None


def test_partial_ioc_recovery_is_verified_before_success(tmp_path: Path) -> None:
    _, guard, sim = _covered(tmp_path)
    prior = guard.stop
    sim.fail_next("replace_order_by_id", 403)
    with _partial(sim):
        result = _add(guard)
    assert not result["ok"]
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1007
    assert all(Decimal(str(o.stop_price)) >= prior for o in _resting_stops(sim, _SYM))
    assert not [c for c in sim.calls("submit_order") if c.payload["type"] == "market"]


def test_pending_resize_survives_restart_until_confirmed(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    sim.replace_pending = "until_completed"
    result = _add(guard)
    assert not result["ok"] and result["protection_pending"]
    assert not sim.calls("cancel_order_by_id")
    positions = {guard.lane.account: {_SYM: sim.get_open_position(_SYM)}}
    restored = ex.restore_guards(farm, positions)[_SYM]
    assert _add(restored)["reason"] == "PYRAMID_PROTECTION_PENDING"
    sim.complete_replace()
    ex.ensure_native_protective_stops(farm, {_SYM: restored}, session="RTH", now_utc=_NOW)
    assert restored.pyramid_pending_cid is None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM)
    assert len(sim.calls("replace_order_by_id")) == 1


def test_lost_stop_ack_does_not_duplicate_or_flatten(tmp_path: Path) -> None:
    _, guard, sim = _covered(tmp_path)
    replace = guard.lane.broker_replace

    def lose_ack(*args: Any, **kwargs: Any) -> None:
        replace(*args, **kwargs)
        raise TimeoutError("lost the response")

    with patch.object(guard.lane, "broker_replace", lose_ack):
        result = _add(guard)
    assert not result["ok"]
    assert not result["protection_pending"]
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) > 1000
    assert len(sim.calls("replace_order_by_id")) == len(sim.calls("submit_order")) == 1


def test_timeout_with_unknown_reservations_waits_for_fresh_evidence(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    replace = guard.lane.broker_replace

    def lose_ack(*args: Any, **kwargs: Any) -> None:
        replace(*args, **kwargs)
        sim.fail_next("get_order_by_client_id", 404)
        sim.fail_next("get_orders", 503, times=2)
        raise TimeoutError("lost the response")

    with patch.object(guard.lane, "broker_replace", lose_ack):
        result = _add(guard)
    assert not result["ok"] and result["protection_pending"]
    assert _add(guard)["reason"] == "PYRAMID_PROTECTION_PENDING"
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert guard.pyramid_pending_cid is None
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) > 1000
    assert len(sim.calls("replace_order_by_id")) == len(sim.calls("submit_order")) == 1


def test_transient_position_read_failure_still_covers_partial_fill(tmp_path: Path) -> None:
    _, guard, sim = _covered(tmp_path)
    submit = guard.lane.submit_house_money_pyramid_entry

    def fail_read(*args: Any, **kwargs: Any) -> Any:
        order = submit(*args, **kwargs)
        sim.fail_next("get_open_position", 503)
        return order

    with _partial(sim), patch.object(guard.lane, "submit_house_money_pyramid_entry", fail_read):
        result = _add(guard)
    assert not result["ok"]
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) == 1007


def test_terminal_ioc_does_not_clear_hold_while_position_lags(tmp_path: Path) -> None:
    farm, guard, sim = _covered(tmp_path)
    old = sim.get_open_position(_SYM)
    with patch.object(sim, "get_open_position", return_value=old):
        result = _add(guard)
        assert not result["ok"] and result["protection_pending"]
        ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
        assert _add(guard)["reason"] == "PYRAMID_PROTECTION_PENDING"
    ex.ensure_native_protective_stops(farm, {_SYM: guard}, session="RTH", now_utc=_NOW)
    assert _stop_cover_qty(sim, _SYM) == _position_qty(sim, _SYM) > 1000
    assert guard.pyramid_pending_cid is None


@pytest.mark.parametrize("live", [True, False])
def test_unknown_stop_evidence_only_holds_live(tmp_path: Path, live: bool) -> None:
    _, guard, sim = _covered(tmp_path, live=live)
    with patch.object(ex, "_working_stop_cover_qty", return_value=Decimal(0)):
        result = _add(guard)
    assert guard.lane.counters["pyramid_stop_unverified_total"] == 1
    if live:
        assert result["reason"] == "PYRAMID_STOP_UNVERIFIED"
        assert not sim.calls("submit_order")
    else:
        assert sim.calls("submit_order") and result["protection_pending"]
        assert guard.lane.counters["pyramid_protection_pending_total"] == 1


def test_supervisor_holds_immediately_when_tranche_reports_pending(tmp_path: Path) -> None:
    sim = FaultInjectingAlpacaSim(session="RTH", paper=False)
    sim.set_price(_SYM, "100")
    sim.open_position(_SYM, 10, "100")

    def prints(ctx: Any) -> None:
        guard = ctx.guards[_SYM]
        guard.lane.margin_snapshot = conviction.extract_broker_margin_snapshot(sim.get_account())
        guard.lock_tier = 1
        for _ in range(2):
            guard.last_pyramid_mono = guard.last_stop_replace_mono = 0.0
            ctx.sip.deliver(_SYM, "100.00", datetime.now(UTC))

    with (
        patch.object(ex, "_pyramid_in_memory_preflight_reason", return_value=(None, {})),
        patch.object(
            ex,
            "execute_house_money_pyramid_tranche",
            return_value={
                "ok": False,
                "reason": "PYRAMID_PROTECTION_PENDING",
                "protection_pending": True,
            },
        ) as add,
    ):
        run = _run_p3_supervisor(
            tmp_path,
            sim,
            session="RTH",
            ticks=5,
            script={3: prints},
            scan_doc=_scan_with_movers("NVDA"),
            constants={"_minute_of_day_et": lambda _dt: 660, "GUARD_REST_POLL_SECS": 3600.0},
        )
    assert run.status["supervision_faults"]["process"] == 0
    assert add.call_count == 1
    assert run.status["entry_hold"]["holds_total"] == 1
