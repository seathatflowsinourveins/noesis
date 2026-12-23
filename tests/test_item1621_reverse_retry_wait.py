"""Item 1621: a refused try of a queued reverse rests 5 s before the next one, LIVE and PAPER.

Simulated brokers, made-up scans and ledgers. Requests, ledger openings and file reads are
counted at the simulator, at ``duckdb.connect`` and at the open and stat calls of Python.
"""

from __future__ import annotations

import builtins
import io
import json
import os
import time
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import pytest
from tests import test_item835_exit_ladder_reads as ladder
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.test_item736_feed_backlog_honest_liveness import _touch_a_ledger
from tests.test_item960_coverage_admission import _flat

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_START = datetime(2026, 12, 16, 15, 30, tzinfo=UTC)
_NIGHT = datetime(2026, 12, 16, 2, 0, tzinfo=UTC)
_WAITING = "WAITING_AFTER_REFUSED_REVERSE"
_FREE = Counter[str]()
_BOTH = ("LIVE", "PAPER")


class _Clock:
    """The ``time`` module as the execution module sees it; only the monotonic clock is moved."""

    def __init__(self) -> None:
        self.offset = 0.0
        self.base = time.monotonic()

    def monotonic(self) -> float:
        return self.base + self.offset

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def _reverse(account: str, now: datetime, source: str, symbol: str, **changes: Any) -> Any:
    """The queued short out of a long in ``symbol``, which was closed a moment ago."""
    fields: dict[str, Any] = {
        "source_symbol": symbol,
        "source_side": "LONG",
        "source_client_id": source,
        "reverse_symbol": symbol,
        "reverse_side": "SHORT",
        "reverse_origin": "DIRECT_SHORT_ETB",
        "fallback_inverse_symbol": "AMDS" if symbol == "AMD" else "NVDS",
        "session": "RTH",
        "natr_pct": Decimal("0.02"),
        "spread_bps": Decimal("1"),
        "trigger_px": Decimal("100"),
        "armed_at_utc": now.isoformat(),
        "enqueued_at_utc": now.isoformat(),
        "preferred_account": account,
        "paper_only": account != tiers._LIVE_ACCOUNT,
        "entry_authority": "OWNER_LINEAGE",
    }
    return ex.PendingReverseCandidate(**(fields | changes))


class _Book:
    """A flat farm with a queued reverse out of a long in NVDA, and a counter on its costs."""

    def __init__(
        self, root: Path, patch: pytest.MonkeyPatch, side: str, *, night: bool = False
    ) -> None:
        self.root, self.patch, self.live, self.night = root, patch, side == "LIVE", night
        self.start = _NIGHT if night else _START
        self.clock = _Clock()
        patch.setattr(ex, "time", self.clock)
        root.mkdir(parents=True, exist_ok=True)
        accounts = [tiers._LIVE_ACCOUNT] if self.live else list(pf.ALPACA_LANE_PROFILES)
        self.sims = {
            acct: FaultInjectingAlpacaSim(paper=not self.live, start=self.start)
            for acct in accounts
        }
        for sim in self.sims.values():
            for symbol in ("NVDA", "NVDS", "AMD", "AMDS", "SQQQ"):
                sim.set_price(symbol, "100.00")
                sim.set_asset(symbol, shortable=True, easy_to_borrow=True)
        self.farm: Any = (
            tiers._live_farm(root, self.sims[tiers._LIVE_ACCOUNT])[0]
            if self.live
            else pf.PaperFarmCoordinator(root, alpaca_clients=self.sims)
        )
        self.lane = self.farm.lanes[accounts[0]]
        self.lane.start_equity = Decimal("100000")
        self.lane.equity_verified_at = self.start.timestamp()
        (root / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
        self.good = {"admitted": True, "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID"}
        patch.setattr(ex, "evaluate_mtf_decisive_entry", lambda *_a, **_k: self.good)
        self.spread, self.quote_error, self.quote_age = 0.01, False, 0.0
        self.scan_age, self.row_age = 1.0, 1.0
        self.cost: Counter[str] = Counter()
        self.counting = False
        self.guards: dict[str, ex.Guard] = {}
        self.cooldowns: dict[str, ex.RapidReentryCooldown] = {}
        self.extra: dict[str, Any] = {}
        self.queue = {"NVDA": self.reverse()}
        self.retries = ex.ReverseRetries()
        self._count_calls()
        self.at = 0.0
        self.move(0.0)

    def reverse(self, source: str = "owner-1", symbol: str = "NVDA", **changes: Any) -> Any:
        session = "OVERNIGHT" if self.night else "RTH"
        return _reverse(self.lane.account, self.start, source, symbol, session=session, **changes)

    @property
    def waits(self) -> tuple[int, int]:
        """The rests begun, and the reverses sent after at least one."""
        return self.retries.waits_begun, self.retries.sent_after_wait

    def _count_calls(self) -> None:
        def counted(kind: str, real: Any) -> Any:
            def call(*args: Any, **kwargs: Any) -> Any:
                self.cost[kind] += self.counting
                return real(*args, **kwargs)

            return call

        self.patch.setattr(duckdb, "connect", counted("ledger", duckdb.connect))
        for module, name in ((builtins, "open"), (io, "open"), (os, "open"), (os, "stat")):
            kind = "stat" if name == "stat" else "file"
            self.patch.setattr(module, name, counted(kind, getattr(module, name)))
        for sim in self.sims.values():
            self.patch.setattr(sim, "_log", counted("request", sim._log))

    def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
        self.cost["quote"] += self.counting
        if self.quote_error:
            raise ConnectionError("made-up quote fault")
        stamp = self.now - timedelta(seconds=self.quote_age)
        quote = SimpleNamespace(
            bid_price=100.0,
            ask_price=100.0 + self.spread,
            bid_size=1,
            ask_size=1,
            timestamp=stamp,
        )
        return {request.symbol_or_symbols: quote}

    @property
    def now(self) -> datetime:
        return self.start + timedelta(seconds=self.at)

    def move(self, at: float) -> None:
        """Both clocks go to ``at`` seconds after the start; the scan is published anew."""
        self.at = self.clock.offset = at
        for sim in self.sims.values():
            if sim.now < self.now:
                sim.set_time(self.now)
        stamp = (self.now - timedelta(seconds=self.scan_age)).isoformat()
        bar = (self.now - timedelta(seconds=self.row_age)).isoformat()
        rows = [{"symbol": name, "bar_close_utc": bar} for name in ("NVDA", "NVDS", "AMD")]
        doc = {"generated_at_utc": stamp, "entries": rows}
        (self.root / tiers._SCAN_MANIFEST).write_text(json.dumps(doc))

    def price(self, symbol: str = "NVDA") -> str:
        """One price of ``symbol`` as ``run_execution`` hands it on; the reason it ended with."""
        session = "OVERNIGHT" if self.night else "RTH"
        admission: dict[str, Any] = {
            "farm": self.farm,
            "manifest_dir": self.root,
            "data": self,
            "trade": SimpleNamespace(symbol=symbol, price=100.0, timestamp=self.now),
            "feed": ex.resolve_session_market_feed(session, int(self.now.timestamp()) * 10**9),
            "session": session,
            "guards": self.guards,
            "reentry_cooldowns": self.cooldowns,
            "coverage_snapshot": _flat(self.now) | {"observed_mono": self.clock.monotonic()},
            "now_utc": self.now,
        } | self.extra
        self.cost.clear()
        self.counting = True
        try:
            return self.retries.attempt(symbol, self.queue, **admission)[1]
        except (ConnectionError, RuntimeError) as exc:
            return type(exc).__name__
        finally:
            self.counting = False

    def prices(self, times: Iterable[float], symbol: str = "NVDA") -> list[str]:
        """The reasons over ``times``; a price inside the rest must cost nothing at all."""
        reasons = []
        for at in times:
            self.move(at)
            reasons.append(self.price(symbol))
            if reasons[-1] == _WAITING:
                assert self.cost == _FREE, self.cost
        return reasons


# --- every refusal from the line on ---------------------------------------------------------

_Setup = Callable[[_Book], None]


def _patch_ex(name: str, value: Any) -> _Setup:
    return lambda book: book.patch.setattr(ex, name, value)


def _lanes(name: str, value: Any) -> _Setup:
    def setup(book: _Book) -> None:
        for lane in book.farm.lanes.values():
            book.patch.setattr(lane, name, value)

    return setup


def _set(**fields: Any) -> _Setup:
    return lambda book: book.__dict__.update(fields)


def _decision(**fields: Any) -> _Setup:
    return lambda book: book.good.update(fields)


def _asset(**fields: Any) -> _Setup:
    def setup(book: _Book) -> None:
        for sim in book.sims.values():
            sim.set_asset("NVDA", **fields)

    return setup


def _no_other_name(book: _Book) -> None:
    _asset(easy_to_borrow=False)(book)
    book.queue["NVDA"] = book.reverse(fallback_inverse_symbol="NVDA")


def _clock_closed(book: _Book) -> None:
    for sim in book.sims.values():
        real = sim.get_clock
        book.patch.setattr(
            sim, "get_clock", lambda real=real: real().model_copy(update={"is_open": False})
        )


def _reserve_gone_after_the_refresh(book: _Book) -> None:
    real = ex.refresh_accounts

    def refresh(*args: Any, **kwargs: Any) -> Any:
        book.patch.setattr(ex, "_lane_exit_reserve_intact", lambda *_a: False)
        return real(*args, **kwargs)

    intact = ex._lane_exit_reserve_intact
    book.patch.setattr(ex, "refresh_accounts", refresh)
    attempt = book.retries.attempt

    def attempt_with_room(*args: Any, **kwargs: Any) -> Any:
        book.patch.setattr(ex, "_lane_exit_reserve_intact", intact)
        return attempt(*args, **kwargs)

    book.patch.setattr(book.retries, "attempt", attempt_with_room)


def _short_sale_mark_during_the_try(book: _Book) -> None:
    asked: list[int] = []

    def active(*_args: Any, **_kwargs: Any) -> bool:
        asked.append(1)
        return len(asked) % 2 == 0

    book.patch.setattr(ex, "_lookup_mover_ssr_active", active)


def _ledger_row(book: _Book, cid: str, symbol: str, side: str, closed_at: Any = None) -> None:
    with ex.open_bounded_duckdb(book.lane.duckdb_path) as db:
        pf._ensure_entry_decisions_table(db)
        db.execute(
            "INSERT INTO paper_entry_decisions (client_order_id,symbol,side,closed_at) "
            "VALUES (?,?,?,?)",
            [cid, symbol, side, closed_at],
        )


def _open_in_ledger(book: _Book) -> None:
    # A reverse of the journal stays queued on this refusal; every other one leaves the queue.
    _ledger_row(book, "owner-1", "OLD", "LONG", book.now)
    _ledger_row(book, "other", "NVDA", "SHORT")
    book.queue["NVDA"] = book.reverse(journal_account=book.lane.account)


def _closed_a_moment_ago(book: _Book) -> None:
    # The ledger query reads the clock of the database.
    stamp = datetime.now(UTC) + timedelta(hours=1)
    _ledger_row(book, "other", "NVDA", "SHORT", stamp)


def _scan_replaced_during_the_try(book: _Book) -> None:
    seen: list[int] = []
    book.patch.setattr(ex, "_scan_signature", lambda _path: seen.append(1) or (len(seen),))


def _halt(book: _Book) -> None:
    held = (True, "TRADING_STATUS_HALTED")
    book.extra["status_buffer"] = SimpleNamespace(is_symbol_halted_or_cooling=lambda _s: held)


def _coverage(**fields: Any) -> _Setup:
    def setup(book: _Book) -> None:
        book.extra["coverage_snapshot"] = _flat(book.now) | fields

    return setup


def _overnight_ibkr(book: _Book) -> None:
    ready = lambda **_kwargs: True  # noqa: E731
    book.patch.setattr(book.farm.ibkr, "is_gateway_ready", ready)


def _pause_on_the_ibkr_route(book: _Book) -> None:
    _overnight_ibkr(book)
    book.cooldowns["NVDA"] = ex.RapidReentryCooldown(
        symbol="NVDA",
        closed_side="SHORT",
        reentry_eligible_after_utc=(book.now + timedelta(hours=1)).isoformat(),
        closed_at_utc=book.now.isoformat(),
        source_client_id="owner-1",
        account=book.lane.account,
        exit_in_profit=False,
        closed_qty=10,
        fast_sell_exit=False,
    )


def _ibkr_answers(reason: str | None) -> _Setup:
    def setup(book: _Book) -> None:
        _overnight_ibkr(book)
        for sim in book.sims.values():
            sim.set_asset("NVDA", attributes=["overnight_tradable"])
        plan = SimpleNamespace(
            symbol="NVDA",
            side="SHORT",
            account=ex.IBKR_PAPER_ACCOUNT,
            natr_pct=Decimal("0.02"),
            origin="X",
            model_dump=lambda **_k: {},
        )
        book.patch.setattr(ex, "resolve_lane_entry_plan", lambda *_a, **_k: plan)
        if reason is not None:
            answer = {"admitted": False, "reason": reason}
            book.patch.setattr(book.farm.ibkr, "is_submitter_ready", lambda **_k: True)
            book.patch.setattr(book.farm.ibkr, "submit_guarded_entry", lambda **_k: answer)

    return setup


def _raises(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("made-up fault")


_GATE = {"allowed": True, "policy_present": True, "notional_multiplier": "0"}
_WEAK = {"admitted": False, "disarm_reasons": []}
_GREEN = {"market_indicator_mtf_sync": {"mtf_sync_state": "STRONG_LONG"}}


def _green_tape(book: _Book) -> None:
    book.patch.setattr(ex, "is_live_dynamic_confidence_sizing_enabled", lambda: True)
    book.patch.setattr(ex, "_live_mtf_source", lambda *_a: _GREEN)
    book.patch.setattr(ex, "_live_increase_hold", lambda *_a: None)
    book.queue = {
        "SQQQ": book.reverse(
            symbol="NVDA",
            reverse_symbol="SQQQ",
            reverse_side="LONG",
            reverse_origin="INVERSE_HEDGE_SQQQ",
            fallback_inverse_symbol="SQQQ",
        )
    }


# name: sides, the reason, what makes it, whether the night session.
_REFUSALS: dict[str, tuple[tuple[str, ...], str, _Setup, bool]] = {
    "outdated scan": (("LIVE",), "REVERSE_SCAN_STALE", _set(scan_age=3600.0), False),
    "no read slots": (
        ("LIVE",),
        "ADMISSION_REFRESH_DEFERRED",
        _patch_ex("unused_entry_modify_rpm_headroom", lambda *_a, **_k: 0),
        False,
    ),
    "an account was not read": (
        _BOTH,
        "NOT_CONFIRMED_FLAT",
        _patch_ex("refresh_accounts", lambda *_a, **_k: {}),
        False,
    ),
    "opposite pair": (
        _BOTH,
        "OPPOSING_INVERSE_PAIR_CONFLICT",
        _patch_ex("find_opposing_inverse_pair_conflict", lambda *_a: "NVDL"),
        False,
    ),
    "daily stop": (
        _BOTH,
        "BREAKER_TRIPPED",
        _lanes("daily_breaker_allows_entry", lambda: False),
        False,
    ),
    "exit reserve": (_BOTH, "EXIT_RESERVE_EXHAUSTED", _reserve_gone_after_the_refresh, False),
    "lane hold": (
        ("LIVE",),
        "HOLD_LIVE_LINEAGE_ENTRIES_DISABLED",
        lambda book: book.patch.setattr(pf, "LIVE_LINEAGE_ENTRIES_ENABLED", False),
        False,
    ),
    "pause on the IBKR route": (
        ("PAPER",),
        "REENTRY_COOLDOWN_ACTIVE",
        _pause_on_the_ibkr_route,
        True,
    ),
    "cost check": (
        _BOTH,
        "TCA_RECALIBRATION_REQUIRED",
        _patch_ex("_cost_calibration_allows_runtime_entry", lambda *_a, **_k: False),
        False,
    ),
    "market clock": (_BOTH, "MARKET_CLOCK_CLOSED", _clock_closed, False),
    "not tradable": (_BOTH, "ASSET_NOT_TRADABLE", _asset(tradable=False), False),
    "not to borrow": (_BOTH, "SHORT_NOT_ETB", _no_other_name, False),
    "short-sale rule": (
        _BOTH,
        "REG_SHO_201_SSR_REJECT_AT_OR_BELOW_NBB",
        _short_sale_mark_during_the_try,
        False,
    ),
    "no quote": (
        ("LIVE",),
        "QUOTE_UNAVAILABLE",
        lambda book: book.extra.update(data=SimpleNamespace(get_stock_latest_quote=lambda _r: {})),
        False,
    ),
    "old quote": (("LIVE",), "QUOTE_STALE", _set(quote_age=30.0), False),
    "wide quote": (_BOTH, "QUOTE_MICROSTRUCTURE_REJECTED", _set(spread=9.0), False),
    "open in the ledger": (_BOTH, "DUPLICATE_OR_OPEN_IN_LEDGER", _open_in_ledger, False),
    "closed in the ledger": (_BOTH, "REENTRY_COOLDOWN_ACTIVE", _closed_a_moment_ago, False),
    "no assignment": (
        ("PAPER",),
        "PAPER_ASSIGNMENT_UNAVAILABLE",
        _patch_ex("resolve_lane_entry_plan", lambda *_a, **_k: None),
        False,
    ),
    "IBKR refuses": (("PAPER",), "RISK_QTY_ZERO", _ibkr_answers("RISK_QTY_ZERO"), True),
    "quarantine": (
        _BOTH,
        "COMPOUNDING_BLEED_QUARANTINE",
        _patch_ex("evaluate_symbol_feedback_gate", lambda *_a, **_k: {"allowed": False}),
        False,
    ),
    "no size left": (
        ("PAPER",),
        "FEEDBACK_NOTIONAL_ZERO",
        _patch_ex("evaluate_symbol_feedback_gate", lambda *_a, **_k: _GATE),
        False,
    ),
    "old row": (("LIVE",), "REVERSE_ROW_STALE", _set(row_age=3600.0), False),
    "green tape": (("LIVE",), "MTF_GREEN_TAPE_COUNTERTREND_DISARMED", _green_tape, False),
    "sparse evidence": (
        ("LIVE",),
        "HOLD_SPARSE_EVIDENCE",
        _decision(admitted=False, disarm_reasons=["HOLD_SPARSE_EVIDENCE"]),
        False,
    ),
    "low confidence": (("LIVE",), "MTF_LOW_CONFIDENCE_DISARMED", _decision(**_WEAK), False),
    "coverage unknown": (("LIVE",), "COVERAGE_UNKNOWN", _coverage(complete=False), False),
    "shares without a stop": (
        ("LIVE",),
        "UNPROTECTED_SHARES_PRESENT",
        lambda book: book.extra.update(unprotected_shares_count=3),
        False,
    ),
    "scan replaced": (
        ("LIVE",),
        "REVERSE_SCAN_CHANGED",
        _scan_replaced_during_the_try,
        False,
    ),
    "halt": (("LIVE",), "TRADING_STATUS_HALTED", _halt, False),
    "not sent": (
        _BOTH,
        "SUBMIT_REJECTED",
        _lanes("submit_guarded_entry", lambda **_kwargs: None),
        False,
    ),
    "error in the quote": (_BOTH, "ConnectionError", _set(quote_error=True), False),
    "error in the refresh": (_BOTH, "RuntimeError", _patch_ex("refresh_accounts", _raises), False),
    "error before the line": (
        _BOTH,
        "RuntimeError",
        _patch_ex("_select_reverse_lane", _raises),
        False,
    ),
}
_LONG = {"outdated scan", "an account was not read"}
_CASES = [(side, name) for name, spec in _REFUSALS.items() for side in spec[0]]


@pytest.mark.parametrize(("side", "name"), _CASES, ids=[f"{s}-{n}" for s, n in _CASES])
def test_every_refusal_rests_five_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, name: str
) -> None:
    _, reason, setup, night = _REFUSALS[name]
    book = _Book(tmp_path, monkeypatch, side, night=night)
    setup(book)
    (symbol,) = book.queue
    # 60 prices in 5 s: one try, and nothing at all for the other 59.
    assert book.prices([i / 12 for i in range(60)], symbol) == [reason] + [_WAITING] * 59
    # Then a price every 2.5 s: one try every 5 s, for some kinds until the reverse expires.
    tries = 59 if name in _LONG else 1
    later = book.prices([5 + 2.5 * i for i in range(2 * tries)], symbol)
    assert later == [reason, _WAITING] * tries
    key = "ERROR" if reason.endswith("Error") else reason
    assert book.retries.tries == {key: 1 + tries}
    assert book.retries.skipped_prices == 59 + tries
    assert book.waits == (1 + tries, 0)
    assert not [call for sim in book.sims.values() for call in sim.calls("submit_order")]


# --- refusals before the line, and the ones that keep no rest -------------------------------


def _paused(book: _Book) -> None:
    # The long of a moment ago: its reverse, a short, waits out the 60 s pause.
    book.cooldowns["NVDA"] = ex.RapidReentryCooldown(
        symbol="NVDA",
        closed_side="LONG",
        reentry_eligible_after_utc=(book.now + timedelta(seconds=60)).isoformat(),
        closed_at_utc=book.now.isoformat(),
        source_client_id="owner-1",
        account=book.lane.account,
        exit_in_profit=False,
        closed_qty=10,
        fast_sell_exit=False,
    )


def _old_print(book: _Book) -> None:
    trade = SimpleNamespace(symbol="NVDA", price=100.0, timestamp=book.now - timedelta(minutes=1))
    book.extra["trade"] = trade


_CHEAP: dict[str, tuple[tuple[str, ...], str, _Setup]] = {
    "the pause": (_BOTH, "OPPOSITE_SIDE_COOLDOWN_ACTIVE", _paused),
    "an old price": (_BOTH, "STALE_OR_INVALID_TRADE", _old_print),
    "a foreign price": (
        _BOTH,
        "SESSION_OR_FEED_MISMATCH",
        lambda book: book.extra.update(feed=None),
    ),
    "a position still open": (
        _BOTH,
        "NOT_CONFIRMED_FLAT",
        lambda book: book.extra.update(guards={"NVDA": object()}),
    ),
    "another farm": (
        _BOTH,
        "EXTERNAL_FARM_ACTIVE",
        _patch_ex("_has_live_external_farm_owner", lambda *_a: (True, {})),
    ),
    "no entry slot": (
        _BOTH,
        "EXIT_RESERVE_EXHAUSTED",
        _patch_ex("_lane_exit_reserve_intact", lambda *_a: False),
    ),
    "no read slots": (
        ("PAPER",),
        "ADMISSION_REFRESH_DEFERRED",
        _patch_ex("unused_entry_modify_rpm_headroom", lambda *_a, **_k: 0),
    ),
}
_CHEAP_CASES = [(side, name) for name, spec in _CHEAP.items() for side in spec[0]]


@pytest.mark.parametrize(("side", "name"), _CHEAP_CASES, ids=[f"{s}-{n}" for s, n in _CHEAP_CASES])
def test_a_refusal_before_the_line_keeps_no_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, name: str
) -> None:
    _, reason, setup = _CHEAP[name]
    book = _Book(tmp_path, monkeypatch, side)
    setup(book)
    for _ in range(12):
        assert book.price() == reason
        assert not book.cost["request"] and not book.cost["quote"] and not book.cost["ledger"]
    assert book.retries.tries == {reason: 12} and book.retries.skipped_prices == 0
    assert book.waits == (0, 0)


@pytest.mark.parametrize("side", _BOTH)
def test_a_position_the_refresh_finds_costs_one_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    """The refresh takes the lock on the name, so the next price is refused before the line."""
    book = _Book(tmp_path, monkeypatch, side)
    book.sims[book.lane.account].open_position("NVDA", 10, "100")
    assert book.price() == "NOT_CONFIRMED_FLAT" and book.cost["request"]
    assert book.price() == "NOT_CONFIRMED_FLAT" and not book.cost["request"]
    # Once the position is gone, what is left of the rest still holds.
    book.farm.symbol_lock.release("NVDA", book.lane.account)
    assert book.prices([4.9]) == [_WAITING]


def test_an_unarmed_ibkr_route_costs_one_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first try stores the route. After its rest a check before the line refuses."""
    book = _Book(tmp_path, monkeypatch, "PAPER", night=True)
    _ibkr_answers(None)(book)
    reason = "IBKR_SUBMITTER_UNARMED"
    assert book.prices([i / 12 for i in range(60)]) == [reason] + [_WAITING] * 59
    for at in (5.0, 5.1, 7.5):
        assert book.prices([at]) == [reason]
        assert not book.cost["request"] and not book.cost["quote"] and not book.cost["ledger"]


# --- the clock ------------------------------------------------------------------------------


@pytest.mark.parametrize("side", _BOTH)
@pytest.mark.parametrize("fault", [False, True], ids=["refused", "error"])
def test_the_rest_runs_from_the_end_of_the_try(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, fault: bool
) -> None:
    book = _Book(tmp_path, monkeypatch, side)
    book.spread = 9.0
    book.quote_error = fault
    real = book.get_stock_latest_quote

    def slow(request: Any) -> Any:
        book.clock.offset += 4.0
        return real(request)

    monkeypatch.setattr(book, "get_stock_latest_quote", slow)
    refused = "ConnectionError" if fault else "QUOTE_MICROSTRUCTURE_REJECTED"
    assert book.prices([0.0, 8.99, 9.0]) == [refused, _WAITING, refused]


@pytest.mark.parametrize("side", _BOTH)
def test_a_reverse_that_becomes_possible_goes_with_the_first_price_after_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    book = _Book(tmp_path, monkeypatch, side)
    book.spread = 9.0
    assert book.price() == "QUOTE_MICROSTRUCTURE_REJECTED"
    book.spread = 0.01
    assert book.prices([1.0, 4.99]) == [_WAITING] * 2
    assert book.prices([5.0]) == ["AUTO_REVERSE_DISPATCHED"]
    assert sum(len(sim.calls("submit_order")) for sim in book.sims.values()) == 1
    assert not book.queue and not book.retries.waits
    assert book.retries.tries == {
        "QUOTE_MICROSTRUCTURE_REJECTED": 1,
        "AUTO_REVERSE_DISPATCHED": 1,
    }


@pytest.mark.parametrize("side", _BOTH)
def test_a_reverse_expires_during_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    book = _Book(tmp_path, monkeypatch, side)
    book.spread = 9.0
    assert book.prices([299.0, 300.0]) == ["QUOTE_MICROSTRUCTURE_REJECTED", _WAITING]
    assert book.prices([300.5]) == ["PENDING_REVERSE_EXPIRED"]
    assert not book.queue and not book.retries.waits


# --- how many rests there were, and what came of them ---------------------------------------


@pytest.mark.parametrize("side", _BOTH)
@pytest.mark.parametrize("rests", [0, 1, 3])
def test_a_reverse_sent_after_a_rest_is_counted_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, rests: int
) -> None:
    book = _Book(tmp_path, monkeypatch, side)
    book.spread = 9.0
    refused = book.prices([5.0 * i for i in range(rests)])
    assert refused == ["QUOTE_MICROSTRUCTURE_REJECTED"] * rests and book.waits == (rests, 0)
    book.spread = 0.01
    assert book.prices([5.0 * rests]) == ["AUTO_REVERSE_DISPATCHED"]
    # The send sets no rest of its own.
    assert book.waits == (rests, int(rests > 0))


@pytest.mark.parametrize("side", _BOTH)
def test_a_cheap_refusal_before_the_send_is_no_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    book = _Book(tmp_path, monkeypatch, side)
    _paused(book)
    assert book.prices([1.0]) == ["OPPOSITE_SIDE_COOLDOWN_ACTIVE"]
    assert book.prices([61.0]) == ["AUTO_REVERSE_DISPATCHED"] and book.waits == (0, 0)


@pytest.mark.parametrize("side", _BOTH)
@pytest.mark.parametrize("sent", [False, True], ids=["before the send", "after the send"])
def test_an_error_begins_a_rest_only_if_the_reverse_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, sent: bool
) -> None:
    book = _Book(tmp_path, monkeypatch, side)
    real = ex._submit_supervised_entry

    def submit(*args: Any, **kwargs: Any) -> Any:
        if sent:
            real(*args, **kwargs)
        return _raises()

    monkeypatch.setattr(ex, "_submit_supervised_entry", submit)
    assert book.price() == "RuntimeError" and book.retries.tries == {"ERROR": 1}
    assert bool(book.queue) is not sent and book.waits == (int(not sent), 0)


@pytest.mark.parametrize("side", _BOTH)
@pytest.mark.parametrize("changes", [1, 2])
def test_a_change_of_name_alone_is_no_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, changes: int
) -> None:
    book = _Book(tmp_path, monkeypatch, side)
    path = {"NVDA": "NVDS", "NVDS": "SQQQ"} if changes == 2 else {"NVDA": "NVDS"}

    def resolve(candidate: Any, **how: Any) -> tuple[str, str, str]:
        name = candidate["reverse_symbol"]
        return (path.get(name, name) if "ssr_active" in how else name), "SHORT", "DIRECT_SHORT_ETB"

    monkeypatch.setattr(ex, "resolve_reverse_candidate_for_session", resolve)
    assert book.prices([0.0]) == ["REROUTED_TO_NVDS"] and book.waits == (0, 0)
    if changes == 2:
        assert book.prices([0.0], "NVDS") == ["REROUTED_TO_SQQQ"] and book.waits == (1, 0)
    (name,) = book.queue
    assert book.prices([5.0], name) == ["AUTO_REVERSE_DISPATCHED"]
    assert book.waits == (changes - 1, changes - 1)


# --- a change of name -----------------------------------------------------------------------


@pytest.mark.parametrize("side", _BOTH)
@pytest.mark.parametrize("borrow", [False, True], ids=["REROUTED", "HTB_REROUTED"])
def test_only_the_first_change_of_name_goes_on_without_a_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, borrow: bool
) -> None:
    book = _Book(tmp_path, monkeypatch, side)
    target = ["NVDS"]

    def resolve(candidate: Any, **how: Any) -> tuple[str, str, str]:
        moves = how.get("borrow_etb") is False if borrow else "ssr_active" in how
        return (target[0] if moves else candidate["reverse_symbol"]), "SHORT", "DIRECT_SHORT_ETB"

    monkeypatch.setattr(ex, "resolve_reverse_candidate_for_session", resolve)
    if borrow:
        for sim in book.sims.values():
            for name in ("NVDA", "NVDS"):
                sim.set_asset(name, easy_to_borrow=False)
    key = "HTB_REROUTED" if borrow else "REROUTED"
    # A refusal first: it doesn't use up the free first try in a new name.
    book.spread = 9.0
    monkeypatch.setattr(ex, "refresh_accounts", lambda *_a, **_k: {})
    assert book.price() == "NOT_CONFIRMED_FLAT"
    monkeypatch.setattr(
        ex,
        "refresh_accounts",
        lambda farm, *_a, **_k: {account: {} for account in farm.lanes},
    )
    assert book.prices([5.0]) == [f"{key}_TO_NVDS"]
    target[0] = "SQQQ"
    # The first price in the new name is tried at once. It changes the name again, and rests.
    assert book.prices([5.0], "NVDS") == [f"{key}_TO_SQQQ"]
    assert list(book.queue) == ["SQQQ"]
    assert book.prices([5.1, 9.99], "SQQQ") == [_WAITING] * 2
    # A refusal in between changes nothing: the third change of name rests too.
    for sim in book.sims.values():
        sim.set_asset("SQQQ", easy_to_borrow=True)
    target[0] = "SQQQ"
    assert book.prices([10.0], "SQQQ") == ["QUOTE_MICROSTRUCTURE_REJECTED"]
    for sim in book.sims.values():
        sim.set_asset("SQQQ", easy_to_borrow=not borrow)
    target[0] = "NVDS"
    assert book.prices([15.0], "SQQQ") == [f"{key}_TO_NVDS"]
    assert book.prices([15.0], "NVDS") == [_WAITING]
    assert book.retries.tries[key] == 3


# --- several reverses and the ways out ------------------------------------------------------


@pytest.mark.parametrize("side", _BOTH)
def test_the_rest_of_one_reverse_does_not_touch_another(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str
) -> None:
    book = _Book(tmp_path, monkeypatch, side)
    book.queue["AMD"] = book.reverse("owner-2", "AMD")
    refused = "QUOTE_MICROSTRUCTURE_REJECTED"
    book.spread = 9.0
    assert book.prices([0.0]) == [refused]
    assert book.prices([2.0], "AMD") == [refused]
    assert book.prices([4.9]) == [_WAITING] and book.prices([4.9], "AMD") == [_WAITING]
    assert book.prices([5.0]) == [refused] and book.prices([5.0], "AMD") == [_WAITING]
    book.spread = 0.01
    assert book.prices([7.0], "AMD") == ["AUTO_REVERSE_DISPATCHED"]
    assert list(book.queue) == ["NVDA"] and set(book.retries.waits) == {"owner-1"}
    # Two rests of NVDA and one of AMD, which alone was sent.
    assert book.waits == (3, 1)
    assert book.prices([9.99]) == [_WAITING]


@pytest.mark.parametrize("side", _BOTH)
@pytest.mark.parametrize("way", ["withdrawn", "replaced", "source gone", "already in the journal"])
def test_nothing_is_kept_of_a_reverse_that_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, way: str
) -> None:
    """Sent and expired are above; here the other ways out of the queue."""
    book = _Book(tmp_path, monkeypatch, side)
    book.spread = 9.0
    assert book.price() == "QUOTE_MICROSTRUCTURE_REJECTED" and set(book.retries.waits) == {
        "owner-1"
    }
    if way == "withdrawn":
        book.spread = 0.01
        _ledger_row(book, "other", "NVDA", "SHORT")
        assert book.prices([5.0]) == ["DUPLICATE_OR_OPEN_IN_LEDGER"]
    elif way == "already in the journal":
        book.spread = 0.01
        _ledger_row(book, "owner-1", "OLD", "LONG", book.now)
        book.queue["NVDA"] = book.reverse(journal_account=book.lane.account)
        monkeypatch.setattr(ex, "_reverse_entry_claimed", lambda *_a: True)
        assert book.prices([5.0]) == ["REVERSE_ALREADY_JOURNALED"]
    elif way == "source gone":
        book.queue.clear()
        book.retries.forget_left(book.queue)
    else:
        book.queue["NVDA"] = book.reverse("owner-2")
        # The new reverse is tried at once, and only its own rest is kept.
        assert book.prices([0.1]) == ["QUOTE_MICROSTRUCTURE_REJECTED"]
        assert set(book.retries.waits) == {"owner-2"} and book.waits == (2, 0)
        # What the reverse before it waited is no rest of this one's own.
        book.queue["NVDA"], book.spread = book.reverse("owner-3"), 0.01
        assert book.prices([0.2]) == ["AUTO_REVERSE_DISPATCHED"] and book.waits == (2, 0)
        return
    assert not book.queue and not book.retries.waits and book.waits == (1, 0)


# --- the supervisor -------------------------------------------------------------------------


@pytest.mark.parametrize("side", _BOTH)
@pytest.mark.parametrize("then", ["refused", "error", "sent"])
def test_the_supervisor_keeps_the_rest_over_a_rebuild_and_counts_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: str, then: str
) -> None:
    """The rest of a refusal or an error outlasts a rebuild, and so does what a send counts."""
    live, fault, sent = side == "LIVE", then == "error", then == "sent"
    now = _START
    asked: list[str] = []
    seen: dict[str, Any] = {}

    def quote(request: Any) -> dict[str, Any]:
        symbols = request.symbol_or_symbols
        wanted = [symbols] if isinstance(symbols, str) else list(symbols)
        if "AMD" in wanted:
            asked.append("AMD")
            if fault:
                raise ConnectionError("made-up quote fault")
        ask = 100.01 if sent and len(asked) > 1 else 109.0
        answer = SimpleNamespace(
            bid_price=100.0, ask_price=ask, bid_size=1, ask_size=1, timestamp=now
        )
        return dict.fromkeys(wanted, answer)

    good = {"admitted": True, "symbol_quality_tier": "TIER_1_MEGA_FLAGSHIP_LIQUID"}
    reconcile = ex.reconcile_closed_guards_for_reverse_and_reentry

    def rebuilt(farm: Any, **kwargs: Any) -> Any:
        seen["queue"], seen["rebuilds"] = kwargs["pending_reverses"], seen.get("rebuilds", 0) + 1
        return reconcile(farm, **kwargs)

    monkeypatch.setattr(ex, "reconcile_closed_guards_for_reverse_and_reentry", rebuilt)
    monkeypatch.setattr(ex, "evaluate_mtf_decisive_entry", lambda *_a, **_k: dict(good))

    def queue_and_price(ctx: Any) -> None:
        account = tiers._LIVE_ACCOUNT if live else "ALPACA_PA1"
        seen["queue"]["AMD"] = _reverse(account, now, "owner-9", "AMD")
        for _ in range(1 if sent else 4):
            ctx.sip.deliver("AMD", "100.00", now)
        seen["before"] = seen["rebuilds"]
        _touch_a_ledger(ctx)

    def price_after_the_rebuild(ctx: Any) -> None:
        assert seen["rebuilds"] > seen["before"] and "AMD" in seen["queue"]
        ctx.sip.deliver("AMD", "100.00", now)

    sims = {
        acct: FaultInjectingAlpacaSim(paper=not live, start=now)
        for acct in ([tiers._LIVE_ACCOUNT] if live else pf.ALPACA_LANE_PROFILES)
    }
    for sim in sims.values():
        sim.set_price("AMD", "100.00")
    receipt = tmp_path / "manifests" / tiers._TCA_MANIFEST
    receipt.parent.mkdir(parents=True)
    receipt.write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    run = tiers._run_p3_supervisor(
        tmp_path,
        sims[tiers._LIVE_ACCOUNT] if live else sims,
        session="RTH",
        ticks=7,
        script={2: queue_and_price, 6: price_after_the_rebuild},
        data_client=SimpleNamespace(
            get_stock_latest_quote=quote, get_stock_latest_trade=lambda _request: {}
        ),
        scan_doc={"generated_at_utc": now.isoformat(), "entries": []},
        constants={"LEDGER_REBUILD_MIN_INTERVAL_SECS": 0.0}
        | ({"REVERSE_RETRY_WAIT_SECS": 0.0} if sent else {}),
        now_utc=now,
    )
    assert run.status["pending_reverse_waits_begun"] == 1
    assert run.status["pending_reverses_sent_after_wait"] == int(sent)
    if sent:
        assert run.status["pending_reverse_tries_by_reason"]["AUTO_REVERSE_DISPATCHED"] == 1
        assert run.status["pending_reverse_count"] == 0
        return
    assert asked == ["AMD"]
    reason = "ERROR" if fault else "QUOTE_MICROSTRUCTURE_REJECTED"
    assert run.status["pending_reverse_tries_by_reason"] == {reason: 1}
    assert run.status["pending_reverse_prices_skipped_in_wait"] == 4
    assert run.status["pending_reverse_count"] == 1
    # The prices skipped in the rest are no skips of an entry.
    skips = run.status["tick_admission_skips"]
    assert skips == ({reason: 1} if live and not fault else {})


@pytest.mark.parametrize("close", [False, True], ids=["ledger change", "position closed"])
def test_a_rebuild_forgets_a_reverse_that_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, close: bool
) -> None:
    """Both places that rebuild the guards: the account refresh and the coverage pass."""
    made: list[ex.ReverseRetries] = []

    class Retries(ex.ReverseRetries):
        def __init__(self) -> None:
            super().__init__()
            made.append(self)

    monkeypatch.setattr(ex, "ReverseRetries", Retries)
    sims = ladder._resting_sims()
    sim = sims["ALPACA_PA1"]
    sim.open_position("AMD", 10, "50.00")
    left: list[set[str]] = []

    def breach(ctx: Any) -> None:
        (resting,) = tiers._resting_stops(sim, "AMD")
        price = str(Decimal(str(resting.stop_price)) - Decimal("0.50"))
        sim.set_price("AMD", price)
        ctx.sip.deliver("AMD", price, datetime.now(UTC))

    def pause_over(ctx: Any) -> None:
        ctx.guards["AMD"].last_exit_check = 0.0

    def rebuild(ctx: Any) -> None:
        made[0].waits["gone"] = (0.0, False)
        if close:
            (rung,) = ladder._exit_orders(sim, "AMD")
            sim.fill(rung.id)
        else:
            _touch_a_ledger(ctx)

    steps: dict[int, Any] = {3: breach, 4: pause_over} if close else {}
    steps |= {5: rebuild, 6: lambda _ctx: left.append(set(made[0].waits))}
    ladder._supervise(
        tmp_path,
        sims,
        steps,
        ticks=7,
        scan=not close,  # only a run with a scan refreshes the accounts
        constants={"LEDGER_REBUILD_MIN_INTERVAL_SECS": 0.0},
    )
    assert len(made) == 1 and left == [set()]


def test_the_name_of_a_skipped_price_is_no_admission_skip_of_live() -> None:
    assert ex.REVERSE_RETRY_WAITING == _WAITING and ex.REVERSE_RETRY_WAIT_SECS == 5.0
    assert not _WAITING.startswith(("QUOTE_", "REVERSE_", "TRADING_STATUS_"))


def test_a_reason_is_counted_without_the_text_of_a_broker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    book = _Book(tmp_path, monkeypatch, "PAPER", night=True)
    _ibkr_answers("NAUTILUS_SUBMIT_ERROR:RuntimeError:made-up text")(book)
    assert book.price().endswith("made-up text")
    assert book.retries.tries == {"NAUTILUS_SUBMIT_ERROR": 1}
