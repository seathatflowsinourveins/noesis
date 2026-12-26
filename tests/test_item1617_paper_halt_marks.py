"""Items 1617 and 1637: which trading-status marks hold an entry or a reverse. Made-up marks only.

PAPER reads a status with its tape. On A and B 2 holds and 3 resumes; on C and O H, P and Q hold
and T resumes; every other code does nothing. A resumption starts the 60 s pause, also when no
mark stands. A mark ends too when nobody watches it any more, or when a trade disproves it.
LIVE is as before: its reverses hold on H, P, Q and 2 whatever the tape, and an ordinary entry on
H, P, Q, M and D as well.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.models import Trade, TradingStatus
from tests import test_item1184_scan_generation as scans
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim
from tests.test_ibkr_paper_native_submitter import _du_test_account, _StubIbkrTransport

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf
from tier0_sota.live import scanner

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_NOW = datetime(2026, 12, 16, 15, 30, tzinfo=UTC)
_CODES = ("H", "P", "Q", "2", "T", "3", "M", "D")
_HALTED, _PAUSED = "TRADING_STATUS_HALTED", "TRADING_STATUS_RESUME_COOLDOWN"
_REVERSE = ({"H", "P", "Q", "2"}, {"T", "3"})
_ORDINARY = ({"H", "P", "Q", "M", "D"}, {"T"})
# Written out here from Alpaca's page, not read from the program: what holds and what resumes.
_BY_TAPE: dict[str, tuple[set[str], set[str]]] = {
    "A": ({"2"}, {"3"}),
    "B": ({"2"}, {"3"}),
    "C": ({"H", "P", "Q"}, {"T"}),
    "O": ({"H", "P", "Q"}, {"T"}),
}
_DOCUMENTED = {"A": "2356789ACDEF", "B": "2356789ACDEF", "C": "HQTP", "O": "HQTP"}
_OWN_TAPE = dict.fromkeys("HPQT", "C") | dict.fromkeys("23MD", "A")
_TAG = "halt mark ended without resumption"
_EXCHANGE, _FINRA = "Q", "D"
_SIP, _BOATS = "market:sip", "market:boats"


def _expected(codes: tuple[str, ...], table: tuple[set[str], set[str]]) -> str | None:
    """The hold after marks of the same second: only a mark that ends a hold starts the pause."""
    holds, ends = table
    state = None
    for code in codes:
        if code in holds:
            state = _HALTED
        elif code in ends and state == _HALTED:
            state = _PAUSED
    return state


def _drive(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    step: Any,
    *,
    ticks: int = 3,
    script: dict[int, Any] | None = None,
    held_shares: int = 0,
    on_subscribe: Any = None,
) -> SimpleNamespace:
    """``run_execution`` with one long mover; ``step`` gets the status callback of each stream.

    ``script`` has further steps by tick. ``held_shares`` are open in NVDA at the start.
    ``on_subscribe(feed, symbols, mark)`` runs when a stream takes names for their statuses.
    """
    shared, own = root / "manifests", root / ("live/manifests" if live else "manifests")
    own.mkdir(parents=True)
    shared.mkdir(parents=True, exist_ok=True)
    (shared / tiers._TCA_MANIFEST).write_text(json.dumps(tiers._MEASURED_TCA_RECEIPT))
    doc, _, _ = tiers._scan_with_one_mover("RTH", "LONG", now_utc=_NOW)
    if live:
        monkeypatch.setenv("TIER0_LIVE_MICRO_1SHARE_ENABLED", "true")
    accounts = ["LIVE"] if live else list(pf.ALPACA_LANE_PROFILES)
    sims = {acct: FaultInjectingAlpacaSim(paper=not live, start=_NOW) for acct in accounts}
    for sim in sims.values():
        sim.set_price("NVDA", "100.00")
    if held_shares:
        next(iter(sims.values())).open_position("NVDA", held_shares, "100.00")
    buffers: list[ex.LiveMTFSyncBuffer] = []
    marks: dict[DataFeed, Any] = {}
    followed: list[set[str]] = []  # the names kept at the last eviction

    class Buffer(ex.LiveMTFSyncBuffer):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            buffers.append(self)

        def evict_unsubscribed(self, active_symbols: Any) -> int:
            followed[:] = [set(active_symbols)]
            return super().evict_unsubscribed(followed[0])

    class PaperBuffer(ex.PaperMTFSyncBuffer):
        def __init__(self) -> None:
            super().__init__()
            buffers.append(self)

        def evict_unsubscribed(self, active_symbols: Any) -> int:
            followed[:] = [set(active_symbols)]
            return super().evict_unsubscribed(followed[0])

    # A stream whose name is put here drops its socket ("raise") or ends ("return").
    interrupt: dict[DataFeed, str] = {}

    def run_stream(stream: Any) -> None:
        while not stream.drive.finished.wait(0.001):
            if (how := interrupt.pop(stream.feed, None)) == "raise":
                raise ConnectionError("scripted socket drop")
            if how == "return":
                return

    def subscribe(stream: Any, callback: Any, *symbols: str) -> None:
        marks[stream.feed] = callback
        if on_subscribe is not None:
            on_subscribe(stream.feed, symbols, mark)

    real = tiers._P3Drive.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        real(self, *args, **kwargs)
        for feed, stream in self.streams.items():
            stream.feed = feed

    monkeypatch.setattr(ex, "LiveMTFSyncBuffer", Buffer)
    monkeypatch.setattr(ex, "PaperMTFSyncBuffer", PaperBuffer)
    monkeypatch.setattr(tiers._P3Stream, "run", run_stream)
    monkeypatch.setattr(tiers._P3Drive, "__init__", init)
    monkeypatch.setattr(tiers._P3Stream, "subscribe_trading_statuses", subscribe, raising=False)

    def mark(
        symbol: str,
        code: str,
        *,
        feed: DataFeed = DataFeed.SIP,
        age: float = 0,
        tape: str | None = None,
        reason: str = "",
    ) -> None:
        event = _status(
            code, _OWN_TAPE[code] if tape is None else tape, -age, symbol=symbol, reason=reason
        )
        asyncio.run(marks[feed](event))

    def step_context(ctx: Any) -> SimpleNamespace:
        def trade(event: Any) -> None:
            asyncio.run(ctx.sip.callback(event))

        def scan(*symbols: str) -> None:
            stamp = _NOW - timedelta(seconds=1 + len(symbols))
            entries = [doc["entries"][0] | {"symbol": s} for s in symbols]
            text = json.dumps(doc | {"entries": entries, "generated_at_utc": stamp.isoformat()})
            (shared / tiers._SCAN_MANIFEST).write_text(text)

        return SimpleNamespace(
            mark=mark,
            buffers=buffers,
            ctx=ctx,
            trade=trade,
            scan=scan,
            interrupt=interrupt,
            followed=followed,
        )

    steps = {2: step} | (script or {})
    run = tiers._run_p3_supervisor(
        root,
        sims["LIVE"] if live else sims,
        session="RTH",
        ticks=ticks,
        script={n: lambda ctx, do=do: do(step_context(ctx)) for n, do in steps.items()},
        scan_doc=doc,
        now_utc=_NOW,
    )
    orders = [c for sim in sims.values() for c in sim.calls("submit_order")]
    calls = [[(c.name, c.payload, c.outcome) for c in sim.call_log] for sim in sims.values()]
    return SimpleNamespace(status=run.status, orders=orders, farm=run.farm, calls=calls)


def _status(
    code: str, tape: str, at: float = 0, *, symbol: str = "NVDA", reason: str = ""
) -> TradingStatus:
    """A status as the client hands it over, ``at`` seconds from now."""
    stamp = _NOW + timedelta(seconds=at)
    raw = {"t": stamp, "sc": code, "sm": "", "rc": reason, "rm": "", "z": tape}
    return TradingStatus(symbol, raw)


def _trade(at: float = 0, *, exchange: str = _EXCHANGE, conditions: str = "@") -> Trade:
    stamp = _NOW + timedelta(seconds=at)
    raw = {"t": stamp, "p": 100.0, "s": 100, "x": exchange, "c": list(conditions), "i": 1, "z": "C"}
    return Trade("NVDA", raw)


def _ns(at: float) -> int:
    return round((_NOW.timestamp() + at) * 10**9)


def _hold(buffer: ex.LiveMTFSyncBuffer, at: float = 0) -> str | None:
    """What holds NVDA ``at`` seconds from now, or the tag of a mark that was given up."""
    blocked, reason = buffer.is_symbol_halted_or_cooling("NVDA", now_ns=_ns(at))
    assert blocked is (reason in (_HALTED, _PAUSED))
    return reason


def _refusal_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    """What the log says about first refusals: the kind of price, the name and what refused it."""
    lines = [m for m in caplog.messages if m.startswith("First of ")]
    return [m.removeprefix("First of ") for m in lines]


def _entry_tags(out: SimpleNamespace) -> list[list[str]]:
    """The warnings in the ledger of every PAPER entry."""
    rows: list[Any] = []
    for lane in out.farm.lanes.values():
        with ex.open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            if ("paper_entry_decisions",) in db.execute("SHOW TABLES").fetchall():
                rows += db.execute(
                    "SELECT strategy_assignment FROM paper_entry_decisions"
                ).fetchall()
    return [json.loads(row[0]).get("decisive_warnings", []) for row in rows]


@pytest.mark.parametrize("live", [True], ids=["LIVE"])
def test_every_sequence_of_up_to_four_marks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    sequences = [s for n in range(1, 5) for s in itertools.product(_CODES, repeat=n)]
    now_ns = int(_NOW.timestamp()) * 10**9
    seen = []

    def step(run: SimpleNamespace) -> None:
        assert len(run.buffers) == 1 + live
        for i, codes in enumerate(sequences):
            for n, code in enumerate(codes):
                # Both tapes come over either stream.
                run.mark(f"S{i}", code, feed=(DataFeed.SIP, DataFeed.BOATS)[(i + n) % 2])
        for i, codes in enumerate(sequences):
            got = [b.is_symbol_halted_or_cooling(f"S{i}", now_ns=now_ns)[1] for b in run.buffers]
            seen.append(codes)
            assert got == [_expected(codes, t) for t in (_REVERSE, _ORDINARY)[: 1 + live]], codes

    _drive(tmp_path, monkeypatch, live, step)
    assert len(seen) == 8 + 8**2 + 8**3 + 8**4


def test_paper_every_sequence_of_up_to_four_marks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same sequences on PAPER: each code on its own tape, and all of them on each tape."""
    sequences = [s for n in range(1, 5) for s in itertools.product(_CODES, repeat=n)]
    seen = []

    def expected(codes: tuple[str, ...], tape: str | None) -> str | None:
        state = None
        for code in codes:
            holds, ends = _BY_TAPE.get(tape or _OWN_TAPE[code], (set(), set()))
            state = _HALTED if code in holds else _PAUSED if code in ends else state
        return state

    def step(run: SimpleNamespace) -> None:
        [buffer] = run.buffers
        assert isinstance(buffer, ex.PaperMTFSyncBuffer)
        for i, codes in enumerate(sequences):
            for n, code in enumerate(codes):
                run.mark(f"S{i}", code, feed=(DataFeed.SIP, DataFeed.BOATS)[(i + n) % 2])
            for tape in ("A", "B", "C", "O", "X"):
                for code in codes:
                    buffer.on_trading_status(_status(code, tape, symbol=f"S{i}{tape}"))
        for i, codes in enumerate(sequences):
            for tape in (None, "A", "B", "C", "O", "X"):
                name = f"S{i}{tape or ''}"
                got = buffer.is_symbol_halted_or_cooling(name, now_ns=_ns(0))[1]
                seen.append(codes)
                assert got == expected(codes, tape), (codes, tape)

    _drive(tmp_path, monkeypatch, False, step)
    assert len(seen) == 6 * (8 + 8**2 + 8**3 + 8**4)


@pytest.mark.parametrize(
    ("codes", "paper_code", "live_held"),
    [
        ("H", "H", True),
        ("P", "P", True),
        ("Q", "Q", True),
        ("2", "2", True),
        ("M", None, True),
        ("D", None, True),
        # Item 1637: on PAPER the pause runs after every resumption, also without a mark.
        ("T", "T", False),
        ("3", "3", False),
        ("DH", "H", True),
        ("D2", "2", True),
        ("HD", "H", True),
        ("HT", "T", True),
        ("23", "3", True),
        ("2T", "T", True),
        # The process started in a halt: its mark was never seen, so the end marks end nothing.
        ("", None, False),
    ],
)
@pytest.mark.parametrize("live", [False, True], ids=["PAPER", "LIVE"])
def test_marks_and_the_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    live: bool,
    codes: str,
    paper_code: str | None,
    live_held: bool,
) -> None:
    def step(run: SimpleNamespace) -> None:
        for code in codes:
            run.mark("NVDA", code)
        for _ in range(3):
            run.ctx.sip.deliver("NVDA", "100.00", _NOW)

    out = _drive(tmp_path, monkeypatch, live, step)
    held = live_held if live else paper_code is not None
    assert bool(out.orders) is not held
    skips = out.status["tick_admission_skips"]
    assert skips.get(_HALTED, 0) + skips.get(_PAUSED, 0) == 3 * held
    if live:
        assert "halt_skips_by_code" not in out.status
        assert "trading_status_refusals" not in out.status
    else:
        by_name = out.status["trading_status_refusals"]["by_name"]
        counts = {row["status_code"]: row["refused_entry_prices"] for row in by_name.values()}
        assert counts == ({paper_code: 3} if paper_code else {})


@pytest.mark.parametrize("codes", ["HT", "23"])
@pytest.mark.parametrize(("age", "held"), [(59, True), (60, False)])
def test_paper_pause_lasts_sixty_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, codes: str, age: float, held: bool
) -> None:
    def step(run: SimpleNamespace) -> None:
        for code in codes:
            run.mark("NVDA", code, age=age)
        run.ctx.sip.deliver("NVDA", "100.00", _NOW)

    out = _drive(tmp_path, monkeypatch, False, step)
    assert bool(out.orders) is not held
    assert out.status["tick_admission_skips"].get(_PAUSED, 0) == held


@pytest.mark.parametrize(("code", "held"), [("2", True), ("D", False)])
def test_paper_reverse_follows_the_same_marks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: str, held: bool
) -> None:
    asked: list[str] = []

    def admit(**kwargs: Any) -> tuple[bool, str]:
        asked.append(kwargs["trade"].symbol)
        return False, "SCRIPTED"

    monkeypatch.setattr(ex, "admit_pending_reverse_on_tick", admit)
    queue: dict[str, Any] = {}
    reconcile = ex.reconcile_closed_guards_for_reverse_and_reentry

    def queue_one(farm: Any, **kwargs: Any) -> Any:
        queue.setdefault("pending", kwargs["pending_reverses"])
        return reconcile(farm, **kwargs)

    monkeypatch.setattr(ex, "reconcile_closed_guards_for_reverse_and_reentry", queue_one)

    recorded: dict[str, Any] = {}

    def step(run: SimpleNamespace) -> None:
        # A name with nothing but its waiting reverse: no candidate counts the price for it.
        queue["pending"]["AMD"] = SimpleNamespace(to_dict=dict)
        run.mark("AMD", code)
        run.ctx.sip.deliver("AMD", "100.00", _NOW)
        recorded.update(run.buffers[0].status_refusals()["by_name"])
        queue["pending"].pop("AMD")

    out = _drive(tmp_path, monkeypatch, False, step)
    assert asked == ([] if held else ["AMD"])
    by_name = {s: (m["status_code"], m["refused_reverse_prices"]) for s, m in recorded.items()}
    assert by_name == ({"AMD": ("2", 1)} if held else {})
    refusals = out.status["trading_status_refusals"]
    assert (refusals["refused_reverse_prices"], refusals["refused_entry_prices"]) == (held, 0)


# ------------------------------------------------------------ item 1637: the rules of PAPER


@pytest.mark.parametrize("tape", ["A", "B", "C", "O"])
def test_every_documented_code_by_tape(tape: str) -> None:
    holds, ends = _BY_TAPE[tape]
    for code in [*_DOCUMENTED[tape], "?", "", "M", *"HQTP23"]:
        for before in (None, _HALTED, _PAUSED):
            buffer = ex.PaperMTFSyncBuffer()
            if before is not None:
                first = min(holds) if before == _HALTED else min(ends)
                buffer.on_trading_status(_status(first, tape, -30))
            assert _hold(buffer) == before
            buffer.on_trading_status(_status(code, tape))
            after = _HALTED if code in holds else _PAUSED if code in ends else before
            assert _hold(buffer) == after, (code, before)
            assert buffer.status_totals["no_known_tape"] == 0


def test_scanner_and_paper_read_one_table() -> None:
    assert ex.TRADING_STATUS_ACTIONS is scanner.TRADING_STATUS_ACTIONS
    names = {"2": "halt", "3": "resume", "H": "halt", "P": "pause", "Q": "quotation", "T": "resume"}
    for tape in ("A", "B", "C", "O", "X", ""):
        for code in (*"23HPQT", "D", "M", "?"):
            known = code in set().union(*_BY_TAPE.get(tape, ()))
            action = scanner._TradingState.action(_status(code, tape))
            assert action == (names[code] if known else "unknown")


def test_status_without_a_known_tape_is_counted_and_sets_nothing() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    stamp = _NOW - timedelta(seconds=1)
    for tape in (None, "", "X"):
        for code in "H2":
            event = SimpleNamespace(symbol="NVDA", status_code=code, timestamp=stamp, tape=tape)
            buffer.on_trading_status(event)
    assert _hold(buffer) is None
    # Nor does one end a mark.
    buffer.on_trading_status(_status("H", "C"))
    buffer.on_trading_status(_status("T", "", 1))
    assert _hold(buffer, 2) == _HALTED
    assert buffer.status_refusals()["no_known_tape"] == 7


@pytest.mark.parametrize("tape", ["A", "B"])
def test_imbalance_code_d_before_during_and_after_a_halt(tape: str) -> None:
    buffer = ex.PaperMTFSyncBuffer()
    seen = []
    for at, code in enumerate("D2D3D"):
        buffer.on_trading_status(_status(code, tape, at))
        seen.append(_hold(buffer, at))
    assert seen == [None, _HALTED, _HALTED, _PAUSED, _PAUSED]
    # 60 s from the resumption (second 3), not from the D after it.
    assert (_hold(buffer, 62.9), _hold(buffer, 63)) == (_PAUSED, None)


def test_quotation_leaves_a_mark_standing_and_sets_one_if_there_is_none() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("H", "C", 0, reason="T1"))
    buffer.on_trading_status(_status("Q", "C", 50, reason="T3"))
    standing = buffer.status_marks["NVDA"]["message"]
    # The mark is still that of the halt message, so the safety net counts from that one.
    assert (standing["status_code"], standing["reason_code"]) == ("H", "T1")
    assert standing["timestamp_utc"] == _NOW.isoformat()
    buffer.on_trading_status(_status("T", "C", 55))
    assert (_hold(buffer, 55), _hold(buffer, 114.9), _hold(buffer, 115)) == (_PAUSED, _PAUSED, None)
    alone = ex.PaperMTFSyncBuffer()
    alone.on_trading_status(_status("Q", "C"))
    assert _hold(alone) == _HALTED


def test_older_and_repeated_statuses() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("2", "A", 10), feed=DataFeed.SIP)
    buffer.on_trading_status(_status("3", "A", 9))  # older than the halt: ends nothing
    assert _hold(buffer, 11) == _HALTED
    # The same message over the other stream adds this stream to the mark and nothing else.
    before = dict(buffer.status_marks["NVDA"])
    buffer.on_trading_status(_status("2", "A", 10), feed=DataFeed.BOATS)
    assert buffer.status_marks["NVDA"] == before | {"streams": {_SIP, _BOATS}}
    buffer.on_trading_status(_status("3", "A", 20))
    buffer.on_trading_status(_status("3", "A", 20))
    buffer.on_trading_status(_status("2", "A", 10))
    assert (_hold(buffer, 79.9), _hold(buffer, 80)) == (_PAUSED, None)
    # Also after the pause has passed and was asked for.
    buffer.on_trading_status(_status("2", "A", 10))
    assert _hold(buffer, 80) is None


@pytest.mark.parametrize(
    ("at", "exchange", "conditions", "feed", "ends"),
    [
        (61, _EXCHANGE, "@", DataFeed.SIP, True),
        (59, _EXCHANGE, "@", DataFeed.SIP, False),
        (60, _EXCHANGE, "@", DataFeed.SIP, False),
        (61, _FINRA, "@", DataFeed.SIP, False),
        (61, "", "@", DataFeed.SIP, False),
        (61, _EXCHANGE, "@", DataFeed.BOATS, False),
        *((61, _EXCHANGE, f"@{c}", DataFeed.SIP, False) for c in "GLPUZMQ9"),
        # An odd lot, an extended-hours trade, a sweep and an auction are trades.
        *((61, _EXCHANGE, f"@{c}", DataFeed.SIP, True) for c in "ITF5O"),
        (61, _EXCHANGE, "", DataFeed.SIP, True),
        (-30, _EXCHANGE, "@", DataFeed.SIP, False),
    ],
)
def test_which_trade_ends_a_mark(
    at: float, exchange: str, conditions: str, feed: DataFeed, ends: bool
) -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("H", "C"))
    buffer.end_mark_by_trade(_trade(at, exchange=exchange, conditions=conditions), feed)
    assert buffer.status_totals["marks_ended_by_trade"] == ends
    assert _hold(buffer, at) == (_PAUSED if ends else _HALTED)
    if ends:
        # The pause starts at that trade, and a second trade neither counts nor moves it.
        buffer.end_mark_by_trade(_trade(at + 30), feed)
        assert (_hold(buffer, at + 59.9), _hold(buffer, at + 60)) == (_PAUSED, None)
        assert buffer.status_totals["marks_ended_by_trade"] == 1


def test_first_trade_after_a_real_halt_before_its_resumption() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("H", "C"))
    buffer.end_mark_by_trade(_trade(300.5), DataFeed.SIP)
    # The resumption is stamped before the trade but comes after it: the pause of the trade stays.
    buffer.on_trading_status(_status("T", "C", 300))
    assert (_hold(buffer, 360.4), _hold(buffer, 360.5)) == (_PAUSED, None)
    # The next halt holds at once, also inside the pause.
    buffer.on_trading_status(_status("H", "C", 310))
    assert _hold(buffer, 311) == _HALTED


def test_quotation_over_the_other_stream_adds_that_stream() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("H", "C"), feed=DataFeed.SIP)
    before = dict(buffer.status_marks["NVDA"])
    buffer.on_trading_status(_status("Q", "C", 5), feed=DataFeed.BOATS)
    assert buffer.status_marks["NVDA"] == before | {"streams": {_SIP, _BOATS}}
    buffer.on_stream_interrupted(_SIP)
    assert _hold(buffer, 6) == _HALTED


def test_new_mark_starts_with_its_own_stream_only() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("H", "C"), feed=DataFeed.BOATS)
    buffer.on_trading_status(_status("T", "C", 1), feed=DataFeed.SIP)
    buffer.on_trading_status(_status("H", "C", 2), feed=DataFeed.SIP)
    # Blue Ocean reported the halt before, not this one.
    buffer.on_stream_interrupted(_SIP)
    assert _hold(buffer, 3) == _TAG


@pytest.mark.parametrize("code", list("HPQT"))
def test_message_older_than_the_proving_trade_changes_nothing(code: str) -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("H", "C"), feed=DataFeed.SIP)
    buffer.end_mark_by_trade(_trade(310), DataFeed.SIP)
    for feed in (DataFeed.SIP, DataFeed.BOATS):
        buffer.on_trading_status(_status(code, "C", 300), feed=feed)
        assert (_hold(buffer, 369.9), _hold(buffer, 370)) == (_PAUSED, None)
    buffer.end_mark_by_trade(_trade(400), DataFeed.SIP)
    assert buffer.status_totals["marks_ended_by_trade"] == 1
    # A halt stamped with the very time of a proving trade is not older than it.
    same = ex.PaperMTFSyncBuffer()
    same.on_trading_status(_status("H", "C"), feed=DataFeed.SIP)
    same.end_mark_by_trade(_trade(310), DataFeed.SIP)
    same.on_trading_status(_status("H", "C", 310), feed=DataFeed.SIP)
    assert _hold(same, 311) == _HALTED
    # The row of a price refused in that pause is still about the halt message.
    buffer.count_refusal("NVDA", "refused_entry_prices")
    row = buffer.status_refusals()["by_name"]["NVDA"]
    assert (row["status_code"], row["timestamp_utc"]) == ("H", _NOW.isoformat())


def test_a_later_halt_message_starts_the_minute_of_the_net_again() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("P", "C"))
    buffer.on_trading_status(_status("H", "C", 50))
    buffer.end_mark_by_trade(_trade(70), DataFeed.SIP)
    assert _hold(buffer, 70) == _HALTED


def test_unfollowed_name_loses_its_mark_until_its_next_status() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    # The pause of an earlier resumption must not run on: a mark that is given up starts none.
    buffer.on_trading_status(_status("T", "C", -5))
    buffer.on_trading_status(_status("H", "C"), feed=DataFeed.SIP)
    buffer.count_refusal("NVDA", "refused_entry_prices")
    buffer.keep_followed({_SIP: {"NVDA", "SPY"}, _BOATS: set()})
    assert _hold(buffer) == _HALTED
    assert buffer.status_refusals()["by_name"].keys() == {"NVDA"}
    buffer.keep_followed({_SIP: {"SPY"}, _BOATS: set()})
    assert _hold(buffer) == _TAG
    # The names in the status file are those followed; the totals stay.
    assert buffer.status_refusals()["by_name"] == {}
    assert buffer.status_refusals()["refused_entry_prices"] == 1
    buffer.keep_followed({_SIP: {"NVDA", "SPY"}, _BOATS: set()})
    assert _hold(buffer) == _TAG
    buffer.on_trading_status(_status("D", "A", 1))
    assert _hold(buffer, 2) == _TAG
    buffer.on_trading_status(_status("H", "C", 3), feed=DataFeed.SIP)
    assert _hold(buffer, 3) == _HALTED
    # A pause is no mark: it runs on while the name is not followed.
    buffer.on_trading_status(_status("T", "C", 4))
    buffer.keep_followed({_SIP: {"SPY"}, _BOATS: set()})
    assert (_hold(buffer, 5), _hold(buffer, 64)) == (_PAUSED, None)


def test_mark_ends_when_no_stream_that_reported_it_follows_the_name() -> None:
    both, tape, boats = (
        {_SIP: {"NVDA"} if sip else set(), _BOATS: {"NVDA"} if other else set()}
        for sip, other in ((True, True), (True, False), (False, True))
    )
    for reported, steps in (
        ((DataFeed.SIP,), ((both, True), (tape, True), (boats, False))),
        ((DataFeed.BOATS,), ((both, True), (boats, True), (tape, False))),
        ((DataFeed.SIP, DataFeed.BOATS), ((tape, True), (both, True), (boats, False))),
    ):
        buffer = ex.PaperMTFSyncBuffer()
        for feed in reported:
            buffer.on_trading_status(_status("H", "C"), feed=feed)
        buffer.count_refusal("NVDA", "refused_entry_prices")
        for followed, holds in steps:
            buffer.keep_followed(followed)
            assert _hold(buffer) == (_HALTED if holds else _TAG), (reported, followed)
            # The row stays while any stream follows the name.
            assert buffer.status_refusals()["by_name"].keys() == {"NVDA"}


def test_only_the_marks_of_the_interrupted_stream_end() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("T", "C", -5), feed=DataFeed.SIP)
    buffer.on_trading_status(_status("H", "C"), feed=DataFeed.SIP)
    buffer.on_trading_status(_status("H", "C", symbol="AMD"), feed=DataFeed.BOATS)
    buffer.on_trading_status(_status("T", "C", symbol="MU"), feed=DataFeed.SIP)
    buffer.on_stream_interrupted("trade_updates:ALPACA_PA1")
    assert _hold(buffer) == _HALTED
    buffer.on_stream_interrupted("market:sip")
    assert _hold(buffer) == _TAG
    assert buffer.is_symbol_halted_or_cooling("AMD", now_ns=_ns(1)) == (True, _HALTED)
    assert buffer.is_symbol_halted_or_cooling("MU", now_ns=_ns(1)) == (True, _PAUSED)


def test_one_status_and_one_mark_check_take_the_lock_once() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    lock, taken = buffer._lock, []

    @contextlib.contextmanager
    def counting() -> Any:
        taken.append(1)
        with lock:
            yield

    class Lock:
        def __enter__(self) -> None:
            self.held = counting()
            self.held.__enter__()

        def __exit__(self, *exc: Any) -> None:
            self.held.__exit__(*exc)

    actions: list[Callable[[], Any]] = [
        lambda: buffer.on_trading_status(_status("H", "C"), feed=DataFeed.SIP),
        lambda: buffer.on_trading_status(_status("D", "A"), feed=DataFeed.SIP),
        lambda: _hold(buffer),
        lambda: buffer.end_mark_by_trade(_trade(61), DataFeed.SIP),
    ]
    vars(buffer)["_lock"] = Lock()
    for action in actions:
        taken.clear()
        action()
        assert len(taken) == 1


# --------------------------------------------------------- item 1637: through the supervisor


def test_trade_ends_a_false_mark_and_the_entry_goes_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    real = ex.PaperMTFSyncBuffer.end_mark_by_trade

    def spy(self: Any, trade: Any, feed: DataFeed) -> None:
        asked.append(trade.symbol)
        real(self, trade, feed)

    monkeypatch.setattr(ex.PaperMTFSyncBuffer, "end_mark_by_trade", spy)

    def step(run: SimpleNamespace) -> None:
        [buffer] = run.buffers
        run.trade(_trade(-300))
        assert asked == []  # A name without a mark: nothing is called.
        run.mark("NVDA", "H", age=200)
        run.trade(_trade(-61, exchange=_FINRA))
        assert _hold(buffer) == _HALTED
        run.trade(_trade(-61))
        assert asked == ["NVDA", "NVDA"] and _hold(buffer, -2) == _PAUSED
        run.trade(_trade())

    out = _drive(tmp_path, monkeypatch, False, step)
    assert len(out.orders) == 1
    assert _entry_tags(out) == [[]]  # The mark was watched to its end.
    assert out.status["trading_status_refusals"]["marks_ended_by_trade"] == 1


def test_trade_on_live_ends_no_mark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def step(run: SimpleNamespace) -> None:
        run.mark("NVDA", "H", age=200)
        run.trade(_trade(-61))
        run.trade(_trade())

    out = _drive(tmp_path, monkeypatch, True, step)
    assert out.orders == []
    assert out.status["tick_admission_skips"][_HALTED] == 1


@pytest.mark.parametrize("live", [False, True], ids=["PAPER", "LIVE"])
def test_halted_dropped_resumed_unseen_and_followed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    def halt(run: SimpleNamespace) -> None:
        run.mark("NVDA", "H")
        run.trade(_trade())
        run.scan()

    def follow(run: SimpleNamespace) -> None:
        assert "NVDA" not in run.followed[0]
        assert {_hold(b) for b in run.buffers} == ({_HALTED} if live else {_TAG})
        run.scan("NVDA")

    def trade(run: SimpleNamespace) -> None:
        run.trade(_trade())

    out = _drive(tmp_path, monkeypatch, live, halt, ticks=9, script={5: follow, 8: trade})
    assert len(out.orders) == (not live)
    assert out.status["tick_admission_skips"][_HALTED] == 1 + live
    if not live:
        assert _entry_tags(out) == [[_TAG]]


@pytest.mark.parametrize("how", ["raise", "return"])
@pytest.mark.parametrize("live", [False, True], ids=["PAPER", "LIVE"])
def test_stream_interrupted_in_the_middle_of_a_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool, how: str
) -> None:
    seen: list[str] = []
    real = ex.PaperMTFSyncBuffer.on_stream_interrupted

    def spy(self: Any, label: str) -> None:
        real(self, label)
        seen.append(label)

    monkeypatch.setattr(ex.PaperMTFSyncBuffer, "on_stream_interrupted", spy)

    def interrupt(run: SimpleNamespace, feed: DataFeed, way: str) -> None:
        """Interrupt one stream and wait until the supervisor's thread has dealt with it."""
        run.interrupt[feed] = way
        deadline = ex.time.monotonic() + 20
        while run.interrupt or (not live and f"market:{feed.value}" not in seen):
            assert ex.time.monotonic() < deadline
            ex.time.sleep(0.001)

    def halt(run: SimpleNamespace) -> None:
        run.mark("NVDA", "2")
        interrupt(run, DataFeed.BOATS, "raise")
        assert _hold(run.buffers[0]) == _HALTED  # The mark came over the other stream.
        interrupt(run, DataFeed.SIP, how)

    def trade(run: SimpleNamespace) -> None:
        run.trade(_trade())

    out = _drive(tmp_path, monkeypatch, live, halt, ticks=5, script={4: trade})
    assert len(out.orders) == (not live)
    if not live:
        assert _entry_tags(out) == [[_TAG]]


@pytest.mark.parametrize(
    ("error", "ends"), [("ConnectionClosedError", True), ("RuntimeError", False)]
)
def test_send_on_a_closed_socket_is_an_interruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str, ends: bool
) -> None:
    fail: list[str] = []
    real = ex.sync_market_data_streams

    def sync(*args: Any, sync_errors: list[dict[str, Any]], **kwargs: Any) -> Any:
        for name in fail:
            sync_errors.append(
                {
                    "feed": "sip",
                    "operation": "x",
                    "symbol_count": 1,
                    "error_type": name,
                    "error": "",
                }
            )
        return real(*args, sync_errors=sync_errors, **kwargs)

    monkeypatch.setattr(ex, "sync_market_data_streams", sync)

    def halt(run: SimpleNamespace) -> None:
        run.mark("NVDA", "H")
        fail.append(error)

    def look(run: SimpleNamespace) -> None:
        assert _hold(run.buffers[0]) == (_TAG if ends else _HALTED)

    _drive(tmp_path, monkeypatch, False, halt, ticks=5, script={4: look})


@pytest.mark.parametrize("refusing", [DataFeed.BOATS, DataFeed.SIP])
@pytest.mark.parametrize("sequence", ["refused, H", "H, refused", "refused for good"])
@pytest.mark.parametrize("error", ["closed", "runtime"])
def test_halt_holds_while_the_other_stream_refuses_the_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, refusing: DataFeed, sequence: str, error: str
) -> None:
    """One stream follows NVDA and reports its halt, the other refuses the subscription."""
    reporting = DataFeed.SIP if refusing is DataFeed.BOATS else DataFeed.BOATS
    log: list[str] = []
    refuse = [True]
    real = tiers._P3Stream.subscribe_trades

    def subscribe_trades(stream: Any, callback: Any, *symbols: str) -> None:
        if stream.feed is refusing and "NVDA" in symbols:
            log.append("refused" if refuse[0] else "accepted")
            if refuse[0] and error == "closed":
                raise ex._alpaca_websockets.ConnectionClosedError(None, None)
            if refuse[0]:
                raise RuntimeError("send failed")
        real(stream, callback, *symbols)

    monkeypatch.setattr(tiers._P3Stream, "subscribe_trades", subscribe_trades)

    def halt(mark: Any) -> None:
        mark("NVDA", "H", feed=reporting)
        log.append("H")

    def at_once(feed: DataFeed, symbols: tuple[str, ...], mark: Any) -> None:
        if sequence == "H, refused" and feed is reporting and "NVDA" in symbols:
            halt(mark)

    def later(run: SimpleNamespace) -> None:
        if sequence != "H, refused":
            assert log == ["refused"]
            halt(run.mark)

    def accept(run: SimpleNamespace) -> None:
        assert "NVDA" not in run.followed[0]  # Not every stream has taken the name.
        assert _hold(run.buffers[0]) == _HALTED
        refuse[0] = sequence == "refused for good"

    def trade(run: SimpleNamespace) -> None:
        assert _hold(run.buffers[0]) == _HALTED
        run.trade(_trade())

    out = _drive(
        tmp_path,
        monkeypatch,
        False,
        later,
        ticks=8,
        script={4: accept, 7: trade},
        on_subscribe=at_once,
    )
    assert log.index("H") < max(i for i, step in enumerate(log) if step == "refused")
    assert log.count("accepted") == (sequence != "refused for good")
    assert out.orders == []
    refusals = out.status["trading_status_refusals"]
    assert (
        refusals["by_name"]["NVDA"]["refused_entry_prices"] == refusals["refused_entry_prices"] == 1
    )


@pytest.mark.parametrize("later", [0, 0.001, -0.001], ids=["same stamp", "later", "earlier"])
@pytest.mark.parametrize("cut", [DataFeed.SIP, DataFeed.BOATS])
@pytest.mark.parametrize("first", [DataFeed.SIP, DataFeed.BOATS])
def test_halt_reported_by_both_streams_outlives_one_of_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first: DataFeed, cut: DataFeed, later: float
) -> None:
    second = DataFeed.BOATS if first is DataFeed.SIP else DataFeed.SIP
    other = DataFeed.BOATS if cut is DataFeed.SIP else DataFeed.SIP
    seen: list[str] = []
    real = ex.PaperMTFSyncBuffer.on_stream_interrupted

    def spy(self: Any, label: str) -> None:
        real(self, label)
        seen.append(label)

    monkeypatch.setattr(ex.PaperMTFSyncBuffer, "on_stream_interrupted", spy)

    def interrupt(run: SimpleNamespace, feed: DataFeed) -> None:
        run.interrupt[feed] = "raise"
        deadline = ex.time.monotonic() + 20
        while f"market:{feed.value}" not in seen:
            assert ex.time.monotonic() < deadline
            ex.time.sleep(0.001)

    def halt(run: SimpleNamespace) -> None:
        run.mark("NVDA", "H", feed=first, age=1)
        run.mark("NVDA", "H", feed=second, age=1 - later)
        interrupt(run, cut)

    def look(run: SimpleNamespace) -> None:
        assert _hold(run.buffers[0]) == _HALTED
        run.trade(_trade())
        interrupt(run, other)
        assert _hold(run.buffers[0]) == _TAG
        run.trade(_trade())

    out = _drive(tmp_path, monkeypatch, False, halt, ticks=6, script={5: look})
    assert out.status["tick_admission_skips"][_HALTED] == 1
    assert len(out.orders) == 1
    assert _entry_tags(out) == [[_TAG]]


def test_mark_stays_until_the_last_stream_has_let_the_name_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse = [True]

    def unsubscribe_trades(stream: Any, *symbols: str) -> None:
        if refuse[0] and stream.feed is DataFeed.BOATS and "NVDA" in symbols:
            raise RuntimeError("send failed")

    monkeypatch.setattr(tiers._P3Stream, "unsubscribe_trades", unsubscribe_trades)

    def halt(run: SimpleNamespace) -> None:
        for feed in (DataFeed.SIP, DataFeed.BOATS):
            run.mark("NVDA", "H", feed=feed)
        run.scan()

    def look(run: SimpleNamespace) -> None:
        assert run.buffers[0].status_marks["NVDA"]["streams"] == {_BOATS}
        assert _hold(run.buffers[0]) == _HALTED
        refuse[0] = False

    def gone(run: SimpleNamespace) -> None:
        assert _hold(run.buffers[0]) == _TAG

    _drive(tmp_path, monkeypatch, False, halt, ticks=8, script={5: look, 8: gone})


def test_late_message_after_the_proving_trade_in_the_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def step(run: SimpleNamespace) -> None:
        run.mark("NVDA", "H", age=400)
        run.trade(_trade(-90))  # 310 s after the halt
        run.mark("NVDA", "Q", age=100)  # stamped 300 s after it
        run.trade(_trade())

    out = _drive(tmp_path, monkeypatch, False, step)
    assert len(out.orders) == 1
    assert _entry_tags(out) == [[]]
    assert out.status["trading_status_refusals"]["marks_ended_by_trade"] == 1


def test_change_of_feed_is_no_interruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    feed = [DataFeed.SIP]
    monkeypatch.setattr(ex, "resolve_session_market_feed", lambda *_: feed[0])

    def step(run: SimpleNamespace) -> None:
        run.mark("NVDA", "H", age=200)
        feed[0] = DataFeed.BOATS
        boats = run.ctx.drive.streams[DataFeed.BOATS]
        asyncio.run(boats.callback(_trade()))

    def look(run: SimpleNamespace) -> None:
        assert _hold(run.buffers[0]) == _HALTED

    out = _drive(tmp_path, monkeypatch, False, step, ticks=6, script={5: look})
    assert out.orders == []
    assert out.status["active_feed"] == "boats"
    assert out.status["trading_status_refusals"]["marks_ended_by_trade"] == 0


def test_refusals_are_recorded_with_code_tape_reason_and_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def step(run: SimpleNamespace) -> None:
        run.mark("NVDA", "2", tape="A", reason="1", age=3)
        run.trade(_trade())
        run.trade(_trade())
        run.mark("NVDA", "H", tape="C", reason="01", age=2)
        run.mark("NVDA", "H", tape="", age=1)
        run.trade(_trade())

    out = _drive(tmp_path, monkeypatch, False, step)
    refusals = out.status["trading_status_refusals"]
    row = refusals.pop("by_name")
    assert refusals == {
        "refused_entry_prices": 3,
        "refused_reverse_prices": 0,
        "no_known_tape": 1,
        "marks_ended_by_trade": 0,
    }
    assert row.keys() == {"NVDA"}
    kept = ("refused_entry_prices", "refused_reverse_prices", "status_code", "tape", "reason_code")
    assert [row["NVDA"][k] for k in kept] == [3, 0, "H", "C", "01"]
    assert row["NVDA"]["timestamp_utc"] == (_NOW - timedelta(seconds=2)).isoformat()
    # The same place as before still has the same count.
    assert out.status["tick_admission_skips"][_HALTED] == 3


def test_refusal_keeps_the_message_that_refused() -> None:
    buffer = ex.PaperMTFSyncBuffer()
    buffer.on_trading_status(_status("H", "C", reason="MWC1"))
    buffer.count_refusal("NVDA", "refused_entry_prices")
    buffer.count_refusal("NVDA", "refused_reverse_prices")
    refused = {
        "refused_entry_prices": 1,
        "refused_reverse_prices": 1,
        "status_code": "H",
        "tape": "C",
        "reason_code": "MWC1",
        "timestamp_utc": _NOW.isoformat(),
    }
    assert buffer.status_refusals()["by_name"] == {"NVDA": refused}
    # The resumption has refused nothing yet. When its pause does, the row is about that message.
    buffer.on_trading_status(_status("T", "C", 300, reason="MWCQ"))
    assert buffer.status_refusals()["by_name"] == {"NVDA": refused}
    buffer.count_refusal("NVDA", "refused_entry_prices")
    row = buffer.status_refusals()["by_name"]["NVDA"]
    assert (row["refused_entry_prices"], row["status_code"], row["reason_code"]) == (2, "T", "MWCQ")


@pytest.mark.parametrize("tape", ["A", "C"])
def test_reason_code_stays_text(tape: str) -> None:
    for reason in ("1", "01", "MWC0"):
        buffer = ex.PaperMTFSyncBuffer()
        buffer.on_trading_status(_status(min(_BY_TAPE[tape][0]), tape, reason=reason))
        assert buffer.status_marks["NVDA"]["message"]["reason_code"] == reason
        assert _hold(buffer) == _HALTED  # Recorded only: no reason holds longer or shorter.


@pytest.mark.parametrize(
    ("code", "ended", "counts", "tags"),
    [
        ("D", False, (0, 0), ()),  # a false halt before: the reverse is asked for
        ("2", False, (1, 0), None),  # a real one: refused, counted as a reverse and not an entry
        ("2", True, (0, 0), (_TAG,)),
    ],
)
def test_waiting_reverse_of_a_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    ended: bool,
    counts: tuple[int, int],
    tags: tuple[str, ...] | None,
) -> None:
    asked: list[tuple[str, ...]] = []

    def admit(**kwargs: Any) -> tuple[bool, str]:
        asked.append(tuple(kwargs["status_tags"]))
        return False, "SCRIPTED"

    monkeypatch.setattr(ex, "admit_pending_reverse_on_tick", admit)
    queue: dict[str, Any] = {}
    reconcile = ex.reconcile_closed_guards_for_reverse_and_reentry

    def queue_one(farm: Any, **kwargs: Any) -> Any:
        queue.setdefault("pending", kwargs["pending_reverses"])
        return reconcile(farm, **kwargs)

    monkeypatch.setattr(ex, "reconcile_closed_guards_for_reverse_and_reentry", queue_one)

    def step(run: SimpleNamespace) -> None:
        queue["pending"]["NVDA"] = SimpleNamespace(to_dict=dict)
        run.mark("NVDA", code)
        if ended:
            run.buffers[0].on_stream_interrupted("market:sip")
        run.trade(_trade())
        queue["pending"].pop("NVDA")

    out = _drive(tmp_path, monkeypatch, False, step)
    assert asked == ([] if tags is None else [tags])
    refusals = out.status["trading_status_refusals"]
    assert (refusals["refused_reverse_prices"], refusals["refused_entry_prices"]) == counts


@pytest.mark.parametrize("tags", [(), (_TAG,)], ids=["no tag", "tag"])
def test_reverse_keeps_the_tag_in_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tags: tuple[str, ...]
) -> None:
    real = ex.admit_pending_reverse_on_tick
    monkeypatch.setattr(
        ex, "admit_pending_reverse_on_tick", lambda **kw: real(**kw, status_tags=tags)
    )
    # The assertions of that test hold with the tag too: it stands beside "scan age".
    scans.test_reverse_scan(tmp_path, monkeypatch, False, 3600, True)
    stored = []
    for path in tmp_path.rglob("*.duckdb"):
        with ex.open_bounded_duckdb(path, read_only=True) as db:
            if ("paper_entry_decisions",) in db.execute("SHOW TABLES").fetchall():
                stored += db.execute(
                    "SELECT json_extract(reconcile_reverse_state, '$.reverse_scan_decision.tags') "
                    "FROM paper_entry_decisions WHERE side='SHORT'"
                ).fetchall()
    assert [json.loads(row[0]) for row in stored] == [["scan age", *tags]]


@pytest.mark.parametrize("ended", [False, True], ids=["no tag", "tag"])
def test_ibkr_entry_keeps_the_tag_in_its_ledger(tmp_path: Path, ended: bool) -> None:
    now = tiers._PRE_CUTOVER_OVERNIGHT_BOATS_UTC
    doc, _, _ = tiers._scan_with_one_mover("OVERNIGHT", "SHORT", now_utc=now)
    sims = {
        acct: FaultInjectingAlpacaSim(start=now, session="OVERNIGHT")
        for acct in pf.ALPACA_LANE_PROFILES
    }
    for sim in sims.values():
        sim.set_price("NVDA", "100.00")
    buffers: list[ex.PaperMTFSyncBuffer] = []
    real = ex.PaperMTFSyncBuffer

    def build() -> ex.PaperMTFSyncBuffer:
        buffers.append(real())
        return buffers[0]

    def arm(ctx: Any) -> None:
        ctx.farm.ibkr.attach_native_submitter(
            account_id=_du_test_account("1234567"),
            transport=_StubIbkrTransport(),
            synthetic_supervisor_armed=True,
            overnight_permission_verified=True,
        )
        ctx.farm.ibkr.write_status(gateway_ready=True, equity=100000.0, now_utc=now)

    def trade(ctx: Any) -> None:
        if ended:
            buffers[0].on_trading_status(_status("H", "C"), feed=DataFeed.SIP)
            buffers[0].on_stream_interrupted("market:sip")
        event = SimpleNamespace(symbol="NVDA", price=100.0, timestamp=now)
        asyncio.run(ctx.drive.streams[DataFeed.BOATS].callback(event))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ex, "PaperMTFSyncBuffer", build)
        run = tiers._run_p3_supervisor(
            tmp_path,
            sims,
            session="OVERNIGHT",
            ticks=5,
            script={1: arm, 4: trade},
            scan_doc=doc,
            now_utc=now,
        )
    with ex.open_bounded_duckdb(run.farm.ibkr.submitter.duckdb_path, read_only=True) as db:
        [(stored,)] = db.execute(
            "SELECT reverse_scan_decision FROM ibkr_paper_orders WHERE NOT is_exit"
        ).fetchall()
    assert (json.loads(stored) if stored else None) == ({"tags": [_TAG]} if ended else None)


def test_live_does_not_read_the_tape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every documented code on every tape does on LIVE what it did before, right or wrong."""
    checked = []

    def step(run: SimpleNamespace) -> None:
        for tape in ("A", "B", "C", "O", ""):
            for before, code in itertools.product(("", "H", "2"), sorted(set("2356789ACDEFHQTPM"))):
                name = f"{tape or 'X'}{before}{code}"
                for each in before + code:
                    run.mark(name, each, tape=tape, reason="MWC1")
                got = [b.is_symbol_halted_or_cooling(name, now_ns=_ns(0))[1] for b in run.buffers]
                assert got == [_expected((*before, code), t) for t in (_REVERSE, _ORDINARY)]
                checked.append(name)

    _drive(tmp_path, monkeypatch, True, step)
    assert len(checked) == 5 * 3 * 17


@pytest.mark.parametrize("live", [False, True], ids=["PAPER", "LIVE"])
def test_protection_and_exits_run_the_same_with_and_without_a_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, live: bool
) -> None:
    calls = []
    for codes in ("", "H", "2"):

        def step(run: SimpleNamespace, codes: str = codes) -> None:
            for code in codes:
                run.mark("NVDA", code)
            for price in ("101.00", "103.00", "99.00", "90.00"):
                run.ctx.sip.deliver("NVDA", price, _NOW)

        with monkeypatch.context() as patch:
            out = _drive(tmp_path / f"run{codes}", patch, live, step, ticks=6, held_shares=10)
        calls.append([[(name, outcome) for name, _, outcome in sim] for sim in out.calls])
        assert out.status["tick_admission_skips"].get(_HALTED, 0) == 0
    assert any(
        name in ("submit_order", "replace_order_by_id") for sim in calls[0] for name, _ in sim
    )
    assert calls[1] == calls[0] and calls[2] == calls[0]


# ----------------------------------------------- item 1637: the counts, the log line, the tag


@pytest.mark.parametrize("kind", ["entry", "reverse"])
def test_500_prices_are_counted_and_logged_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, kind: str
) -> None:
    caplog.set_level(logging.INFO)
    queue: dict[str, Any] = {}
    reconcile = ex.reconcile_closed_guards_for_reverse_and_reentry

    def queue_one(farm: Any, **kwargs: Any) -> Any:
        queue.setdefault("pending", kwargs["pending_reverses"])
        return reconcile(farm, **kwargs)

    monkeypatch.setattr(ex, "reconcile_closed_guards_for_reverse_and_reentry", queue_one)
    written: list[tuple[int, bool, bool]] = []
    locks: list[Any] = []
    supervisor: list[int] = []

    class Handler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.getMessage().startswith("First of "):
                free = [lock.acquire(blocking=False) for lock in locks]
                for lock, taken in zip(locks, free, strict=True):
                    if taken:
                        lock.release()
                written.append((threading.get_ident(), *free))

    handler = Handler()

    def prices(run: SimpleNamespace) -> None:
        if kind == "reverse":
            queue["pending"]["NVDA"] = SimpleNamespace(to_dict=dict)
        for _ in range(500):
            run.trade(_trade())
        assert _refusal_lines(caplog) == before  # Nothing is written on the way of a price.
        if kind == "reverse":
            queue["pending"].pop("NVDA")

    before: list[str] = []

    def first(run: SimpleNamespace) -> None:
        on_trade = run.ctx.sip.callback
        process = dict(zip(on_trade.__code__.co_freevars, on_trade.__closure__, strict=True))
        inner = process["process"].cell_contents
        cells = dict(zip(inner.__code__.co_freevars, inner.__closure__, strict=True))
        locks.extend([cells["lock"].cell_contents, run.buffers[0]._lock])
        supervisor.append(threading.get_ident())
        logging.getLogger().addHandler(handler)
        run.mark("NVDA", "H", age=30, reason="T1")
        prices(run)

    def pause(run: SimpleNamespace) -> None:
        before[:] = [f"refused_{kind}_prices: NVDA by the halt, {_message('H', 30, 'T1')}"]
        assert _refusal_lines(caplog) == before
        run.mark("NVDA", "T", age=20)
        prices(run)

    def again(run: SimpleNamespace) -> None:
        assert _refusal_lines(caplog) == before
        run.mark("NVDA", "P", age=10, reason="LUDP")
        prices(run)

    try:
        out = _drive(tmp_path, monkeypatch, False, first, ticks=8, script={4: pause, 6: again})
    finally:
        logging.getLogger().removeHandler(handler)
    second = f"refused_{kind}_prices: NVDA by the halt, {_message('P', 10, 'LUDP')}"
    assert _refusal_lines(caplog) == [*before, second]
    # Written by the supervisor's loop, with neither its lock nor the buffer's held.
    assert written == [(supervisor[0], True, True)] * 2
    refusals = out.status["trading_status_refusals"]
    other = "reverse" if kind == "entry" else "entry"
    for counts in (refusals, refusals["by_name"]["NVDA"]):
        assert counts[f"refused_{kind}_prices"] == 1500
        assert counts[f"refused_{other}_prices"] == 0
    assert out.orders == []


def _message(code: str, age: float, reason: str) -> str:
    stamp = (_NOW - timedelta(seconds=age)).isoformat()
    return f"code={code} tape={_OWN_TAPE[code]} reason={reason} message={stamp}"


def test_which_refusal_is_the_first_of_a_mark(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    buffer = ex.PaperMTFSyncBuffer()
    entry, reverse = "refused_entry_prices", "refused_reverse_prices"

    def refuse(*kinds: str) -> list[str]:
        caplog.clear()
        for kind in kinds * 3:
            buffer.count_refusal("NVDA", kind)
        buffer.log_first_refusals()
        return [line.split(",")[0] for line in _refusal_lines(caplog)]

    def status(code: str, at: float, feed: DataFeed = DataFeed.SIP) -> None:
        buffer.on_trading_status(_status(code, "C", at), feed=feed)

    status("P", 0)
    # One line for entries and one for reverses.
    assert refuse(entry) == [f"{entry}: NVDA by the halt"]
    assert refuse(entry, reverse) == [f"{reverse}: NVDA by the halt"]
    # A later message, a copy, and the pause after the halt belong to the same mark.
    for code, at, feed in (
        ("H", 10, DataFeed.SIP),
        ("H", 10.001, DataFeed.BOATS),
        ("Q", 20, DataFeed.SIP),
        ("T", 30, DataFeed.SIP),
        ("T", 30.001, DataFeed.BOATS),
    ):
        status(code, at, feed)
        assert refuse(entry, reverse) == []
    # A halt inside the pause is a new mark. Here the pause is the first to refuse.
    status("H", 40)
    status("T", 50)
    assert refuse(entry) == [f"{entry}: NVDA by the 60 s after the halt"]
    # So is a resumption without a mark when the last pause is over.
    status("T", 109)
    assert refuse(entry) == []
    status("T", 169)
    assert refuse(entry) == [f"{entry}: NVDA by the 60 s after the halt"]
    # The pause after a trade that ended the mark is still about the halt message.
    status("H", 240)
    buffer.end_mark_by_trade(_trade(301), DataFeed.SIP)
    assert refuse(entry) == [f"{entry}: NVDA by the 60 s after the halt"]
    assert _refusal_lines(caplog)[0].endswith((_NOW + timedelta(seconds=240)).isoformat())
    # And a halt after a mark that was given up.
    status("H", 400)
    assert refuse(entry) == [f"{entry}: NVDA by the halt"]
    buffer.on_stream_interrupted(_SIP)
    assert refuse() == []
    status("H", 400)
    assert refuse(entry) == [f"{entry}: NVDA by the halt"]


def test_refusal_in_the_last_tick_is_logged_and_the_stop_waits_for_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The line comes after the streams are stopped and the last status is on disk."""
    caplog.set_level(logging.INFO)
    status = tmp_path / "manifests" / "paper_farm_execution_status.json"
    drives: list[Any] = []
    stops: list[Any] = []
    writes: list[tuple[int, str, int]] = []  # The tick, the status on disk, the streams stopped.
    waits: list[str] = []
    writing: list[int] = []  # The thread that writes the lines, while it does.
    write = ex.PaperMTFSyncBuffer.log_first_refusals
    sleep, wait = time.sleep, threading.Condition.wait

    def watched_sleep(secs: float) -> None:
        if threading.get_ident() in writing:
            waits.append("sleep")
        sleep(secs)

    def watched_wait(self: Any, timeout: float | None = None) -> bool:
        if threading.get_ident() in writing:
            waits.append("wait")
        return wait(self, timeout)

    def watched_write(self: Any) -> None:
        on_disk = json.loads(status.read_text("utf-8"))["status"] if status.is_file() else ""
        writes.append((drives[0].loop_ticks if drives else 0, on_disk, len(stops)))
        writing.append(threading.get_ident())
        try:
            write(self)
        finally:
            writing.clear()

    def last(run: SimpleNamespace) -> None:
        run.mark("NVDA", "2", reason="1")
        run.trade(_trade())
        assert _refusal_lines(caplog) == []

    monkeypatch.setattr(time, "sleep", watched_sleep)
    monkeypatch.setattr(threading.Condition, "wait", watched_wait)
    monkeypatch.setattr(ex.PaperMTFSyncBuffer, "log_first_refusals", watched_write)
    stop = tiers._P3Stream.stop
    monkeypatch.setattr(tiers._P3Stream, "stop", lambda self: (stops.append(self), stop(self))[1])
    script = {2: lambda run: drives.append(run.ctx.drive), 4: last}
    _drive(tmp_path, monkeypatch, False, lambda run: None, ticks=3, script=script)
    line = f"refused_entry_prices: NVDA by the halt, {_message('2', 0, '1')}"
    assert _refusal_lines(caplog) == [line]
    log = (tmp_path / "manifests" / "paper_farm_execution.log").read_text("utf-8")
    assert log.count(line) == 1
    # The run makes no tick more for the line, and the write itself waits for nothing.
    assert drives[0].loop_ticks == 4
    assert writes[-1] == (4, "STOPPED", 2)
    assert [w for w in writes[:-1] if w[1] == "STOPPED" or w[2]] == []
    assert waits == []


@pytest.mark.parametrize("before", ["nothing", "a code that does nothing", "a mark given up"])
def test_accepted_entry_writes_no_line_and_is_tagged_only_after_a_mark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, before: str
) -> None:
    caplog.set_level(logging.INFO)

    def step(run: SimpleNamespace) -> None:
        if before == "a code that does nothing":
            run.mark("NVDA", "D")
        if before == "a mark given up":
            run.mark("NVDA", "H")
            run.buffers[0].on_stream_interrupted(_SIP)
        run.trade(_trade())

    out = _drive(tmp_path, monkeypatch, False, step)
    assert len(out.orders) == 1
    tags = ["halt mark ended without resumption"] if before == "a mark given up" else []
    assert _entry_tags(out) == [tags]
    assert _refusal_lines(caplog) == []


def test_live_writes_no_refusal_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    def step(run: SimpleNamespace) -> None:
        run.mark("NVDA", "H")
        run.trade(_trade())

    out = _drive(tmp_path, monkeypatch, True, step)
    assert out.status["tick_admission_skips"][_HALTED] == 1
    assert _refusal_lines(caplog) == []
