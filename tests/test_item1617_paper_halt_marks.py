"""Item 1617: which trading-status marks hold a PAPER entry or reverse. Synthetic marks only.

H, P, Q and 2 hold; T and 3 end a hold and start the 60 s pause; M and D do nothing. That is
the list of the LIVE reverses. An ordinary LIVE entry keeps both tables, as before.
"""

from __future__ import annotations

import asyncio
import itertools
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alpaca.data.enums import DataFeed
from tests import test_live_tiers as tiers
from tests.alpaca_sim import FaultInjectingAlpacaSim

from tier0_sota.live import execution as ex
from tier0_sota.live import paper_farm as pf

pytestmark = pytest.mark.usefixtures("no_live_broker_access")

_NOW = datetime(2026, 12, 16, 15, 30, tzinfo=UTC)
_CODES = ("H", "P", "Q", "2", "T", "3", "M", "D")
_HALTED, _PAUSED = "TRADING_STATUS_HALTED", "TRADING_STATUS_RESUME_COOLDOWN"
_REVERSE = ({"H", "P", "Q", "2"}, {"T", "3"})
_ORDINARY = ({"H", "P", "Q", "M", "D"}, {"T"})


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
) -> SimpleNamespace:
    """``run_execution`` with one long mover; ``step`` gets the status callback of each tape."""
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
    buffers: list[ex.LiveMTFSyncBuffer] = []
    marks: dict[DataFeed, Any] = {}

    class Buffer(ex.LiveMTFSyncBuffer):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            buffers.append(self)

    def subscribe(stream: Any, callback: Any, *_symbols: str) -> None:
        marks[stream.feed] = callback

    real = tiers._P3Drive.__init__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        real(self, *args, **kwargs)
        for feed, stream in self.streams.items():
            stream.feed = feed

    monkeypatch.setattr(ex, "LiveMTFSyncBuffer", Buffer)
    monkeypatch.setattr(tiers._P3Drive, "__init__", init)
    monkeypatch.setattr(tiers._P3Stream, "subscribe_trading_statuses", subscribe, raising=False)

    def mark(symbol: str, code: str, *, feed: DataFeed = DataFeed.SIP, age: float = 0) -> None:
        stamp = _NOW - timedelta(seconds=age)
        event = SimpleNamespace(symbol=symbol, status_code=code, timestamp=stamp)
        asyncio.run(marks[feed](event))

    run = tiers._run_p3_supervisor(
        root,
        sims["LIVE"] if live else sims,
        session="RTH",
        ticks=ticks,
        script={2: lambda ctx: step(SimpleNamespace(mark=mark, buffers=buffers, ctx=ctx))},
        scan_doc=doc,
        now_utc=_NOW,
    )
    orders = [c for sim in sims.values() for c in sim.calls("submit_order")]
    return SimpleNamespace(status=run.status, orders=orders, farm=run.farm)


@pytest.mark.parametrize("live", [False, True], ids=["PAPER", "LIVE"])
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


@pytest.mark.parametrize(
    ("codes", "paper_code", "live_held"),
    [
        ("H", "H", True),
        ("P", "P", True),
        ("Q", "Q", True),
        ("2", "2", True),
        ("M", None, True),
        ("D", None, True),
        ("T", None, False),
        ("3", None, False),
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
    else:
        assert out.status["halt_skips_by_code"] == ({paper_code: 3} if paper_code else {})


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

    def step(run: SimpleNamespace) -> None:
        # A name with nothing but its waiting reverse: no candidate counts the price for it.
        queue["pending"]["AMD"] = SimpleNamespace(to_dict=dict)
        run.mark("AMD", code)
        run.ctx.sip.deliver("AMD", "100.00", _NOW)
        queue["pending"].pop("AMD")

    out = _drive(tmp_path, monkeypatch, False, step)
    assert asked == ([] if held else ["AMD"])
    assert out.status["halt_skips_by_code"] == ({"2": 1} if held else {})
