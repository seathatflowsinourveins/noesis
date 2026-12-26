"""Nightly list of US security types from OpenFIGI, for display only. The server never runs this.

tier0-openfigi-types.service runs `prepare`, then curl on the file it wrote, then `take-over`.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from tier0_sota.live.compounding_feedback import atomic_write_text
from tier0_sota.live.terminal_feed_store import resolve_terminal_manifest_dir
from tier0_sota.openbb_backend import display_store as store

URL = "https://api.openfigi.com/v3/mapping"
UNIVERSE = ".nms_equity_universe_cache.json"  # the scanner's own daily list, read only
MIN_UNIVERSE = 1000  # the scanner never writes a shorter list
BATCH = 10  # OpenFIGI's limit without a key. The unit's --rate keeps the other one, 25 a minute.
PARTS = "security_types.parts"
# `next` resets these, so every block repeats them. A Retry-After beats the delay, which else
# waits out OpenFIGI's one-minute window.
PER_REQUEST = """fail
silent
show-error
retry = 1
retry-delay = 60
max-time = 30
max-redirs = 0
noproxy = "*"
proto = "=https"
"""
NO_ANSWER = {"warning": "No identifier found."}
SHARE_CLASS = "BRK.B"  # never on the scanner's list, asked only to test how it is written
_FUNDS = """GLD SLV USO UNG IBIT FBTC GBTC ETHA FXE DBC UUP PPLT UVXY SVXY VIXY UCO SCO BOIL KOLD
AGQ ZSL VXX FNGU NRGU BULZ AMJB SPY QQQ DIA MDY IWM TQQQ SQQQ SOXL SOXS TSLL TSLS NVDL VOO ARKK
PDI UTF"""
_STOCKS = f"ARCC MAIN TSM BABA NVO ASML SHOP MSTR AAPL NVDA BE CBRS IONQ {SHARE_CLASS}"
KNOWN = dict.fromkeys(_FUNDS.split(), "fund") | dict.fromkeys(_STOCKS.split(), "stock")


def prepare(manifests: Path, now: datetime) -> str:
    """Write curl's request file, ten symbols a block, into a fresh private folder."""
    store.validate_root([manifests])
    universe = json.loads(store.read_bytes(manifests / UNIVERSE))
    today = now.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    if universe["ny_date"] != today or len(universe["symbols"]) < MIN_UNIVERSE:
        raise ValueError(f"the scanner's list is not a full list of {today}")
    symbols = sorted({*universe["symbols"], SHARE_CLASS})
    with store.private_directory(create=True):
        parts = store.DISPLAY_ROOT / PARTS
        if parts.exists():
            shutil.rmtree(parts)
        parts.mkdir(mode=0o700)
        blocks = []
        for index, batch in enumerate(batched(symbols, BATCH, strict=False)):
            jobs = [
                {"idType": "TICKER", "idValue": symbol.replace(".", "/"), "exchCode": "US"}
                for symbol in batch
            ]
            body, output = json.dumps(json.dumps(jobs)), json.dumps(f"{parts}/{index:04d}.json")
            blocks.append(f'url = "{URL}"\njson = {body}\noutput = {output}\n{PER_REQUEST}')
        (parts / "request.conf").write_text("next\n".join(blocks))
        asked = {"started_utc": now.isoformat(), "scanner_date": today, "symbols": symbols}
        (parts / "asked.json").write_text(json.dumps(asked))
    return f"{len(symbols)} symbols to ask in {len(blocks)} requests"


def _read(symbol: str, reply: Any) -> dict[str, Any]:
    if reply == NO_ANSWER:
        return {"figi": [], "type": store.UNKNOWN}
    if not isinstance(reply, dict) or not reply.get("data"):
        raise ValueError("a symbol was not answered")
    if {found["ticker"] for found in reply["data"]} != {symbol.replace(".", "/")}:
        return {"figi": [], "type": store.UNKNOWN}  # an answer for another name
    kinds = {found["securityType"] for found in reply["data"]}
    kind = kinds.pop() if len(kinds) == 1 else None
    return {"figi": [found["figi"] for found in reply["data"]], "type": kind or store.UNKNOWN}


def _check(answers: dict[str, dict[str, Any]], old: dict[str, dict[str, Any]]) -> None:
    wrong = [
        f"{symbol} is {answers[symbol]['type']}"
        for symbol in sorted(KNOWN.keys() & answers.keys())
        if store.READS_AS.get(answers[symbol]["type"]) != KNOWN[symbol]
        and (answers[symbol]["figi"] or symbol != SHARE_CLASS)
    ]
    if wrong:
        raise ValueError(f"known symbols read wrong: {', '.join(wrong)}")
    both = answers.keys() & old.keys()
    # A name that gets its first type is no change. A name that loses its type is one.
    changed = sum(old[s]["type"] not in (answers[s]["type"], store.UNKNOWN) for s in both)
    if changed * 100 > len(both):
        raise ValueError(f"{changed} of {len(both)} types changed, more than 1 percent")


def take_over(now: datetime) -> str:
    """Replace the old list in one step, only when every answer is there and every check holds."""
    with store.private_directory(create=False):
        parts = store.DISPLAY_ROOT / PARTS
        asked = json.loads((parts / "asked.json").read_bytes())
        answers: dict[str, dict[str, Any]] = {}
        for index, batch in enumerate(batched(asked.pop("symbols"), BATCH, strict=False)):
            replies = json.loads((parts / f"{index:04d}.json").read_bytes())
            if not isinstance(replies, list) or len(replies) != len(batch):
                raise ValueError(f"answer {index:04d} does not match its request")
            answers |= zip(batch, map(_read, batch, replies), strict=True)
        try:
            old = store.read_listing(now)[0]["answers"]
        except (OSError, *store.INVALID):
            old = {}  # a missing, broken or expired list counts as none
        _check(answers, old)
        left = sorted(KNOWN.keys() - answers.keys())
        doc = asked | {
            "source": URL,
            "ended_utc": now.isoformat(),
            "known_not_listed": left,
            "answers": answers,
            "answers_sha256": store.answers_sha256(answers),
        }
        atomic_write_text(store.DISPLAY_ROOT / store.LISTING, json.dumps(doc), fsync=True)
        shutil.rmtree(parts)
    names = " ".join(left) or "none"
    return f"{len(answers)} types in use, {len(old)} before, known but not listed: {names}"


def main(step: str) -> int:
    now = datetime.now(UTC)
    steps = {
        "prepare": lambda: prepare(resolve_terminal_manifest_dir(), now),
        "take-over": lambda: take_over(now),
    }
    try:
        print(steps[step]())
    except Exception as exc:  # any reason ends the unit as failed, in one line
        reason = " ".join(str(exc).split())
        print(f"type list refused at {step}: {type(exc).__name__}: {reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
