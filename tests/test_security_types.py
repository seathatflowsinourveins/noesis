"""Item 1634: the nightly type list. Invented lists, and answers in OpenFIGI's own form."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from tests.movers_support import type_list

from tier0_sota.openbb_backend import display_store as store
from tier0_sota.openbb_backend import security_types as nightly

ROOT = Path(__file__).resolve().parents[1]
UNIT = ROOT / "docker/systemd/tier0-openfigi-types.service"
NOW = datetime(2026, 12, 23, 5, 20, tzinfo=UTC)  # 00:20 New York
PLAIN = [f"N{i:04d}" for i in range(1000)]
# As OpenFIGI answered on 2026-12-23. RVII is a fund that it calls a common stock.
STOCKS = {
    **dict.fromkeys(("BAK", "BBD", "CIB", "TSM", "BABA", "NVO"), "ADR"),
    **dict.fromkeys(("BXSL", "MSDL", "MSIF", "OZ", "SGU", "RVII"), "Common Stock"),
    "ASML": "NY Reg Shrs",
}


def raw_type(symbol: str) -> str:
    funds = {"PDI": "Closed-End Fund", "UTF": "Closed-End Fund"}
    default = "ETP" if nightly.KNOWN.get(symbol) == "fund" else "Common Stock"
    return (funds | STOCKS).get(symbol, default)


NOTHING = {"warning": "No identifier found."}


def found(symbol: str, *kinds: str | None) -> dict[str, Any]:
    entries = [
        {
            "figi": f"BBG{i}{symbol}",
            "ticker": symbol.replace(".", "/"),
            "exchCode": "US",
            "securityType": kind,
        }
        for i, kind in enumerate(kinds)
    ]
    return {"data": entries}


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    display = tmp_path / "noesis-openbb"
    display.mkdir(mode=0o700)
    manifests = tmp_path / "invented"
    manifests.mkdir()
    monkeypatch.setattr(store, "DISPLAY_ROOT", display)
    monkeypatch.setenv("TIER0_MANIFEST_DIR", str(manifests))
    monkeypatch.delenv("TIER0_TERMINAL_PLANE", raising=False)
    return manifests


def universe(manifests: Path, *left_out: str, date: str = "2026-12-23", plain: Any = PLAIN) -> None:
    symbols = {*plain, *nightly.KNOWN, *STOCKS} - {nightly.SHARE_CLASS, *left_out}
    doc = {"ny_date": date, "symbols": dict.fromkeys(symbols, "NYSE")}
    (manifests / nightly.UNIVERSE).write_text(json.dumps(doc))


def parts() -> Path:
    return store.DISPLAY_ROOT / nightly.PARTS


def answer(changes: dict[str, Any] | None = None) -> None:
    """Stand in for curl: one answer file for every request that was prepared."""
    symbols = json.loads((parts() / "asked.json").read_text())["symbols"]
    for index in range(0, len(symbols), 10):
        batch = symbols[index : index + 10]
        replies = [(changes or {}).get(s) or found(s, raw_type(s)) for s in batch]
        (parts() / f"{index // 10:04d}.json").write_text(json.dumps(replies))


def night(manifests: Path, changes: dict[str, Any] | None = None, *left_out: str) -> str:
    universe(manifests, *left_out)
    nightly.prepare(manifests, NOW)
    answer(changes)
    return nightly.take_over(NOW + timedelta(minutes=50))


def listed() -> dict[str, Any]:
    return json.loads((store.DISPLAY_ROOT / store.LISTING).read_text())


def test_prepare_asks_every_symbol_ten_a_request(folders: Path) -> None:
    universe(folders)
    message = nightly.prepare(folders, NOW)
    blocks = (parts() / "request.conf").read_text().split("next\n")
    asked = json.loads((parts() / "asked.json").read_text())
    jobs = []
    for index, block in enumerate(blocks):
        lines = dict(line.split(" = ", 1) for line in block.splitlines() if " = " in line)
        jobs.append(json.loads(json.loads(lines["json"])))
        assert json.loads(lines["output"]) == str(parts() / f"{index:04d}.json")
        assert lines["url"] == '"https://api.openfigi.com/v3/mapping"'
        assert lines["proto"] == '"=https"' and lines["noproxy"] == '"*"'
        assert (lines["retry"], lines["max-redirs"]) == ("1", "0")
        assert "fail" in block.splitlines()
    assert {len(batch) for batch in jobs[:-1]} == {10} and 0 < len(jobs[-1]) <= 10
    assert message == f"{len(asked['symbols'])} symbols to ask in {len(blocks)} requests"
    sent = [job for batch in jobs for job in batch]
    assert [job["idValue"].replace("/", ".") for job in sent] == asked["symbols"]
    assert {(*job, job["idType"], job["exchCode"]) for job in sent} == {
        ("idType", "idValue", "exchCode", "TICKER", "US")
    }
    assert "BRK/B" in {job["idValue"] for job in sent}  # the scanner's list has no such name
    assert parts().stat().st_mode & 0o777 == 0o700


def test_full_night(folders: Path) -> None:
    changes = {
        "N0001": NOTHING,
        "N0002": found("N0002", "Common Stock", "Common Stock"),
        "N0003": found("N0003", "Common Stock", "ADR"),
        "N0004": found("N0004", "MLP"),
        "N0005": found("N0005", None),
        "BRK.B": NOTHING,
    }
    message = night(folders, changes)
    count = len({*PLAIN, *nightly.KNOWN, *STOCKS})
    assert message == f"{count} types in use, 0 before, known but not listed: none"
    doc = listed()
    assert doc["source"] == nightly.URL and doc["scanner_date"] == "2026-12-23"
    assert doc["started_utc"] == NOW.isoformat()
    assert doc["ended_utc"] == (NOW + timedelta(minutes=50)).isoformat()
    assert doc["answers"]["N0002"] == {"figi": ["BBG0N0002", "BBG1N0002"], "type": "Common Stock"}
    assert doc["answers"]["N0001"] == {"figi": [], "type": "type unknown"}
    types, label = store.listings(NOW + timedelta(hours=1))
    digest = doc["answers_sha256"][:12]
    assert label == f"OpenFIGI 2026-12-23 sha256:{digest}, 4 of {len(types)} unknown"
    assert [types[f"N000{i}"] for i in range(6)] == [
        "stock",
        "type unknown",
        "stock",
        "type unknown",
        "MLP",
        "type unknown",
    ]
    assert types["BRK.B"] == "type unknown" and types["GLD"] == types["PDI"] == "fund"
    assert {types[symbol] for symbol in STOCKS} == {"stock"}
    assert not parts().exists() and not list(store.DISPLAY_ROOT.glob("*.tmp"))


def test_known_symbol_that_left_the_scanner_list_is_named(folders: Path) -> None:
    message = night(folders, None, "FNGU", "CBRS")
    assert message.endswith("known but not listed: CBRS FNGU")
    assert listed()["known_not_listed"] == ["CBRS", "FNGU"]
    assert "FNGU" not in store.listings(NOW + timedelta(hours=1))[0]


def refuse(case: str, manifests: Path) -> str:
    """Bring about one reason for a refusal. Return the step that must refuse."""
    symbols = sorted({*PLAIN, *nightly.KNOWN, *STOCKS})
    if case == "missing_universe":
        return "prepare"
    universe(
        manifests,
        date="2026-12-22" if case == "list_of_yesterday" else "2026-12-23",
        plain=PLAIN[:900] if case == "short_list" else PLAIN,
    )
    if case in {"list_of_yesterday", "short_list"}:
        return "prepare"
    nightly.prepare(manifests, NOW)
    first = parts() / "0000.json"
    if case == "wrong_known":
        answer({"GLD": found("GLD", "Common Stock")})
    elif case == "known_without_an_answer":
        answer({"GLD": NOTHING})
    elif case == "nothing_but_warnings":
        answer(dict.fromkeys(symbols, NOTHING))
    elif case == "two_percent_unanswered":
        answer(dict.fromkeys(PLAIN[: len(symbols) // 50], NOTHING))
    elif case == "wrong_share_class":
        answer({"BRK.B": found("BRK.B", "ETP")})
    elif case == "two_types_for_a_known":
        answer({"AAPL": found("AAPL", "Common Stock", "ETP")})
    elif case == "two_percent_changed":
        changed = PLAIN[: len(symbols) // 50 + 1]
        answer({symbol: found(symbol, "ADR") for symbol in changed})
    elif case == "refused_symbol":
        answer({"N0001": {"error": "Invalid idValue format"}})
    elif case == "no_data":
        answer({"N0001": {"data": []}})
    else:
        answer()
    if case == "missing_answer":
        first.unlink()
    elif case in {"empty_answer", "broken_answer", "not_a_list", "one_too_few"}:
        first.write_text(
            {
                "empty_answer": "",
                "broken_answer": '[{"data": [',
                "not_a_list": '{"error": "invented"}',
                "one_too_few": json.dumps(json.loads(first.read_text())[:-1]),
            }[case]
        )
    return "take-over"


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return NOW.astimezone(tz)

    monkeypatch.setattr(nightly, "datetime", Clock)


REFUSALS = {
    "missing_universe": "FileNotFoundError",
    "list_of_yesterday": "not a full list of 2026-12-23",
    "short_list": "not a full list of 2026-12-23",
    "missing_answer": "0000.json",
    "empty_answer": "JSONDecodeError",
    "broken_answer": "JSONDecodeError",
    "not_a_list": "answer 0000 does not match its request",
    "one_too_few": "answer 0000 does not match its request",
    "refused_symbol": "a symbol was not answered",
    "no_data": "a symbol was not answered",
    "wrong_known": "known symbols read wrong: GLD is Common Stock",
    "known_without_an_answer": "known symbols read wrong: GLD is type unknown",
    "nothing_but_warnings": "AAPL is type unknown",
    "two_percent_unanswered": "types changed, more than 1 percent",
    "wrong_share_class": "known symbols read wrong: BRK.B is ETP",
    "two_types_for_a_known": "known symbols read wrong: AAPL is type unknown",
    "two_percent_changed": "types changed, more than 1 percent",
}


@pytest.mark.parametrize("case", REFUSALS)
def test_refusal_keeps_the_old_list_and_exits_1(
    folders: Path, clock: None, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    types = {symbol: raw_type(symbol) for symbol in (*PLAIN, *nightly.KNOWN, *STOCKS)}
    old = type_list(store.DISPLAY_ROOT, types, NOW - timedelta(days=1))
    before = old.read_bytes()
    step = refuse(case, folders)
    capsys.readouterr()
    assert nightly.main(step) == 1
    said = capsys.readouterr()
    assert said.out == "" and said.err.count("\n") == 1
    assert said.err.startswith(f"type list refused at {step}: ") and REFUSALS[case] in said.err
    assert old.read_bytes() == before


def test_first_night_of_nothing_but_warnings_writes_no_list(folders: Path) -> None:
    universe(folders)
    nightly.prepare(folders, NOW)
    answer(dict.fromkeys(json.loads((parts() / "asked.json").read_text())["symbols"], NOTHING))
    with pytest.raises(ValueError, match="known symbols read wrong") as refusal:
        nightly.take_over(NOW)
    for symbol in nightly.KNOWN.keys() - {nightly.SHARE_CLASS}:  # every one is named
        assert f"{symbol} is type unknown" in str(refusal.value)
    assert not (store.DISPLAY_ROOT / store.LISTING).exists()


def test_a_first_type_is_no_change(folders: Path) -> None:
    unanswered = dict.fromkeys(PLAIN[:22], NOTHING)  # 2 percent
    night(folders, unanswered)
    assert listed()["answers"]["N0000"]["type"] == "type unknown"
    message = night(folders)
    count = len(listed()["answers"])
    assert message.startswith(f"{count} types in use, {count} before, ")
    assert listed()["answers"]["N0000"]["type"] == "Common Stock"
    before = listed()
    with pytest.raises(ValueError, match="22 of .* types changed"):
        night(folders, unanswered)
    assert listed() == before


def test_an_answer_for_another_ticker_costs_one_name(folders: Path) -> None:
    night(folders, {"N0001": found("N0002", "Common Stock"), "N0002": found("N0001", "ETP")})
    answers = listed()["answers"]
    assert answers["N0001"] == answers["N0002"] == {"figi": [], "type": "type unknown"}
    assert answers["N0003"]["type"] == "Common Stock"
    assert answers["BRK.B"]["type"] == "Common Stock"  # asked and answered as BRK/B
    mixed = found("N0004", "Common Stock")["data"] + found("N0005", "Common Stock")["data"]
    night(folders, {"N0004": {"data": mixed}})
    assert listed()["answers"]["N0004"]["type"] == "type unknown"


def test_one_percent_of_the_types_may_change(folders: Path) -> None:
    symbols = [*PLAIN, *(set(nightly.KNOWN) | set(STOCKS))]
    type_list(store.DISPLAY_ROOT, {s: raw_type(s) for s in symbols}, NOW - timedelta(days=1))
    allowed = len(symbols) // 100
    night(folders, {symbol: found(symbol, "ADR") for symbol in PLAIN[:allowed]})
    assert listed()["answers"]["N0000"]["type"] == "ADR"
    before = listed()
    one_more = {s: found(s, "REIT") for s in PLAIN[: allowed + 1]}
    with pytest.raises(ValueError, match="more than 1 percent"):
        night(folders, one_more)
    assert listed() == before


@pytest.mark.parametrize("state", ["none", "broken", "expired"])
def test_without_a_usable_old_list_nothing_is_compared(folders: Path, state: str) -> None:
    if state != "none":
        age = timedelta(days=9 if state == "expired" else 1)
        path = type_list(store.DISPLAY_ROOT, dict.fromkeys(PLAIN, "MLP"), NOW - age)
        if state == "broken":
            path.write_text(path.read_text()[:-5])
    night(folders)
    assert listed()["answers"]["N0000"]["type"] == "Common Stock"


def test_a_stopped_run_leaves_the_old_list_and_the_next_one_cleans_up(folders: Path) -> None:
    night(folders)
    before = listed()
    nightly.prepare(folders, NOW)
    answer()
    (parts() / "0050.json").unlink()  # curl was stopped here
    with pytest.raises(FileNotFoundError):
        nightly.take_over(NOW)
    assert listed() == before
    (parts() / "left-over").touch()
    nightly.prepare(folders, NOW)
    assert sorted(path.name for path in parts().iterdir()) == ["asked.json", "request.conf"]


def test_the_list_is_only_written_to_a_private_folder(folders: Path) -> None:
    universe(folders)
    store.DISPLAY_ROOT.chmod(0o755)
    with pytest.raises(PermissionError, match="private"):
        nightly.prepare(folders, NOW)
    assert list(store.DISPLAY_ROOT.iterdir()) == []


@pytest.mark.parametrize(
    "case,reason",
    [
        ("eight_days", None),
        ("nine_days", "older than 8 days"),
        ("from_the_future", "older than 8 days"),
        ("wrong_sha256", "SHA-256 does not match"),
        ("changed_type", "SHA-256 does not match"),
        ("missing", "no type list"),
        ("broken", "JSONDecodeError"),
        ("not_an_object", "TypeError"),
        ("no_date", "KeyError"),
        ("linked", "OSError"),
    ],
)
def test_reader(folders: Path, tmp_path: Path, case: str, reason: str | None) -> None:
    ages = {"eight_days": 8, "nine_days": 9, "from_the_future": -1}
    ended = NOW - timedelta(days=ages.get(case, 1))
    changes = {"answers_sha256": "0" * 64} if case == "wrong_sha256" else {}
    path = type_list(store.DISPLAY_ROOT, {"AAPL": "Common Stock"}, ended, **changes)
    if case == "changed_type":
        path.write_text(path.read_text().replace("Common Stock", "ETP"))
    elif case == "missing":
        path.unlink()
    elif case == "broken":
        path.write_text("{")
    elif case == "not_an_object":
        path.write_text("[]")
    elif case == "no_date":
        doc = json.loads(path.read_text())
        del doc["ended_utc"]
        path.write_text(json.dumps(doc))
    elif case == "linked":
        path.symlink_to(path.rename(tmp_path / "elsewhere"))
    types, label = store.listings(NOW)
    if reason is None:
        assert types == {"AAPL": "stock"} and label.startswith("OpenFIGI 2026-12-15 sha256:")
    else:
        assert types == {} and label.startswith("type unknown (") and reason in label


def test_unit_and_timer() -> None:
    unit = UNIT.read_text()
    steps = [line for line in unit.splitlines() if line.startswith("ExecStart=")]
    assert len(steps) == 3
    assert steps[0].endswith("-m tier0_sota.openbb_backend.security_types prepare")
    assert steps[2].endswith("-m tier0_sota.openbb_backend.security_types take-over")
    shown = store.DISPLAY_ROOT.relative_to(Path.home()) / nightly.PARTS / "request.conf"
    assert steps[1] == f"ExecStart=/usr/bin/curl -q --fail-early --rate 24/m -K %h/{shown}"
    assert "Type=oneshot" in unit and "TimeoutStartSec=90min" in unit
    assert "# Install path: ~/.config/systemd/user/tier0-openfigi-types.service" in unit
    assert "Restart=" not in unit and "ExecStart=-" not in unit
    timer = UNIT.with_suffix(".timer").read_text()
    assert "OnCalendar=Mon..Fri *-*-* 00:20:00 America/New_York" in timer
    assert "Persistent=false" in timer and "Unit=tier0-openfigi-types.service" in timer
    analyze = shutil.which("systemd-analyze")
    if analyze:
        files = [str(UNIT), str(UNIT.with_suffix(".timer"))]
        done = subprocess.run([analyze, "verify", "--man=no", *files], capture_output=True)
        assert done.returncode == 0, done.stderr


def test_server_never_loads_the_nightly_run() -> None:
    code = (
        "import sys, tier0_sota.openbb_backend.main;"
        "sys.exit('tier0_sota.openbb_backend.security_types' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0


def test_command_ends_with_1_and_one_line(folders: Path, tmp_path: Path) -> None:
    command = [sys.executable, "-W", "ignore", "-m", nightly.__name__, "prepare"]
    env = os.environ | {"HOME": str(tmp_path / "home"), "PYTHONPATH": str(ROOT / "src")}
    done = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True)
    assert done.returncode == 1 and done.stdout == ""
    assert done.stderr.startswith("type list refused at prepare: FileNotFoundError")
    assert done.stderr.count("\n") == 1


class Figi(BaseHTTPRequestHandler):
    """A local stand-in. `plan` holds the status of each request in turn, then 200. 0 is late."""

    plan: list[int] = []
    seen: list[tuple[str, dict[str, str], list[dict[str, str]]]] = []
    times: list[float] = []

    def do_POST(self) -> None:
        jobs = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.seen.append((self.path, dict(self.headers), jobs))
        self.times.append(time.monotonic())
        status = self.plan.pop(0) if self.plan else 200
        if status == 0:
            time.sleep(1.5)
            return
        symbols = [job["idValue"].replace("/", ".") for job in jobs]
        body = json.dumps([found(symbol, raw_type(symbol)) for symbol in symbols]).encode()
        self.send_response(status)
        if status == 429:
            self.send_header("Retry-After", "1")
        if status == 302:
            self.send_header("Location", "/elsewhere")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        with suppress(OSError):
            self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def figi() -> Generator[str]:
    Figi.plan, Figi.seen, Figi.times = [], [], []
    server = HTTPServer(("127.0.0.1", 0), Figi)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v3/mapping"
    server.shutdown()
    server.server_close()


@pytest.mark.skipif(shutil.which("curl") is None, reason="needs curl")
@pytest.mark.parametrize(
    "plan,code,requests",
    [
        pytest.param([200, 429], 0, 3, id="one_429_is_repeated"),
        pytest.param([429, 429], 22, 2, id="second_429_ends_the_run"),
        pytest.param([403], 22, 1, id="refused"),
        pytest.param([0, 0], 28, 2, id="late"),
    ],
)
def test_real_curl_with_the_prepared_file(
    folders: Path,
    monkeypatch: pytest.MonkeyPatch,
    figi: str,
    plan: list[int],
    code: int,
    requests: int,
) -> None:
    monkeypatch.setattr(nightly, "URL", figi)
    monkeypatch.setattr(nightly, "MIN_UNIVERSE", 1)
    settings = nightly.PER_REQUEST.replace("=https", "=http")
    if code == 28:
        settings = settings.replace("= 60", "= 1").replace("max-time = 30", "max-time = 1")
    monkeypatch.setattr(nightly, "PER_REQUEST", settings)
    symbols = {"ny_date": "2026-12-23", "symbols": dict.fromkeys(PLAIN[:14], "NYSE")}
    (folders / nightly.UNIVERSE).write_text(json.dumps(symbols))
    nightly.prepare(folders, NOW)
    Figi.plan = plan
    line = next(x for x in UNIT.read_text().splitlines() if x.startswith("ExecStart=/usr/bin/curl"))
    command = shlex.split(line.removeprefix("ExecStart=").replace("24/m", "50/s"))
    command[0], command[-1] = "curl", str(parts() / "request.conf")
    # A proxy in the environment must not be used by any block.
    env = os.environ | {"http_proxy": "http://127.0.0.1:9", "ALL_PROXY": "http://127.0.0.1:9"}
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == code, done.stderr
    assert len(Figi.seen) == requests or code == 28  # the server takes one request at a time
    for path, headers, _ in Figi.seen:
        assert path == "/v3/mapping" and headers["Content-Type"] == "application/json"
        assert set(headers) == {"Host", "User-Agent", "Accept", "Content-Type", "Content-Length"}
        assert headers["User-Agent"].startswith("curl/")
    if code != 28 and 429 in plan:
        # The answer said one second. Without it the file's own delay of a minute would hold.
        assert 1 <= Figi.times[-1 if code else 2] - Figi.times[0 if code else 1] < 10
    if code:
        assert any(word in done.stderr for word in ("429", "403", "timed out"))
        with pytest.raises(FileNotFoundError):
            nightly.take_over(NOW)
        return
    assert [len(jobs) for _, _, jobs in Figi.seen] == [10, 5, 5]
    nightly.take_over(NOW)
    assert store.listings(NOW)[0] == dict.fromkeys(["BRK.B", *PLAIN[:14]], "stock")
