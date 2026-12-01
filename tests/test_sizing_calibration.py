"""Offline contract tests for ADR-0046 sizing evidence, including an independent lake replay."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from copy import deepcopy
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from scripts import build_sizing_calibration as gen

from tier0_sota import calibration as cal
from tier0_sota import engine
from tier0_sota.provenance import compute_canonical_sha256

FIXTURES = Path(__file__).parent / "fixtures/sizing_calibration"
ROOT = FIXTURES.parents[2]
type Record = dict[str, Any]


def ns(day: str, hm: str) -> int:
    return int(datetime.fromisoformat(f"{day}T{hm}").replace(tzinfo=cal.NY).timestamp()) * cal.NS


def fixture() -> tuple[Record, list[Record]]:
    sibling = next(FIXTURES.glob("sizing_calibration_*.samples.json"))
    doc = json.loads(sibling.with_suffix("").with_suffix(".json").read_bytes())
    return doc, json.loads(sibling.read_bytes())


def seal(folder: Path, doc: Record, samples: list[Record]) -> Path:
    doc["source_samples_sha256"] = cal.samples_digest(samples)
    doc["payload_sha256"] = cal.payload_digest(doc)
    return gen.write_artifact(folder, doc, samples)


def load(path: Path) -> tuple[str, dict[cal.RowKey, Record]]:
    return cal.load_accepted(path, path.stem.removeprefix("sizing_calibration_"))


def example(sym: str, day: str, hm: str, side: str = "LONG") -> Record:
    at = ns(day, hm)
    session, trade, end = cal.session_window(at)
    return gen.sample(
        (sym, side, session, str(trade)),
        at,
        100.0,
        99.0 if side == "LONG" else 101.0,
        at + gen.BAR_DURATION_NS,
        end,
        f"bars-1min/{day}",
    )


def class_row(samples: list[Record]) -> Record:
    return cal.make_row(cal.row_keys(samples[0])[1], samples)


def with_rows(folder: Path, samples: list[Record], rows: list[Record]) -> Path:
    doc, _ = fixture()
    dates = [s["trade_date"] for s in samples]
    doc.update(
        rows=rows, source_window={"first_trade_date": min(dates), "last_trade_date": max(dates)}
    )
    return seal(folder, doc, samples)


def only_row(path: Path) -> Record:
    status, rows = load(path)
    assert status == "ACCEPTED"
    assert len(rows) == 1
    return next(iter(rows.values()))


def test_accepted_fixture_is_accepted():
    doc, _ = fixture()
    path = FIXTURES / f"sizing_calibration_{doc['payload_sha256']}.json"
    row = only_row(path)
    assert (row["status"], row["n_cal"], row["n_sessions"]) == ("ACCEPTED", 39, 10)
    assert Decimal(row["distance_pct"]) == Decimal("0.0038")


@pytest.mark.parametrize("day,reason", [("2026-10-16", "post-wall"), ("2026-11-23", "post-wall")])
def test_postwall_row_rejected(tmp_path, day, reason):
    _, samples = fixture()
    samples.append(example("NVDA", day, "17:00"))
    row = only_row(with_rows(tmp_path, samples, [class_row(samples)]))
    assert (row["status"], row["reason"]) == ("REJECTED_ROW", reason)


def test_holdout_dated_sample_rejected(tmp_path):
    _, samples = fixture()
    samples.append(example("NVDA", "2026-10-02", "17:00"))
    assert only_row(with_rows(tmp_path, samples, [class_row(samples)]))["reason"] == "holdout"


def test_row_below_39_events_is_rejected(tmp_path):
    _, samples = fixture()
    for n, status in ((38, "REJECTED_ROW"), (39, "ACCEPTED")):
        row = only_row(with_rows(tmp_path, samples[:n], [class_row(samples[:n])]))
        assert (row["status"], row["n_cal"]) == (status, n)


def test_class_row_below_10_sessions_is_rejected(tmp_path):
    _, samples = fixture()
    samples = [s for s in samples if s["trade_date"] != "2026-10-01"]
    for day in sorted({s["trade_date"] for s in samples})[: 39 - len(samples)]:
        samples.append(example("QQQ", day, "17:00"))
    row = only_row(with_rows(tmp_path, samples, [class_row(samples)]))
    assert (row["n_cal"], row["n_sessions"], row["reason"]) == (39, 9, "insufficient sessions")


def test_confidence_level_other_than_095_refuses(tmp_path):
    doc, samples = fixture()
    doc["method"]["confidence_level"] = "0.90"
    assert load(seal(tmp_path, doc, samples)) == ("REJECTED", {})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_fit", 1),
        ("n_cal", 38),
        ("n_sessions", 9),
        ("first_trade_date", "2026-01-01"),
        ("last_trade_date", "2026-10-02"),
        ("sample_ids_sha256", "0" * 64),
        ("n_fit", False),
    ],
)
def test_samples_file_recomputes_every_proof_field(tmp_path, field, value):
    doc, samples = fixture()
    doc["rows"][0][field] = value
    assert load(seal(tmp_path, doc, samples)) == ("REJECTED", {})


@pytest.mark.parametrize(
    "field",
    [
        "distance_pct",
        "adverse_excursion_pct",
        "event_id",
        "session",
        "worst_bar_close_ns",
        "label_end_ns",
    ],
)
def test_samples_disagreeing_with_distance_refuses(tmp_path, field):
    doc, samples = fixture()
    if field == "distance_pct":
        doc["rows"][0][field] = "0.02"
    else:
        sample = samples[0]
        sample[field] = {
            "adverse_excursion_pct": "0.015",
            "event_id": "a" * 64,
            "session": "OVERNIGHT",
            "worst_bar_close_ns": sample["signal_bar_close_ns"],
            "label_end_ns": sample["label_end_ns"] - 1,
        }[field]
    assert load(seal(tmp_path, doc, samples)) == ("REJECTED", {})


def test_forged_payload_hash_refuses(tmp_path):
    doc, samples = fixture()
    doc["payload_sha256"] = "a" * 64
    assert load(gen.write_artifact(tmp_path, doc, samples)) == ("REJECTED", {})


def test_wrong_expected_digest_refuses(tmp_path):
    doc, samples = fixture()
    path = seal(tmp_path, doc, samples)
    assert cal.load_accepted(path, "b" * 64) == ("REJECTED", {})
    assert cal.load_accepted(
        path, doc["payload_sha256"], expected_generator_code_digest="b" * 64
    ) == ("REJECTED", {})


def test_duplicate_key_refuses(tmp_path):
    doc, samples = fixture()
    doc["rows"] *= 2
    path = seal(tmp_path, doc, samples)
    assert only_row(path)["reason"] == "duplicate key"
    assert cal.startup_check(tmp_path, doc["payload_sha256"])["rejected_rows_count"] == 2


def test_mixed_document_rejects_only_bad_row(tmp_path):
    doc, samples = fixture()
    subset = [s for s in samples if s["symbol"] == samples[0]["symbol"]]
    doc["rows"].append(cal.make_row(cal.row_keys(subset[0])[0], subset))
    status, rows = load(seal(tmp_path, doc, samples))
    assert status == "ACCEPTED"
    assert {k[0]: r["status"] for k, r in rows.items()} == {
        "class": "ACCEPTED",
        "symbol": "REJECTED_ROW",
    }


def test_loader_exception_is_refusal(tmp_path, monkeypatch):
    doc, samples = fixture()
    path = seal(tmp_path, doc, samples)

    def denied(*_):
        raise PermissionError("denied")

    monkeypatch.setattr(Path, "read_bytes", denied)
    assert load(path) == ("REJECTED", {})


def test_holdout_constant_matches_receipt():
    receipts = list((ROOT / "docs/evidence/sizing-calibration").glob("dry-run-*.json"))
    assert receipts
    generator_pins = set()
    for path in receipts:
        receipt = json.loads(path.read_bytes())
        generator_pins.add(receipt["generator_code_digest"])
        assert receipt["git_dirty"] is False
        assert len(bytes.fromhex(receipt["git_sha"])) == 20
        assert receipt["sessions"] == {
            "holdout_start": str(cal.HOLDOUT_FIRST_TRADE_DATE),
            "holdout_end": str(cal.HOLDOUT_LAST_TRADE_DATE),
        }
        assert receipt["replay_verified"] is True and receipt["mismatches"] == 0
        assert ns("2026-10-01", "20:00") == cal.HOLDOUT_START_UTC_NS
        partitions = receipt["source_partitions"]
        dates = [Path(p["source_partition"]).name for p in partitions]
        assert dates == sorted(set(dates)) and dates[-1] == "2026-10-01"
        assert all(p["files"] for p in partitions)
        assert any(p["minimum_observed_step_ns"] == gen.BAR_DURATION_NS for p in partitions)
        assert receipt["bar_timestamp"]["exchange_endpoint_and_cadence_matches"] > 0
        assert receipt["consumer"]["found_sha256"] == receipt["payload_sha256"]
        assert receipt["consumer"]["accepted_rows_count"] == (
            receipt["eligible_symbol_rows"] + receipt["eligible_class_rows"]
        )
        symbol_rows = [r for k, r in receipt["rows"].items() if k.startswith("symbol/")]
        class_rows = [r for k, r in receipt["rows"].items() if k.startswith("class/")]
        for rows, count in [
            (symbol_rows, "eligible_symbol_rows"),
            (class_rows, "eligible_class_rows"),
        ]:
            assert sum(r["n_cal"] for r in rows) == receipt["distinct_events"]
            assert (
                sum(r["excluded_no_forward_bar"] for r in rows)
                == receipt["excluded_no_forward_bar"]
            )
            assert sum(r["reason"] == "eligible" for r in rows) == receipt[count]
    doc, _ = fixture()
    assert doc["generator_code_digest"] in generator_pins
    pin = doc["payload_sha256"]
    status, _rows = cal.load_accepted(
        FIXTURES / f"sizing_calibration_{pin}.json",
        pin,
        expected_generator_code_digest=doc["generator_code_digest"],
    )
    assert status == "ACCEPTED"


def test_artifact_resolved_by_content_name_per_lane(tmp_path):
    doc, samples = fixture()
    first = seal(tmp_path, doc, samples)
    doc["generated_at_utc"] = "2026-11-01T00:00:00Z"
    second = seal(tmp_path, doc, samples)
    assert first != second
    for path in (first, second):
        expected = path.stem.split("_")[-1]
        check = cal.startup_check(tmp_path, expected)
        assert check["expected_sha256"] == check["found_sha256"] == expected
        assert check["accepted_rows_count"] == 1


def test_todays_structure_accepts_zero_of_27(tmp_path):
    # Model the historical shape and split without importing a host or post-wall manifest.
    names = list(cal.SYMBOL_CLASS_MAP_V1)[:27]
    legacy = {"per_symbol_min_trailing_pct": dict.fromkeys(names, 0.00175)}
    assert load(seal(tmp_path, legacy, [])) == ("REJECTED", {})
    samples = [
        example(sym, "2026-11-23" if i < 17 else "2026-10-02", "12:00")
        for i, sym in enumerate(names)
    ]
    rows = [cal.make_row(cal.row_keys(s)[0], [s]) for s in samples]
    status, checked = load(with_rows(tmp_path, samples, rows))
    assert status == "ACCEPTED" and len(checked) == 27
    assert all(r["status"] == "REJECTED_ROW" for r in checked.values())
    assert sum(r["reason"] == "post-wall" for r in checked.values()) == 17
    assert sum(r["reason"] == "holdout" for r in checked.values()) == 10


def test_payload_hash_excludes_its_own_field():
    doc, _ = fixture()
    expected = doc.pop("payload_sha256")
    assert compute_canonical_sha256(doc) == expected
    doc["payload_sha256"] = "anything"
    assert cal.payload_digest(doc) == expected


def test_generator_reads_no_postwall_or_holdout_source(tmp_path):
    archive = tmp_path / "prewall-lake/alpaca-sip/raw"
    raw = archive / "bars-1min"
    for name in ("2026-10-01", "2026-10-02", "2026-10-16"):
        (raw / name).mkdir(parents=True)
        if name != "2026-10-01":
            (raw / name / "trap.parquet").write_bytes(b"must never be opened")
    bars = bars_fixture().select(gen.COLUMNS)
    evening = bars.with_columns(
        (pl.lit(ns("2026-10-01", "21:00")) + pl.int_range(pl.len()) * gen.BAR_DURATION_NS).alias(
            "t_ns"
        )
    )
    pl.concat([bars, evening]).write_parquet(raw / "2026-10-01/source.parquet")
    path = gen.build(tmp_path, date(2026, 10, 1), tmp_path / "artifacts", dry_run=False)
    samples = json.loads(path.with_suffix(".samples.json").read_bytes())
    assert len(samples) == 2 and {s["trade_date"] for s in samples} == {"2026-10-01"}
    assert {s["session"] for s in samples} == {"RTH"}
    assert load(path)[0] == "ACCEPTED"
    for day in (date(2026, 10, 2), date(2026, 10, 16)):
        with pytest.raises(ValueError, match="holdout"):
            gen.build(tmp_path, day, tmp_path / "receipts", dry_run=True)


@pytest.mark.parametrize(
    ("time_et", "claimed"), [("2026-10-01 21:00", "2026-10-01"), ("2026-09-30 12:00", "2026-09-29")]
)
def test_forged_trade_date_refuses(tmp_path, time_et, claimed):
    day, hm = time_et.split()
    s = example("NVDA", day, hm)
    s["trade_date"] = claimed
    s["event_id"] = cal.event_id("NVDA", "LONG", s["session"], claimed)
    assert load(with_rows(tmp_path, [s], [class_row([s])])) == ("REJECTED", {})


@pytest.mark.parametrize("copies", [2, 39])
def test_duplicate_event_sample_refuses(tmp_path, copies):
    doc, samples = fixture()
    assert load(seal(tmp_path, doc, samples + [samples[0]] * (copies - 1))) == ("REJECTED", {})
    doc["rows"][0]["event_ids"].append(samples[0]["event_id"])
    assert load(seal(tmp_path, doc, samples)) == ("REJECTED", {})


def test_label_spanning_oct_2_rejected(tmp_path, monkeypatch):
    doc, samples = fixture()
    assert max(s["label_end_ns"] for s in samples) == cal.HOLDOUT_START_UTC_NS
    assert only_row(seal(tmp_path, doc, samples))["status"] == "ACCEPTED"
    real = cal.session_window

    # No real XNYS close is 1 ns past the hour. Exercise an internally consistent
    # window at that boundary, then separately refuse it against the real calendar.
    def plus_one(at):
        session, day, end = real(at)
        return session, day, end + int(end == cal.HOLDOUT_START_UTC_NS)

    for s in samples:
        if s["label_end_ns"] == cal.HOLDOUT_START_UTC_NS:
            s["label_end_ns"] += 1
    path = seal(tmp_path, doc, samples)
    assert load(path) == ("REJECTED", {})
    monkeypatch.setattr(cal, "session_window", plus_one)
    assert only_row(path)["reason"] == "holdout"


@pytest.mark.parametrize(
    ("day", "hm", "session", "trade"),
    [
        ("2026-09-24", "21:00", "OVERNIGHT", "2026-09-25"),
        ("2026-09-25", "01:00", "OVERNIGHT", "2026-09-25"),
        ("2026-09-27", "21:00", "OVERNIGHT", "2026-09-28"),
        ("2026-10-01", "21:00", "OVERNIGHT", "2026-10-02"),
        ("2026-10-01", "16:00", "RTH", "2026-10-01"),
        ("2026-10-01", "20:00", "AFTER_HOURS", "2026-10-01"),
        ("2026-09-25", "21:00", "CLOSED", ""),
        ("2026-09-06", "21:00", "CLOSED", ""),
    ],
)
def test_overnight_bar_takes_next_session_date(day, hm, session, trade):
    if session == "CLOSED":
        with pytest.raises(ValueError, match="CLOSED"):
            cal.session_window(ns(day, hm))
    else:
        actual, effective_day, end = cal.session_window(ns(day, hm))
        assert (actual, str(effective_day)) == (session, trade)
        if session == "OVERNIGHT":
            assert end == ns(trade, "04:00")


@pytest.mark.parametrize("bad_day", ["2026-09-24", "2026-09-25"])
def test_fallback_calendar_day_refuses(tmp_path, monkeypatch, bad_day):
    s = example("NVDA", "2026-09-24", "21:00")
    path = with_rows(tmp_path, [s], [class_row([s])])
    monkeypatch.setattr(
        engine, "session_calendar_consistency", lambda d: {"consistent": str(d) != bad_day}
    )
    assert load(path) == ("REJECTED", {})


def symbol_history() -> list[Record]:
    samples = []
    day = date(2026, 1, 2)
    while len(samples) < 39:
        if engine.us_equity_session_bounds_et(day):
            samples.append(example("NVDA", str(day), "17:00"))
        day += timedelta(days=1)
    return samples


def test_same_event_under_symbol_and_class_key_is_allowed(tmp_path):
    samples = symbol_history()
    rows = [cal.make_row(key, samples) for key in cal.row_keys(samples[0])]
    status, result = load(with_rows(tmp_path, samples, rows))
    assert status == "ACCEPTED" and [r["status"] for r in result.values()] == ["ACCEPTED"] * 2


def test_disjoint_duplicate_keys_keep_eligible_sibling(tmp_path):
    samples = symbol_history()
    symbol, cls = cal.row_keys(samples[0])
    rows = [
        cal.make_row(symbol, samples[:19]),
        cal.make_row(cls, samples),
        cal.make_row(symbol, samples[19:]),
    ]
    status, result = load(with_rows(tmp_path, samples, rows))
    assert status == "ACCEPTED"
    assert result[cls]["status"] == "ACCEPTED"
    assert result[symbol]["reason"] == "duplicate key"


def bars_fixture() -> pl.DataFrame:
    data = json.loads((FIXTURES / "bars.json").read_bytes())
    return pl.DataFrame(data).with_columns((pl.col("t_ns") + gen.BAR_DURATION_NS).alias("close_ns"))


def test_signal_bar_own_range_excluded_and_last_bar_excluded(tmp_path):
    samples, excluded = gen.generate_events(bars_fixture())
    assert excluded == {("QQQ", "LONG", "RTH", "2026-10-01")}
    s = next(s for s in samples if s["side"] == "LONG")
    assert Decimal(s["adverse_excursion_pct"]) == 0
    assert (
        s["worst_price"] == s["ref_price"] and s["worst_bar_close_ns"] == s["signal_bar_close_ns"]
    )
    s["signal_bar_close_ns"] = s["label_end_ns"]
    assert load(with_rows(tmp_path, [s], [class_row([s])])) == ("REJECTED", {})


def test_generator_emits_first_qualifying_signal():
    samples, _ = gen.generate_events(bars_fixture().reverse())
    assert {s["side"]: s["signal_bar_close_ns"] for s in samples} == {
        "LONG": ns("2026-10-01", "10:02"),
        "SHORT": ns("2026-10-01", "10:05"),
    }
    short = next(s for s in samples if s["side"] == "SHORT")
    assert Decimal(short["worst_price"]) == 102
    assert short["worst_bar_close_ns"] == ns("2026-10-01", "10:06")


def test_independent_chronological_partition_replay_matches_and_detects_tamper(tmp_path):
    root = tmp_path / "bars-1min"
    bars = bars_fixture().select(gen.COLUMNS)
    day = root / "2026-10-01"
    day.mkdir(parents=True)
    bars.reverse().write_parquet(day / "b.parquet")
    previous = root / "2026-09-30"
    previous.mkdir()
    for partition, hm, prices, trades in [
        (previous, "21:00", (98.0, 100.0, 97.0, 100.0), 1000),
        (day, "01:00", (97.0, 98.0, 95.0, 96.0), 1),
    ]:
        row = dict(
            zip(
                gen.COLUMNS,
                ["NVDA", ns(partition.name, hm), *prices, 1000000.0, trades],
                strict=True,
            )
        )
        pl.DataFrame([row]).write_parquet(partition / "a.parquet")
    last = date(2026, 10, 1)
    inventory: list[Record] = []
    samples, excluded = [], set()
    for frame in gen.trade_days(gen.source_partitions(tmp_path, last), last, inventory):
        events, empty = gen.generate_events(frame)
        samples += events
        excluded.update(empty)
    overnight = next(s for s in samples if s["session"] == "OVERNIGHT")
    assert (overnight["trade_date"], Decimal(overnight["worst_price"])) == (
        "2026-10-01",
        Decimal(95),
    )
    assert gen.replay_verify(tmp_path, last, inventory, samples, excluded) == {
        "replay_verified": True,
        "mismatches": 0,
    }
    forged = deepcopy(samples)
    forged[0]["ref_price"] = "999"
    with pytest.raises(ValueError, match="mismatches"):
        gen.replay_verify(tmp_path, last, inventory, forged, excluded)
    with pytest.raises(ValueError, match="mismatches"):
        gen.replay_verify(tmp_path, last, inventory, samples, set())
    bars.write_parquet(day / "b.parquet")
    with pytest.raises(ValueError, match="SHA-256"):
        gen.replay_verify(tmp_path, last, inventory, samples, excluded)


@pytest.mark.parametrize(
    "fault",
    ["missing", "bad_sha", "corrupt_document", "corrupt_samples", "missing_samples", "permission"],
)
def test_startup_check_never_raises(tmp_path, monkeypatch, fault):
    doc, samples = fixture()
    path = seal(tmp_path, doc, samples)
    expected = doc["payload_sha256"]
    if fault == "missing":
        path.unlink()
    elif fault == "bad_sha":
        expected = "../other"
    elif fault == "corrupt_document":
        path.write_text("{")
    elif fault == "corrupt_samples":
        path.with_suffix(".samples.json").write_text("[]")
    elif fault == "missing_samples":
        path.with_suffix(".samples.json").unlink()
    else:

        def denied(*_):
            raise PermissionError("denied")

        monkeypatch.setattr(Path, "read_bytes", denied)
    report = cal.startup_check(tmp_path, expected)
    assert report["status"] == "REJECTED" and report["reason"]
    assert report["accepted_rows_count"] == 0


def test_startup_check_reports_own_release_digest(tmp_path):
    doc, samples = fixture()
    seal(tmp_path, doc, samples)
    assert (
        cal.startup_check(tmp_path, doc["payload_sha256"], release_root=tmp_path)["status"]
        == "REJECTED"
    )
    module = tmp_path / "src/tier0_sota/calibration.py"
    module.parent.mkdir(parents=True)
    shutil.copyfile(cal.__file__, module)
    spec = importlib.util.spec_from_file_location("release_calibration", module)
    assert spec and spec.loader
    running = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(running)
    manifest = tmp_path / "RELEASE_MANIFEST.sha256"
    manifest.write_bytes(b"# tier0-live-release v1\n# files_sha256=" + b"a" * 64 + b"\n")
    report = running.startup_check(tmp_path, doc["payload_sha256"], release_root=tmp_path)
    assert report["loader_realpath"] == str(module.resolve()) and report["loader_under_running_src"]
    assert report["release_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert report["status"] == "ACCEPTED"


@pytest.mark.parametrize(
    ("field", "wrong"), [("symbol", "SLGL"), ("side", "SHORT"), ("session", "RTH")]
)
def test_row_lists_event_of_other_key_refuses(tmp_path, field, wrong):
    _, samples = fixture()
    subset = [s for s in samples if s["symbol"] == samples[0]["symbol"]]
    row = cal.make_row(cal.row_keys(subset[0])[0], subset)
    row["key"][field] = wrong
    assert load(with_rows(tmp_path, subset, [row])) == ("REJECTED", {})


@pytest.mark.parametrize("symbol", ["SLGL", "MISSING-FROM-CLASS-MAP"])
def test_class_row_member_not_in_class_map_refuses(tmp_path, symbol):
    _, samples = fixture()
    s = samples[0]
    s["symbol"] = symbol
    s["event_id"] = cal.event_id(symbol, s["side"], s["session"], s["trade_date"])
    row = cal.make_row(("class", "flagship_liquid", "LONG", "AFTER_HOURS"), samples)
    assert load(with_rows(tmp_path, samples, [row])) == ("REJECTED", {})


def test_holdout_sample_rejects_row_not_document(tmp_path):
    doc, samples = fixture()
    # SPY belongs to the class too, but only the symbol row lists the holdout event.
    bad = example("SPY", "2026-10-02", "17:00")
    rows = [doc["rows"][0], cal.make_row(cal.row_keys(bad)[0], [bad])]
    status, results = load(with_rows(tmp_path, samples + [bad], rows))
    assert status == "ACCEPTED"
    assert sorted(r["status"] for r in results.values()) == ["ACCEPTED", "REJECTED_ROW"]


@pytest.mark.parametrize(
    "pct, status", [("0", "REJECTED_ROW"), ("0.02", "ACCEPTED"), ("0.02001", "REJECTED_ROW")]
)
def test_exact_distance_bounds(tmp_path, pct, status):
    _, samples = fixture()
    for s in samples:
        s.update(
            ref_price="100", worst_price=str(100 * (1 - Decimal(pct))), adverse_excursion_pct=pct
        )
        if Decimal(pct) == 0:
            s["worst_bar_close_ns"] = s["signal_bar_close_ns"]
    assert only_row(with_rows(tmp_path, samples, [class_row(samples)]))["status"] == status


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "symbol_class_map_sha256",
        "symbol_class_map_version",
        "generator_code_digest",
    ],
)
def test_schema_class_map_and_generator_pins(tmp_path, field):
    doc, samples = fixture()
    doc[field] = "wrong"
    assert load(seal(tmp_path, doc, samples)) == ("REJECTED", {})


def test_consumer_cli(tmp_path):
    doc, _ = fixture()
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/check_sizing_calibration_consumer.py"),
            "--manifest-dir",
            str(FIXTURES),
            "--expected-sha256",
            doc["payload_sha256"],
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout)["accepted_rows_count"] == 1


def test_generator_code_digest_hashes_release_sources_and_builder(tmp_path):
    files = {
        "src/nested/a.py": b"hello",
        "src/data.json": b"[]",
        "scripts/build_sizing_calibration.py": b"builder",
    }
    for name, data in {
        **files,
        "src/nested/__pycache__/a.pyc": b"cache",
        "src/a.pyc": b"cache",
        "scripts/other.py": b"unrelated",
        "README.md": b"unrelated",
    }.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    records = "".join(
        f"{hashlib.sha256(files[name]).hexdigest()}  {name}\n" for name in sorted(files)
    )
    expected = hashlib.sha256(records.encode()).hexdigest()
    assert gen.generator_code_digest(tmp_path) == expected
    (tmp_path / "scripts/build_sizing_calibration.py").write_bytes(b"changed")
    assert gen.generator_code_digest(tmp_path) != expected


def test_timestamp_witness_distinguishes_open_and_close_labels():
    partition = {
        "source_partition": "bars-1min/2026-10-01",
        "minimum_observed_step_ns": gen.BAR_DURATION_NS,
        "first_open_et": "2026-10-01T04:00:00-04:00",
        "last_close_et": "2026-10-01T20:00:00-04:00",
    }
    assert gen.timestamp_evidence([partition])["exchange_endpoint_and_cadence_matches"] == 1
    partition.update(
        first_open_et="2026-10-01T04:01:00-04:00", last_close_et="2026-10-01T20:01:00-04:00"
    )
    assert gen.timestamp_evidence([partition])["exchange_endpoint_and_cadence_matches"] == 0
