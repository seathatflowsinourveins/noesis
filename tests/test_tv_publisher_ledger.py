"""Durability and visibility checks on a private, fictional publication."""

import json
from datetime import datetime

import duckdb
import pytest

from tier0_sota.tv import publisher


def test_tick_lock_rejects_concurrent_writer(tmp_path):
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    out = tmp_path / "runtime"
    out.mkdir(mode=0o700)
    with publisher.publisher_ledger(out, state) as db:
        assert len(db.execute("SHOW TABLES").fetchall()) == 6
        with pytest.raises(BlockingIOError), publisher.publisher_ledger(out, state):
            pytest.fail("admitted competing publisher")
    with publisher.publisher_ledger(out, state) as db:
        assert db.execute("SELECT count(*) FROM tv_publications").fetchone() == (0,)


def test_scan_bytes_read_once_and_original_time_preserved(tmp_path):
    import hashlib

    raw = b'{"generated_at_utc":"2026-01-05T14:01:02+00:00","grand_market_ranking":{}}'
    scan = tmp_path / "movers.json"
    scan.write_bytes(raw)
    held = publisher.ScanInput.read(scan)
    scan.write_bytes(b"{}")
    assert held.sha256 == hashlib.sha256(raw).hexdigest()
    assert held.document["generated_at_utc"] == "2026-01-05T14:01:02+00:00"
    for corrupt in (b'{"grand_market_ranking":{},"grand_market_ranking":{}}', b"[]", b'{"v":NaN}'):
        scan.write_bytes(corrupt)
        assert publisher.ScanInput.read(scan).reason == "UNAVAILABLE_INVALID"
    scan.unlink()
    assert publisher.ScanInput.read(scan).reason == "UNAVAILABLE_MISSING"


def test_shared_gate_receives_distinct_embedded_and_standalone_inputs(tmp_path):
    movers, separate = tmp_path / "scan", tmp_path / "ranking"
    movers.write_text('{"grand_market_ranking":{"top_candidates":[]} }')
    separate.write_text('{"top_candidates":[{}]}')
    held = publisher.Generation.read(movers, separate, None, None)
    separate.unlink()
    options = held.gate_arguments(
        observed_clock={"wall_utc": "fictional"}, publisher_digest="b" * 64
    )
    assert options["ranking_doc"] is held.movers.document["grand_market_ranking"]
    assert options["standalone_ranking_doc"] == {"top_candidates": [{}]}
    assert options["observed_clock"] == {"wall_utc": "fictional"}
    assert options["source_ceiling_seconds"] == 180
    assert held.source_error == "UNAVAILABLE_INVALID"
    assert (
        publisher.Generation.read(movers, separate, None, None).source_error
        == "UNAVAILABLE_MISSING"
    )


def test_deadline_before_replace_preserves_visible_bytes(tmp_path):
    path = tmp_path / "fictional"
    path.write_bytes(b"previous")
    with pytest.raises(TimeoutError):
        publisher._replace_bytes(path, b"new", deadline_ns=0)
    assert path.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [path]


def test_failed_snapshot_keeps_independently_readable_previous_generation(tmp_path, monkeypatch):
    out, state = tmp_path / "runtime", tmp_path / "state"
    for path in (out, state):
        path.mkdir(mode=0o700)
    with publisher.publisher_ledger(out, state) as db:
        publisher._export_snapshot(db, state)
        latest = (state / "latest.json").read_bytes()
        generation = state / json.loads(latest)["generation"]
        assert len(list(generation.glob("tv_*.parquet"))) == 6
        with duckdb.connect(":memory:") as reader:
            assert reader.read_parquet(str(generation / "tv_publications.parquet")).count(
                "*"
            ).fetchall() == [(0,)]
        manifest = json.loads((generation / "manifest.json").read_bytes())
        assert manifest["latest_receipted_at_utc"] == dict.fromkeys(publisher.OUTPUTS)

        def fail_export(*args, **kwargs):
            raise OSError("fictional export interruption")

        monkeypatch.setattr(publisher, "_replace_bytes", fail_export)
        with pytest.raises(OSError):
            publisher._export_snapshot(db, state)
        assert (state / "latest.json").read_bytes() == latest


def test_visible_bytes_needed_for_receipt(tmp_path, monkeypatch):
    out = tmp_path / "runtime"
    out.mkdir(mode=0o700)
    state = tmp_path / "durable"
    state.mkdir(mode=0o700)
    stamp = "2026-09-08T14:40:00.000000+00:00"
    name = publisher.META_FILE
    content = b"{}"
    proof = {
        "output": name,
        "published_at_utc": stamp,
        "companion_published_at_utc": None,
        "publisher_code_digest": "b" * 64,
        "ranking_status": "UNAVAILABLE_MISSING",
        "unavailable_reason": "UNAVAILABLE_MISSING",
        "source_age_secs": None,
        "source_scan": {
            "scan_generated_at_utc": None,
            "scan_code_digest": None,
            "source_file_sha256": None,
            "ranking_source": None,
            "ranking_file_sha256": None,
        },
        "counts": {
            "rows": 0,
            "eligible": 0,
            "eligible_disarmed": 0,
            "unavailable": 0,
            "disarmed": 0,
        },
        "calibration": {
            side: {
                "status": "UNAVAILABLE",
                "reason": "CALIBRATION_EVIDENCE_NOT_SUPPLIED",
                "qualified_count": None,
                "cohort_count": None,
            }
            for side in ("LONG", "SHORT")
        },
        "max_source_age_secs": 180,
        "max_age_secs": 60,
        "source_freshness": None,
        "producer_clock": None,
        "watchlist": None,
        "publisher_clock": {
            "boot_id_sha256": "c" * 64,
            "boottime_before_ns": 100,
            "boottime_after_ns": 103,
            "clock_resolution_ns": 1,
            "wall_unix_ns": int(datetime.fromisoformat(stamp).timestamp()) * 10**9,
        },
    }
    with publisher.publisher_ledger(out, state) as db:
        publisher._commit_output(
            db, proof, content, {"rows": [], "schema_version": "tier0.live-meta-trend.v1"}
        )
    with publisher.publisher_ledger(out, state) as db:
        (out / name).write_bytes(b"other")
        publisher._reconcile(db, out)
        assert db.execute("SELECT count(*) FROM tv_publication_receipts").fetchone() == (0,)
        (out / name).write_bytes(content)

        def unavailable_receipt(*args, **kwargs):
            raise OSError("synthetic receipt failure")

        with monkeypatch.context() as fault:
            fault.setattr(publisher, "_replace_bytes", unavailable_receipt)
            with pytest.raises(OSError, match="synthetic receipt failure"):
                publisher._reconcile(db, out)
        assert db.execute("SELECT count(*) FROM tv_publication_receipts").fetchone() == (0,)
        publisher._reconcile(db, out)
        assert db.execute("SELECT confirmed_by FROM tv_publication_receipts").fetchone() == (
            "NEXT_TICK",
        )
        receipt = json.loads((out / (name + ".receipt.json")).read_bytes())
        assert receipt["confirmed_by"] == "NEXT_TICK"
        assert receipt["readback_sha256"] == receipt["document_sha256"]
        publisher._reconcile(db, out)
        with pytest.raises(duckdb.ConstraintException):
            publisher._commit_output(
                db, proof, content, {"rows": [], "schema_version": "tier0.live-meta-trend.v1"}
            )


def test_entitlement_proof_must_describe_this_acquisition(tmp_path):
    path = tmp_path / "fictional.json"
    fields = dict(
        market_data_feed="fixture",
        feed_sources=["fictional-feed"],
        market_data_budgeter={"fixture": True},
        generated_at_utc="2026-02-04T14:00:00+00:00",
        scan_code_digest="b" * 64,
    )
    path.write_text(json.dumps({**fields, "full_market_sweep_summary": {"universe_scanned": 7}}))
    generation = publisher.Generation.read(path, None, None, None)
    evidence = {**fields, "universe_scanned": 7, "entitled_source_present": True}
    assert generation.matches_acquisition(evidence)
    for key in evidence:
        assert not generation.matches_acquisition({**evidence, key: None})
    assert not generation.matches_acquisition({**evidence, "universe_scanned": 8})
    assert not generation.matches_acquisition({**evidence, "market_data_budgeter": {"fixture": 1}})
    assert not generation.matches_acquisition({**evidence, "entitled_source_present": 1})


def test_publisher_checks_each_installed_schema_byte(tmp_path):
    from pathlib import Path

    schema_dir = Path(publisher.__file__).parent
    for filename in publisher.SCHEMA_PINS:
        (tmp_path / filename).write_bytes((schema_dir / filename).read_bytes())
    publisher.verify_schema_pins(tmp_path)
    for filename in publisher.SCHEMA_PINS:
        copy = tmp_path / filename
        original = copy.read_bytes()
        copy.write_bytes(original + b" ")
        with pytest.raises(ValueError, match="publisher schema digest mismatch"):
            publisher.verify_schema_pins(tmp_path)
        copy.write_bytes(original)
