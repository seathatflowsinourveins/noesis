"""Durability and visibility checks on a private, fictional publication."""

import json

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
    options = held.gate_arguments(observed_clock={"wall_utc": "fictional"}, release=tmp_path)
    assert options["ranking_doc"] is held.movers.document["grand_market_ranking"]
    assert options["standalone_ranking_doc"] == {"top_candidates": [{}]}
    assert options["observed_clock"] == {"wall_utc": "fictional"}
    assert options["source_ceiling_seconds"] == 180
    assert options["release_dir"] == tmp_path and options["expected_code_digest"] is None
    missing = publisher.Generation.read(movers, separate, None, None).standalone
    assert missing is not None and missing.reason == "UNAVAILABLE_MISSING"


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
        (generation,) = (state / "snapshots").iterdir()
        latest = (generation / "manifest.json").read_bytes()
        assert len(list(generation.glob("tv_*.parquet"))) == 6
        with duckdb.connect(":memory:") as reader:
            assert reader.read_parquet(str(generation / "tv_publications.parquet")).count(
                "*"
            ).fetchall() == [(0,)]
        manifest = json.loads((generation / "manifest.json").read_bytes())
        assert manifest["latest_receipted"] == dict.fromkeys(publisher.OUTPUTS)

        def fail_export(*args, **kwargs):
            raise OSError("fictional export interruption")

        monkeypatch.setattr(publisher, "_replace_bytes", fail_export)
        with pytest.raises(OSError):
            publisher._export_snapshot(db, state)
        assert (generation / "manifest.json").read_bytes() == latest
        assert list((state / "snapshots").iterdir()) == [generation]


def test_visible_bytes_needed_for_receipt(tmp_path, monkeypatch):
    out = tmp_path / "runtime"
    out.mkdir(mode=0o700)
    state = tmp_path / "durable"
    state.mkdir(mode=0o700)
    from dataclasses import replace

    from test_tv_publisher_previews import _fixture

    frame = replace(_fixture(), rows=[])
    name = publisher.META_FILE
    document = publisher._meta_document(frame)
    content = publisher._json_bytes(document)
    proof = frame.proof(name, None, None)
    with publisher.publisher_ledger(out, state) as db:
        publisher._commit_output(db, proof, content, document)
    with publisher.publisher_ledger(out, state) as db:
        record = db.execute("SELECT receipt_context FROM tv_publications").fetchone()
        assert record is not None
        stored = record[0]
        changed = dict(json.loads(stored), output="different-output")
        db.execute("UPDATE tv_publications SET receipt_context=?", [json.dumps(changed)])
        with pytest.raises(ValueError, match="ledger output identity mismatch"):
            publisher._reconcile(db, out)
        db.execute("UPDATE tv_publications SET receipt_context=?", [stored])
        (out / name).write_bytes(b"other")
        publisher._reconcile(db, out)
        assert db.execute("SELECT count(*) FROM tv_publication_receipts").fetchone() == (0,)
        (out / name).write_bytes(content)

        from unittest.mock import Mock

        for failed_statement in ("INSERT INTO tv_publication_receipts", "COMMIT"):

            def fail_receipt_transaction(sql, *args, failed=failed_statement):
                if sql.startswith(failed):
                    raise duckdb.Error("synthetic receipt commit failure")
                return db.execute(sql, *args)

            failed_db = Mock(spec=duckdb.DuckDBPyConnection)
            failed_db.execute.side_effect = fail_receipt_transaction
            with pytest.raises(duckdb.Error, match="synthetic receipt commit"):
                publisher._confirm(failed_db, out, json.loads(stored), mode="NEXT_TICK")
            assert not (out / (name + ".receipt.json")).exists()
            assert db.execute("SELECT count(*) FROM tv_publication_receipts").fetchone() == (0,)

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
            publisher._commit_output(db, proof, content, document)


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
