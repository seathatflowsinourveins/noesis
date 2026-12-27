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

    from tests.test_tv_publisher_previews import _fixture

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


def test_reconcile_distinguishes_absence_and_other_read_errors(tmp_path, monkeypatch):
    from dataclasses import replace
    from pathlib import Path

    from tests.test_tv_publisher_previews import _fixture

    frame = replace(_fixture(), rows=[])
    out, state = tmp_path / "out", tmp_path / "state"
    for path in (out, state):
        path.mkdir(mode=0o700)
    doc = publisher._meta_document(frame)
    with publisher.publisher_ledger(out, state) as db:
        publisher._commit_output(
            db, frame.proof(publisher.META_FILE, None, None), publisher._json_bytes(doc), doc
        )
        assert publisher._reconcile(db, out) == set()
        assert db.execute("SELECT count(*) FROM tv_publication_receipts").fetchone() == (0,)
        real = Path.read_bytes

        def denied(path):
            if path == out / publisher.META_FILE:
                raise PermissionError("fictional denied read")
            return real(path)

        monkeypatch.setattr(Path, "read_bytes", denied)
        skipped = publisher._reconcile(db, out)
        assert skipped == {publisher.META_FILE}
        with pytest.raises(publisher.PublicationFailure, match="no-same-tick-receipt"):
            publisher._write_tick(db, out, lambda: frame, skipped=skipped)
        assert db.execute("SELECT count(*) FROM tv_publication_receipts").fetchone() == (0,)
        assert not list(out.iterdir())


def test_backward_wall_step_stops_before_next_receipt_or_rename(tmp_path, monkeypatch):
    from datetime import timedelta

    from tests.test_tv_publisher_previews import _fixture

    frame = _fixture()
    out, state = tmp_path / "out", tmp_path / "state"
    for path in (out, state):
        path.mkdir(mode=0o700)
    monkeypatch.setattr(publisher, "monotonic_ns", lambda: 1)
    monkeypatch.setattr(publisher, "_wall_now", lambda: frame.instant - timedelta(microseconds=1))
    with publisher.publisher_ledger(out, state) as db:
        with pytest.raises(publisher.PublicationFailure, match="clock-stepped-back"):
            publisher._write_tick(db, out, lambda: frame)
        assert db.execute("SELECT count(*) FROM tv_publication_receipts").fetchone() == (0,)
    assert set(p.name for p in out.iterdir()) == {publisher.META_FILE}


def test_transaction_refuses_changed_first_digest_decision(tmp_path, monkeypatch):
    from tests.test_tv_publisher_previews import _fixture

    frame = _fixture()
    out, state = tmp_path / "out", tmp_path / "state"
    for path in (out, state):
        path.mkdir(mode=0o700)
    ids = [e["event_id"] for e in frame.previews]
    original = publisher._first_digests
    reads = 0

    def changed(db, events):
        nonlocal reads
        result = original(db, events)
        reads += 1
        if reads == 2:
            result[ids[0]] = "a" * 64
        return result

    monkeypatch.setattr(publisher, "_first_digests", changed)
    monkeypatch.setattr(publisher, "monotonic_ns", lambda: 1)
    monkeypatch.setattr(publisher, "_wall_now", lambda: frame.instant)
    with publisher.publisher_ledger(out, state) as db:
        with pytest.raises(publisher.PublicationFailure, match="evaluation"):
            publisher._write_tick(db, out, lambda: frame, prepared_event_ids=ids)
        assert reads == 2
        assert db.execute("SELECT count(*) FROM tv_alert_events").fetchone() == (0,)
        assert db.execute(
            "SELECT count(*) FROM tv_publications WHERE output=?", [publisher.ALERT_FILE]
        ).fetchone() == (0,)
        assert not (out / publisher.ALERT_FILE).exists()


def test_snapshot_retains_two_atomic_full_generations(tmp_path):
    import hashlib

    out, state = tmp_path / "out", tmp_path / "state"
    for path in (out, state):
        path.mkdir(mode=0o700)
    with publisher.publisher_ledger(out, state) as db:
        for _ in range(3):
            publisher._export_snapshot(db, state)
        snapshots = sorted((state / "snapshots").iterdir())
        assert len(snapshots) == 2
        for directory in snapshots:
            assert publisher.SNAPSHOT_NAME.fullmatch(directory.name)
            manifest = json.loads((directory / "manifest.json").read_bytes())
            assert set(manifest["tables"]) == set(publisher.LEDGER_TABLES)
            assert manifest["latest_receipted"] == dict.fromkeys(publisher.OUTPUTS)
            for table, record in manifest["tables"].items():
                path = directory / (table + ".parquet")
                assert record == dict(
                    rows=0, file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
                )


def test_skipped_alert_keeps_independent_display_receipts(tmp_path, monkeypatch):
    from dataclasses import replace

    from tests.test_tv_publisher_previews import _fixture

    frame = replace(_fixture(), previews=())
    out, state = tmp_path / "out", tmp_path / "state"
    for d in (out, state):
        d.mkdir(mode=0o700)
    monkeypatch.setattr(publisher, "_wall_now", lambda: frame.instant)
    monkeypatch.setattr(publisher, "monotonic_ns", lambda: 1)
    with publisher.publisher_ledger(out, state) as db:
        with pytest.raises(publisher.PublicationFailure, match="no-same-tick-receipt"):
            publisher._write_tick(db, out, lambda: frame, skipped={publisher.ALERT_FILE})
        names = {r[0] for r in db.execute("SELECT output FROM tv_publication_receipts").fetchall()}
    assert names == {publisher.META_FILE, publisher.WATCH_FILE, publisher.PAYLOAD_FILE}
    assert not (out / publisher.ALERT_FILE).exists()


def test_publisher_ledger_enforces_duckdb_external_access_lockdown(tmp_path):
    """F8/P2-3 regression (ADR-0064): DuckDB lockdown + bounded RecordBatchReader snapshot."""
    import hashlib
    import warnings

    import pyarrow.parquet as pq

    out, state = tmp_path / "out", tmp_path / "state"
    for path in (out, state):
        path.mkdir(mode=0o700)
    probe_parquet = tmp_path / "external_probe.parquet"
    with duckdb.connect(":memory:") as writer:
        writer.sql("SELECT 1 AS x").write_parquet(str(probe_parquet))

    with publisher.publisher_ledger(out, state) as db:
        assert db.execute("SELECT current_setting('enable_external_access')").fetchall() == [
            (False,)
        ]
        assert db.execute("SELECT current_setting('autoload_known_extensions')").fetchall() == [
            (False,)
        ]
        assert db.execute("SELECT current_setting('autoinstall_known_extensions')").fetchall() == [
            (False,)
        ]
        assert db.execute("SELECT current_setting('lock_configuration')").fetchall() == [(True,)]
        with pytest.raises(duckdb.Error):
            db.execute("SET enable_external_access = true")
        with pytest.raises(duckdb.PermissionException):
            db.execute("SELECT * FROM read_parquet(?)", [str(probe_parquet)]).fetchall()
        # Seed >8192 rows into tv_alert_events to exercise multi-batch Arrow streaming (>1 batch).
        db.execute(
            "INSERT INTO tv_alert_events "
            "SELECT 'ev-' || i::VARCHAR, 'EXTREME_MOVER', 'NVDA', 'LONG', '1m', "
            "1700000000000 + i, NULL, '2026-12-26T15:00:00.000000Z', "
            "'2026-12-26T15:00:00.000000Z' FROM range(0, 9000) t(i)"
        )
        # Atomic snapshot export streams bounded Arrow batches with zero warnings & locked FS.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            publisher._export_snapshot(db, state)
        snapshots = list((state / "snapshots").iterdir())
        assert len(snapshots) == 1
        manifest = json.loads((snapshots[0] / "manifest.json").read_bytes())
        ev_pq = snapshots[0] / "tv_alert_events.parquet"
        assert manifest["tables"]["tv_alert_events"] == {
            "file": "tv_alert_events.parquet",
            "rows": 9000,
            "sha256": hashlib.sha256(ev_pq.read_bytes()).hexdigest(),
        }
        assert pq.read_table(ev_pq).num_rows == 9000
        # Empty ledger tables also produce valid 0-row Parquet files.
        pub_pq = snapshots[0] / "tv_publications.parquet"
        assert manifest["tables"]["tv_publications"]["rows"] == 0
        assert pq.read_table(pub_pq).num_rows == 0
