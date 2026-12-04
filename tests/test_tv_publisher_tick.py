"""Four-file offline publication with a pre-evaluated fictional unavailable scan."""

import json
from datetime import UTC, datetime

from tier0_sota.tv import publisher as p


def test_private_tick_emits_unavailability_and_all_four_receipts(tmp_path, monkeypatch):
    out, state = tmp_path / "out", tmp_path / "state"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    source = p.ManifestSource(
        scan_generated_at_utc=None,
        scan_code_digest=None,
        risk_kernel_sha256=None,
        movers_schema_version=None,
        ranking_schema_version=None,
        ranking_status="UNAVAILABLE_MISSING",
        unavailable_reason="UNAVAILABLE_MISSING",
        source_file_sha256=None,
        source_age_secs=None,
        max_source_age_secs=180,
        active_session=None,
        ranking_source=None,
        ranking_file_sha256=None,
    )
    calibration = p.Calibration.model_validate(
        {
            side: dict(
                status="UNAVAILABLE",
                evidence_id=None,
                evidence_sha256=None,
                data_cutoff_date=None,
                reason="CALIBRATION_EVIDENCE_NOT_SUPPLIED",
                cohort_count=None,
                qualified_count=None,
            )
            for side in ("LONG", "SHORT")
        }
    )
    monkeypatch.setattr(p, "monotonic_ns", lambda: 1)
    count = 0

    def sample():
        nonlocal count
        count += 1
        ns = 1767362401000000000 + count * 1_000_000
        from tier0_sota.live import ranking_contract as rc

        instant = datetime.fromtimestamp(ns / 10**9, UTC)
        monkeypatch.setattr(p, "_wall_now", lambda: instant)
        clock = p.PublisherClock.model_validate(
            rc.capture_observer_clock_evidence(wall_utc=instant.isoformat(timespec="microseconds"))
        )
        return p.Evaluation(
            source=source,
            calibration=calibration,
            publisher_clock=clock,
            publisher_clock_bracket=p.ClockBracket(boottime_before_ns=None, boottime_after_ns=None),
            acquisition_evidence=None,
            publisher_digest="a" * 64,
            producer_clock=None,
            freshness=None,
            rows=[],
            disarmed=frozenset(),
            darkpool_symbols=(),
            previews=(),
            authorized_entries=frozenset(),
        )

    with p.publisher_ledger(out, state) as db:
        stamp, disposition = p._write_tick(db, out, sample)
        assert disposition == "unavailable"
        assert count == 2
        assert db.execute("select count(*) from tv_publication_receipts").fetchone() == (4,)
    assert set(x.name for x in out.iterdir()) == set(p.OUTPUTS) | {
        n + ".receipt.json" for n in p.OUTPUTS
    }
    assert len(json.loads((out / p.ALERT_FILE).read_bytes())["alerts"]) == 0
    pair = p.verify_display_bytes(
        *[
            (out / n).read_bytes()
            for n in (
                p.WATCH_FILE,
                p.PAYLOAD_FILE,
                p.WATCH_FILE + ".receipt.json",
                p.PAYLOAD_FILE + ".receipt.json",
            )
        ]
    )
    assert pair.source_scan.unavailable_reason == "UNAVAILABLE_MISSING"
    assert [x.members for x in pair.sections[2:4]] == [[], []]
    assert stamp == datetime.fromtimestamp(1767362401.001, UTC).isoformat(timespec="microseconds")


def test_publication_reads_generation_inside_lock_and_before_evaluation(tmp_path):
    out, state = tmp_path / "out", tmp_path / "state"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    movers = tmp_path / "fictional.json"
    movers.write_bytes(b'{"grand_market_ranking":{"fixture":true}}')
    source_reads = []

    def prepare(generation, release):
        assert release == tmp_path
        assert generation.embedded == {"fixture": True}
        assert (state / "tv_publisher.lock").is_file()
        source_reads.append(generation)
        raise RuntimeError("fixture stops after preparation")

    import pytest

    with pytest.raises(RuntimeError, match="fixture stops"):
        p.publish_generation(
            movers=movers,
            ranking=None,
            out=out,
            state=state,
            release=tmp_path,
            calibration=None,
            calibration_sha256=None,
            prepare=prepare,
        )
    assert len(source_reads) == 1
    assert not list(out.iterdir())
    assert not (state / "latest.json").exists()
