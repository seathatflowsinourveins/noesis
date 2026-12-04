"""Release-independent original-fiction preview and retry controls."""

from dataclasses import replace
from datetime import timedelta

import pytest

from tier0_sota.live import ranking_contract as rc
from tier0_sota.tv import publisher as p


def _fixture():
    stamp = "2026-01-02T14:00:00+00:00"
    millis = 1767362400000
    digest = "c" * 64
    closed = dict(
        bar_state="CLOSED",
        bar_close_utc=stamp,
        vote=1,
        source_vote=1,
        source="fictional closed observation",
        unavailable_reason=None,
    )
    daily = dict(
        prior_bar_state="CLOSED",
        current_bar_state="PENDING",
        vote=1,
        source_vote=1,
        vote_basis="LAST_CLOSED_1M_VS_PRIOR_EXTENDED_SESSION_CLOSE",
        prior_session_date="2025-12-31",
        prior_close_utc="2025-12-31T21:00:00+00:00",
        current_session_date="2026-01-02",
        source="fictional prior close",
        unavailable_reason=None,
    )
    row = p.MetaRow.model_validate(
        dict(
            symbol="FQZZ",
            tv_symbol="NYSE:FQZZ",
            grand_rank=1,
            eligible=True,
            disarmed=False,
            disarm_reasons=[],
            unavailable_reason=None,
            source_extreme_mover_eligible=True,
            timeframes={**{slot: closed for slot in ("1m", "5m", "15m", "1h")}, "1D": daily},
            meta_trend=dict(
                status="SUBSTANTIATED",
                direction=1,
                mega_trend_tier="UNANIMOUS_5_OF_5_MEGA_TREND",
                substantiated_count=5,
                aligned_intervals_count=5,
                total_intervals=5,
                unavailable_reason=None,
            ),
        )
    )
    source = p.ManifestSource(
        scan_generated_at_utc=stamp,
        scan_code_digest=digest,
        risk_kernel_sha256="f" * 64,
        movers_schema_version="tier0.whole-market-movers.v2",
        ranking_schema_version="tier0.grand-market-ranking.v1",
        ranking_status="CURRENT",
        unavailable_reason=None,
        source_file_sha256="e" * 64,
        source_age_secs=1,
        max_source_age_secs=180,
        active_session="PRE_MARKET",
        ranking_source="EMBEDDED",
        ranking_file_sha256=None,
    )
    side = dict(
        status="UNAVAILABLE",
        reason="CALIBRATION_EVIDENCE_NOT_SUPPLIED",
        data_cutoff_date=None,
        evidence_id=None,
        evidence_sha256=None,
        qualified_count=None,
        cohort_count=None,
    )
    observer = rc.capture_observer_clock_evidence(
        observer_id="fiction",
        wall_utc="2026-01-02T14:00:01.000000+00:00",
        boot_id="fiction",
        boottime_ns=2 * 10**9,
        monotonic_ns=2 * 10**9,
        clock_resolution_us=1,
        read_host_clock=True,
    )
    producer = rc.capture_scan_clock_evidence(
        generated_at_utc=stamp,
        scan_code_digest=digest,
        wall_utc=stamp,
        boot_id="fiction",
        boottime_ns=10**9,
        monotonic_ns=10**9,
        clock_resolution_us=1,
        read_host_clock=False,
    )
    clock = p.PublisherClock.model_validate(observer)
    previews = []
    for typ in ("EARLY_EXTREME_VOL_BREAKPOINT", "MEGA_TREND_MTF_UNANIMOUS"):
        event_id = rc.compute_tv_alert_event_id(
            symbol="FQZZ",
            side="BUY",
            alert_type=typ,
            bar_timeframe="1m",
            bar_close_utc_ms=millis,
            event_disposition="DIAGNOSTIC",
        )
        wire = dict(
            schema_version="tier0.tv-alert.v1",
            symbol="FQZZ",
            ts_utc_ms=millis,
            bar_confirmed=True,
            side="BUY",
            qty=1,
            venue="IBKR",
            session="PRE_MARKET",
            order_type="STOP_LIMIT",
            trigger_price=10.00,
            stop_price=9.96,
            limit_collar_bps=8,
            trailing_schedule="baseline",
            natr_pct=0.01,
            auto_reverse=False,
            auto_reentry=False,
            reentry_cooldown_secs=60,
            strategy_id="fictional",
            calibrated_category=typ,
        )
        previews.append(
            dict(
                event_id=event_id,
                event_disposition="DIAGNOSTIC",
                alert_type=typ,
                symbol="FQZZ",
                side="BUY",
                bar_timeframe="1m",
                bar_close_utc=stamp,
                bar_close_utc_ms=millis,
                payload=wire,
            )
        )
    return p.Evaluation(
        source=source,
        calibration=p.Calibration.model_validate(dict(LONG=side, SHORT=side)),
        publisher_clock=clock,
        diagnostic_fixture_enabled=True,
        publisher_digest=digest,
        publisher_clock_bracket=p.ClockBracket(
            boottime_before_ns=2 * 10**9, boottime_after_ns=2 * 10**9 + 1
        ),
        acquisition_evidence=p.Acquisition(
            entitled_source_present=True,
            market_data_feed="sip",
            feed_sources_count=1,
            universe_scanned=1,
        ),
        producer_clock=producer,
        freshness=rc.evaluate_clock_freshness(producer, observer),
        rows=[row],
        disarmed=frozenset(),
        darkpool_symbols=("NYSE:FQZZ",),
        previews=previews,
        authorized_entries=frozenset(),
    )


def _next_tick(frame):
    clock = frame.publisher_clock.model_copy(
        update={
            "wall_ns": frame.publisher_clock.wall_ns + 10**9,
            "wall_utc": (frame.instant + timedelta(seconds=1)).isoformat(timespec="microseconds"),
            "boottime_ns": 3 * 10**9,
            "monotonic_ns": 3 * 10**9,
        }
    )
    return replace(
        frame,
        source=frame.source.model_copy(update={"source_age_secs": 2.0}),
        publisher_clock=clock,
        publisher_clock_bracket=p.ClockBracket(
            boottime_before_ns=3 * 10**9, boottime_after_ns=3 * 10**9 + 1
        ),
        freshness=rc.evaluate_clock_freshness(frame.producer_clock, clock.model_dump()),
    )


def test_two_diagnostics_preserve_first_time_and_refuse_payload_change(tmp_path, monkeypatch):
    """Acceptance case 7 supersedes alert_publication/pos-03-retry-same-events-next-tick.json."""
    out, state = tmp_path / "out", tmp_path / "state"
    for d in (out, state):
        d.mkdir(mode=0o700)
    frame = _fixture()
    monkeypatch.setattr(p, "monotonic_ns", lambda: 1)
    monkeypatch.setattr(p, "_wall_now", lambda: frame.instant)
    with p.publisher_ledger(out, state) as db:
        stamp, result = p._write_tick(
            db, out, lambda: frame, prepared_event_ids=[v["event_id"] for v in frame.previews]
        )
        assert result == "pass"
        newer = _next_tick(frame)
        a, b = frame.previews
        changed = dict(b, payload={**b["payload"], "limit_collar_bps": 9})
        retry = replace(newer, previews=[a, changed])
        monkeypatch.setattr(p, "_wall_now", lambda: newer.instant)
        p._write_tick(
            db, out, lambda: retry, prepared_event_ids=[v["event_id"] for v in retry.previews]
        )
        import json

        companion = json.loads((out / p.META_FILE).read_bytes())
        second = json.loads((out / p.ALERT_FILE).read_bytes())
        assert (
            second["publication"]["companion_meta_trend_published_at_utc"]
            == companion["publication"]["published_at_utc"]
            == retry.publisher_clock.wall_utc
        )
        assert second["calibration"] == companion["calibration"]
        assert [a["event_id"] for a in second["alerts"]] == [frame.previews[0]["event_id"]]
        assert db.execute("select count(*) from tv_alert_events").fetchone() == (2,)
        assert db.execute(
            "select distinct first_committed_at_utc_text from tv_alert_events"
        ).fetchall() == [(stamp,)]
        assert db.execute("select count(*) from tv_alert_publication_events").fetchone() == (3,)
        assert db.execute(
            "select sum(suppressed_payload_changed) from tv_alert_publication_counts"
        ).fetchone() == (1,)


def test_entry_requires_qualification_and_governed_minute(tmp_path):
    frame = _fixture()
    raw = frame.previews[0]
    entry = dict(raw, event_disposition="ENTRY")
    entry["event_id"] = rc.compute_tv_alert_event_id(
        alert_type=raw["alert_type"],
        symbol=raw["symbol"],
        side=raw["side"],
        bar_timeframe=raw["bar_timeframe"],
        bar_close_utc_ms=raw["bar_close_utc_ms"],
        event_disposition="ENTRY",
    )
    with p.duckdb.connect(":memory:") as db:
        db.execute(p.LEDGER_SCHEMA)
        test = replace(frame, previews=[entry])
        doc = p._alert_document(db, test, frame, frame.instant.isoformat(timespec="microseconds"))
        assert doc["counts"]["suppressed_uncalibrated"] == 1
        assert not doc["alerts"]


@pytest.mark.parametrize(
    ("complete", "count", "accepted"),
    [(False, None, True), (False, 1, False), (True, None, False), (True, 1, True)],
)
def test_inventory_retains_one_independent_neutral_slot(complete, count, accepted):
    row = _fixture().rows[0].model_dump(by_alias=True)
    bars = row["timeframes"]
    missing = dict(
        vote=None,
        source_vote=None,
        source=None,
        bar_close_utc=None,
        bar_state="UNAVAILABLE",
        unavailable_reason="SOURCE_BAR_CLOSE_NOT_PUBLISHED",
    )
    bars["1m"] = dict(
        missing,
        unavailable_reason="SOURCE_BAR_FINALITY_NOT_ATTESTED",
        source_bar_close_utc="2026-01-02T14:00:00+00:00",
    )
    bars["15m"] = bars["1h"] = missing
    bars["5m"].update(vote=0, source_vote=0)
    bars["1D"].update(vote=None, unavailable_reason="DEPENDS_ON_1M_UNAVAILABLE")
    if not complete:
        bars["15m"] = dict(missing, unavailable_reason="SOURCE_SLOT_NOT_ACCOUNTED")
    row["meta_trend"].update(
        inventory_complete=complete,
        status="UNAVAILABLE",
        direction=None,
        mega_trend_tier=None,
        substantiated_count=count,
        aligned_intervals_count=None,
        unavailable_reason="TIMEFRAME_EVIDENCE_INCOMPLETE",
    )
    if accepted:
        assert p.MetaRow.model_validate(row).timeframes.five.vote == 0
    else:
        with pytest.raises(ValueError):
            p.MetaRow.model_validate(row)


def test_rank_label_alone_cannot_generate_an_extreme_volume_event():
    frame = _fixture()
    candidate = dict(
        symbol="FQZZ",
        side="BUY",
        last_price=10.0,
        natr_pct=0.015,
        grand_rank=1,
        exchange="NYSE",
        opportunity_track="EARLY_MOMENTUM_IGNITION",
    )

    def build(cand):
        return p.ranked_preview(
            cand,
            frame.rows[0],
            alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
            disposition="DIAGNOSTIC",
            session="PRE_MARKET",
            venue="IBKR",
            profile="IBKR_PAPER_4002",
            macro=0,
            compute_event_id=rc.compute_tv_alert_event_id,
        )

    assert build(candidate) is None
    preview = build({**candidate, "volume_breakpoint": {"extreme_early_vol_breakpoint": True}})
    assert preview is not None
    assert preview["payload"]["ts_utc_ms"] == preview["bar_close_utc_ms"] == 1767362400000
    assert preview["payload"]["calibrated_category"] == preview["alert_type"]


def test_retained_preview_refuses_disarmed_companion():
    frame = _fixture()
    vetoed = frame.rows[0].model_copy(update={"eligible": False, "disarmed": True})
    with p.duckdb.connect(":memory:") as db:
        db.execute(p.LEDGER_SCHEMA)
        doc = p._alert_document(
            db,
            frame,
            replace(frame, rows=[vetoed]),
            frame.instant.isoformat(timespec="microseconds"),
        )
        assert not doc["alerts"]
        assert doc["counts"]["suppressed_disarmed"] == 2


def test_projection_copies_finality_and_discards_restricted_raw_timestamp():
    from tier0_sota.tv import publisher as p

    evidence = {
        "vote": None,
        "source_vote": 1,
        "source_ref": None,
        "bar_state": "UNAVAILABLE",
        "bar_close_utc": None,
        "source_bar_close_utc": None,
        "reason": "SOURCE_BAR_CLOSE_INVALID",
        "diagnostic_raw_timestamp": "original-invalid-fiction",
    }
    slots = {k: evidence for k in ("1m", "15m", "1h")}
    slots["5m"] = {
        **evidence,
        "source_ref": "fictional:attested",
        "bar_complete": True,
        "bar_state": "CLOSED",
        "bar_close_utc": "2026-01-02T14:00:00+00:00",
        "reason": None,
        "vote": 1,
    }
    slots["1D"] = {
        "vote": None,
        "source_vote": 1,
        "reason": "DEPENDS_ON_1M_UNAVAILABLE",
        "source_ref": None,
        "prior_bar_state": "UNAVAILABLE",
        "prior_session_date": None,
        "prior_close_utc": None,
        "current_bar_state": "PENDING",
        "current_session_date": "2026-01-02",
    }
    inventory = {
        "slots": slots,
        "unaccounted_slots": [],
        "inventory_complete": True,
        "total_intervals": 5,
        "substantiated_count": 1,
        "aligned_intervals_count": None,
        "direction": None,
        "four_of_five_observed": False,
        "mega_trend_unanimous": False,
    }
    frames, trend = p.project_inventory(inventory)
    assert frames.five.vote == 1 and trend.substantiated_count == 1
    assert frames.minute.source_bar_close_utc is None
    assert "original-invalid-fiction" not in frames.model_dump_json()
    inventory["inventory_complete"] = False
    inventory["unaccounted_slots"] = ["15m"]
    inventory["substantiated_count"] = None
    _, trend = p.project_inventory(inventory)
    assert trend.inventory_complete is False and trend.substantiated_count is None


def test_changed_builder_stage_time_is_a_visible_conflict(tmp_path, monkeypatch):
    out, state = tmp_path / "out", tmp_path / "state"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    fixture = _fixture()
    source = dict(
        symbol="FQZZ",
        side="BUY",
        grand_rank=1,
        exchange="NYSE",
        last_price=10.0,
        natr_pct=0.015,
        volume_breakpoint={"extreme_early_vol_breakpoint": True},
    )

    def build():
        preview = p.ranked_preview(
            source,
            fixture.rows[0],
            alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
            disposition="DIAGNOSTIC",
            session="PRE_MARKET",
            venue="IBKR",
            profile="IBKR_PAPER_4002",
            macro=0,
            compute_event_id=rc.compute_tv_alert_event_id,
        )
        assert preview is not None
        return preview

    original = build()
    monkeypatch.setattr(p, "monotonic_ns", lambda: 1)
    monkeypatch.setattr(p, "_wall_now", lambda: fixture.instant)
    with p.publisher_ledger(out, state) as db:
        first = replace(fixture, previews=[original])
        stamp, _ = p._write_tick(
            db, out, lambda: first, prepared_event_ids=[v["event_id"] for v in first.previews]
        )
        regenerated = build()
        assert original["event_id"] == regenerated["event_id"]
        assert {
            key
            for key, value in original["payload"].items()
            if value != regenerated["payload"][key]
        } == {"staged_at_utc"}
        altered = replace(fixture, previews=[regenerated])
        rejected = p._alert_document(db, altered, first, stamp)
        assert rejected["counts"]["suppressed_payload_changed"] == 1
        assert rejected["alerts"] == []
        retry = p._alert_document(db, first, first, stamp)
        assert retry["alerts"] == [original]


@pytest.mark.parametrize(
    ("alert_type", "directional_votes", "own_trigger", "authorised", "expected"),
    [
        ("EARLY_EXTREME_VOL_BREAKPOINT", 4, True, True, True),
        ("EARLY_EXTREME_VOL_BREAKPOINT", 4, False, False, False),
        ("EARLY_EXTREME_VOL_BREAKPOINT", 4, True, False, False),
        ("MEGA_TREND_MTF_UNANIMOUS", 5, True, True, True),
        ("MEGA_TREND_MTF_UNANIMOUS", 4, True, True, False),
    ],
)
def test_event_specific_entry_on_ranked_row(
    alert_type, directional_votes, own_trigger, authorised, expected
):
    fixture = _fixture()
    row = fixture.rows[0].model_dump(by_alias=True)
    if directional_votes == 4:
        row["timeframes"]["15m"].update(vote=0, source_vote=0)
        row["meta_trend"].update(
            aligned_intervals_count=4, mega_trend_tier="STRONG_4_OF_5_MEGA_TREND"
        )
    row = p.MetaRow.model_validate(row)
    candidate = dict(
        symbol="FQZZ",
        side="BUY",
        grand_rank=1,
        exchange="NYSE",
        last_price=10.0,
        natr_pct=0.015,
        volume_breakpoint={"extreme_early_vol_breakpoint": own_trigger},
    )
    preview = p.ranked_preview(
        candidate,
        row,
        alert_type=alert_type,
        disposition="ENTRY",
        session="PRE_MARKET",
        venue="IBKR",
        profile="IBKR_PAPER_4002",
        macro=0,
        compute_event_id=rc.compute_tv_alert_event_id,
    )
    qualified = p.CalibrationSide.model_validate(
        dict(
            status="QUALIFIED",
            reason=None,
            evidence_id="fictional",
            evidence_sha256="a" * 64,
            data_cutoff_date="2025-12-15",
            qualified_count=1,
            cohort_count=15,
        )
    )
    now = replace(
        fixture,
        rows=[row],
        calibration=fixture.calibration.model_copy(update={"LONG": qualified}),
        unanimous_entry_sides=frozenset({("FQZZ", "LONG")})
        if directional_votes == 5 and authorised
        else frozenset(),
        previews=[preview] if preview else [],
        authorized_entries=frozenset({preview["event_id"]})
        if authorised and preview
        else frozenset(),
    )
    with p.duckdb.connect(":memory:") as db:
        db.execute(p.LEDGER_SCHEMA)
        doc = p._alert_document(db, now, now, now.instant.isoformat(timespec="microseconds"))
    assert bool(doc["alerts"]) == expected


@pytest.mark.parametrize(
    "line",
    [61, 64, 66, 69, 84, 153, 185, 194, 197, 201, 205],
    ids=[
        "61-max-source-age",
        "64-age-without-scan",
        "66-current-without-scan",
        "69-age-on-future-scan",
        "84-premature-stale",
        "153-close-after-publication",
        "185-duplicate-event",
        "194-event-hash",
        "197-close-milliseconds",
        "201-wire-identity",
        "205-alert-after-scan",
    ],
)
def test_decision17_named_frozen_mutation(line):
    """Individually break the eleven inherited checks of mutation-check-output.txt."""
    frame = _fixture()
    with p.duckdb.connect(":memory:") as db:
        db.execute(p.LEDGER_SCHEMA)
        doc = p._alert_document(db, frame, frame, frame.publisher_clock.wall_utc)
    model = p.AlertManifest
    if line < 180:
        doc = p._meta_document(frame)
        model = p.MetaManifest
    source = doc["source_scan"]
    if line == 61:
        source["max_source_age_secs"] = 181
    elif line in (64, 66):
        source["scan_generated_at_utc"] = None
        if line == 64:
            source.update(
                ranking_status="UNAVAILABLE_MISSING", unavailable_reason="UNAVAILABLE_MISSING"
            )
            doc.update(
                rows=[],
                counts=dict(rows=0, eligible=0, eligible_disarmed=0, unavailable=0, disarmed=0),
            )
        else:
            source["source_age_secs"] = None
    elif line == 69:
        source.update(
            scan_generated_at_utc="2026-01-02T14:00:02+00:00",
            ranking_status="UNAVAILABLE_INVALID",
            unavailable_reason="UNAVAILABLE_INVALID",
        )
        doc.update(
            rows=[], counts=dict(rows=0, eligible=0, eligible_disarmed=0, unavailable=0, disarmed=0)
        )
    elif line == 84:
        source.update(ranking_status="UNAVAILABLE_STALE", unavailable_reason="UNAVAILABLE_STALE")
        doc.update(
            rows=[], counts=dict(rows=0, eligible=0, eligible_disarmed=0, unavailable=0, disarmed=0)
        )
    elif line == 153:
        doc["rows"][0]["timeframes"]["1m"]["bar_close_utc"] = "2026-01-02T14:01:00+00:00"
    elif line == 185:
        doc["alerts"].append(dict(doc["alerts"][0]))
        doc["counts"]["alerts"] += 1
        doc["counts"]["by_alert_type"][doc["alerts"][0]["alert_type"]] += 1
    elif line == 194:
        doc["alerts"][0]["event_id"] = "0" * 64
    elif line == 197:
        doc["alerts"][0]["bar_close_utc"] = "2026-01-02T13:59:00+00:00"
    elif line == 201:
        doc["alerts"][0]["payload"]["symbol"] = "FXZA"
    elif line == 205:
        source.update(scan_generated_at_utc="2026-01-02T13:59:59+00:00", source_age_secs=2)
    with pytest.raises(ValueError):
        model.model_validate(doc)


def test_retained_diagnostic_requires_explicit_fixture_switch():
    frame = _fixture()
    frame = replace(frame, diagnostic_fixture_enabled=False)
    with p.duckdb.connect(":memory:") as db:
        db.execute(p.LEDGER_SCHEMA)
        doc = p._alert_document(db, frame, frame, frame.publisher_clock.wall_utc)
    assert doc["alerts"] == [] and doc["counts"]["suppressed_unavailable"] == 2


def test_free_form_annotation_validates_on_legacy_wire_and_is_refused_in_preview():
    frame = _fixture()
    original = frame.previews[0]
    raw = dict(original["payload"], momentum_trigger_reason={"reason": [{"annotation": "fiction"}]})
    p.TvAlertV1.model_validate(raw)
    with pytest.raises(ValueError, match="governance annotation"):
        p.Preview.model_validate(dict(original, payload=raw))


def test_exact_wire_symbol_before_publication_and_after_readback(tmp_path, monkeypatch):
    import json

    out, state = tmp_path / "out", tmp_path / "state"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    frame = _fixture()
    event = frame.previews[0]
    assert event["symbol"] == event["payload"]["symbol"] == "FQZZ"
    wrong = {**event, "payload": {**event["payload"], "symbol": "fqzz"}}
    with pytest.raises(ValueError, match="wire symbol"):
        p.Preview.model_validate(wrong)

    def publish(frame, candidate):
        monkeypatch.setattr(p, "_wall_now", lambda: frame.instant)
        observation = replace(frame, previews=[candidate])
        return p.publish_generation(
            out=out,
            state=state,
            movers=tmp_path / "scan",
            ranking=None,
            release=tmp_path,
            calibration=None,
            calibration_sha256=None,
            prepared_event_ids=[candidate["event_id"]],
            prepare=lambda generation, release: (frame.publisher_digest, lambda: observation),
        )

    monkeypatch.setattr(p, "monotonic_ns", lambda: 1)
    with pytest.raises(ValueError, match="wire symbol"):
        publish(frame, wrong)
    assert not (out / p.ALERT_FILE).exists()
    receipt_path = out / (p.ALERT_FILE + ".receipt.json")
    assert not receipt_path.exists()
    with p.publisher_ledger(out, state) as db:
        assert db.execute("select count(*) from tv_alert_events").fetchone() == (0,)
        assert db.execute(
            "select count(*) from tv_publications where output=?", [p.ALERT_FILE]
        ).fetchone() == (0,)
        assert db.execute(
            "select count(*) from tv_publication_receipts where output=?", [p.ALERT_FILE]
        ).fetchone() == (0,)

    assert publish(_next_tick(frame), event)[2] == "pass"
    raw = (out / p.ALERT_FILE).read_bytes()
    manifest = json.loads(raw)
    assert manifest["alerts"] == [event]
    assert p._json_bytes(manifest["alerts"][0]["payload"]) == p._json_bytes(event["payload"])
    receipt = json.loads(receipt_path.read_bytes())
    assert receipt["document_sha256"] == receipt["readback_sha256"] == p._sha(raw)

    # Readback must also reject pre-existing malformed bytes, even when their digest matches.
    bad_bytes = p._json_bytes({**manifest, "alerts": [wrong]})
    recovered = tmp_path / "recovery"
    recovered.mkdir(mode=0o700)
    (recovered / p.ALERT_FILE).write_bytes(bad_bytes)
    proof = {**receipt, "document_sha256": p._sha(bad_bytes), "byte_length": len(bad_bytes)}
    with p.publisher_ledger(out, state) as db:
        with pytest.raises(ValueError, match="wire symbol"):
            p._confirm(db, recovered, proof, mode="NEXT_TICK")
        assert db.execute("select event_id from tv_alert_events").fetchall() == [
            (event["event_id"],)
        ]
    assert not (recovered / receipt_path.name).exists()
