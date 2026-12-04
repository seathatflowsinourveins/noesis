"""Release-independent original-fiction preview and retry controls."""

from dataclasses import replace

import pytest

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
    clock = p.PublisherClock(
        boot_id_sha256=digest,
        wall_unix_ns=(millis + 1000) * 1000000,
        boottime_before_ns=10**9,
        boottime_after_ns=10**9 + 1,
        clock_resolution_ns=1,
    )
    previews = []
    for typ, event_id in (
        ("EARLY_EXTREME_VOL_BREAKPOINT", "5" * 64),
        ("MEGA_TREND_MTF_UNANIMOUS", "6" * 64),
    ):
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
        publisher_digest=digest,
        producer_clock={"timebase_id": "fictional"},
        freshness=dict(
            available=True,
            verdict="AVAILABLE",
            ceiling_us=180000000,
            lower_bound_us=999999,
            upper_bound_us=1000001,
        ),
        rows=[row],
        disarmed=frozenset(),
        darkpool_symbols=("NYSE:FQZZ",),
        previews=previews,
        authorized_entries=frozenset(),
    )


def test_two_diagnostics_preserve_first_time_and_refuse_payload_change(tmp_path):
    out, state = tmp_path / "out", tmp_path / "state"
    for d in (out, state):
        d.mkdir(mode=0o700)
    frame = _fixture()
    with p.publisher_ledger(out, state) as db:
        stamp, result = p._write_tick(db, out, lambda: frame)
        assert result == "pass"
        newer = replace(
            frame,
            publisher_clock=frame.publisher_clock.model_copy(
                update={"wall_unix_ns": frame.publisher_clock.wall_unix_ns + 10**9}
            ),
        )
        a, b = frame.previews
        changed = dict(b, payload={**b["payload"], "limit_collar_bps": 9})
        retry = replace(newer, previews=[a, changed])
        p._write_tick(db, out, lambda: retry)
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
            compute_event_id=lambda **fields: "a" * 64,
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
    _, trend = p.project_inventory(inventory)
    assert trend.inventory_complete is False and trend.substantiated_count is None


def test_changed_builder_stage_time_is_a_visible_conflict(tmp_path):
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
            compute_event_id=lambda **fields: "1" * 64,
        )
        assert preview is not None
        return preview

    original = build()
    with p.publisher_ledger(out, state) as db:
        first = replace(fixture, previews=[original])
        stamp, _ = p._write_tick(db, out, lambda: first)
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
        compute_event_id=lambda **fields: "1" * 64,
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
        previews=[preview] if preview else [],
        authorized_entries=frozenset({"1" * 64}) if authorised else frozenset(),
    )
    with p.duckdb.connect(":memory:") as db:
        db.execute(p.LEDGER_SCHEMA)
        doc = p._alert_document(db, now, now, now.instant.isoformat(timespec="microseconds"))
    assert bool(doc["alerts"]) == expected
