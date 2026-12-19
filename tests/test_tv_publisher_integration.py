"""Original fictional scans exercising the versioned Stage-400 import and ranked wire producer."""

import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from tier0_sota.live import ranking_contract as rc
from tier0_sota.tv import publisher as p

SYMBOL = "FTVZ"
INSTANT = datetime(2026, 2, 4, 15, 0, tzinfo=UTC)
CLOSE = INSTANT.isoformat()
DIGEST = "e" * 64
BOOT = "fictional-private-boot"


def _sample(seconds) -> dict[str, Any]:
    return dict(
        wall_utc=(INSTANT + timedelta(seconds=seconds)).isoformat(timespec="microseconds"),
        boot_id=BOOT,
        boottime_ns=10**12 + seconds * 10**9,
        monotonic_ns=10**12 + seconds * 10**9,
        clock_resolution_us=1,
        read_host_clock=False,
    )


def _observer(seconds=1):
    sample = _sample(seconds)
    sample["read_host_clock"] = True
    observed = rc.capture_observer_clock_evidence(**sample)
    clock = p.ClockBracket(
        boottime_before_ns=observed["boottime_ns"] - 20,
        boottime_after_ns=observed["boottime_ns"] + 20,
    )
    return clock, observed


def _scan(path, *, digest=None, four=False, trigger=True, entitled=True):
    digest = digest or DIGEST
    scan_id = rc.build_scan_id(CLOSE, digest)
    slots = {}
    for interval in rc.INTRADAY_TIMEFRAME_SLOTS:
        slots[interval] = dict(
            interval=interval,
            bar_state="CLOSED",
            bar_complete=True,
            bar_close_utc=CLOSE,
            vote=0 if four and interval == "15m" else 1,
            source_ref=f"fixture:{interval}:slot",
            producer_finality=dict(
                attested=True,
                finality_source="exchange_consolidated_final_bar",
                symbol=SYMBOL,
                interval=interval,
                bar_close_utc=CLOSE,
                scan_id=scan_id,
            ),
        )
    prior = "2026-02-04T01:00:00+00:00"
    slots["1D"] = dict(
        interval="1D",
        vote=1,
        prior_bar_state="CLOSED",
        prior_close_utc=prior,
        prior_session_date="2026-02-03",
        current_session_date="2026-02-04",
        current_bar_state="PENDING",
        current_session_1m_bar_close_utc=CLOSE,
        source_ref="fixture:prior-close",
        producer_finality=dict(
            attested=True,
            finality_source="exchange_session_close",
            symbol=SYMBOL,
            interval="1D",
            prior_close_utc=prior,
            scan_id=scan_id,
        ),
    )
    candidate = dict(
        symbol=SYMBOL,
        exchange="NYSE",
        grand_rank=1,
        side="BUY",
        last_price=17.0,
        natr_pct=0.01,
        mtf_bar_slots=slots,
        volume_breakpoint={"extreme_early_vol_breakpoint": trigger},
        unusual_volume_buildup=True,
        scan_code_digest=digest,
    )
    shared = dict(
        generated_at_utc=CLOSE,
        scan_code_digest=digest,
        scan_clock_evidence=rc.capture_scan_clock_evidence(
            generated_at_utc=CLOSE, scan_code_digest=digest, **_sample(0)
        ),
    )
    ranking = dict(
        **shared,
        schema_version=rc.GRAND_MARKET_RANKING_SCHEMA,
        active_session="RTH",
        universe_scanned=1,
        risk_kernel_sha256=rc.RISK_KERNEL_SHA256,
        paper_only=True,
        live_execution_enabled=False,
        disarmed_candidates=[],
        disarmed_symbols=[],
        top_candidates=[candidate],
        macro_regime=0,
    )
    movers = dict(
        **shared,
        schema_version=rc.WHOLE_MARKET_MOVERS_SCHEMA,
        grand_market_ranking=ranking,
        market_data_feed="sip",
        feed_sources=["alpaca_sip"] if entitled else [],
        market_data_budgeter={"max_rpm": 1000},
        full_market_sweep_summary={"universe_scanned": 1},
        entries=[
            {
                "symbol": SYMBOL,
                "exchange": "NYSE",
                "unusual_volume_buildup": True,
                "extreme_mover_eligible": True,
            }
        ],
    )
    path.write_text(json.dumps(movers))
    return candidate


def _calibration(path):
    pin = dict(
        schema_version="tier0.calibration-pin.synthetic.v1",
        evidence_id="fixture/ranking-prior",
        data_cutoff_date="2025-12-29",
        fit_end_exclusive_utc="2025-12-30T00:00:00+00:00",
        cohorts=[
            dict(
                direction=side,
                kind="fixture",
                session="RTH",
                quality_tier=f"fiction-{i:02}",
                qualified=(i == 2 and side == "LONG"),
            )
            for side in ("LONG", "SHORT")
            for i in range(15)
        ],
    )
    raw = json.dumps(pin).encode()
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


@pytest.mark.parametrize(
    ("four", "trigger", "entitled", "event_type", "expected"),
    [
        (True, True, True, "EARLY_EXTREME_VOL_BREAKPOINT", True),
        (True, False, True, "EARLY_EXTREME_VOL_BREAKPOINT", False),
        (True, True, True, "MEGA_TREND_MTF_UNANIMOUS", False),
        (False, True, True, "MEGA_TREND_MTF_UNANIMOUS", True),
        (False, True, False, "MEGA_TREND_MTF_UNANIMOUS", False),
    ],
)
def test_bound_fixture_intent_uses_real_gate(
    tmp_path, monkeypatch, frozen_release, four, trigger, entitled, event_type, expected
):
    movers, cal = tmp_path / "movers", tmp_path / "calibration"
    candidate = _scan(movers, four=four, trigger=trigger, entitled=entitled)
    gen = p.Generation.read(movers, None, cal, _calibration(cal))
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer())
    assert gen.embedded is not None and gen.embedded["top_candidates"] == [candidate]
    shared = rc.evaluate_shared_ranking_gate(
        **gen.gate_arguments(observed_clock=_observer()[1], release=frozen_release[0])
    )
    evidence = shared["rows"][0]
    assert evidence["eligible"] is True
    assert shared["acquisition_evidence"]["entitled_source_present"] is entitled
    assert evidence["entry_authorized_by_side"]["LONG"] is (not four and entitled)
    if not entitled:
        with pytest.raises(p.PublicationFailure, match="evaluation"):
            p._generation_evaluator(gen, DIGEST, frozen_release[0], gates=rc)()
        return
    evaluation = p._generation_evaluator(gen, DIGEST, frozen_release[0], gates=rc)()
    assert evaluation.candidate_provider_bound is True
    matched_previews = [pr for pr in evaluation.previews if pr["alert_type"] == event_type]
    assert bool(matched_previews) is expected
    if expected:
        assert matched_previews[0]["event_id"] in evaluation.authorized_entries
    else:
        assert all(pr["event_id"] not in evaluation.authorized_entries for pr in matched_previews)
    row = evaluation.rows[0]
    assert row.meta_trend.aligned_intervals_count == (4 if four else 5)
    assert evaluation.calibration.LONG.status == "QUALIFIED"
    # This fixture explicitly binds its paper intent to this retained ranked row and verified bar.
    preview = p.ranked_preview(
        candidate,
        row,
        alert_type=event_type,
        disposition="ENTRY",
        session="RTH",
        venue="IBKR",
        profile="IBKR_PAPER_4002",
        macro=0,
        compute_event_id=rc.compute_tv_alert_event_id,
    )
    if preview is None:
        assert not expected
        return
    authorized = (
        event_type != "MEGA_TREND_MTF_UNANIMOUS" or evidence["entry_authorized_by_side"]["LONG"]
    )
    bound = replace(
        evaluation,
        previews=(preview,),
        authorized_entries=frozenset([preview["event_id"]]) if authorized else frozenset(),
    )
    with p.duckdb.connect(":memory:") as db:
        db.execute(p.LEDGER_SCHEMA)
        doc = p._alert_document(db, bound, bound, bound.instant.isoformat(timespec="microseconds"))
    assert bool(doc["alerts"]) is expected
    assert doc["evidence_class"] == "SCHEMA_VALID_PREVIEW"


@pytest.fixture(scope="module")
def frozen_release(tmp_path_factory):
    import shutil
    from pathlib import Path

    from tier0_sota.live.stage_manifest import resolve_running_code_root

    release = tmp_path_factory.mktemp("private-fixture-release")
    shutil.copytree(
        Path(resolve_running_code_root()) / "src",
        release / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    records = [
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(release).as_posix()}"
        for path in sorted((release / "src").rglob("*"))
        if path.is_file()
    ]
    body = "\n".join(records) + "\n"
    digest = hashlib.sha256(body.encode()).hexdigest()
    (release / "RELEASE_MANIFEST.sha256").write_text(
        f"# tier0-live-release v1\n# files_sha256={digest}\n" + body
    )
    assert rc.verify_release_code_digest(release_dir=release) == (digest, None)
    return release, digest


@pytest.fixture(autouse=True)
def matching_scan_digest(monkeypatch, frozen_release):
    monkeypatch.setattr(p, "monotonic_ns", lambda: 1)
    monkeypatch.setitem(globals(), "DIGEST", frozen_release[1])
    sample = _observer

    def observed(seconds=1):
        bracket, clock = sample(seconds)
        monkeypatch.setattr(p, "_wall_now", lambda: datetime.fromisoformat(clock["wall_utc"]))
        return bracket, clock

    monkeypatch.setitem(globals(), "_observer", observed)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("current", None),
        ("origin", "UNAVAILABLE_INVALID"),
        ("missing", "UNAVAILABLE_MISSING"),
        ("no_embedded", "UNAVAILABLE_MISSING"),
        ("invalid_movers", "UNAVAILABLE_INVALID"),
        ("missing_separate", "UNAVAILABLE_MISSING"),
        ("invalid_separate", "UNAVAILABLE_INVALID"),
        ("matching_separate", None),
        ("mismatch_no_clock", "UNAVAILABLE_CLOCK_UNVERIFIED"),
        ("future", "UNAVAILABLE_INVALID"),
        ("future_straddled", "UNAVAILABLE_CLOCK_UNVERIFIED"),
        ("elapsed_unverified", "UNAVAILABLE_CLOCK_UNVERIFIED"),
        ("clock", "UNAVAILABLE_CLOCK_UNVERIFIED"),
        ("malformed_clock", "UNAVAILABLE_CLOCK_UNVERIFIED"),
        ("mixed", "UNAVAILABLE_INVALID"),
        ("different_instant", "UNAVAILABLE_INVALID"),
        ("no_offset", "UNAVAILABLE_INVALID"),
        ("equivalent_utc", None),
        ("source_zulu", None),
        ("scan_digest", "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"),
        ("invalid_symbol", None),
        ("stale", "UNAVAILABLE_STALE"),
        ("release", "UNAVAILABLE_PUBLISHER_DIGEST_MISMATCH"),
    ],
)
def test_command_reports_only_complete_receipted_result(
    tmp_path, monkeypatch, capsys, frozen_release, case, reason
):
    release, digest = frozen_release
    out, state = tmp_path / "runtime", tmp_path / "state"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    movers = tmp_path / "scan.json"
    _scan(movers, digest=digest, entitled=case != "origin")
    argv = [
        "publish",
        "--out-dir",
        str(out),
        "--state-dir",
        str(state),
        "--movers",
        str(movers),
        "--release-dir",
        str(release if case != "release" else tmp_path),
    ]
    parsed = json.loads(movers.read_bytes())
    if case == "mismatch_no_clock":
        _scan(movers, digest="d" * 64)
        parsed = json.loads(movers.read_bytes())
    if case in (
        "no_embedded",
        "invalid_movers",
        "missing_separate",
        "invalid_separate",
        "matching_separate",
    ):
        standalone = tmp_path / "rank.json"
        argv += ["--ranking", str(standalone)]
        if case != "missing_separate":
            standalone.write_text(
                "null" if case == "invalid_separate" else json.dumps(parsed["grand_market_ranking"])
            )
        if case == "no_embedded":
            parsed.pop("grand_market_ranking")
            movers.write_text(json.dumps(parsed))
        elif case == "invalid_movers":
            movers.write_text("[]")
    if case in ("future", "future_straddled"):
        parsed["grand_market_ranking"]["top_candidates"][0]["mtf_bar_slots"] = {}
        movers.write_text(json.dumps(parsed))
    bound = dict(
        relative_error_bound_us=1_000_000,
        bound_provenance="paired-reference-measurement",
        bound_measured_at_utc=(INSTANT - timedelta(seconds=10)).isoformat(),
        bound_valid_for_seconds=60,
        clock_resolution_us=0,
    )
    if case == "future_straddled":
        for doc in (parsed, parsed["grand_market_ranking"]):
            doc["scan_clock_evidence"].update(
                bound,
                boot_id="fictional-second-boot",
                timebase_id="linux-boottime:fictional-second-boot",
            )
        movers.write_text(json.dumps(parsed))
    if case in ("clock", "mismatch_no_clock", "elapsed_unverified"):
        parsed.pop("scan_clock_evidence")
        parsed["grand_market_ranking"].pop("scan_clock_evidence")
        movers.write_text(json.dumps(parsed))
    if case == "malformed_clock":
        parsed["scan_clock_evidence"] = "fictional malformed clock"
        parsed["grand_market_ranking"]["scan_clock_evidence"] = "fictional malformed clock"
        movers.write_text(json.dumps(parsed))
    if case == "invalid_symbol":
        parsed["entries"].append(
            {"symbol": "fictional invalid symbol", "extreme_mover_eligible": True}
        )
        movers.write_text(json.dumps(parsed))
    if case == "missing":
        movers.unlink()
    if case in ("different_instant", "no_offset", "equivalent_utc"):
        parsed["generated_at_utc"] = {
            "different_instant": (INSTANT + timedelta(microseconds=1)).isoformat(),
            "no_offset": INSTANT.replace(tzinfo=None).isoformat(),
            "equivalent_utc": CLOSE.replace("+00:00", "Z"),
        }[case]
        movers.write_text(json.dumps(parsed))
    if case == "source_zulu":
        for doc in (parsed, parsed["grand_market_ranking"]):
            doc["generated_at_utc"] = CLOSE.replace("+00:00", "Z")
            doc["scan_clock_evidence"]["generated_at_utc"] = doc["generated_at_utc"]
        movers.write_text(json.dumps(parsed))
    if case == "scan_digest":
        _scan(movers, digest="d" * 64)
    if case == "mixed":
        standalone = tmp_path / "rank.json"
        standalone.write_text(
            json.dumps({**parsed["grand_market_ranking"], "changed_fictional_field": True})
        )
        argv += ["--ranking", str(standalone)]
    start = (
        200
        if case in ("stale", "elapsed_unverified")
        else -1
        if case in ("future", "future_straddled")
        else 1
    )
    samples = iter((start, start if start < 0 else start + 1))

    def capture(gates):
        bracket, observed = _observer(next(samples))
        if case == "future_straddled":
            observed.update(bound)
        return bracket, observed

    monkeypatch.setattr(p, "_capture_publication_clock", capture)
    before = set(tmp_path.rglob("*"))
    if case in ("origin", "release", "malformed_clock"):
        assert p.main(argv) == 1
        assert capsys.readouterr().out.split() == (
            [digest, "-", "failed", "evaluation"]
            if case in ("origin", "malformed_clock")
            else ["-", "-", "failed", "release-unverified"]
        )
        assert list(out.iterdir()) == []
        return
    assert p.main(argv) == 0
    created = set(tmp_path.rglob("*")) - before
    assert all(path.is_relative_to(out) or path.is_relative_to(state) for path in created)
    lines = capsys.readouterr()
    result = lines.out.strip().split()
    assert result == [
        digest,
        (INSTANT + timedelta(seconds=start)).isoformat(timespec="microseconds"),
        "unavailable" if reason else "pass",
    ]
    assert not lines.err
    receipts = [
        p.PublicationReceipt.model_validate_json((out / (name + ".receipt.json")).read_bytes())
        for name in p.OUTPUTS
    ]
    assert all(r.confirmed_by == "SAME_TICK" and r.unavailable_reason == reason for r in receipts)
    if case in ("missing", "invalid_movers", "no_embedded", "missing_separate", "invalid_separate"):
        assert all(
            r.source_freshness is None
            and r.acquisition_evidence is None
            and r.source_scan.ranking_source is None
            and r.source_scan.ranking_file_sha256 is None
            for r in receipts
        )
    if case in ("mixed", "matching_separate"):
        assert all(
            r.source_scan.ranking_source == "STANDALONE"
            and r.source_scan.ranking_file_sha256
            == hashlib.sha256((tmp_path / "rank.json").read_bytes()).hexdigest()
            for r in receipts
        )
    if case in ("future", "future_straddled"):
        assert all(r.source_age_secs is None for r in receipts)
    if case == "future_straddled":
        assert receipts[0].source_freshness is not None
        assert (
            receipts[0].source_freshness.lower_bound_us,
            receipts[0].source_freshness.upper_bound_us,
        ) == (-3_000_000, 1_000_000)
    if case == "elapsed_unverified":
        assert receipts[0].source_age_secs == 200
    preview = p.AlertManifest.model_validate_json((out / p.ALERT_FILE).read_bytes())
    assert preview.alerts == [] and preview.evidence_class == "SCHEMA_VALID_PREVIEW"
    payload = p.DisplayPayload.model_validate_json((out / p.PAYLOAD_FILE).read_bytes())
    assert bool(payload.sections[2].members) == (reason is None)
    assert bool(payload.sections[3].members) == (reason is None)
    if case == "source_zulu":
        assert preview.source_scan.scan_generated_at_utc == CLOSE
        assert (
            preview.source_scan.source_file_sha256
            == hashlib.sha256(movers.read_bytes()).hexdigest()
        )
    if case == "invalid_symbol":
        manifest = p.MetaManifest.model_validate_json((out / p.META_FILE).read_bytes())
        assert [(r.symbol, r.eligible) for r in manifest.rows] == [(SYMBOL, True)]
    assert len(list(out.iterdir())) == 8
    (latest,) = (state / "snapshots").iterdir()
    assert len(list(latest.glob("*.parquet"))) == 6
    assert list(samples) == []


@pytest.mark.parametrize(
    ("only_five", "forged_minute", "expected_count"),
    [(False, False, 0), (True, False, 1), (False, True, 0)],
)
def test_attributable_slot_controls_on_actual_gate(
    tmp_path, monkeypatch, frozen_release, only_five, forged_minute, expected_count
):
    path = tmp_path / "fictional-scan"
    _scan(path)
    scan = json.loads(path.read_bytes())
    candidate = scan["grand_market_ranking"]["top_candidates"][0]
    slots = candidate["mtf_bar_slots"]
    for label, slot in slots.items():
        if label == "5m" and only_five:
            continue
        slot.pop("producer_finality")
        if label == "1m" and forged_minute:
            slot["bar_complete"] = True
            slot["finality_attested"] = True
            slot["source_ref"] = "fixture:closed-minute-claim"
    path.write_text(json.dumps(scan))
    gen = p.Generation.read(path, None, None, None)
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer())
    evaluation = p._generation_evaluator(gen, DIGEST, frozen_release[0], gates=rc)()
    row = evaluation.rows[0]
    assert row.meta_trend.inventory_complete
    assert row.meta_trend.substantiated_count == expected_count
    assert row.meta_trend.status == "UNAVAILABLE"
    assert row.timeframes.minute.vote is None
    assert row.timeframes.daily.vote is None
    assert not evaluation.authorized_entries


def test_complete_read_uses_the_same_publication_clock_and_reports_content_age(
    tmp_path, monkeypatch, frozen_release
):
    movers = tmp_path / "fictional-scan"
    _scan(movers)
    gen = p.Generation.read(movers, None, None, None)
    ranking = gen.embedded
    assert ranking is not None
    source = ranking["scan_clock_evidence"]
    out, state = tmp_path / "runtime", tmp_path / "durable"
    for d in (out, state):
        d.mkdir(mode=0o700)
    meta, alert = _observer(170), _observer(171)
    samples = iter((meta, alert))

    def capture(gates):
        bracket, clock = next(samples)
        monkeypatch.setattr(p, "_wall_now", lambda: datetime.fromisoformat(clock["wall_utc"]))
        return bracket, clock

    monkeypatch.setattr(p, "_capture_publication_clock", capture)
    with p.publisher_ledger(out, state) as db:
        stamp, word = p._write_tick(
            db, out, p._generation_evaluator(gen, DIGEST, frozen_release[0], gates=rc)
        )
    assert word == "pass" and stamp == meta[1]["wall_utc"]
    retained = [
        (out / name).read_bytes()
        for name in (
            p.WATCH_FILE,
            p.PAYLOAD_FILE,
            p.WATCH_FILE + ".receipt.json",
            p.PAYLOAD_FILE + ".receipt.json",
        )
    ]
    p.verify_display_bytes(*retained)
    for elapsed, expected in [(20, True), (60, False), (61, False)]:
        reader = _observer(170 + elapsed)[1]
        result = rc.evaluate_two_stage_freshness(
            source_clock=source, publication_clock=meta[1], reader_clock=reader
        )
        assert result["both_available"] is expected
        assert result["content_age_midpoint_us"] == (170 + elapsed) * 1_000_000
        assert (
            p.qualified_freshness(result["publication_freshness"], ceiling_us=60_000_000)
            == "AVAILABLE"
        ) is expected
        assert result["source_freshness"]["upper_bound_us"] < 180_000_000


def test_missing_supplied_calibration_file_has_no_readable_evidence(
    tmp_path, monkeypatch, frozen_release
):
    path = tmp_path / "fixture-scan"
    _scan(path)
    gen = p.Generation.read(path, None, tmp_path / "absent-calibration", "a" * 64)
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer())
    evaluation = p._generation_evaluator(gen, DIGEST, frozen_release[0], gates=rc)()
    assert evaluation.calibration.LONG.reason == "CALIBRATION_EVIDENCE_NOT_SUPPLIED"
    assert evaluation.calibration.SHORT.qualified_count is None


@pytest.mark.parametrize(
    ("stamp_change", "count"),
    [
        ("none", 0),
        ("bare", None),
        ("placeholder", None),
        ("malformed", 0),
    ],
)
def test_stamped_accounting_is_observational(
    tmp_path, monkeypatch, frozen_release, stamp_change, count
):
    path = tmp_path / "fictional-scan"
    _scan(path)
    movers = json.loads(path.read_bytes())
    candidate = movers["grand_market_ranking"]["top_candidates"][0]
    candidate.pop("mtf_bar_slots")
    observed = "fictional-malformed-instant" if stamp_change == "malformed" else CLOSE
    inventory = rc.build_unattested_scanner_bar_inventory(
        symbol=SYMBOL,
        observed_1m_close_utc=observed,
        observed_1m_vote=1,
        scan_id=rc.build_scan_id(CLOSE, DIGEST),
        as_of_utc=CLOSE,
    )
    if stamp_change == "bare":
        inventory["slots"]["15m"] = {}
    elif stamp_change == "placeholder":
        inventory["slots"]["15m"] = {"placeholder": True, "interval": "15m"}
    candidate["mtf_bar_inventory"] = inventory
    path.write_text(json.dumps(movers))
    gen = p.Generation.read(path, None, None, None)
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer())
    evaluation = p._generation_evaluator(gen, DIGEST, frozen_release[0], gates=rc)()
    row = evaluation.rows[0]
    assert row.meta_trend.inventory_complete is (count is not None)
    assert row.meta_trend.substantiated_count == count
    assert row.meta_trend.status == "UNAVAILABLE"
    assert not evaluation.previews
    if stamp_change == "malformed":
        assert row.timeframes.minute.source_bar_close_utc is None
        assert row.timeframes.minute.unavailable_reason == "SOURCE_BAR_CLOSE_INVALID"
        assert observed not in row.model_dump_json()


def test_late_receipt_failure_reports_attempt_identity_and_stops(
    tmp_path, monkeypatch, capsys, frozen_release
):
    release, digest = frozen_release
    out, state = tmp_path / "runtime", tmp_path / "durable"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    scan = tmp_path / "fiction"
    _scan(scan, digest=digest)
    samples = iter((1, 2))
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer(next(samples)))
    replace_visible = p._replace_bytes

    def fail_final_receipt(path, data, **kwargs):
        if path.name == p.PAYLOAD_FILE + ".receipt.json":
            raise OSError("fictional sensitive detail")
        replace_visible(path, data, **kwargs)

    monkeypatch.setattr(p, "_replace_bytes", fail_final_receipt)
    rc_value = p.main(
        [
            "publish",
            "--movers",
            str(scan),
            "--out-dir",
            str(out),
            "--state-dir",
            str(state),
            "--release-dir",
            str(release),
        ]
    )
    assert rc_value != 0
    stream = capsys.readouterr()
    assert stream.out.split() == [
        digest,
        _observer(1)[1]["wall_utc"],
        "failed",
        "no-same-tick-receipt",
    ]
    assert not stream.err
    assert not (state / "latest.json").exists()
    with p.publisher_ledger(out, state) as db:
        assert db.execute("SELECT count(*) FROM tv_publication_receipts").fetchone() == (3,)


@pytest.mark.parametrize(
    "mutation",
    ["qualified", "fifth-key", "malformed-known", "missing-staged-id", "overnight-route"],
)
def test_staged_builder_projects_only_governed_wire_on_publication(
    tmp_path, monkeypatch, frozen_release, mutation
):
    """Fictional explicit ENTRY and paper route, single retained ranked builder result."""
    release, digest = frozen_release
    out, state = tmp_path / "runtime", tmp_path / "durable"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    movers, calibration = tmp_path / "scan", tmp_path / "calibration"
    if mutation == "overnight-route":
        overnight = INSTANT.replace(hour=2)
        monkeypatch.setitem(globals(), "INSTANT", overnight)
        monkeypatch.setitem(globals(), "CLOSE", overnight.isoformat())
    candidate = _scan(movers, digest=digest, four=True)
    if mutation == "overnight-route":
        scan = json.loads(movers.read_bytes())
        scan["grand_market_ranking"]["active_session"] = "OVERNIGHT"
        candidate = scan["grand_market_ranking"]["top_candidates"][0]
        candidate["side"] = "SELL"
        movers.write_text(json.dumps(scan))
    pin = _calibration(calibration)
    builder = p._build_grand_rank_candidate_alert
    original = {}
    allowed_staged = {
        "broker_entry_order",
        "broker_protective_order",
        "market_data_source_policy",
        "protective_order_mechanism",
    }

    def staged(*args, **kwargs):
        record = builder(*args, **kwargs)
        original.update(record["payload"])
        assert allowed_staged <= original.keys()
        if mutation == "malformed-known":
            record["payload"]["broker_entry_order"] = []
        elif mutation == "missing-staged-id":
            record["payload"].pop("alert_id")
        elif mutation == "fifth-key":
            record["payload"]["unapproved_extra_key"] = True
        return record

    monkeypatch.setattr(p, "_build_grand_rank_candidate_alert", staged)
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer())

    def prepare(generation, frozen):
        code, evaluate = p._prepare_publication(generation, frozen)
        at_publication = evaluate()
        preview = p.ranked_preview(
            candidate,
            at_publication.rows[0],
            alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
            disposition="ENTRY",
            session="OVERNIGHT" if mutation == "overnight-route" else "RTH",
            venue="ALPACA",
            profile="ALPACA_PAPER_1000",
            macro=0,
            compute_event_id=rc.compute_tv_alert_event_id,
        )
        assert (preview is None) == (mutation == "overnight-route")
        bound = replace(
            at_publication,
            previews=(preview,) if preview else (),
            authorized_entries=frozenset([preview["event_id"]]) if preview else frozenset(),
            candidate_provider_bound=True,
        )
        return code, lambda: bound

    def publish():
        return p.publish_generation(
            movers=movers,
            ranking=None,
            out=out,
            state=state,
            release=release,
            calibration=calibration,
            calibration_sha256=pin,
            prepare=prepare,
            prepared_event_ids=[]
            if mutation == "overnight-route"
            else [
                rc.compute_tv_alert_event_id(
                    alert_type="EARLY_EXTREME_VOL_BREAKPOINT",
                    symbol=SYMBOL,
                    side="BUY",
                    bar_timeframe="1m",
                    bar_close_utc_ms=(INSTANT - datetime(1970, 1, 1, tzinfo=UTC))
                    // timedelta(milliseconds=1),
                    event_disposition="ENTRY",
                )
            ],
        )

    if mutation not in ("qualified", "overnight-route"):
        with pytest.raises(ValueError):
            publish()
        assert not list(out.iterdir())
        return
    assert publish()[2] == "pass"
    record = json.loads((out / p.ALERT_FILE).read_bytes())
    if mutation == "overnight-route":
        assert (original["venue"], original["venue_profile"]) == ("IBKR", "IBKR_PAPER_4002")
        assert record["alerts"] == []
        assert (
            json.loads((out / (p.ALERT_FILE + ".receipt.json")).read_bytes())[
                "alert_candidate_source"
            ]
            == "BOUND"
        )
        return
    assert (original["venue"], original["venue_profile"]) == ("ALPACA", "ALPACA_PAPER_1000")
    (event,) = record["alerts"]
    wire = {k: v for k, v in original.items() if k not in allowed_staged}
    assert p._json_bytes(event["payload"]) == p._json_bytes(wire)
    assert record["evidence_class"] == "SCHEMA_VALID_PREVIEW"
    assert (
        json.loads((out / (p.ALERT_FILE + ".receipt.json")).read_bytes())["alert_candidate_source"]
        == "BOUND"
    )
    with p.publisher_ledger(out, state) as db:
        assert db.execute("SELECT payload_sha256 FROM tv_alert_publication_events").fetchone() == (
            hashlib.sha256(p._json_bytes(wire)).hexdigest(),
        )


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (-1, "UNAVAILABLE_CLOCK_UNVERIFIED"),
        (181, "UNAVAILABLE_CLOCK_UNVERIFIED"),
        (179, "UNAVAILABLE_CLOCK_UNVERIFIED"),
        (1, "UNAVAILABLE_CLOCK_UNVERIFIED"),
        (182, "UNAVAILABLE_STALE"),
        (-3, "UNAVAILABLE_INVALID"),
        (2, "AVAILABLE"),
        (177, "AVAILABLE"),
    ],
)
def test_b21_native_interval_and_separately_stated_age(
    tmp_path, monkeypatch, frozen_release, seconds, expected
):
    """Two fictional measured endpoints with a total 2 s error bound, no second acquisition."""
    release, digest = frozen_release
    out, state = tmp_path / "runtime", tmp_path / "durable"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    movers = tmp_path / "movers"
    _scan(movers, digest=digest)
    source = json.loads(movers.read_bytes())
    source["grand_market_ranking"]["top_candidates"][0]["mtf_bar_slots"] = {}
    evidence = dict(
        relative_error_bound_us=1_000_000,
        bound_provenance="paired-reference-measurement",
        bound_measured_at_utc=(INSTANT - timedelta(seconds=10)).isoformat(),
        bound_valid_for_seconds=600,
        clock_resolution_us=0,
    )
    for document in (source, source["grand_market_ranking"]):
        document["scan_clock_evidence"].update(
            evidence, boot_id="fictional-clock-b", timebase_id="linux-boottime:fictional-clock-b"
        )
    movers.write_text(json.dumps(source))

    def capture(gates):
        bracket, clock = _observer(seconds)
        clock.update(evidence)
        return bracket, clock

    monkeypatch.setattr(p, "_capture_publication_clock", capture)
    _, _, word = p.publish_generation(
        movers=movers,
        ranking=None,
        calibration=None,
        calibration_sha256=None,
        release=release,
        out=out,
        state=state,
        prepare=p._prepare_publication,
    )
    assert word == ("pass" if expected == "AVAILABLE" else "unavailable")
    for name in p.OUTPUTS:
        receipt = json.loads((out / (name + ".receipt.json")).read_bytes())
        actual = receipt["source_freshness"]
        assert len(actual) == 33 and set(actual) == set(p.SourceFreshness.model_fields)
        assert actual["raw_age_us"] == seconds * 1_000_000
        assert (actual["lower_bound_us"], actual["upper_bound_us"]) == (
            (seconds - 2) * 1_000_000,
            (seconds + 2) * 1_000_000,
        )
        assert actual["verdict"] == expected
        assert receipt["source_age_secs"] == (seconds if seconds >= 0 else None)


@pytest.mark.parametrize("bad_finality", ["self-asserted", "floored-quote", "other-interval"])
def test_b25_refuses_unattributable_close(tmp_path, monkeypatch, frozen_release, bad_finality):
    release, digest = frozen_release
    movers = tmp_path / "movers"
    _scan(movers, digest=digest)
    scan = json.loads(movers.read_bytes())
    minute = scan["grand_market_ranking"]["top_candidates"][0]["mtf_bar_slots"]["1m"]
    if bad_finality == "self-asserted":
        minute.pop("producer_finality")
    elif bad_finality == "floored-quote":
        minute["producer_finality"]["finality_source"] = "floored_quote"
    else:
        minute["producer_finality"]["interval"] = "5m"
    movers.write_text(json.dumps(scan))
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer())
    gen = p.Generation.read(movers, None, None, None)
    _, evaluate = p._prepare_publication(gen, release)
    row = evaluate().rows[0]
    assert (
        row.timeframes.minute.bar_state == "UNAVAILABLE"
        and row.timeframes.minute.bar_close_utc is None
    )
    assert row.timeframes.minute.vote is None and row.meta_trend.mega_trend_tier is None


@pytest.mark.parametrize(
    "mode", ["native", "signed_offset_interval", "corrected_midpoint_radius", "unknown"]
)
def test_native_result_refuses_fabricated_mode_without_measured_evidence(
    tmp_path, monkeypatch, frozen_release, mode
):
    release, digest = frozen_release
    movers = tmp_path / "scan"
    _scan(movers, digest=digest)
    original = rc.evaluate_shared_ranking_gate

    def evaluate(**kwargs):
        assert kwargs["expected_code_digest"] is None and kwargs["release_dir"] == release
        result = original(**kwargs)
        assert result["freshness_result"]["offset_mode"] == "same_timebase"
        if mode != "native":
            result["freshness_result"]["offset_mode"] = mode
        return result

    monkeypatch.setattr(rc, "evaluate_shared_ranking_gate", evaluate)
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer())
    _, bound = p._prepare_publication(p.Generation.read(movers, None, None, None), release)
    if mode == "native":
        assert bound().source.ranking_status == "CURRENT"
    else:
        with pytest.raises(p.PublicationFailure, match="evaluation"):
            bound()


@pytest.mark.parametrize("fault", ["scan", "instant", "reason", "bounds", "counts", "digest"])
def test_invalid_receipt_rejected_before_commit_and_next_tick_recovers(
    tmp_path, monkeypatch, frozen_release, fault
):
    release, digest = frozen_release
    movers = tmp_path / "scan"
    _scan(movers, digest=digest)
    out, state = tmp_path / "out", tmp_path / "state"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer())
    original = p.Evaluation.proof

    def broken(self, *args, **kwargs):
        proof = original(self, *args, **kwargs)
        if fault == "scan":
            proof["producer_clock"]["scan_code_digest"] = "1" * 64
        elif fault == "instant":
            proof["source_freshness"]["observed_wall_utc"] = CLOSE
        elif fault == "reason":
            proof["source_freshness"]["reason"] = "UNAVAILABLE_INVALID"
        elif fault == "bounds":
            proof["source_freshness"]["upper_bound_us"] = -1
        elif fault == "counts":
            proof["meta_trend_counts"]["unavailable"] = 1
        else:
            proof["output_schema_sha256"] = "1" * 64
        return proof

    arguments: dict[str, Any] = dict(
        movers=movers,
        ranking=None,
        out=out,
        state=state,
        release=release,
        calibration=None,
        calibration_sha256=None,
        prepare=p._prepare_publication,
    )
    with monkeypatch.context() as injection:
        injection.setattr(p.Evaluation, "proof", broken)
        with pytest.raises(ValueError):
            p.publish_generation(**arguments)
    assert list(out.iterdir()) == []
    with p.publisher_ledger(out, state) as db:
        assert db.execute("select count(*) from tv_publications").fetchone() == (0,)
        assert db.execute("select count(*) from tv_publication_receipts").fetchone() == (0,)
    assert p.publish_generation(**arguments)[2] == "pass"
    assert all((out / (name + ".receipt.json")).exists() for name in p.OUTPUTS)


@pytest.mark.parametrize(
    ("mode", "seconds", "offset", "allowed"),
    [
        ("signed_offset_interval", 1, 3, True),
        ("corrected_midpoint_radius", 1, 3, True),
        ("signed_offset_interval", -5, 31, False),
        ("corrected_midpoint_radius", 1, 185, False),
    ],
)
def test_genuine_signed_source_keeps_wall_age_and_withholds_unrepresentable(
    tmp_path, monkeypatch, frozen_release, mode, seconds, offset, allowed
):
    release, digest = frozen_release
    out, state = tmp_path / "out", tmp_path / "state"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    movers = tmp_path / "scan"
    _scan(movers, digest=digest)
    # In the reader clock basis the producing instant can be up to 185 seconds earlier.
    # Give this fictional measurement a span covering both translated endpoints.
    evidence: dict[str, Any] = dict(
        bound_evidence_kind=rc.BOUND_KIND_PAIRED_TWO_WAY_EXCHANGE,
        bound_provenance="paired-two-way-exchange:fictional-source",
        bound_record_sha256="3" * 64,
        bound_validity_clock="reader_wall_utc",
        measurement_start_utc=(INSTANT - timedelta(seconds=202)).isoformat(),
        measurement_end_utc=(INSTANT - timedelta(seconds=201)).isoformat(),
        bound_valid_from_utc=(INSTANT - timedelta(seconds=200)).isoformat(),
        bound_valid_until_utc=(INSTANT + timedelta(seconds=10)).isoformat(),
        includes_drift_and_resolution=True,
    )
    if mode == "signed_offset_interval":
        evidence.update(offset_lo_us=offset * 10**6 - 1, offset_hi_us=offset * 10**6 + 1)
    else:
        evidence.update(offset_midpoint_us=offset * 10**6, residual_radius_us=1)

    def sample(gates):
        bracket, stamp = _observer(seconds)
        stamp.update(boot_id="fictional-other", timebase_id="linux-boottime:fictional-other")
        return bracket, stamp

    monkeypatch.setattr(p, "_capture_publication_clock", sample)

    def prepare(gen, folder):
        return digest, p._generation_evaluator(
            gen, digest, folder, gates=rc, offset_evidence=evidence
        )

    args: dict[str, Any] = dict(
        movers=movers,
        ranking=None,
        out=out,
        state=state,
        release=release,
        calibration=None,
        calibration_sha256=None,
        prepare=prepare,
    )
    if allowed:
        assert p.publish_generation(**args)[2] == "pass"
        for name in p.OUTPUTS:
            receipt = json.loads((out / (name + ".receipt.json")).read_bytes())
            assert receipt["source_freshness"]["offset_mode"] == mode
            assert receipt["source_freshness"]["raw_age_us"] == seconds * 10**6
            assert receipt["source_age_secs"] == seconds
            receipt["source_freshness"]["raw_age_us"] += 1
            with pytest.raises(ValueError, match="signed raw"):
                p._pinned_receipt(receipt)
    else:
        with pytest.raises(p.PublicationFailure, match="evaluation"):
            p.publish_generation(**args)
        assert not list(out.iterdir())


@pytest.mark.parametrize(
    ("feed", "sources", "universe", "wanted"),
    [
        ("  fictional  ", ["a", "b"], 3, ("fictional", 2, 3)),
        ("", {}, True, (None, None, None)),
        ("  ", [], -4, (None, 0, None)),
        ("\n\t", None, 0, (None, None, 0)),
        ("\r\n fictional \n", [], 0, ("fictional", 0, 0)),
        (5, None, 3.0, (None, None, None)),
        ("wrong\nline", [], 0, None),
        ("x" * 65, [], 0, None),
    ],
)
def test_acquisition_projection(feed, sources, universe, wanted):
    evidence: dict[str, Any] = dict(
        entitled_source_present=True,
        market_data_feed=feed,
        feed_sources=sources,
        universe_scanned=universe,
    )
    if wanted is None:
        with pytest.raises(ValueError):
            p._acquisition_projection(evidence)
    else:
        actual = p._acquisition_projection(evidence)
        assert (
            actual.market_data_feed,
            actual.feed_sources_count,
            actual.universe_scanned,
        ) == wanted
        assert set(actual.model_dump()) == {
            "market_data_feed",
            "feed_sources_count",
            "universe_scanned",
            "entitled_source_present",
        }


@pytest.mark.parametrize(
    ("name", "invalid"),
    [
        ("missing", None),
        ("extra", "fiction"),
        ("relative_error_bound_us", -1),
        ("bound_provenance", ""),
        ("bound_measured_at_utc", "2026-02-30T00:00:00+00:00"),
    ],
)
def test_supplied_invalid_scan_clock_fails_before_publication(
    tmp_path, monkeypatch, frozen_release, name, invalid
):
    release, digest = frozen_release
    scan = tmp_path / "scan"
    _scan(scan, digest=digest)
    doc = json.loads(scan.read_bytes())
    clock = doc["grand_market_ranking"]["scan_clock_evidence"]
    if name == "missing":
        clock.pop("clock_resolution_us")
    else:
        clock[name] = invalid
    scan.write_text(json.dumps(doc))
    out, state = tmp_path / "out", tmp_path / "state"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer())
    with pytest.raises(p.PublicationFailure, match="evaluation"):
        p.publish_generation(
            movers=scan,
            ranking=None,
            out=out,
            state=state,
            release=release,
            calibration=None,
            calibration_sha256=None,
            prepare=p._prepare_publication,
        )
    assert not list(out.iterdir())
    with p.publisher_ledger(out, state) as db:
        assert db.execute("select count(*) from tv_publications").fetchone() == (0,)


@pytest.mark.parametrize("mode", ["signed_offset_interval", "corrected_midpoint_radius"])
@pytest.mark.parametrize(
    ("basis", "start_us", "end_us", "forge", "outcome"),
    [
        ("reader_wall_utc", 1_000_000, 10_000_000, False, "pass"),
        ("producer_wall_utc", -1_000_000, 4_000_000, False, "pass"),
        ("reader_wall_utc", 3_000_000, 10_000_000, False, "unavailable"),
        ("reader_wall_utc", 2_000_000, 10_000_000, False, "unavailable"),
        ("producer_wall_utc", -1_000_000, 3_000_000, False, "unavailable"),
        ("reader_wall_utc", 3_000_000, 10_000_000, True, "refuse"),
        ("reader_wall_utc", 2_000_000, 10_000_000, True, "refuse"),
        ("producer_wall_utc", -1_000_000, 3_000_000, True, "refuse"),
        ("unsupported", -10_000_000, 10_000_000, True, "refuse"),
    ],
)
def test_signed_validity_on_declared_clock_before_publication(
    tmp_path, monkeypatch, frozen_release, mode, basis, start_us, end_us, forge, outcome
):
    release, digest = frozen_release
    scan = tmp_path / "scan"
    out, state = tmp_path / "out", tmp_path / "state"
    for directory in (out, state):
        directory.mkdir(mode=0o700)
    _scan(scan, digest=digest)

    def instant(microseconds):
        return (INSTANT + timedelta(microseconds=microseconds)).isoformat()

    record = dict(
        bound_evidence_kind=rc.BOUND_KIND_PAIRED_TWO_WAY_EXCHANGE,
        bound_provenance="paired-two-way-exchange:fictional-source",
        bound_record_sha256="3" * 64,
        bound_validity_clock=basis,
        measurement_start_utc=instant(-12_000_000),
        measurement_end_utc=instant(-11_000_000),
        bound_valid_from_utc=instant(start_us),
        bound_valid_until_utc=instant(end_us),
        includes_drift_and_resolution=True,
    )
    if mode == "signed_offset_interval":
        record.update(offset_lo_us=-2_000_001, offset_hi_us=-1_999_999)
    else:
        record.update(offset_midpoint_us=-2_000_000, residual_radius_us=1)

    def capture(gates):
        bracket, stamp = _observer(5)
        stamp.update(boot_id="fictional-other", timebase_id="linux-boottime:fictional-other")
        return bracket, stamp

    monkeypatch.setattr(p, "_capture_publication_clock", capture)
    original = rc.evaluate_shared_ranking_gate
    if forge:

        def altered(**kwargs):
            # A coherent AVAILABLE result from a wider span cannot certify this record.
            wider = dict(
                record,
                bound_validity_clock="reader_wall_utc",
                bound_valid_from_utc=instant(-10_000_000),
                bound_valid_until_utc=instant(10_000_000),
            )
            kwargs["offset_evidence"] = wider
            gate = original(**kwargs)
            fresh = gate["freshness_result"]
            assert fresh["verdict"] == "AVAILABLE"
            fresh.update(
                bound_valid_from_utc=instant(start_us), bound_valid_until_utc=instant(end_us)
            )
            return gate

        monkeypatch.setattr(rc, "evaluate_shared_ranking_gate", altered)

    def prepare(gen, folder):
        return digest, p._generation_evaluator(
            gen, digest, folder, gates=rc, offset_evidence=record
        )

    def publish():
        return p.publish_generation(
            movers=scan,
            ranking=None,
            out=out,
            state=state,
            release=release,
            calibration=None,
            calibration_sha256=None,
            prepare=prepare,
        )

    if outcome == "refuse":
        with pytest.raises(ValueError):
            publish()
        assert not list(out.iterdir())
        with p.publisher_ledger(out, state) as db:
            assert db.execute("select count(*) from tv_publications").fetchone() == (0,)
            assert db.execute("select count(*) from tv_publication_receipts").fetchone() == (0,)
        return

    assert publish()[2] == outcome
    for name in p.OUTPUTS:
        receipt = json.loads((out / (name + ".receipt.json")).read_bytes())
        fresh = receipt["source_freshness"]
        assert receipt["source_age_secs"] == 5.0
        assert (fresh["produced_wall_utc"], fresh["observed_wall_utc"]) == (
            instant(0),
            instant(5_000_000),
        )
        assert fresh["raw_age_us"] == 5_000_000
        if outcome == "pass":
            assert (fresh["offset_mode"], fresh["lower_bound_us"], fresh["upper_bound_us"]) == (
                mode,
                2_999_999,
                3_000_001,
            )
            assert fresh["verdict"] == "AVAILABLE"
            qualified = p.PublicationReceipt.model_validate(receipt)
            with pytest.raises(p.PublicationFailure, match="evaluation"):
                qualified.verify_source_evidence(None)
            fresh["observed_timebase_id"] = "linux-boottime:fictional-unrelated"
            with pytest.raises(ValueError):
                p.PublicationReceipt.model_validate(receipt).verify_source_evidence(record)
        else:
            assert fresh["verdict"] == "UNAVAILABLE_CLOCK_UNVERIFIED"


def _licensed_scan(
    path,
    *,
    digest: str,
    entitlement_ref: str | None = "alpaca-sip-entitled-acct-01",
    entitled: bool = True,
) -> dict[str, Any]:
    scan_id = rc.build_scan_id(CLOSE, digest)
    slots: dict[str, Any] = {}
    for interval in rc.INTRADAY_TIMEFRAME_SLOTS:
        ref = f"alpaca_sip:wave1b:{SYMBOL}:{interval}"
        slots[interval] = {
            "interval": interval,
            "bar_state": "CLOSED",
            "bar_complete": True,
            "bar_close_utc": CLOSE,
            "vote": 1,
            "source_ref": ref,
            "producer_finality": {
                "attested": True,
                "finality_source": "alpaca_sip_bar_close",
                "symbol": SYMBOL,
                "interval": interval,
                "bar_close_utc": CLOSE,
                "scan_id": scan_id,
                "source_ref": ref,
            },
        }
    prior = "2026-02-04T01:00:00+00:00"
    daily_ref = f"alpaca_sip:wave1b:{SYMBOL}:1D:2026-02-03"
    slots["1D"] = {
        "interval": "1D",
        "vote": 1,
        "prior_bar_state": "CLOSED",
        "prior_close_utc": prior,
        "prior_session_date": "2026-02-03",
        "current_session_date": "2026-02-04",
        "current_bar_state": "PENDING",
        "current_session_1m_bar_close_utc": CLOSE,
        "source_ref": daily_ref,
        "producer_finality": {
            "attested": True,
            "finality_source": "alpaca_sip_daily_close",
            "symbol": SYMBOL,
            "interval": "1D",
            "prior_close_utc": prior,
            "scan_id": scan_id,
            "source_ref": daily_ref,
        },
    }
    candidate: dict[str, Any] = {
        "symbol": SYMBOL,
        "exchange": "NYSE",
        "grand_rank": 1,
        "side": "BUY",
        "last_price": 17.0,
        "natr_pct": 0.01,
        "extreme_mover_eligible": True,
        "mtf_bar_slots": slots,
        "volume_breakpoint": {"extreme_early_vol_breakpoint": True},
        "unusual_volume_buildup": True,
        "scan_code_digest": digest,
    }
    shared = {
        "generated_at_utc": CLOSE,
        "scan_code_digest": digest,
        "scan_clock_evidence": rc.capture_scan_clock_evidence(
            generated_at_utc=CLOSE, scan_code_digest=digest, **_sample(0)
        ),
    }
    ranking: dict[str, Any] = {
        **shared,
        "schema_version": rc.GRAND_MARKET_RANKING_SCHEMA,
        "active_session": "RTH",
        "universe_scanned": 1,
        "risk_kernel_sha256": rc.RISK_KERNEL_SHA256,
        "paper_only": True,
        "live_execution_enabled": False,
        "disarmed_candidates": [],
        "disarmed_symbols": [],
        "top_candidates": [candidate],
        "macro_regime": 0,
    }
    movers: dict[str, Any] = {
        **shared,
        "schema_version": rc.WHOLE_MARKET_MOVERS_SCHEMA,
        "grand_market_ranking": ranking,
        "market_data_feed": "sip",
        "feed_sources": ["alpaca_sip", "finra_trf_exchange_d"] if entitled else [],
        "market_data_budgeter": {"max_rpm": 1000},
        "full_market_sweep_summary": {"universe_scanned": 1},
        "entries": [
            {
                "symbol": SYMBOL,
                "exchange": "NYSE",
                "unusual_volume_buildup": True,
                "extreme_mover_eligible": True,
            }
        ],
    }
    if entitlement_ref is not None:
        ranking["entitlement_ref"] = entitlement_ref
        movers["entitlement_ref"] = entitlement_ref
    path.write_text(json.dumps(movers), encoding="utf-8")
    return movers


def _licensed_calibration(path) -> str:
    cohorts: list[dict[str, Any]] = []
    for direction in ("LONG", "SHORT"):
        idx = 0
        for sess in ("PRE_MARKET", "RTH", "AFTER_HOURS"):
            for tier in ("A", "B", "C", "D", "E"):
                cohorts.append(
                    {
                        "cohort_id": f"{direction}|CORE|{sess}|{tier}",
                        "direction": direction,
                        "kind": "CORE",
                        "session": sess,
                        "quality_tier": tier,
                        "qualified": direction == "LONG" and idx == 0,
                    }
                )
                idx += 1
    pin = {
        "schema_version": "tier0.calibration-pin.v1",
        "evidence_id": "cal-wave1b-2026-02-04",
        "data_cutoff_date": "2025-12-29",
        "fit_end_exclusive_utc": "2025-12-30T00:00:00+00:00",
        "cohorts": cohorts,
    }
    raw = json.dumps(pin, sort_keys=True, separators=(",", ":")).encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_wave1b_publisher_decision11_post_hook_stages_and_is_idempotent(
    tmp_path, monkeypatch, frozen_release
):
    from tier0_sota.tv import bridge as tv_bridge

    release, digest = frozen_release
    out, state = tmp_path / "out", tmp_path / "state"
    out.mkdir(mode=0o700)
    state.mkdir(mode=0o700)
    movers = tmp_path / "movers.json"
    cal = tmp_path / "calibration.json"
    _licensed_scan(movers, digest=digest)
    cal_sha = _licensed_calibration(cal)
    primary_stage = tmp_path / "primary_stage"
    primary_stage.mkdir(mode=0o700)
    staged_path = primary_stage / "staged_tv_presets.json"
    intake_db = primary_stage / "tv_decision11_intake.duckdb"
    _, recv_clock = _observer(2)
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer(1))
    monkeypatch.setattr(rc, "verify_release_code_digest", lambda release_dir=None: (digest, None))

    _, _, verdict = p.publish_generation(
        movers=movers,
        ranking=None,
        out=out,
        state=state,
        release=release,
        calibration=cal,
        calibration_sha256=cal_sha,
        prepare=p._prepare_publication,
        decision11_post_hook={
            "staged_path": staged_path,
            "intake_db_path": intake_db,
            "source_kind": "LICENSED_LOCAL",
            "receiver_clock_evidence": recv_clock,
        },
    )
    assert verdict == "pass"
    alert_doc = json.loads((out / p.ALERT_FILE).read_text(encoding="utf-8"))
    assert len(alert_doc["alerts"]) >= 1

    intake_state = tv_bridge.load_decision11_intake_state(intake_db)
    assert len(intake_state["tv_intake_receipts"]) == len(alert_doc["alerts"])
    assert all(r["actionable_preset_emitted"] is True for r in intake_state["tv_intake_receipts"])
    staged_doc = json.loads(staged_path.read_text(encoding="utf-8"))
    assert staged_doc["paper_only"] is True
    assert staged_doc["semi_auto_confirmed"] is False
    assert staged_doc["live_execution_enabled"] is False
    assert len(staged_doc["presets"]) == 1
    assert len(intake_state["tv_intake_receipts"]) == len(alert_doc["alerts"])
    for preset in staged_doc["presets"]:
        assert preset["symbol"] == SYMBOL
        assert preset["qty"] == 1
        assert preset["semi_auto_confirmed"] is False
        contract = staged_doc["preset_contracts_by_alert_id"][preset["alert_id"]]
        assert contract["input_form"] == "tv_decision11_intake"

    # Re-ingesting the identical receipted manifest is strictly idempotent (zero duplicate presets).
    retry = tv_bridge.ingest_decision11_publisher_manifest(
        out / p.ALERT_FILE,
        movers_path=movers,
        calibration_pin_path=cal,
        calibration_sha256=cal_sha,
        release_dir=release,
        intake_db_path=intake_db,
        staged_path=staged_path,
        source_kind="LICENSED_LOCAL",
        receiver_clock_evidence=recv_clock,
    )
    assert retry["ok"] is True
    assert retry["accepted_count"] == 0
    assert retry["duplicate_count"] == len(alert_doc["alerts"])
    assert retry["staged_count"] == 0
    assert len(tv_bridge.load_decision11_intake_state(intake_db)["tv_intake_receipts"]) == len(
        alert_doc["alerts"]
    )
    assert len(json.loads(staged_path.read_text(encoding="utf-8"))["presets"]) == 1

    # Disallowed origin fails closed before writing any publication output or staging any preset.
    bad_out, bad_state = tmp_path / "bad_out", tmp_path / "bad_state"
    bad_out.mkdir(mode=0o700)
    bad_state.mkdir(mode=0o700)
    bad_stage = tmp_path / "bad_stage"
    bad_stage.mkdir(mode=0o700)
    with pytest.raises(p.PublicationFailure, match="decision11-intake"):
        p.publish_generation(
            movers=movers,
            ranking=None,
            out=bad_out,
            state=bad_state,
            release=release,
            calibration=cal,
            calibration_sha256=cal_sha,
            prepare=p._prepare_publication,
            decision11_post_hook={
                "staged_path": bad_stage / "bad_staged.json",
                "intake_db_path": bad_stage / "bad_intake.duckdb",
                "source_kind": "TV_SCRAPED_UNVERIFIED",
                "receiver_clock_evidence": recv_clock,
            },
        )
    assert not (bad_stage / "bad_staged.json").exists()

    # Missing entitlement_ref fails closed in Decision-11 intake with zero staged presets.
    no_ref_movers = tmp_path / "no_ref_movers.json"
    _licensed_scan(no_ref_movers, digest=digest, entitlement_ref=None)
    no_ref_out, no_ref_state = tmp_path / "noref_out", tmp_path / "noref_state"
    no_ref_out.mkdir(mode=0o700)
    no_ref_state.mkdir(mode=0o700)
    noref_stage = tmp_path / "noref_stage"
    noref_stage.mkdir(mode=0o700)
    with pytest.raises(p.PublicationFailure, match="decision11-intake"):
        p.publish_generation(
            movers=no_ref_movers,
            ranking=None,
            out=no_ref_out,
            state=no_ref_state,
            release=release,
            calibration=cal,
            calibration_sha256=cal_sha,
            prepare=p._prepare_publication,
            decision11_post_hook={
                "staged_path": noref_stage / "noref_staged.json",
                "intake_db_path": noref_stage / "noref_intake.duckdb",
                "source_kind": "LICENSED_LOCAL",
                "receiver_clock_evidence": recv_clock,
            },
        )
    assert not (noref_stage / "noref_staged.json").exists()

    # Tampered alert manifest fails closed against its receipt (and bool qty=True refused).
    (out / p.ALERT_FILE).write_bytes((out / p.ALERT_FILE).read_bytes() + b" ")
    with pytest.raises(ValueError, match="receipt mismatch"):
        tv_bridge.ingest_decision11_publisher_manifest(
            out / p.ALERT_FILE,
            movers_path=movers,
            calibration_pin_path=cal,
            calibration_sha256=cal_sha,
            release_dir=release,
            intake_db_path=intake_db,
            staged_path=staged_path,
            source_kind="LICENSED_LOCAL",
            receiver_clock_evidence=recv_clock,
        )
    bad_bool_doc = json.loads((out / p.ALERT_FILE).read_text(encoding="utf-8"))
    bad_bool_doc["safety"]["qty"] = True
    with pytest.raises(ValueError, match="safety invariants"):
        p.verify_alert_bytes(
            json.dumps(bad_bool_doc).encode("utf-8"),
            (out / (p.ALERT_FILE + ".receipt.json")).read_bytes(),
        )

    # Crash-recovery vs archive protection:
    # 1) Removing staged JSON while TV audit DuckDB still records the preset must NOT resurrect it.
    # 2) Simulating pre-stage crash (neither JSON nor audit DuckDB written) recovers on retry.
    # 3) Advancing publication clock between meta & alert writes passes via companion timestamp.
    rec_out, rec_state = tmp_path / "rec_out", tmp_path / "rec_state"
    rec_out.mkdir(mode=0o700)
    rec_state.mkdir(mode=0o700)
    rec_stage = tmp_path / "rec_stage"
    rec_stage.mkdir(mode=0o700)
    rec_staged = rec_stage / "rec_staged.json"
    rec_db = rec_stage / "rec_intake.duckdb"
    clock_step = iter((1, 2))
    monkeypatch.setattr(
        p, "_capture_publication_clock", lambda gates: _observer(next(clock_step, 2))
    )
    _, _, rec_verdict = p.publish_generation(
        movers=movers,
        ranking=None,
        out=rec_out,
        state=rec_state,
        release=release,
        calibration=cal,
        calibration_sha256=cal_sha,
        prepare=p._prepare_publication,
        decision11_post_hook={
            "staged_path": rec_staged,
            "intake_db_path": rec_db,
            "source_kind": "LICENSED_LOCAL",
            "receiver_clock_evidence": recv_clock,
        },
    )
    assert rec_verdict == "pass" and rec_staged.is_file()
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer(1))

    # Mismatched calibration bytes fail closed against manifest per-side evidence_sha256.
    wrong_cal = tmp_path / "wrong_cal.json"
    wrong_cal.write_text(json.dumps({"schema_version": "tier0.calibration-pin.v1", "cohorts": []}))
    with pytest.raises(ValueError, match="calibration pin SHA-256"):
        tv_bridge.ingest_decision11_publisher_manifest(
            rec_out / p.ALERT_FILE,
            movers_path=movers,
            calibration_pin_path=wrong_cal,
            calibration_sha256=cal_sha,
            release_dir=release,
            intake_db_path=rec_db,
            staged_path=rec_staged,
            source_kind="LICENSED_LOCAL",
            receiver_clock_evidence=recv_clock,
        )

    # Archived preset (in TV DuckDB audit, removed from active JSON) is NOT resurrected on retry.
    rec_staged.unlink()
    no_resurrect = tv_bridge.ingest_decision11_publisher_manifest(
        rec_out / p.ALERT_FILE,
        movers_path=movers,
        calibration_pin_path=cal,
        calibration_sha256=cal_sha,
        release_dir=release,
        intake_db_path=rec_db,
        staged_path=rec_staged,
        source_kind="LICENSED_LOCAL",
        receiver_clock_evidence=recv_clock,
    )
    assert no_resurrect["ok"] is True and no_resurrect["staged_count"] == 0
    assert not rec_staged.exists()

    # Corrupt or symlinked TV audit DuckDB MUST fail closed on duplicate retry (never resurrect).
    import duckdb

    audit_db = tv_bridge._resolve_tv_audit_duckdb_path(rec_staged)
    audit_db.write_bytes(b"corrupt-duckdb-header-bytes")
    with pytest.raises((duckdb.Error, ValueError, OSError)):
        tv_bridge.ingest_decision11_publisher_manifest(
            rec_out / p.ALERT_FILE,
            movers_path=movers,
            calibration_pin_path=cal,
            calibration_sha256=cal_sha,
            release_dir=release,
            intake_db_path=rec_db,
            staged_path=rec_staged,
            source_kind="LICENSED_LOCAL",
            receiver_clock_evidence=recv_clock,
        )
    assert not rec_staged.exists()

    symlink_target = tmp_path / "dummy_target.duckdb"
    symlink_target.write_bytes(b"")
    audit_db.unlink()
    audit_db.symlink_to(symlink_target)
    with pytest.raises(ValueError, match="symlink"):
        tv_bridge.ingest_decision11_publisher_manifest(
            rec_out / p.ALERT_FILE,
            movers_path=movers,
            calibration_pin_path=cal,
            calibration_sha256=cal_sha,
            release_dir=release,
            intake_db_path=rec_db,
            staged_path=rec_staged,
            source_kind="LICENSED_LOCAL",
            receiver_clock_evidence=recv_clock,
        )
    assert not rec_staged.exists()

    # True pre-stage crash (neither active JSON nor TV DuckDB audit written) recovers on retry.
    audit_db.unlink()
    recovered = tv_bridge.ingest_decision11_publisher_manifest(
        rec_out / p.ALERT_FILE,
        movers_path=movers,
        calibration_pin_path=cal,
        calibration_sha256=cal_sha,
        release_dir=release,
        intake_db_path=rec_db,
        staged_path=rec_staged,
        source_kind="LICENSED_LOCAL",
        receiver_clock_evidence=recv_clock,
    )
    assert recovered["ok"] is True and recovered["duplicate_count"] >= 1
    assert recovered["staged_count"] >= 1 and rec_staged.is_file()

    # Delayed original writer interleaving: after duplicate recovery + archival (status archived in
    # DuckDB and removed from active JSON), a delayed newly-accepted writer MUST NOT resurrect or
    # overwrite the archived audit row as ACTIVE_STAGED.
    recovered_presets = json.loads(rec_staged.read_text(encoding="utf-8"))["presets"]
    delayed_preset = dict(recovered_presets[0])
    delayed_aid = str(delayed_preset["alert_id"])
    with duckdb.connect(str(audit_db)) as conn:
        conn.execute(
            "UPDATE tv_staged_presets SET status = 'EXECUTED_ARCHIVED' WHERE alert_id = ?",
            [delayed_aid],
        )
    rec_staged.unlink()
    delayed_res: dict[str, Any] = {"accepted": True, "actionable_preset_emitted": True}
    delayed_staged = tv_bridge._stage_validated_decision11_batch(
        [(delayed_res, delayed_preset)],
        staged_path=rec_staged,
    )
    assert delayed_staged == []
    assert "staged_alert_id" not in delayed_res
    assert not rec_staged.exists()
    with duckdb.connect(str(audit_db), read_only=True) as conn:
        row = conn.execute(
            "SELECT status FROM tv_staged_presets WHERE alert_id = ?", [delayed_aid]
        ).fetchone()
    assert row == ("EXECUTED_ARCHIVED",)

    # Scanner-shaped movers without entitlement_ref fail closed by default, and succeed only
    # when an attributable non-synthetic retained entitlement_ref is supplied explicitly.
    ext_out, ext_state = tmp_path / "ext_out", tmp_path / "ext_state"
    ext_out.mkdir(mode=0o700)
    ext_state.mkdir(mode=0o700)
    ext_stage = tmp_path / "ext_stage"
    ext_stage.mkdir(mode=0o700)
    ext_staged = ext_stage / "ext_staged.json"
    ext_db = ext_stage / "ext_intake.duckdb"
    _, _, ext_verdict = p.publish_generation(
        movers=no_ref_movers,
        ranking=None,
        out=ext_out,
        state=ext_state,
        release=release,
        calibration=cal,
        calibration_sha256=cal_sha,
        prepare=p._prepare_publication,
        decision11_post_hook={
            "staged_path": ext_staged,
            "intake_db_path": ext_db,
            "source_kind": "LICENSED_LOCAL",
            "retained_acquisition_evidence": {"entitlement_ref": "alpaca-sip-entitled-acct-01"},
            "receiver_clock_evidence": recv_clock,
        },
    )
    assert ext_verdict == "pass" and ext_staged.is_file()


def test_wave1b_verify_display_cli_and_tv_console_receipt_gating(
    tmp_path, monkeypatch, capsys, frozen_release
):
    import os
    import shutil
    import subprocess
    import time
    from pathlib import Path

    release, digest = frozen_release
    out, state = tmp_path / "pub_out", tmp_path / "pub_state"
    out.mkdir(mode=0o700)
    state.mkdir(mode=0o700)
    movers = tmp_path / "movers.json"
    cal = tmp_path / "cal.json"

    # Publish with a live host clock so real two-stage 60s freshness passes in subprocess checks.
    from datetime import date
    from zoneinfo import ZoneInfo

    from tier0_sota.engine import us_equity_session_bounds_et

    ny_tz = ZoneInfo("America/New_York")

    def _build_scan_for_clock(
        dt_utc: datetime, obs_clock: dict, *, session_ref_dt: datetime | None = None
    ) -> tuple[dict, tuple[date | None, date, str | None]]:
        local_et = (session_ref_dt or dt_utc).astimezone(ny_tz)
        if p.current_et_session(local_et) == "OVERNIGHT" and local_et.hour >= 20:
            cur_sess_dt = (local_et + timedelta(days=1)).date()
            cur_bar_state: str | None = "PENDING"
        elif (day_bounds := us_equity_session_bounds_et(local_et.date())) is not None:
            cur_sess_dt = local_et.date()
            cur_bar_state = "PENDING" if local_et < day_bounds.post_close else "CLOSED"
        else:
            cur_sess_dt = None
            cur_bar_state = None
        prior_sess_dt = (
            (cur_sess_dt - timedelta(days=1)) if cur_sess_dt is not None else local_et.date()
        )
        while (prior_bounds := us_equity_session_bounds_et(prior_sess_dt)) is None:
            prior_sess_dt -= timedelta(days=1)
        prior_close_iso = prior_bounds.regular_close.astimezone(UTC).isoformat()
        close_iso = dt_utc.isoformat(timespec="microseconds")
        doc = _licensed_scan(movers, digest=digest)
        scan_id = rc.build_scan_id(close_iso, digest)
        doc["generated_at_utc"] = close_iso
        doc["scan_clock_evidence"] = rc.capture_scan_clock_evidence(
            generated_at_utc=close_iso,
            scan_code_digest=digest,
            wall_utc=close_iso,
            boot_id=obs_clock["boot_id"],
            boottime_ns=obs_clock["boottime_ns"],
            monotonic_ns=obs_clock["monotonic_ns"],
            clock_resolution_us=obs_clock["clock_resolution_us"],
            read_host_clock=False,
        )
        doc["grand_market_ranking"]["generated_at_utc"] = close_iso
        doc["grand_market_ranking"]["scan_clock_evidence"] = doc["scan_clock_evidence"]
        cand = doc["grand_market_ranking"]["top_candidates"][0]
        for iv in rc.INTRADAY_TIMEFRAME_SLOTS:
            cand["mtf_bar_slots"][iv]["bar_close_utc"] = close_iso
            cand["mtf_bar_slots"][iv]["producer_finality"]["bar_close_utc"] = close_iso
            cand["mtf_bar_slots"][iv]["producer_finality"]["scan_id"] = scan_id
        d1 = cand["mtf_bar_slots"]["1D"]
        d1["prior_session_date"] = prior_sess_dt.isoformat()
        d1["current_session_date"] = None if cur_sess_dt is None else cur_sess_dt.isoformat()
        d1["current_bar_state"] = cur_bar_state
        d1["prior_close_utc"] = prior_close_iso
        d1["current_session_1m_bar_close_utc"] = close_iso
        d1["producer_finality"]["prior_close_utc"] = prior_close_iso
        d1["producer_finality"]["scan_id"] = scan_id
        return doc, (cur_sess_dt, prior_sess_dt, cur_bar_state)

    def _shift_clock_back(obs_clock: dict, delta_us: int) -> tuple[datetime, dict]:
        dt = datetime.fromisoformat(obs_clock["wall_utc"]) - timedelta(microseconds=delta_us)
        delta_ns = delta_us * 1000
        bt = obs_clock["boottime_ns"]
        mono = obs_clock["monotonic_ns"]
        shifted = rc.capture_observer_clock_evidence(
            wall_utc=dt.isoformat(timespec="microseconds"),
            boot_id=obs_clock["boot_id"],
            boottime_ns=(None if bt is None else max(0, bt - delta_ns)),
            monotonic_ns=(None if mono is None else max(0, mono - delta_ns)),
            clock_resolution_us=obs_clock["clock_resolution_us"],
            read_host_clock=False,
        )
        return dt, shifted

    cal_sha = _licensed_calibration(cal)
    monkeypatch.setattr(rc, "verify_release_code_digest", lambda release_dir=None: (digest, None))

    frozen_expectations = (
        (
            (2026, 7, 15, 14, 0),
            "2026-07-15",
            "2026-07-14",
            "PENDING",
            "2026-07-14T20:00:00+00:00",
        ),
        (
            (2026, 12, 18, 20, 15),
            "2026-12-18",
            "2026-12-17",
            "CLOSED",
            "2026-12-17T21:00:00+00:00",
        ),
        (
            (2026, 12, 19, 12, 0),
            None,
            "2026-12-18",
            "UNAVAILABLE",
            "2026-12-18T21:00:00+00:00",
        ),
        (
            (2026, 12, 20, 12, 0),
            None,
            "2026-12-18",
            "UNAVAILABLE",
            "2026-12-18T21:00:00+00:00",
        ),
        (
            (2026, 12, 20, 20, 15),
            "2026-12-21",
            "2026-12-18",
            "PENDING",
            "2026-12-18T21:00:00+00:00",
        ),
        (
            (2026, 12, 21, 10, 0),
            "2026-12-21",
            "2026-12-18",
            "PENDING",
            "2026-12-18T21:00:00+00:00",
        ),
        (
            (2026, 12, 21, 20, 15),
            "2026-12-22",
            "2026-12-21",
            "PENDING",
            "2026-12-21T21:00:00+00:00",
        ),
        (
            (2026, 12, 22, 2, 0),
            "2026-12-22",
            "2026-12-21",
            "PENDING",
            "2026-12-21T21:00:00+00:00",
        ),
        (
            (2026, 12, 24, 20, 15),
            "2026-12-24",
            "2026-12-23",
            "CLOSED",
            "2026-12-23T21:00:00+00:00",
        ),
        (
            (2026, 12, 25, 12, 0),
            None,
            "2026-12-24",
            "UNAVAILABLE",
            "2026-12-24T18:00:00+00:00",
        ),
    )
    frozen_out = tmp_path / "frozen_out"
    frozen_state = tmp_path / "frozen_state"
    frozen_out.mkdir(mode=0o700)
    frozen_state.mkdir(mode=0o700)
    for (
        (y, m, d, hh, mm),
        exp_cur,
        exp_prior,
        exp_state,
        exp_prior_close_utc,
    ) in frozen_expectations:
        frozen_utc = datetime(y, m, d, hh, mm, tzinfo=ny_tz).astimezone(UTC)
        frozen_obs = rc.capture_observer_clock_evidence(
            wall_utc=frozen_utc.isoformat(timespec="microseconds"),
            boot_id="frozen-boot",
            boottime_ns=1_000_000_000,
            monotonic_ns=1_000_000_000,
            clock_resolution_us=1,
            read_host_clock=False,
        )
        frozen_scan_dt, frozen_scan_obs = _shift_clock_back(frozen_obs, 50_000)
        frozen_doc, _ = _build_scan_for_clock(
            frozen_scan_dt, frozen_scan_obs, session_ref_dt=frozen_utc
        )
        movers.write_text(json.dumps(frozen_doc), encoding="utf-8")
        monkeypatch.setattr(
            p,
            "_capture_publication_clock",
            lambda gates, _obs=frozen_obs: (
                p.ClockBracket(boottime_before_ns=999_999_990, boottime_after_ns=1_000_000_010),
                {**_obs, "host_clock_read": True},
            ),
        )
        monkeypatch.setattr(p, "_wall_now", lambda _dt=frozen_utc: _dt)
        _, _, frozen_verdict = p.publish_generation(
            movers=movers,
            ranking=None,
            out=frozen_out,
            state=frozen_state,
            release=release,
            calibration=cal,
            calibration_sha256=cal_sha,
            prepare=p._prepare_publication,
        )
        assert frozen_verdict == "pass"
        written_meta = p.MetaManifest.model_validate_json(
            (frozen_out / p.META_FILE).read_text(encoding="utf-8")
        )
        written_daily = written_meta.rows[0].timeframes.daily
        assert written_daily.current_session_date == exp_cur
        assert written_daily.prior_session_date == exp_prior
        assert written_daily.current_bar_state == exp_state
        assert written_daily.prior_close_utc == exp_prior_close_utc

    # Negative controls at 2026-12-18 20:15 ET:
    # reject weekend non-trading date & post-close wrong bar state.
    neg_utc = datetime(2026, 12, 18, 20, 15, tzinfo=ny_tz).astimezone(UTC)
    neg_obs = rc.capture_observer_clock_evidence(
        wall_utc=neg_utc.isoformat(timespec="microseconds"),
        boot_id="frozen-boot",
        boottime_ns=1_000_000_000,
        monotonic_ns=1_000_000_000,
        clock_resolution_us=1,
        read_host_clock=False,
    )
    neg_scan_dt, neg_scan_obs = _shift_clock_back(neg_obs, 50_000)
    monkeypatch.setattr(
        p,
        "_capture_publication_clock",
        lambda gates, _obs=neg_obs: (
            p.ClockBracket(boottime_before_ns=999_999_990, boottime_after_ns=1_000_000_010),
            {**_obs, "host_clock_read": True},
        ),
    )
    monkeypatch.setattr(p, "_wall_now", lambda _dt=neg_utc: _dt)
    from pydantic import ValidationError

    for bad_field, bad_value, err_match in (
        ("current_session_date", "2026-12-19", "invalid daily session order"),
        (
            "current_bar_state",
            "PENDING",
            "daily current session disagrees with publication instant",
        ),
    ):
        neg_doc, _ = _build_scan_for_clock(neg_scan_dt, neg_scan_obs, session_ref_dt=neg_utc)
        neg_doc["grand_market_ranking"]["top_candidates"][0]["mtf_bar_slots"]["1D"][bad_field] = (
            bad_value
        )
        movers.write_text(json.dumps(neg_doc), encoding="utf-8")
        with pytest.raises(ValidationError, match=err_match):
            p.publish_generation(
                movers=movers,
                ranking=None,
                out=frozen_out,
                state=frozen_state,
                release=release,
                calibration=cal,
                calibration_sha256=cal_sha,
                prepare=p._prepare_publication,
            )

    # Negative control at Christmas 2026-12-25 12:00 ET (prior half-day 2026-12-24 closes 18:00Z,
    # post_close 22:00Z): reject prior_close_utc after extended session close.
    xmas_utc = datetime(2026, 12, 25, 12, 0, tzinfo=ny_tz).astimezone(UTC)
    xmas_obs = rc.capture_observer_clock_evidence(
        wall_utc=xmas_utc.isoformat(timespec="microseconds"),
        boot_id="frozen-boot",
        boottime_ns=1_000_000_000,
        monotonic_ns=1_000_000_000,
        clock_resolution_us=1,
        read_host_clock=False,
    )
    xmas_scan_dt, xmas_scan_obs = _shift_clock_back(xmas_obs, 50_000)
    monkeypatch.setattr(
        p,
        "_capture_publication_clock",
        lambda gates, _obs=xmas_obs: (
            p.ClockBracket(boottime_before_ns=999_999_990, boottime_after_ns=1_000_000_010),
            {**_obs, "host_clock_read": True},
        ),
    )
    monkeypatch.setattr(p, "_wall_now", lambda _dt=xmas_utc: _dt)
    xmas_doc, _ = _build_scan_for_clock(xmas_scan_dt, xmas_scan_obs, session_ref_dt=xmas_utc)
    bad_prior_close = "2026-12-24T23:00:00+00:00"
    xmas_d1 = xmas_doc["grand_market_ranking"]["top_candidates"][0]["mtf_bar_slots"]["1D"]
    xmas_d1["prior_close_utc"] = bad_prior_close
    xmas_d1["producer_finality"]["prior_close_utc"] = bad_prior_close
    movers.write_text(json.dumps(xmas_doc), encoding="utf-8")
    with pytest.raises(ValidationError, match="prior daily close outside its extended session"):
        p.publish_generation(
            movers=movers,
            ranking=None,
            out=frozen_out,
            state=frozen_state,
            release=release,
            calibration=cal,
            calibration_sha256=cal_sha,
            prepare=p._prepare_publication,
        )

    live_scan_clock = rc.capture_observer_clock_evidence(read_host_clock=True)
    live_pub_dt = datetime.fromisoformat(live_scan_clock["wall_utc"])
    res_us = live_scan_clock["clock_resolution_us"] or 1
    rel_us = live_scan_clock.get("relative_error_bound_us") or 0
    scan_delta_us = min(5_000_000, max(50_000, 4 * (res_us + rel_us)))
    live_scan_dt, shifted_scan_clock = _shift_clock_back(live_scan_clock, scan_delta_us)
    live_doc, (exp_live_cur, exp_live_prior, exp_live_state) = _build_scan_for_clock(
        live_scan_dt, shifted_scan_clock, session_ref_dt=live_pub_dt
    )
    movers.write_text(json.dumps(live_doc), encoding="utf-8")

    def _live_capture(_gates):
        bt = live_scan_clock["boottime_ns"]
        if bt is None:
            return p.ClockBracket(boottime_before_ns=None, boottime_after_ns=None), dict(
                live_scan_clock
            )
        return p.ClockBracket(boottime_before_ns=bt - 10, boottime_after_ns=bt + 10), dict(
            live_scan_clock
        )

    monkeypatch.setattr(p, "_capture_publication_clock", _live_capture)
    monkeypatch.setattr(p, "_wall_now", lambda: live_pub_dt)
    monkeypatch.setattr(rc, "verify_release_code_digest", lambda release_dir=None: (digest, None))
    _, _, verdict = p.publish_generation(
        movers=movers,
        ranking=None,
        out=out,
        state=state,
        release=release,
        calibration=cal,
        calibration_sha256=cal_sha,
        prepare=p._prepare_publication,
    )
    live_meta = p.MetaManifest.model_validate_json((out / p.META_FILE).read_text(encoding="utf-8"))
    live_daily = live_meta.rows[0].timeframes.daily
    assert live_daily.current_session_date == (
        None if exp_live_cur is None else exp_live_cur.isoformat()
    )
    assert live_daily.prior_session_date == exp_live_prior.isoformat()
    assert live_daily.current_bar_state == (
        "UNAVAILABLE" if exp_live_state is None else exp_live_state
    )
    if not hasattr(time, "CLOCK_BOOTTIME") and (
        live_scan_clock["boot_id"] is None or live_scan_clock["boottime_ns"] is None
    ):
        assert verdict == "unavailable"
        payload_doc = json.loads((out / p.PAYLOAD_FILE).read_text(encoding="utf-8"))
        assert payload_doc["source_scan"]["unavailable_reason"] == rc.UNAVAILABLE_CLOCK_UNVERIFIED
        assert (
            p.main(
                [
                    "verify-display",
                    "--out-dir",
                    str(out),
                    "--require-available",
                    "--print-watchlist-path",
                ]
            )
            == 1
        )
        capsys.readouterr()
        assert (
            p.main(
                [
                    "publish",
                    "--movers",
                    str(movers),
                    "--out-dir",
                    str(out),
                    "--state-dir",
                    str(state),
                    "--release-dir",
                    str(release),
                    "--venue",
                    "ALPACA",
                    "--venue-profile",
                    "IBKR_PAPER_4002",
                ]
            )
            == 1
        )
        capsys.readouterr()
        bash_bin = shutil.which("bash")
        if bash_bin is not None:
            repo_root = Path(__file__).resolve().parents[1]
            fake_bin = tmp_path / "bin"
            fake_bin.mkdir()
            clip_out = tmp_path / "clipboard.txt"
            for tool_name in ("clip.exe", "wl-copy", "xclip", "pbcopy"):
                fake_clip = fake_bin / tool_name
                fake_clip.write_text(f"#!/usr/bin/env bash\ncat > {clip_out}\n", encoding="utf-8")
                fake_clip.chmod(0o755)
            env = os.environ.copy()
            env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
            env["TIER0_TV_PUBLISHER_OUT_DIR"] = str(out)
            env["PYTHONPATH"] = str(repo_root / "src")
            bad_copy = subprocess.run(
                [bash_bin, str(repo_root / "scripts" / "tv_console.sh"), "copy-watchlist"],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert bad_copy.returncode != 0
            assert not clip_out.exists()
        return

    assert verdict == "pass"

    assert (
        p.main(
            [
                "verify-display",
                "--out-dir",
                str(out),
                "--require-available",
                "--print-watchlist-path",
            ]
        )
        == 0
    )
    printed_path = capsys.readouterr().out.strip()
    assert Path(printed_path) == out / p.WATCH_FILE

    # Incompatible venue/venue-profile pair fails closed.
    assert (
        p.main(
            [
                "publish",
                "--movers",
                str(movers),
                "--out-dir",
                str(out),
                "--state-dir",
                str(state),
                "--release-dir",
                str(release),
                "--venue",
                "ALPACA",
                "--venue-profile",
                "IBKR_PAPER_4002",
            ]
        )
        == 1
    )
    capsys.readouterr()

    # Exercise scripts/tv_console.sh receipt + 60s freshness verified display & clipboard gating.
    bash_bin = shutil.which("bash")
    if bash_bin is None:
        return
    repo_root = Path(__file__).resolve().parents[1]
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    clip_out = tmp_path / "clipboard.txt"
    for tool_name in ("clip.exe", "wl-copy", "xclip", "pbcopy"):
        fake_clip = fake_bin / tool_name
        fake_clip.write_text(f"#!/usr/bin/env bash\ncat > {clip_out}\n", encoding="utf-8")
        fake_clip.chmod(0o755)
    env = os.environ.copy()
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '')}"
    env["TIER0_TV_PUBLISHER_OUT_DIR"] = str(out)
    env["PYTHONPATH"] = str(repo_root / "src")

    payload_proc = subprocess.run(
        [bash_bin, str(repo_root / "scripts" / "tv_console.sh"), "watchlist-payload"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert payload_proc.returncode == 0, payload_proc.stderr
    payload_json = json.loads(payload_proc.stdout)
    assert payload_json["schema_version"] == "tier0.tv-watchlist-sync-payload.v2"

    copy_proc = subprocess.run(
        [bash_bin, str(repo_root / "scripts" / "tv_console.sh"), "copy-watchlist"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert copy_proc.returncode == 0, copy_proc.stderr
    copied_text = clip_out.read_text(encoding="utf-8").strip()
    assert copied_text.endswith(p.WATCH_FILE)

    # Stale (>60s old) publication fails closed BEFORE touching clipboard.
    stale_out, stale_state = tmp_path / "stale_out", tmp_path / "stale_state"
    stale_out.mkdir(mode=0o700)
    stale_state.mkdir(mode=0o700)
    stale_movers = tmp_path / "stale_movers.json"
    _licensed_scan(stale_movers, digest=digest)
    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer(1))
    _, _, stale_verdict = p.publish_generation(
        movers=stale_movers,
        ranking=None,
        out=stale_out,
        state=stale_state,
        release=release,
        calibration=cal,
        calibration_sha256=cal_sha,
        prepare=p._prepare_publication,
    )
    assert stale_verdict == "pass"
    clip_out.unlink()
    stale_env = {**env, "TIER0_TV_PUBLISHER_OUT_DIR": str(stale_out)}
    stale_copy = subprocess.run(
        [bash_bin, str(repo_root / "scripts" / "tv_console.sh"), "copy-watchlist"],
        cwd=repo_root,
        env=stale_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert stale_copy.returncode != 0
    assert not clip_out.exists()

    # Tampering watchlist bytes must fail closed BEFORE touching the clipboard.
    (out / p.WATCH_FILE).write_bytes((out / p.WATCH_FILE).read_bytes() + b"\nNYSE:TAMPER\n")
    assert p.main(["verify-display", "--out-dir", str(out), "--require-available"]) == 1
    capsys.readouterr()
    bad_copy = subprocess.run(
        [bash_bin, str(repo_root / "scripts" / "tv_console.sh"), "copy-watchlist"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_copy.returncode != 0
    assert not clip_out.exists()


def test_wave1b_systemd_units_and_just_tv_publish_contract():
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    service = (repo_root / "docker" / "systemd" / "tier0-tv-publisher.service").read_text(
        encoding="utf-8"
    )
    timer = (repo_root / "docker" / "systemd" / "tier0-tv-publisher.timer").read_text(
        encoding="utf-8"
    )
    justfile = (repo_root / "justfile").read_text(encoding="utf-8")

    assert "UMask=0077" in service
    assert "PrivateNetwork=yes" in service
    assert rc.RISK_KERNEL_SHA256 in service
    assert "tv_sota_pack" in service and "disjoint" in service
    assert "chmod 0700" in service
    assert "%%T" in service and '"%T"' not in service
    assert ":9223" not in service
    assert "Unit=tier0-tv-publisher.service" in timer
    assert "\ntv-publish *args:\n" in justfile
    assert "tier0_sota.tv.publisher" in justfile


def test_wave1b_duplicate_recovery_refuses_expired_and_recovers_interrupted_commit_window(
    tmp_path, monkeypatch, frozen_release
):
    """Expired duplicate recovery refuses staging; interrupted commit window recovers."""
    import duckdb

    from tier0_sota.tv import bridge as tv_bridge

    release, digest = frozen_release
    out, state = tmp_path / "pub_out", tmp_path / "pub_state"
    out.mkdir(mode=0o700)
    state.mkdir(mode=0o700)
    movers = tmp_path / "movers.json"
    cal = tmp_path / "cal.json"
    _licensed_scan(movers, digest=digest)
    cal_sha = _licensed_calibration(cal)

    monkeypatch.setattr(p, "_capture_publication_clock", lambda gates: _observer(1))
    monkeypatch.setattr(rc, "verify_release_code_digest", lambda release_dir=None: (digest, None))
    _, _, verdict = p.publish_generation(
        movers=movers,
        ranking=None,
        out=out,
        state=state,
        release=release,
        calibration=cal,
        calibration_sha256=cal_sha,
        prepare=p._prepare_publication,
    )
    assert verdict == "pass"

    fresh_recv = _observer(1)[1]
    expired_recv = _observer(3600)[1]  # 1 hour later -> well past freshness ceiling

    # A) Interrupted after Decision-11 intake commit (before staging): retrying after expiry MUST
    #    NOT stage the expired signal even though the historical intake receipt was actionable.
    exp_dir = tmp_path / "exp_case"
    exp_dir.mkdir(mode=0o700)
    exp_staged = exp_dir / "staged_tv_presets.json"
    exp_db = exp_dir / "intake.duckdb"

    real_stage = tv_bridge._stage_validated_decision11_batch

    def _boom_stage(*args, **kwargs):
        raise RuntimeError("simulated crash before staging")

    monkeypatch.setattr(tv_bridge, "_stage_validated_decision11_batch", _boom_stage)
    with pytest.raises(RuntimeError, match="simulated crash before staging"):
        tv_bridge.ingest_decision11_publisher_manifest(
            out / p.ALERT_FILE,
            movers_path=movers,
            calibration_pin_path=cal,
            calibration_sha256=cal_sha,
            release_dir=release,
            intake_db_path=exp_db,
            staged_path=exp_staged,
            source_kind="LICENSED_LOCAL",
            receiver_clock_evidence=fresh_recv,
        )
    monkeypatch.setattr(tv_bridge, "_stage_validated_decision11_batch", real_stage)
    assert not exp_staged.exists()

    late_retry = tv_bridge.ingest_decision11_publisher_manifest(
        out / p.ALERT_FILE,
        movers_path=movers,
        calibration_pin_path=cal,
        calibration_sha256=cal_sha,
        release_dir=release,
        intake_db_path=exp_db,
        staged_path=exp_staged,
        source_kind="LICENSED_LOCAL",
        receiver_clock_evidence=expired_recv,
    )
    assert late_retry["ok"] is True
    assert late_retry["duplicate_count"] >= 1
    assert late_retry["staged_count"] == 0
    assert not exp_staged.exists()
    assert any(
        r.get("recovery_eligible") is False
        and r.get("recovery_refused_outcome")
        == tv_bridge.DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED
        for r in late_retry["results"]
    )

    # B) Crash AFTER persist_tv_presets_duckdb() commits (simulated _atomic_write_json failure):
    #    tv_staged_pending_publications preserves recoverability while fresh, and once completed
    #    the pending table is cleared and archived presets are never resurrected.
    win_dir = tmp_path / "commit_window"
    win_dir.mkdir(mode=0o700)
    win_staged = win_dir / "staged_tv_presets.json"
    win_db = win_dir / "intake.duckdb"
    real_atomic_write = tv_bridge._atomic_write_json

    def _fail_json_write(*args, **kwargs):
        raise OSError("simulated crash after DuckDB audit commit")

    monkeypatch.setattr(tv_bridge, "_atomic_write_json", _fail_json_write)
    with pytest.raises(OSError, match="simulated crash after DuckDB audit commit"):
        tv_bridge.ingest_decision11_publisher_manifest(
            out / p.ALERT_FILE,
            movers_path=movers,
            calibration_pin_path=cal,
            calibration_sha256=cal_sha,
            release_dir=release,
            intake_db_path=win_db,
            staged_path=win_staged,
            source_kind="LICENSED_LOCAL",
            receiver_clock_evidence=fresh_recv,
        )
    monkeypatch.setattr(tv_bridge, "_atomic_write_json", real_atomic_write)
    assert not win_staged.exists()
    audit_db = tv_bridge._resolve_tv_audit_duckdb_path(win_staged)
    with duckdb.connect(str(audit_db), read_only=True) as conn:
        staged_row = conn.execute("SELECT COUNT(*) FROM tv_staged_presets").fetchone()
        pending_row = conn.execute("SELECT COUNT(*) FROM tv_staged_pending_publications").fetchone()
        assert staged_row is not None and staged_row[0] >= 1
        assert pending_row is not None and pending_row[0] >= 1

    recovered = tv_bridge.ingest_decision11_publisher_manifest(
        out / p.ALERT_FILE,
        movers_path=movers,
        calibration_pin_path=cal,
        calibration_sha256=cal_sha,
        release_dir=release,
        intake_db_path=win_db,
        staged_path=win_staged,
        source_kind="LICENSED_LOCAL",
        receiver_clock_evidence=fresh_recv,
    )
    assert recovered["ok"] is True
    assert recovered["duplicate_count"] >= 1
    assert recovered["staged_count"] >= 1
    assert win_staged.is_file()
    with duckdb.connect(str(audit_db), read_only=True) as conn:
        cleared_row = conn.execute("SELECT COUNT(*) FROM tv_staged_pending_publications").fetchone()
        assert cleared_row is not None and cleared_row[0] == 0

    # Once completed and removed/archived, retry must NOT resurrect.
    win_staged.unlink()
    no_resurrect = tv_bridge.ingest_decision11_publisher_manifest(
        out / p.ALERT_FILE,
        movers_path=movers,
        calibration_pin_path=cal,
        calibration_sha256=cal_sha,
        release_dir=release,
        intake_db_path=win_db,
        staged_path=win_staged,
        source_kind="LICENSED_LOCAL",
        receiver_clock_evidence=fresh_recv,
    )
    assert no_resurrect["ok"] is True and no_resurrect["staged_count"] == 0
    assert not win_staged.exists()

    # C) Failure during Parquet export AFTER DuckDB commit also stays recoverable while fresh.
    pq_dir = tmp_path / "parquet_window"
    pq_dir.mkdir(mode=0o700)
    pq_staged = pq_dir / "staged_tv_presets.json"
    pq_db = pq_dir / "intake.duckdb"
    real_replace = tv_bridge.os.replace

    def _fail_parquet_replace(src, dst):
        if str(dst).endswith("tv_staged_presets.parquet"):
            raise OSError("simulated Parquet export crash after DuckDB commit")
        return real_replace(src, dst)

    monkeypatch.setattr(tv_bridge.os, "replace", _fail_parquet_replace)
    with pytest.raises(OSError, match="simulated Parquet export crash"):
        tv_bridge.ingest_decision11_publisher_manifest(
            out / p.ALERT_FILE,
            movers_path=movers,
            calibration_pin_path=cal,
            calibration_sha256=cal_sha,
            release_dir=release,
            intake_db_path=pq_db,
            staged_path=pq_staged,
            source_kind="LICENSED_LOCAL",
            receiver_clock_evidence=fresh_recv,
        )
    monkeypatch.setattr(tv_bridge.os, "replace", real_replace)
    assert not pq_staged.exists()

    pq_recovered = tv_bridge.ingest_decision11_publisher_manifest(
        out / p.ALERT_FILE,
        movers_path=movers,
        calibration_pin_path=cal,
        calibration_sha256=cal_sha,
        release_dir=release,
        intake_db_path=pq_db,
        staged_path=pq_staged,
        source_kind="LICENSED_LOCAL",
        receiver_clock_evidence=fresh_recv,
    )
    assert pq_recovered["ok"] is True
    assert pq_recovered["duplicate_count"] >= 1
    assert pq_recovered["staged_count"] >= 1
    assert pq_staged.is_file()
    assert (pq_dir / "tv_staged_presets.parquet").is_file()


def test_wave1b_windows_host_clock_fallback_and_ps1_wsl2_reader_routing(monkeypatch):
    """_read_host_clock avoids Unix-only AttributeError on Windows; ps1 routes through WSL2."""
    import time
    from pathlib import Path

    monkeypatch.delattr(time, "CLOCK_REALTIME", raising=False)
    monkeypatch.delattr(time, "CLOCK_BOOTTIME", raising=False)
    monkeypatch.delattr(time, "clock_getres", raising=False)
    monkeypatch.delattr(time, "clock_gettime_ns", raising=False)

    obs = rc.capture_observer_clock_evidence(observer_id="win-test", read_host_clock=True)
    assert obs["host_clock_read"] is True
    assert isinstance(obs["clock_resolution_us"], int) and obs["clock_resolution_us"] >= 1
    assert obs["boottime_ns"] is None
    assert obs["timebase_id"] is None

    # Cross-host read without paired offset evidence fails closed with UNAVAILABLE_CLOCK_UNVERIFIED.
    linux_pub = _observer(1)[1]
    fresh = rc.evaluate_clock_freshness(linux_pub, obs, ceiling_seconds=60)
    assert fresh["available"] is False
    assert fresh["verdict"] == rc.UNAVAILABLE_CLOCK_UNVERIFIED

    ps1_text = (Path(__file__).resolve().parents[1] / "scripts" / "tv_console.ps1").read_text(
        encoding="utf-8"
    )
    assert "function Invoke-Tier0DisplayVerify" in ps1_text
    assert "wsl.exe -d $distro -- bash -lc" in ps1_text
    assert "wslpath -w" in ps1_text
    assert (
        "Invoke-Tier0DisplayVerify -PublisherOutDir $PublisherOutDir -PrintFlag '--print-payload'"
        in ps1_text
    )
    assert (
        "Invoke-Tier0DisplayVerify -PublisherOutDir $PublisherOutDir "
        "-PrintFlag '--print-watchlist-path'" in ps1_text
    )
