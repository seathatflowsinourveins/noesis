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
    assert evaluation.previews == () and not evaluation.authorized_entries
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
