"""Synthetic Item 629 display reconciliation. Uses the native sibling's tmp_path only.
No broker, real document, producer, terminal or network. Run only this file.
"""

import json
from datetime import UTC, datetime

import pytest
from tests import test_finos_live_tier1 as native

evidence = native.evidence

PROT = "live_protected_shares_count"
AUDIT = "lossless_coverage_audit"


@pytest.fixture(autouse=True)
def invented_day(monkeypatch):
    monkeypatch.setattr(native, "_RTH", datetime(2024, 2, 13, 16, tzinfo=UTC))


def document(evidence, gap=0):
    if gap:
        native._publish_session(evidence, native._RTH, "RTH", gap)
    p = evidence["observer"]
    doc = json.loads(p.read_text())
    assert doc["generated_at_utc"].startswith("2024-02-13")
    totals = {
        "live_open_positions_count": 1,
        "live_total_open_shares": 3,
        PROT: 3 - gap,
        "live_unprotected_shares_count": gap,
        "all_live_shares_protected": not gap,
    }
    doc.update(totals)
    doc[AUDIT] = totals.copy()
    pos = doc["open_positions"][0]
    assert pos["protected_shares"] == 3 - gap and pos["unprotected_shares"] == gap
    return doc


def view(evidence, doc):
    # The native fixture opens an in-process stream before synthetic publication,
    # then compares the REST result with the update on advisory and protection fields.
    row = native._observer_update(evidence["observer"], doc)
    native._assert_no_forbidden_keys(row)
    with native.TestClient(native.main.app).websocket_connect("/ws/finos_live_tier1") as ws:
        first = ws.receive_json()["rows"][0]
    again = native._display("finos-live-tier1")
    for other in (first, again):
        for key in (
            "advisory_status",
            "protection_status",
            "protection_reason",
            "unprotected_shares",
            "adverse_unprotected_shares",
        ):
            assert row[key] == other[key]
    return row


def refuse(row):
    assert row["advisory_status"] == "UNAVAILABLE", (
        row["advisory_status"],
        row["protection_status"],
        row["protection_reason"],
    )
    native._denied(row)


@pytest.mark.parametrize("place", ["outer", "audit"])
@pytest.mark.parametrize("value", [0, 2.75, 4, None, True])
def test_one_present_total(evidence, place, value):
    doc = document(evidence)
    dest = doc if place == "outer" else doc[AUDIT]
    dest[PROT] = value
    row = view(evidence, doc)
    assert row["adverse_unprotected_shares"] is None
    refuse(row)
    assert row["protection_reason"] == (
        "INVALID_OBSERVER_PROTECTED_TOTAL"
        if value is None or value is True
        else "OBSERVER_PROTECTED_TOTAL_CONFLICT"
    )


@pytest.mark.parametrize("rev", [False, True])
def test_both_totals_agree_with_each_other_but_not_the_row(evidence, rev):
    doc = document(evidence)
    doc[PROT] = doc[AUDIT][PROT] = 0
    if rev:
        doc[AUDIT] = dict(reversed(tuple(doc[AUDIT].items())))
        doc = dict(reversed(tuple(doc.items())))
    row = view(evidence, doc)
    refuse(row)
    assert row["protection_reason"] == "OBSERVER_PROTECTED_TOTAL_CONFLICT"


@pytest.mark.parametrize("place", ["outer", "audit"])
def test_protected_conflict_beside_real_reported_gap(evidence, place):
    doc = document(evidence, gap=1)
    dest = doc if place == "outer" else doc[AUDIT]
    dest[PROT] = 3
    row = view(evidence, doc)
    assert row["adverse_unprotected_shares"] == 1
    refuse(row)
    assert row["protection_reason"] == "OBSERVER_PROTECTED_TOTAL_CONFLICT"


@pytest.mark.parametrize("gap", [0, 1, 2])
def test_consistent_controls(evidence, gap):
    row = view(evidence, document(evidence, gap))
    assert row["protection_status"] == "CURRENT" and not row["protection_reason"]
    assert row["unprotected_shares"] == gap
    assert row["advisory_status"] == ("ALERT_UNPROTECTED_SHARES" if gap else "OK_24X5_PROTECTED")
    assert row["adverse_unprotected_shares"] == (gap or None)


def test_legacy_shape_control(evidence):
    doc = document(evidence)
    del doc[PROT], doc[AUDIT]
    row = view(evidence, doc)
    assert row["protection_status"] == "CURRENT" and row["advisory_status"] == "OK_24X5_PROTECTED"


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("live_total_open_shares", 4, "TELEMETRY_OBSERVER_POSITION_CONFLICT"),
        ("live_unprotected_shares_count", 1, "OBSERVER_SHARE_CONFLICT"),
        ("all_live_shares_protected", False, "OBSERVER_SHARE_CONFLICT"),
    ],
)
def test_other_present_totals(evidence, field, value, reason):
    doc = document(evidence)
    doc[AUDIT][field] = value
    row = view(evidence, doc)
    refuse(row)
    assert row["protection_reason"] == reason


def test_missing_row_coverage_kept(evidence):
    doc = document(evidence)
    del doc["open_positions"][0]["unprotected_shares"]
    row = view(evidence, doc)
    refuse(row)
    assert row["protection_reason"] == "OBSERVER_GAP_MISSING"


@pytest.mark.parametrize("place", ["outer", "audit"])
@pytest.mark.parametrize("total", [6, 3, 6.01, None])
def test_629_fractional_book(evidence, place, total):
    # Two fractional remainders and only one summary field. The newer observer
    # and the coverage book report the same gap, so its timestamp must win.
    doc = document(evidence)
    doc["generated_at_utc"] = native._fresh_ts(-1)
    cov = json.loads(evidence["live"].read_text())
    exe = json.loads(evidence["live_exec"].read_text())
    rows = cov["share_protection_table"]
    active = exe["active_positions"]
    positions = doc["open_positions"]
    for group in (rows, active, positions):
        group.append(dict(group[0], symbol="SECOND"))
        group[0]["qty"], group[1]["qty"] = 3.1, 3.2
    for pos, row, gap in zip(positions, rows, (0.1, 0.2), strict=True):
        pos["unprotected_shares"] = gap
        row["fractional_unprotected_qty"] = str(gap)
    # Legacy rows may report only qty and their explicit gap.
    del positions[1]["protected_shares"]
    for summary in (doc, doc[AUDIT]):
        summary.update(
            live_open_positions_count=2,
            live_total_open_shares=6.3,
            live_unprotected_shares_count=0.3,
            all_live_shares_protected=False,
        )
        del summary[PROT]
    (doc if place == "outer" else doc[AUDIT])[PROT] = total
    cov.update(fractional_unprotected_qty="0.3", all_shares_protected=False)
    evidence["live"].write_text(json.dumps(cov))
    evidence["live_exec"].write_text(json.dumps(exe))

    client = native.TestClient(native.main.app)
    path = evidence["observer"]
    path.unlink()
    with client.websocket_connect("/ws/finos_live_tier1") as ws:
        assert ws.receive_json()["rows"][0]["protection_reason"] == "TELEMETRY_MISSING"
        incoming = path.with_suffix(".tmp")
        incoming.write_text(json.dumps(doc))
        incoming.replace(path)
        frame = ws.receive_json()
        if frame["op"] == "remove":
            frame = ws.receive_json()
    rest = client.get("/tier0/finos-live-tier1").json()["rowData"]
    with client.websocket_connect("/ws/finos_live_tier1") as ws:
        fresh = ws.receive_json()["rows"]
    repeat = client.get("/tier0/finos-live-tier1").json()["rowData"]
    for snapshot in (frame["rows"], rest, fresh, repeat):
        assert sorted(row["symbol"] for row in snapshot) == ["SECOND", "TEST"]
        for row in snapshot:
            assert row["adverse_unprotected_shares"] == 0.3
            assert row["adverse_observed_at_utc"] == doc["generated_at_utc"]
            assert row["reported_protection_failure"] is True
            assert row["past_observer_gap"] is None
            if total == 6:
                assert row["protection_status"] == "CURRENT"
                assert row["advisory_status"] == "ALERT_UNPROTECTED_SHARES"
                assert row["unprotected_shares"] == {"TEST": 0.1, "SECOND": 0.2}[row["symbol"]]
            else:
                refuse(row)
                assert row["protection_status"] == "UNAVAILABLE"
                assert row["fractional_unprotected_qty"] is None
                assert row["protection_reason"] == (
                    "INVALID_OBSERVER_PROTECTED_TOTAL"
                    if total is None
                    else "OBSERVER_PROTECTED_TOTAL_CONFLICT"
                )


def test_629_protected_total_flat(evidence):
    doc = document(evidence)
    doc["open_positions"] = []
    for summary in (doc, doc[AUDIT]):
        summary.update(
            live_open_positions_count=0, live_total_open_shares=0, live_protected_shares_count=0
        )
    native._change(evidence["live_exec"], active_positions=[])
    native._change(evidence["live"], share_protection_table=[])
    assert view(evidence, doc)["advisory_status"] == "FLAT_READ_ONLY"
    doc[AUDIT][PROT] = 1
    row = view(evidence, doc)
    refuse(row)
    assert row["protection_reason"] == "TELEMETRY_OBSERVER_FLAT_CONFLICT"


@pytest.mark.parametrize("stale", [False, True])
def test_629_protected_total_raw_and_history(evidence, stale):
    doc = document(evidence, gap=1)
    doc[PROT] = 0
    if stale:
        doc["generated_at_utc"] = native._fresh_ts(-61)
    row = view(evidence, doc)
    refuse(row)
    reason = "TELEMETRY_STALE_TELEMETRY" if stale else "OBSERVER_PROTECTED_TOTAL_CONFLICT"
    assert row["protection_reason"] == reason
    assert row["adverse_unprotected_shares"] == 1
    if stale:
        assert row["past_observer_gap"]["generated_at_utc"] == doc["generated_at_utc"]
        assert row["past_observer_gap"]["unprotected_shares"] == 1
    else:
        assert row["past_observer_gap"] is None
    for route, field in (
        ("persymbol-unified-scorecard", "live_unprot_shares"),
        ("persymbol-trailing-live-protection", "live_unprotected"),
    ):
        raw = native._display(route + "?symbol=TEST")
        assert raw["protection_status"] == "UNVERIFIED"
        assert raw["telemetry_protection_certified"] is False
        assert raw["protection_reason"] == reason
        assert raw[field] is None
