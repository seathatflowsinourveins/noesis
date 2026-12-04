"""Offline publisher controls using original fictional memberships."""

import hashlib
import json

import pytest

from tier0_sota.live.stage_manifest import resolve_running_code_digest
from tier0_sota.tv.publisher import project_memberships


def test_dynamic_overlap_and_static_disarm():
    sections = (
        ("NASDAQ:FSYN",),
        ("NASDAQ:FSYN", "NYSE:FSYZ"),
        (),
        ("NYSE:FSYZ",),
        ("AMEX:FSYX", "NASDAQ:FSYN"),
        (),
    )
    result = project_memberships(sections, disarmed={"FSYX"})
    assert result.local == (*sections[:4], ("NASDAQ:FSYN",), ())
    assert result.projected == (("NASDAQ:FSYN",), ("NYSE:FSYZ",), (), (), (), ())
    assert result.memberships == {"NASDAQ:FSYN": (1, 2, 5), "NYSE:FSYZ": (2, 4)}


def test_missing_heading_refused():
    with pytest.raises(ValueError, match="six"):
        project_memberships(((), ()), disarmed=set())


def test_static_display_matches_legacy_lists():
    from tier0_sota.tv.publisher import build_sections, render_watchlist
    from tier0_sota.tv.tickets import render_tv_watchlist

    projection = build_sections([], [], disarmed=set(), source_available=False)
    assert render_watchlist(projection) == render_tv_watchlist([]).encode()


def test_uncapped_display_uses_shared_eligibility_and_full_disarm():
    from tier0_sota.tv.publisher import build_sections

    rows = [
        {"symbol": f"FS{i}", "tv_symbol": f"NASDAQ:FS{i}", "grand_rank": i, "eligible": i > 0}
        for i in range(20)
    ]
    dark = [f"NASDAQ:FS{i}" for i in range(20)]
    projection = build_sections(rows[::-1], dark, disarmed={"FS2"}, source_available=True)
    assert projection.local[2] == tuple(dark[i] for i in range(1, 17) if i != 2)
    assert projection.local[3] == tuple(s for s in dark if s != "NASDAQ:FS2")
    assert len(projection.projected[3]) == 4
    unavailable = build_sections(rows, dark, disarmed=set(), source_available=False)
    assert unavailable.local[2:4] == ((), ())


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        ({"rvol": 0.4, "rvol_normalized": 3}, False),
        ({"rvol_normalized": "2.0"}, True),
        ({"hidden_volume_ratio": 1.15}, True),
        ({"darkpool_trf_ratio": 0.349}, False),
        ({"darkpool_trf_ratio": 0.35}, True),
        ({"watch_tier": "uv_darkpool_buildup"}, True),
        ({"unusual_volume_buildup": 1}, False),
        ({"unusual_volume_buildup": True}, True),
    ],
)
def test_darkpool_display_predicate(row, expected):
    from tier0_sota.tv.publisher import darkpool_unusual_volume

    assert darkpool_unusual_volume(row) is expected


def test_display_bytes_and_both_receipts_bind_the_generation():
    from tier0_sota.tv import publisher as p

    source = p.SourceIdentity(
        scan_generated_at_utc="2026-01-02T14:00:00+00:00",
        scan_code_digest="a" * 64,
        unavailable_reason=None,
    )
    stamp = "2026-01-02T14:00:01.000000+00:00"
    pub = p.DisplayPublication(
        output="tv_watchlist_sync_payload.json",
        published_at_utc=stamp,
        publisher_code_digest="a" * 64,
    )
    rows = p.project_memberships(((), (), ("NYSE:FTST",), ("NYSE:FTST",), (), ()), disarmed=set())
    text = p.render_watchlist(rows)
    payload = p.build_display_payload(rows, pub, source).model_dump_json().encode()
    common = {
        "schema_version": "tier0.tv-publication-receipt.v1",
        "published_at_utc": stamp,
        "companion_published_at_utc": stamp,
        "confirmed_at_utc": stamp,
        "confirmed_by": "SAME_TICK",
        "publisher_code_digest": "a" * 64,
        "source_scan": {
            "scan_generated_at_utc": source.scan_generated_at_utc,
            "scan_code_digest": "a" * 64,
            "source_file_sha256": "d" * 64,
            "ranking_source": "EMBEDDED",
            "ranking_file_sha256": None,
        },
        "ranking_status": "CURRENT",
        "unavailable_reason": None,
        "source_age_secs": 1,
        "max_source_age_secs": 180,
        "max_age_secs": 60,
        "producer_clock": {"timebase_id": "fiction"},
        "publisher_clock": {
            "boot_id_sha256": "a" * 64,
            "wall_unix_ns": 1767362401000000000,
            "boottime_before_ns": 100,
            "boottime_after_ns": 101,
            "clock_resolution_ns": 1,
        },
        "source_freshness": {
            "available": True,
            "verdict": "AVAILABLE",
            "ceiling_us": 180000000,
            "lower_bound_us": 999999,
            "upper_bound_us": 1000001,
        },
        "calibration": {
            s: {
                "status": "UNAVAILABLE",
                "reason": "CALIBRATION_EVIDENCE_NOT_SUPPLIED",
                "qualified_count": None,
                "cohort_count": None,
            }
            for s in ("LONG", "SHORT")
        },
        "counts": {
            "rows": 1,
            "eligible": 1,
            "disarmed": 0,
            "unavailable": 0,
            "eligible_disarmed": 0,
        },
        "watchlist": {
            "section_line_counts": [0, 0, 1, 1, 0, 0],
            "overlap_symbols": 1,
            "disarmed_excluded": 0,
            "unresolved_exchange": 0,
        },
    }

    def receipt(data, name, **changes):
        sha = hashlib.sha256(data).hexdigest()
        return json.dumps(
            {
                **common,
                "output": name,
                "document_sha256": sha,
                "readback_sha256": sha,
                "byte_length": len(data),
                **changes,
            }
        ).encode()

    a, b = receipt(text, p.WATCH_FILE), receipt(payload, p.PAYLOAD_FILE)
    assert p.verify_display_bytes(text, payload, a, b).counts.overlap_symbols == 1
    for inputs in (
        (text + b"X", payload, a, b),
        (text, payload, a, a),
        (
            text,
            payload,
            a,
            receipt(
                payload,
                p.PAYLOAD_FILE,
                source_scan={**common["source_scan"], "source_file_sha256": "f" * 64},
            ),
        ),
    ):
        with pytest.raises(ValueError):
            p.verify_display_bytes(*inputs)


@pytest.mark.parametrize(
    "ranking_at,expected",
    [
        ("2026-09-04T13:00:00.123456+00:00", True),
        ("2026-09-04T13:00:00.123455Z", False),
        ("2026-09-04T13:00:00.123456", False),
    ],
)
def test_embedded_ranking_belongs_to_exact_source_instant(ranking_at, expected):
    from tier0_sota.tv.publisher import verified_embedded_ranking

    digest = resolve_running_code_digest()
    ranking = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": ranking_at,
        "scan_code_digest": digest,
    }
    scan = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": "2026-09-04T13:00:00.123456Z",
        "scan_code_digest": digest,
        "grand_market_ranking": ranking,
    }
    if expected:
        assert verified_embedded_ranking(scan) is ranking
    else:
        with pytest.raises(ValueError):
            verified_embedded_ranking(scan)


def test_unrelated_release_cannot_attest_scan():
    from tier0_sota.tv.publisher import verified_embedded_ranking

    stamp = {"generated_at_utc": "2026-09-04T13:00:00Z", "scan_code_digest": "a" * 64}
    with pytest.raises(ValueError, match="digest"):
        verified_embedded_ranking(
            {
                **stamp,
                "schema_version": "tier0.whole-market-movers.v2",
                "grand_market_ranking": {
                    **stamp,
                    "schema_version": "tier0.grand-market-ranking.v1",
                },
            }
        )


def test_darkpool_uses_resolved_identity_and_retains_unmapped_for_counts():
    from types import SimpleNamespace

    from tier0_sota.tv import publisher

    rows = [
        {"symbol": "FXOR", "tv_symbol": "NYSE:FXOR", "rvol": 3, "extreme_mover_eligible": False},
        {"symbol": "FAAB", "tv_symbol": "NYSE:FABB", "rvol": 4},
        {"symbol": "FXNM", "rvol_normalized": 2.5},
        {"symbol": "FXNO", "rvol": 1},
    ]

    def resolve(row):
        if row["symbol"] == "FAAB":
            return SimpleNamespace(canonical_symbol=None, malformed_reason="ambiguous")
        return SimpleNamespace(canonical_symbol=row["symbol"], malformed_reason=None)

    symbols = publisher.darkpool_members(rows, resolve_identity=resolve)
    assert symbols == ["NYSE:FXOR", "FXNM"]
    projection = publisher.build_sections([], symbols, disarmed=set(), source_available=True)
    assert projection.local[3] == ("NYSE:FXOR",)
    assert projection.unresolved_exchange == 1
