"""Offline publisher controls using original fictional memberships."""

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
