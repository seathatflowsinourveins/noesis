"""Offline publisher controls using original fictional memberships."""

import hashlib
import json

import pytest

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


def test_static_display_matches_governed_bytes():
    from tier0_sota.tv.publisher import build_sections, render_watchlist

    expected = b"""###01_MACRO_REGIME_BREADTH
AMEX:SPY
NASDAQ:QQQ
AMEX:IWM
AMEX:RSP
NASDAQ:SOXX
CBOE:VIX
NASDAQ:TLT
###02_CRASH_DEFENSIVE_HEDGES
AMEX:SOXS
NASDAQ:SQQQ
AMEX:SPXS
AMEX:SDOW
###03_LIVE_MOVERS_TOP15
###04_DARKPOOL_UNUSUAL_VOL
###05_BIDIRECTIONAL_PAIRS
AMEX:SOXL
AMEX:SOXS
NASDAQ:TQQQ
NASDAQ:SQQQ
AMEX:UPRO
AMEX:SPXS
###06_OVERNIGHT_24X5_LEADERS
NASDAQ:NVDA
NASDAQ:TSLA
NASDAQ:AMD
NASDAQ:PLTR
NASDAQ:SMCI
NASDAQ:MSTR
NASDAQ:COIN
NASDAQ:AVGO
NASDAQ:META
"""
    projection = build_sections([], [], disarmed=set(), source_available=False)
    assert len(expected) == 445
    assert hashlib.sha256(expected).hexdigest() == (
        "ec93a46e7a007ffefed8f5b8220f4d1b6e8d5f0fe5a429e07d84ee2cbf533d7b"
    )
    assert render_watchlist(projection) == expected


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
    from tests.test_tv_publisher_previews import _fixture

    from tier0_sota.tv import publisher as p

    frame = _fixture()
    source = p.SourceIdentity.model_validate(
        frame.source.model_dump(include=set(p.SourceIdentity.model_fields))
    )
    stamp = frame.publisher_clock.wall_utc
    pub = p.DisplayPublication(
        output=p.PAYLOAD_FILE, published_at_utc=stamp, publisher_code_digest=frame.publisher_digest
    )
    rows = p.project_memberships(((), (), ("NYSE:FTST",), ("NYSE:FTST",), (), ()), disarmed=set())
    text = p.render_watchlist(rows)
    payload = p.build_display_payload(rows, pub, source).model_dump_json().encode()
    counts = p.WatchCounts(
        section_line_counts=[0, 0, 1, 1, 0, 0],
        overlap_symbols=1,
        disarmed_excluded=0,
        unresolved_exchange=0,
    )
    common = frame.proof(p.WATCH_FILE, stamp, counts)

    def receipt(data, name, **changes):
        sha = hashlib.sha256(data).hexdigest()
        return json.dumps(
            {
                **frame.proof(name, stamp, counts),
                "schema_version": "tier0.tv-publication-receipt.v1",
                "confirmed_at_utc": stamp,
                "confirmed_by": "SAME_TICK",
                "output": name,
                "document_sha256": sha,
                "readback_sha256": sha,
                "byte_length": len(data),
                **changes,
            }
        ).encode()

    a, b = receipt(text, p.WATCH_FILE), receipt(payload, p.PAYLOAD_FILE)
    assert p.verify_display_bytes(text, payload, a, b).counts.overlap_symbols == 1
    with pytest.raises(ValueError, match="source age does not match"):
        p.PublicationReceipt.model_validate_json(receipt(text, p.WATCH_FILE, source_age_secs=0.25))
    for inputs in (
        (text + b"X", payload, a, b),
        (text, payload, a, a),
        (text, payload, b'{"byte_length":0,' + a[1:], b),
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


def test_darkpool_duplicate_canonical_symbol_keeps_first_exchange():
    from tier0_sota.live.ranking_contract import resolve_canonical_symbol_identity
    from tier0_sota.tv import publisher

    rows = [dict(symbol="FQAA", tv_symbol=tv, rvol=3) for tv in ("NYSE:FQAA", "NASDAQ:FQAA")]
    assert publisher.darkpool_members(rows, resolve_identity=resolve_canonical_symbol_identity) == [
        "NYSE:FQAA"
    ]
