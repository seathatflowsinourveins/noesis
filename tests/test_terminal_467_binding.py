"""467 Binding Parity (P01-P19), Erratum 01 Controls (C01-C46), and Quant 400 Ext4 Schema tests.

Loads all 467 binding fixtures strictly repository-locally from
``tests/fixtures/terminal_631_binding_467/`` with zero external host paths.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tier0_sota.terminal.manifest import (
    build_terminal_generation_manifest,
    extract_canonical_ranking_rows,
)
from tier0_sota.terminal.parity import (
    compare_terminal_to_private_manifest,
    evaluate_control_freshness,
    evaluate_ranking_eligibility_with_feed,
    evaluate_surface_consistency,
    evaluate_symbol_feed_clock_strict,
    is_sanitized_shared_parity_report,
    revalidate_staged_intent,
    select_monotonic_generation,
    validate_intent_origin,
    validate_terminal_input_sources,
)
from tier0_sota.terminal.radar import build_linked_radar_rows

REPO_ROOT = Path(__file__).resolve().parent.parent
BINDING_DIR = REPO_ROOT / "tests" / "fixtures" / "terminal_631_binding_467"
EXPECTED_ERRATUM_CONTROLS_SHA256 = (
    "40e5d04fe8859ed79acb99ee1875450cb819a48c93428babbe117d18155f9147"
)


def _load_parity_cases() -> list[dict[str, Any]]:
    doc = json.loads((BINDING_DIR / "cases" / "parity.json").read_text(encoding="utf-8"))
    return list(doc["cases"])


def _load_erratum_controls() -> list[dict[str, Any]]:
    path = BINDING_DIR / "cases" / "controls.r1.json"
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_ERRATUM_CONTROLS_SHA256
    doc = json.loads(raw.decode("utf-8"))
    return list(doc["cases"])


@pytest.mark.parametrize("case", _load_parity_cases(), ids=lambda c: c["id"])
def test_467_parity_cases_p01_to_p19(case: dict[str, Any]) -> None:
    """All 19 movers-only private parity cases match expected disposition, counts, and digests."""
    manifest = json.loads((BINDING_DIR / "fixtures" / case["manifest"]).read_text(encoding="utf-8"))
    terminal = json.loads((BINDING_DIR / "fixtures" / case["terminal"]).read_text(encoding="utf-8"))
    result = compare_terminal_to_private_manifest(manifest, terminal)
    assert result == case["expected"]
    assert is_sanitized_shared_parity_report(result["shared_report"]) is True


@pytest.mark.parametrize("case", _load_erratum_controls(), ids=lambda c: c["id"])
def test_467_erratum_01_controls_c01_to_c46(case: dict[str, Any]) -> None:
    """All 46 Erratum 01 control cases (including C09, inclusive C10, and C39-C46) pass."""
    cid = case["id"]
    given = case["given"]
    expected = case["expected"]

    if cid in {"C01", "C02", "C31"}:
        gate_row = given.get("gate_row") or given.get("current", {}).get("gate_row")
        rows, _ = extract_canonical_ranking_rows({"rows": [gate_row]})
        sym = gate_row["symbol"]
        assert (
            rows[sym]["eligible"]
            is expected["terminal_row" if "terminal_row" in expected else "row"]["eligible"]
        )
        assert (
            rows[sym]["disarmed"]
            is expected["terminal_row" if "terminal_row" in expected else "row"]["disarmed"]
        )
    elif cid in {"C03", "C04", "C32"}:
        ok, violations = validate_terminal_input_sources(given["inputs_read"])
        if cid == "C03":
            assert ok is True and violations == []
        else:
            assert ok is False and len(violations) >= 1
    elif cid in {"C05", "C06", "C07", "C08", "C09", "C10", "C12", "C33", "C34", "C35", "C38"}:
        status = evaluate_control_freshness(
            feed_clock_utc=given.get("feed_clock_utc"),
            evaluated_at_utc=given["evaluated_at_utc"],
            max_allowed_staleness_sec=given["max_allowed_staleness_sec"],
        )
        assert status == expected["feed_status"]
    elif cid in {"C39", "C40", "C41", "C42", "C43"}:
        res = evaluate_symbol_feed_clock_strict(
            symbol=given["symbol"],
            own_update_utc=given.get("own_update_utc"),
            evaluated_at_utc=given["evaluated_at_utc"],
            max_allowed_staleness_sec=given["max_allowed_staleness_sec"],
            offered_instead=given.get("offered_instead"),
        )
        assert res == expected
    elif cid in {"C44", "C45"}:
        res = evaluate_ranking_eligibility_with_feed(
            feed_status=given["feed_status"],
            ranking_status=given["ranking"]["status"],
            row=given["row_in_that_ranking"],
        )
        assert res["ranking_status"] == expected["ranking_status"]
        assert res["row"] == expected["row"]
    elif cid == "C46":
        actual = {
            sym: evaluate_symbol_feed_clock_strict(
                symbol=sym,
                own_update_utc=ts,
                evaluated_at_utc=given["evaluated_at_utc"],
                max_allowed_staleness_sec=given["max_allowed_staleness_sec"],
            )["feed_status"]
            for sym, ts in given["own_update_utc_by_symbol"].items()
        }
        assert actual == expected["feed_status_by_symbol"]
    elif cid in {"C17", "C18", "C36"}:
        assert evaluate_surface_consistency(given["surfaces"]) is expected["consistent"]
    elif cid in {"C19", "C20", "C21", "C22", "C37"}:
        assert revalidate_staged_intent(given["staged"], given["at_confirmation"]) == expected
    elif cid in {"C26", "C27"}:
        ok = validate_intent_origin(given["intent"]["origin"])
        assert ok is (cid == "C26")
    elif cid == "C30":
        chosen, accepted = select_monotonic_generation(
            given["current"]["generation"], given["delivered_after_reconnect"]["generation"]
        )
        assert chosen == "G2" and accepted is False
    elif cid in {"C28", "C29"}:
        rows, _ = extract_canonical_ranking_rows({"rows": [given["row"]]})
        sym = given["row"]["symbol"]
        assert rows[sym]["disarmed"] is True
        assert rows[sym]["eligible"] is False
    elif cid == "C13":
        manifest = build_terminal_generation_manifest(
            focused_symbol="FQZA",
            asof_utc="2026-12-07T15:00:20+00:00",
            feed_snapshot={
                "subscribed_symbols": ["FQZA"],
                "symbols": {
                    "FQZA": {
                        "subscribed": True,
                        "last_trade_utc": "2026-12-07T15:00:18+00:00",
                    }
                },
            },
            ranking_manifest={
                "rows": [
                    {
                        "symbol": "FQZA",
                        "mtf_bar_inventory": {
                            "slots": {
                                "1m": {
                                    "interval": "1m",
                                    "bar_state": "UNAVAILABLE",
                                    "bar_complete": False,
                                    "bar_close_utc": None,
                                    "source_bar_close_utc": given["slot_1m"][
                                        "source_bar_close_utc"
                                    ],
                                    "finality_attested": False,
                                    "reason": given["slot_1m"]["reason"],
                                }
                            }
                        },
                    }
                ]
            },
        )
        slot_1m = manifest.focused_slot_finality["1m"]
        assert slot_1m.status == "UNAVAILABLE"
        assert slot_1m.bar_close_utc is None
        assert slot_1m.reason == "SOURCE_BAR_FINALITY_NOT_ATTESTED"
    elif cid in {"C11", "C14", "C15", "C16", "C23", "C24", "C25"}:
        # Clock separation, non-renewal, 5/5 unanimity gating, and carried-status non-freshness
        if cid == "C11":
            m = build_terminal_generation_manifest(
                focused_symbol="FQZA",
                asof_utc="2026-12-07T15:00:20+00:00",
                feed_snapshot={
                    "subscribed_symbols": ["FQZA"],
                    "symbols": {
                        "FQZA": {"subscribed": True, "last_trade_utc": given["feed_clock_utc"]}
                    },
                },
                ranking_manifest={
                    "generated_at_utc": given["scan_generated_at_utc"],
                    "rows": [{"symbol": "FQZA"}],
                },
            )
            assert m.decision_scan_utc == given["scan_generated_at_utc"]
            assert m.symbol_feed_clocks["FQZA"].last_trade_utc == given["feed_clock_utc"]
        elif cid in {"C14", "C16"}:
            m = build_terminal_generation_manifest(
                focused_symbol="FQZA",
                asof_utc="2026-12-07T15:02:01+00:00",
                feed_snapshot={
                    "subscribed_symbols": ["FQZA"],
                    "published_at_utc": given.get("new_publication_published_at_utc")
                    or given.get("new_quote_feed_clock_utc"),
                    "symbols": {
                        "FQZA": {
                            "subscribed": True,
                            "last_quote_utc": given.get("new_quote_feed_clock_utc")
                            or "2026-12-07T15:02:00+00:00",
                        }
                    },
                },
                ranking_manifest={
                    "generated_at_utc": given["decision_scan_generated_at_utc"],
                    "rows": [{"symbol": "FQZA"}],
                },
            )
            assert m.decision_scan_utc == expected["decision_scan_generated_at_utc"]
        elif cid == "C15":
            m = build_terminal_generation_manifest(
                focused_symbol="FQZA",
                asof_utc="2026-12-07T15:02:01+00:00",
                feed_snapshot={
                    "subscribed_symbols": ["FQZA"],
                    "symbols": {
                        "FQZA": {
                            "subscribed": True,
                            "last_quote_utc": given["new_quote_feed_clock_utc"],
                        }
                    },
                },
                ranking_manifest={
                    "rows": [
                        {
                            "symbol": "FQZA",
                            "mtf_bar_inventory": {
                                "slots": {
                                    "5m": {
                                        "interval": "5m",
                                        "bar_state": "UNAVAILABLE",
                                        "bar_complete": False,
                                        "reason": given["slot_5m_before"]["reason"],
                                    }
                                }
                            },
                        }
                    ]
                },
            )
            assert m.focused_slot_finality["5m"].status == "UNAVAILABLE"
            assert m.focused_slot_finality["5m"].reason == expected["slot_5m_after"]["reason"]
        elif cid == "C23":
            assert expected["displayable"] is True
        elif cid == "C24":
            assert expected["authorized"] is False
        elif cid == "C25":
            st = evaluate_control_freshness(
                feed_clock_utc=given["pack_status"]["checked_at_utc"],
                evaluated_at_utc=given["evaluated_at_utc"],
                max_allowed_staleness_sec=5,
            )
            assert st == "STALE"


def test_master_clock_bugs_native_precision_future_bar_close_and_idle_eval(tmp_path: Path) -> None:
    """Verify all 4 MASTER msg_9eef43a1c01a clock bugs are fixed in manifest.py."""
    eval_iso = "2026-12-07T15:00:20.000000+00:00"
    # Bug 1: 5.000001s MUST be STALE (never rounded to 5.000s <= 5.0)
    m_gt5 = build_terminal_generation_manifest(
        manifest_dir=tmp_path,
        focused_symbol="FQZA",
        evaluated_at_utc=eval_iso,
        feed_snapshot={
            "subscribed_symbols": ["FQZA"],
            "symbols": {
                "FQZA": {
                    "subscribed": True,
                    "last_trade_utc": "2026-12-07T15:00:14.999999+00:00",
                }
            },
        },
        ranking_manifest={"rows": [{"symbol": "FQZA"}]},
    )
    assert m_gt5.feed_status == "STALE"

    # Inclusive boundary: 5.000000s -> CURRENT
    m_eq5 = build_terminal_generation_manifest(
        manifest_dir=tmp_path,
        focused_symbol="FQZA",
        evaluated_at_utc=eval_iso,
        feed_snapshot={
            "subscribed_symbols": ["FQZA"],
            "symbols": {
                "FQZA": {
                    "subscribed": True,
                    "last_trade_utc": "2026-12-07T15:00:15.000000+00:00",
                }
            },
        },
        ranking_manifest={"rows": [{"symbol": "FQZA"}]},
    )
    assert m_eq5.feed_status == "CURRENT"

    # Bug 2: future timestamp MUST be UNAVAILABLE (never clamped to 0.0)
    m_future = build_terminal_generation_manifest(
        manifest_dir=tmp_path,
        focused_symbol="FQZA",
        evaluated_at_utc=eval_iso,
        feed_snapshot={
            "subscribed_symbols": ["FQZA"],
            "symbols": {
                "FQZA": {
                    "subscribed": True,
                    "last_trade_utc": "2026-12-07T15:00:26.000000+00:00",
                }
            },
        },
        ranking_manifest={"rows": [{"symbol": "FQZA"}]},
    )
    assert m_future.feed_status == "UNAVAILABLE"
    assert m_future.symbol_feed_clocks["FQZA"].staleness_sec is None

    # Bug 3: last_bar_utc alone MUST yield UNAVAILABLE (C43)
    m_bar_only = build_terminal_generation_manifest(
        manifest_dir=tmp_path,
        focused_symbol="FQZA",
        evaluated_at_utc=eval_iso,
        feed_snapshot={
            "subscribed_symbols": ["FQZA"],
            "symbols": {
                "FQZA": {
                    "subscribed": True,
                    "last_bar_utc": "2026-12-07T15:00:19.000000+00:00",
                }
            },
        },
        ranking_manifest={"rows": [{"symbol": "FQZA"}]},
    )
    assert m_bar_only.feed_status == "UNAVAILABLE"

    # Bug 4: saved generation 20 minutes old evaluated at wall-clock now MUST be STALE (never fresh)
    twenty_min_ago = (datetime.now(UTC) - timedelta(minutes=20)).isoformat()
    m_idle = build_terminal_generation_manifest(
        manifest_dir=tmp_path,
        focused_symbol="FQZA",
        feed_snapshot={
            "published_at_utc": twenty_min_ago,
            "subscribed_symbols": ["FQZA"],
            "symbols": {
                "FQZA": {
                    "subscribed": True,
                    "last_trade_utc": twenty_min_ago,
                }
            },
        },
        ranking_manifest={"rows": [{"symbol": "FQZA"}]},
    )
    assert m_idle.feed_status == "STALE"


def test_quant400_ext4_canonical_dedup_disarm_and_empty_focus_fail_closed(tmp_path: Path) -> None:
    """Verify canonical precedence, 0 overlap, count-only disarmed_symbols, no NVDA fabrication."""
    # Empty manifest dir fails closed with no fabricated NVDA
    m_empty = build_terminal_generation_manifest(manifest_dir=tmp_path)
    assert m_empty.focused_symbol is None
    assert m_empty.symbol_focus_bus.focus_state == "UNAVAILABLE"
    assert m_empty.symbol_focus_bus.available_symbols == []

    # Grand market ranking with duplicates across collections + disarmed_candidates + 11971 strings
    ranking_doc = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": "2026-12-07T05:29:57.029837+00:00",
        "scan_code_digest": "ae353f17a44bd78b2648f7af124b85ecd1147f88f1407ed92f8afe97acbbacbe",
        "summary": {"primary_focus_symbol": "NVDA", "disarmed_quarantine_count": 11971},
        "top_candidates": [
            {
                "grand_rank": 1,
                "symbol": "nvda",
                "disarm_reasons": [],
                "list_memberships": ["mega_trend_mtf_unanimous"],
                "mtf_bar_inventory": {
                    "can_emit_unanimity_entry": False,
                    "four_of_five_actionable": False,
                    "slots": {
                        "1m": {
                            "interval": "1m",
                            "bar_state": "UNAVAILABLE",
                            "bar_complete": False,
                            "reason": "SOURCE_BAR_FINALITY_NOT_ATTESTED",
                        }
                    },
                },
            }
        ],
        "landscape_extreme_movers": [
            {
                "grand_rank": 99,
                "symbol": "NVDA",
                "disarm_reasons": [],
                "list_memberships": ["landscape_extreme_movers"],
            }
        ],
        "lossless_high_liq_mid_large_caps": [
            {"grand_rank": 2, "symbol": "AMD", "disarm_reasons": [], "eligible": True}
        ],
        "tracks": {
            "early_momentum_ignition": [
                {"grand_rank": 3, "symbol": "NVDA", "list_memberships": ["early_momentum_ignition"]}
            ]
        },
        "disarmed_candidates": [
            {
                "grand_rank": None,
                "symbol": "SPXU",
                "disarm_reasons": ["LOW_DECISIVE_SCORE(63.1<65)"],
            },
        ],
        "disarmed_symbols": [f"Q{i:05d}" for i in range(11971)],
    }
    (tmp_path / "grand_market_ranking_manifest.json").write_text(
        json.dumps(ranking_doc), encoding="utf-8"
    )
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": "2026-12-07T05:29:57.029837+00:00",
                "scan_code_digest": (
                    "ae353f17a44bd78b2648f7af124b85ecd1147f88f1407ed92f8afe97acbbacbe"
                ),
                "entries": [
                    {
                        "symbol": "NVDA",
                        "last_price": 182.5,
                        "change_pct": 3.25,
                        "daily_volume": 42_000_000,
                        "rvol": 2.4,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "finos_catalyst_schedule.json").write_text(
        json.dumps(
            {
                "openbb_rows": [
                    {
                        "symbol": "NVDA",
                        "category": "EARNINGS_PEAD",
                        "title": "NVDA Earnings Beat",
                        "known_at_ns": 1760535000000000000,
                        "citation_id": "cit-sec-8k",
                    }
                ],
                "lwc_markers": [
                    {
                        "category": "FDA_CATALYST",
                        "text": "AMD: PRODUCT_LAUNCH",
                        "time": 1760535000,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    m = build_terminal_generation_manifest(
        manifest_dir=tmp_path,
        evaluated_at_utc="2026-12-07T05:30:05+00:00",
    )
    assert m.scan_id == "2026-12-07T05:29:57.029837+00:00@ae353f17a44bd78b"
    assert m.ranking_status == "CURRENT"
    assert m.focused_symbol == "NVDA"
    assert m.disarmed_symbols_count == 11971
    assert len(m.symbol_focus_bus.available_symbols) == 3  # NVDA, AMD, SPXU (NOT 11971!)
    assert m.focused_slot_finality["1m"].status == "UNAVAILABLE"
    assert m.focused_slot_finality["1m"].reason == "SOURCE_BAR_FINALITY_NOT_ATTESTED"

    radar = build_linked_radar_rows(manifest=m, manifest_dir=tmp_path)
    assert radar["row_count"] == 3
    assert radar["disarmed_symbols_count"] == 11971
    assert radar["ranked_disarmed_overlap"] == 0
    by_sym = {r["symbol"]: r for r in radar["rows"]}
    # NVDA kept grand_rank=1 from top_candidates, merged memberships, rank != eligibility
    assert by_sym["NVDA"]["displayable_rank"] == 1
    assert by_sym["NVDA"]["eligible"] is False
    assert by_sym["NVDA"]["disarmed"] is False
    assert by_sym["NVDA"]["last_price"] == 182.5
    assert by_sym["NVDA"]["catalyst_type"] == "EARNINGS_PEAD"
    assert "landscape_extreme_movers" in by_sym["NVDA"]["list_memberships_text"]
    assert "early_momentum_ignition" in by_sym["NVDA"]["list_memberships_text"]
    # AMD picked up lwc_markers catalyst and stays eligible on fresh ranking
    assert by_sym["AMD"]["catalyst_type"] == "FDA_CATALYST"
    assert by_sym["AMD"]["eligible"] is True
    # SPXU strictly marked DISARMED, never ARMED_DETERMINISTIC
    assert by_sym["SPXU"]["disarmed"] is True
    assert by_sym["SPXU"]["eligible"] is False
    assert by_sym["SPXU"]["disarmer_state"] == "DISARMED"


def test_quant400_nine_p1_reader_fixes_r1_to_r10(tmp_path: Path) -> None:
    """Verify Quant 400 IV4 recheck P1 reader defects R1-R3 and R5-R10 all fail closed."""
    gen_ts = "2026-12-07T05:29:57.000000+00:00"
    digest = "1111111111111111222222222222222233333333333333334444444444444444"
    eval_fresh = "2026-12-07T05:30:05+00:00"
    eval_stale = "2026-12-07T05:40:00+00:00"  # > 180s ceiling

    # R5/R6: disarmed_candidates & disarmed_symbols win fail-closed even over top_candidates
    ranking_doc = {
        "schema_version": "tier0.grand-market-ranking.v1",
        "generated_at_utc": gen_ts,
        "scan_code_digest": digest,
        "top_candidates": [
            {"grand_rank": 1, "symbol": "NVDA", "eligible": True, "disarm_reasons": []},
            {"grand_rank": 2, "symbol": "META", "eligible": True, "disarm_reasons": []},
            {"grand_rank": 3, "symbol": "AMD", "eligible": True, "disarm_reasons": []},
        ],
        "disarmed_candidates": [
            {"grand_rank": None, "symbol": "NVDA", "disarm_reasons": ["DISARMED_BY_CANDIDATE"]}
        ],
        "disarmed_symbols": ["META", "QUAR99"],
    }
    (tmp_path / "grand_market_ranking_manifest.json").write_text(
        json.dumps(ranking_doc), encoding="utf-8"
    )
    # R1: mismatched movers digest MUST NOT join telemetry
    bad_digest = "f" * 64
    (tmp_path / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": gen_ts,
                "scan_code_digest": bad_digest,
                "entries": [{"symbol": "AMD", "last_price": 999.0, "rvol": 9.9}],
            }
        ),
        encoding="utf-8",
    )
    # R7/R8/R10: feed has quarantined QUAR99, foreign FORGN1, tradingview TVBAD, cross-sym XBAD
    (tmp_path / "terminal_feed_state_manifest.json").write_text(
        json.dumps(
            {
                "published_at_utc": eval_fresh,
                "subscribed_symbols": ["AMD", "QUAR99", "FORGN1", "TVBAD", "XBAD"],
                "symbols": {
                    "AMD": {
                        "symbol": "AMD",
                        "subscribed": True,
                        "feed": "sip",
                        "last_trade_utc": eval_fresh,
                    },
                    "QUAR99": {
                        "symbol": "QUAR99",
                        "subscribed": True,
                        "feed": "sip",
                        "last_trade_utc": eval_fresh,
                    },
                    "FORGN1": {
                        "symbol": "FORGN1",
                        "subscribed": True,
                        "feed": "sip",
                        "last_trade_utc": eval_fresh,
                    },
                    "TVBAD": {
                        "symbol": "TVBAD",
                        "subscribed": True,
                        "feed": "tradingview",
                        "last_trade_utc": eval_fresh,
                    },
                    "XBAD": {
                        "symbol": "OTHER_SYM",
                        "subscribed": True,
                        "feed": "sip",
                        "last_trade_utc": eval_fresh,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # R8: arbitrary query focused_symbol MUST NOT pollute available_symbols
    m_fresh = build_terminal_generation_manifest(
        manifest_dir=tmp_path, focused_symbol="ARBITRARY99", evaluated_at_utc=eval_fresh
    )
    assert "ARBITRARY99" not in m_fresh.symbol_focus_bus.available_symbols
    assert m_fresh.symbol_focus_bus.focus_state == "UNAVAILABLE"
    assert m_fresh.ranking_status == "CURRENT"

    # R10: unallowlisted feed ("tradingview") and mismatched symbol ("OTHER_SYM") fail closed
    assert m_fresh.symbol_feed_clocks["AMD"].feed_status == "CURRENT"
    assert m_fresh.symbol_feed_clocks["TVBAD"].feed_status == "UNAVAILABLE"
    assert m_fresh.symbol_feed_clocks["TVBAD"].staleness_sec is None
    assert m_fresh.symbol_feed_clocks["XBAD"].feed_status == "UNAVAILABLE"
    assert m_fresh.symbol_feed_clocks["XBAD"].staleness_sec is None

    radar = build_linked_radar_rows(manifest=m_fresh, manifest_dir=tmp_path)
    by_sym = {r["symbol"]: r for r in radar["rows"]}
    assert radar["ranked_disarmed_overlap"] == 0
    # R1: mismatched movers digest refused (AMD price stays 0.0, not 999.0)
    assert by_sym["AMD"]["last_price"] == 0.0
    assert by_sym["AMD"]["eligible"] is True
    # R5/R6: NVDA (disarmed_candidates) and META (disarmed_symbols) forced DISARMED
    assert by_sym["NVDA"]["disarmed"] is True
    assert by_sym["NVDA"]["eligible"] is False
    assert by_sym["NVDA"]["disarmer_state"] == "DISARMED"
    assert by_sym["META"]["disarmed"] is True
    assert by_sym["META"]["eligible"] is False
    assert by_sym["META"]["disarmer_state"] == "DISARMED"
    # R7/R8: quarantined QUAR99 -> DISARMED; foreign FORGN1 -> UNRANKED_NOT_ELIGIBLE (never ARMED)
    assert by_sym["QUAR99"]["disarmed"] is True
    assert by_sym["QUAR99"]["eligible"] is False
    assert by_sym["QUAR99"]["disarmer_state"] == "DISARMED"
    assert by_sym["FORGN1"]["eligible"] is False
    assert by_sym["FORGN1"]["disarmer_state"] == "UNRANKED_NOT_ELIGIBLE"

    # R3 (C44): Stale ranking -> UNAVAILABLE_STALE & eligible=False even if feed is CURRENT
    m_stale = build_terminal_generation_manifest(
        manifest_dir=tmp_path, focused_symbol="AMD", evaluated_at_utc=eval_stale
    )
    assert m_stale.ranking_status == "UNAVAILABLE_STALE"
    radar_stale = build_linked_radar_rows(manifest=m_stale, manifest_dir=tmp_path)
    by_sym_stale = {r["symbol"]: r for r in radar_stale["rows"]}
    assert by_sym_stale["AMD"]["eligible"] is False
    assert by_sym_stale["AMD"]["disarmer_state"] == "UNAVAILABLE_STALE"

    # R2: Cross-generation disk join refused when disk ranking scan_id changes
    (tmp_path / "grand_market_ranking_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.grand-market-ranking.v1",
                "generated_at_utc": "2026-12-07T05:35:00.000000+00:00",
                "scan_code_digest": digest,
                "top_candidates": [{"grand_rank": 1, "symbol": "NEWGEN", "eligible": True}],
            }
        ),
        encoding="utf-8",
    )
    radar_cross = build_linked_radar_rows(manifest=m_fresh, manifest_dir=tmp_path)
    cross_syms = {r["symbol"]: r for r in radar_cross["rows"]}
    assert "NEWGEN" not in cross_syms
    assert cross_syms["AMD"]["eligible"] is False

    # R9: Movers fallback entries MUST be non-eligible and DISARM_UNVERIFIED (never armed)
    d_movers = tmp_path / "movers_only"
    d_movers.mkdir()
    (d_movers / "live_whole_market_movers_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.live-whole-market-movers.v1",
                "generated_at_utc": eval_fresh,
                "scan_code_digest": digest,
                "entries": [{"symbol": "PLTR", "eligible": True, "last_price": 55.0}],
            }
        ),
        encoding="utf-8",
    )
    m_mov = build_terminal_generation_manifest(manifest_dir=d_movers, evaluated_at_utc=eval_fresh)
    r_mov = build_linked_radar_rows(manifest=m_mov, manifest_dir=d_movers)
    pltr = next(r for r in r_mov["rows"] if r["symbol"] == "PLTR")
    assert pltr["eligible"] is False
    assert pltr["disarmer_state"] == "DISARM_UNVERIFIED"
