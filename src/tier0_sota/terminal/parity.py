"""Offline 467 movers-only parity comparator & terminal control evaluators (Item 629A / 631).

Pure in-memory read-only functions that never access private publication directories or
modify any external state. Implements the 467 parity procedure (Steps 1-6) and synthetic
control invariants (freshness, surface consistency, revalidation, generation monotonicity,
and input-boundary enforcement).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, Final, Literal

from tier0_sota.terminal.manifest import (
    MAX_ALLOWED_STALENESS_SEC,
    evaluate_feed_clock_freshness,
    parse_utc_instant_strict,
)

PARITY_TIMEFRAME_LABELS: Final[tuple[str, ...]] = ("1m", "5m", "15m", "1h", "1D")
PARITY_DIFF_CLASSES: Final[tuple[str, ...]] = (
    "only_in_manifest",
    "only_in_terminal",
    "outside_listed_in_manifest",
    "rank_differs",
    "eligibility_differs",
    "disarmed_flag_differs",
    "disarm_reasons_differ",
    "slot_state_differs_rows",
    "slot_state_differs_slots",
    "slot_reason_differs_slots",
    "counts_differ",
)
PARITY_IDENTITY_KEYS: Final[tuple[str, ...]] = (
    "scan_generated_at_utc",
    "scan_code_digest",
    "source_file_sha256",
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"[0-9a-f]{64}")

_FORBIDDEN_INPUT_TOKENS: Final[tuple[str, ...]] = (
    "live_meta_trend_manifest",
    "private manifest",
    "tradingview",
)


def _unavailable_parity_result(reason: str) -> dict[str, Any]:
    return {
        "shared_report": {
            "disposition": "UNAVAILABLE",
            "counts": None,
            "differences": None,
            "digests": None,
        },
        "private_record": {"unavailable_reason": reason},
    }


def compare_terminal_to_private_manifest(
    manifest: Mapping[str, Any],
    terminal_record: Mapping[str, Any],
) -> dict[str, Any]:
    """Run the 467 movers-only private parity comparison (Steps 1-6) purely in memory.

    Returns ``{"shared_report": ..., "private_record": ...}`` where ``shared_report``
    contains strictly a disposition word, whole-number counts/differences, and (when matched)
    the two scan-side SHA-256 digests — zero symbols, zero rows, zero reason texts.
    """
    source = manifest.get("source_scan")
    if not isinstance(source, Mapping):
        return _unavailable_parity_result("PUBLICATION_NOT_AVAILABLE")

    # Step 1: publication usability
    if source.get("ranking_status") != "CURRENT" or source.get("unavailable_reason") is not None:
        return _unavailable_parity_result("PUBLICATION_NOT_AVAILABLE")

    # Step 2: private scan identity match
    scan = terminal_record.get("scan")
    if not isinstance(scan, Mapping):
        return _unavailable_parity_result("IDENTITY_MISSING")
    if any(scan.get(key) is None or source.get(key) is None for key in PARITY_IDENTITY_KEYS):
        return _unavailable_parity_result("IDENTITY_MISSING")

    scan_dt = parse_utc_instant_strict(scan.get("scan_generated_at_utc"))
    src_dt = parse_utc_instant_strict(source.get("scan_generated_at_utc"))
    if (
        scan_dt is None
        or src_dt is None
        or scan_dt != src_dt
        or any(scan[key] != source[key] for key in PARITY_IDENTITY_KEYS[1:])
    ):
        return _unavailable_parity_result("IDENTITY_NOT_MATCHED")

    # Steps 3 & 4: movers-only population comparison by symbol
    manifest_rows = manifest.get("rows") or []
    terminal_rows = terminal_record.get("rows") or []
    outside_rows = terminal_record.get("rows_outside_manifest_population") or []

    left: dict[str, Mapping[str, Any]] = {str(r["symbol"]): r for r in manifest_rows}
    right: dict[str, Mapping[str, Any]] = {str(r["symbol"]): r for r in terminal_rows}

    diff: dict[str, int] = dict.fromkeys(PARITY_DIFF_CLASSES, 0)
    diff["only_in_manifest"] = len(left.keys() - right.keys())
    diff["only_in_terminal"] = len(right.keys() - left.keys())
    diff["outside_listed_in_manifest"] = sum(1 for r in outside_rows if str(r["symbol"]) in left)

    for sym in left.keys() & right.keys():
        a = left[sym]
        b = right[sym]
        diff["rank_differs"] += int(a["grand_rank"] != b["grand_rank"])
        diff["eligibility_differs"] += int(a["eligible"] != b["eligible"])
        diff["disarmed_flag_differs"] += int(a["disarmed"] != b["disarmed"])
        diff["disarm_reasons_differ"] += int(set(a["disarm_reasons"]) != set(b["disarm_reasons"]))

        slot_states_diff = 0
        for label in PARITY_TIMEFRAME_LABELS:
            mine = a["timeframes"][label]
            theirs = b["slots"][label]
            if label == "1D":
                differs = (mine["prior_bar_state"], mine["current_bar_state"]) != (
                    theirs["prior_state"],
                    theirs["current_state"],
                )
            else:
                differs = mine["bar_state"] != theirs["state"]
            slot_states_diff += int(differs)
            diff["slot_reason_differs_slots"] += int(mine["unavailable_reason"] != theirs["reason"])
        diff["slot_state_differs_slots"] += slot_states_diff
        diff["slot_state_differs_rows"] += int(bool(slot_states_diff))

    def _tally(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
        return {
            "rows": len(rows),
            "eligible": sum(1 for r in rows if bool(r["eligible"])),
            "disarmed": sum(1 for r in rows if bool(r["disarmed"])),
        }

    manifest_counts = manifest["counts"]
    counts = {
        "manifest": {
            key: int(manifest_counts[key])
            for key in ("rows", "eligible", "disarmed", "unavailable")
        },
        "terminal": _tally(terminal_rows),
        "outside_not_compared": _tally(outside_rows),
    }
    diff["counts_differ"] = sum(
        int(counts["manifest"][key] != counts["terminal"][key])
        for key in ("rows", "eligible", "disarmed")
    )

    disposition: Literal["PASS", "MISMATCH"] = "MISMATCH" if any(diff.values()) else "PASS"
    return {
        "shared_report": {
            "disposition": disposition,
            "counts": counts,
            "differences": diff,
            "digests": {
                "scan_code_digest": str(source["scan_code_digest"]),
                "source_file_sha256": str(source["source_file_sha256"]),
            },
        },
        "private_record": {"unavailable_reason": None},
    }


def is_sanitized_shared_parity_report(report: Mapping[str, Any]) -> bool:
    """Verify a shared parity report carries ONLY disposition, whole numbers, and two digests."""
    if set(report) != {"disposition", "counts", "differences", "digests"}:
        return False
    disp = report["disposition"]
    if disp not in ("PASS", "MISMATCH", "UNAVAILABLE"):
        return False
    if disp == "UNAVAILABLE":
        return (
            report["counts"] is None and report["differences"] is None and report["digests"] is None
        )
    counts = report["counts"]
    diffs = report["differences"]
    digests = report["digests"]
    if not (
        isinstance(counts, Mapping) and isinstance(diffs, Mapping) and isinstance(digests, Mapping)
    ):
        return False
    if set(counts) != {"manifest", "terminal", "outside_not_compared"}:
        return False
    if set(diffs) != set(PARITY_DIFF_CLASSES):
        return False
    if set(digests) != {"scan_code_digest", "source_file_sha256"}:
        return False
    nums = [v for grp in counts.values() for v in grp.values()] + list(diffs.values())
    if not all(type(v) is int and v >= 0 for v in nums):
        return False
    return all(isinstance(v, str) and bool(_SHA256_RE.fullmatch(v)) for v in digests.values())


def evaluate_surface_consistency(surfaces: Mapping[str, str]) -> bool:
    """Return True iff every terminal surface carries the exact same generation and status."""
    return bool(surfaces) and len(set(surfaces.values())) == 1


def revalidate_staged_intent(
    staged: Mapping[str, Any],
    at_confirmation: Mapping[str, Any],
) -> dict[str, Any]:
    """Revalidate generation, freshness, eligibility, and disarm posture at confirmation."""
    passed = (
        at_confirmation.get("generation") == staged.get("generation")
        and at_confirmation.get("feed_status") == "CURRENT"
        and bool(at_confirmation.get("eligible")) is True
        and bool(at_confirmation.get("disarmed")) is False
    )
    if passed:
        return {"revalidation": "PASSED"}
    return {"revalidation": "FAILED", "confirmation": "REFUSED"}


def select_monotonic_generation(
    current_generation: str,
    delivered_generation: str,
) -> tuple[str, bool]:
    """Prevent an older generation from replacing a newer generation on reconnect (C30)."""

    def _gen_key(gen: str) -> tuple[int, str]:
        m = re.search(r"(\d+)$", gen.strip())
        return (int(m.group(1)), gen) if m else (-1, gen)

    if _gen_key(delivered_generation) < _gen_key(current_generation):
        return current_generation, False
    return delivered_generation, True


def validate_terminal_input_sources(inputs_read: Sequence[str]) -> tuple[bool, list[str]]:
    """Refuse any private manifest or TradingView material as a terminal generation input."""
    violations = [
        item
        for item in inputs_read
        if any(tok in str(item).lower() for tok in _FORBIDDEN_INPUT_TOKENS)
    ]
    return len(violations) == 0, violations


def validate_intent_origin(origin: str) -> bool:
    """Allow intent staging strictly from the local terminal generation (never TradingView)."""
    low = str(origin or "").strip().lower()
    if "tradingview" in low:
        return False
    return low.startswith("local generation")


def evaluate_control_freshness(
    *,
    feed_clock_utc: Any,
    evaluated_at_utc: Any,
    max_allowed_staleness_sec: int | float = MAX_ALLOWED_STALENESS_SEC,
) -> Literal["CURRENT", "STALE", "UNAVAILABLE"]:
    """Evaluate feed freshness with exact inclusive <= limit boundary at native precision."""
    status, _ = evaluate_feed_clock_freshness(
        feed_clock_utc,
        evaluated_at_utc,
        max_allowed_staleness_sec=max_allowed_staleness_sec,
    )
    return status


_REJECTED_FEED_CLOCK_SUBSTITUTES: Final[frozenset[str]] = frozenset(
    {
        "unrelated quote",
        "dark-pool timestamp",
        "heartbeat",
        "bar-close",
        "scan",
        "page refresh",
    }
)


def evaluate_symbol_feed_clock_strict(
    *,
    symbol: str,
    own_update_utc: Any,
    evaluated_at_utc: Any,
    max_allowed_staleness_sec: int | float = MAX_ALLOWED_STALENESS_SEC,
    offered_instead: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate per-symbol feed status per 467 Erratum 01 (C09, C10, C39-C43, C46).

    Strictly uses only the symbol's own authenticated source update timestamp.
    Explicitly refuses unrelated quotes, dark-pool timestamps, feed-wide heartbeats,
    bar-close times, scan timestamps, and page refreshes as stand-ins.
    """
    _ = offered_instead  # Intentionally never allowed to stand in for own_update_utc
    status = evaluate_control_freshness(
        feed_clock_utc=own_update_utc,
        evaluated_at_utc=evaluated_at_utc,
        max_allowed_staleness_sec=max_allowed_staleness_sec,
    )
    return {
        "symbol": str(symbol).strip().upper(),
        "feed_status": status,
    }


def evaluate_ranking_eligibility_with_feed(
    *,
    feed_status: str,
    ranking_status: str,
    row: Mapping[str, Any],
) -> dict[str, Any]:
    """Enforce C44 & C45: a CURRENT feed never refreshes a stale ranking or arms a row."""
    _ = feed_status  # CURRENT feed alone cannot upgrade ranking_status or row eligibility
    is_disarmed = bool(row.get("disarmed")) or bool(row.get("disarm_reasons"))
    is_eligible = (
        False if (is_disarmed or ranking_status != "CURRENT") else bool(row.get("eligible", False))
    )
    return {
        "ranking_status": str(ranking_status),
        "row": {
            "symbol": str(row.get("symbol") or "").strip().upper(),
            "eligible": is_eligible,
        },
    }


__all__ = [
    "PARITY_DIFF_CLASSES",
    "PARITY_IDENTITY_KEYS",
    "PARITY_TIMEFRAME_LABELS",
    "compare_terminal_to_private_manifest",
    "evaluate_control_freshness",
    "evaluate_ranking_eligibility_with_feed",
    "evaluate_surface_consistency",
    "evaluate_symbol_feed_clock_strict",
    "is_sanitized_shared_parity_report",
    "revalidate_staged_intent",
    "select_monotonic_generation",
    "validate_intent_origin",
    "validate_terminal_input_sources",
]
