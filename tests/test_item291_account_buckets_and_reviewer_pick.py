"""Item 291: Antigravity per-bucket reporting and the opposite-family reviewer picker.

Offline only. Every row is synthetic: no network, no real ``orca`` call, no account switch. The
``status=error`` and null-``rateLimits`` rows in particular are synthetic, because no live
Antigravity row showed either shape when this was written.

The fixtures follow the bucket layout a live account list has: four rows per account
(``gemini-weekly``, ``gemini-5h``, ``3p-weekly``, ``3p-5h``), where the five-hour row of a group
is left out once that group's weekly quota is used up. ``_payload`` adds the two five-hour rows
to the active account for that reason, so every test below runs through the four-bucket layout
unless it asks for something else.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import orca_account_failover as failover  # noqa: E402

NOW_MS = 1_800_000_000_000
FRESH_MS = NOW_MS - 60_000
DAY_MS = 86_400_000
RESET_AHEAD_MS = NOW_MS + 3 * DAY_MS
GEMINI = "gemini-weekly"
THIRD_PARTY = "3p-weekly"
SESSION = "gemini-5h"
THIRD_PARTY_SESSION = "3p-5h"
MISSING = object()
NAME_CANARY = "BucketNameCanary7391"
GROUP_CANARY = "BucketGroupCanary5527"
WINDOW_CANARY = "BucketWindowCanary8846"


def _bucket(bucket_id: str, used: Any, *, resets_at: Any = RESET_AHEAD_MS, **extra: Any) -> dict:
    return {
        "id": bucket_id,
        "name": NAME_CANARY,
        "group": GROUP_CANARY,
        "windowName": WINDOW_CANARY,
        "usedPercent": used,
        "windowMinutes": 10080,
        "resetsAt": resets_at,
        "resetDescription": None,
        **extra,
    }


def _reading(
    gemini: Any = MISSING,
    third_party: Any = MISSING,
    *,
    session: Any = MISSING,
    third_party_session: Any = MISSING,
    status: str = "ok",
    updated_at: Any = FRESH_MS,
    **extra: Any,
) -> dict[str, Any]:
    """One account's ``rateLimits`` object in the shape Orca 1.4.302 reports for Antigravity."""
    buckets = [
        _bucket(bucket_id, used)
        for bucket_id, used in (
            (GEMINI, gemini),
            (SESSION, session),
            (THIRD_PARTY, third_party),
            (THIRD_PARTY_SESSION, third_party_session),
        )
        if used is not MISSING
    ]
    reading: dict[str, Any] = {
        "provider": "antigravity",
        "session": None,
        "weekly": None,
        "buckets": buckets,
        "error": None,
        "status": status,
        **extra,
    }
    if updated_at is not MISSING:
        reading["updatedAt"] = updated_at
    return reading


def _has_row(reading: dict[str, Any], bucket_id: str) -> bool:
    return any(isinstance(b, dict) and b.get("id") == bucket_id for b in reading["buckets"])


def _third_party_weekly_is_used_up(reading: dict[str, Any]) -> bool:
    used = next(
        (
            b.get("usedPercent")
            for b in reading["buckets"]
            if isinstance(b, dict) and b.get("id") == THIRD_PARTY
        ),
        None,
    )
    return isinstance(used, (int, float)) and not isinstance(used, bool) and used >= 100


def _payload(
    rows: dict[str, Any],
    *,
    active: str = "agy-a",
    active_session: Any = 4,
    active_third_party_session: Any = 0,
) -> dict[str, Any]:
    """Orca ``account list --json`` payload; a row is a reading, ``None`` (null) or ``MISSING``.

    As on a live host, the active account carries the five-hour rows. Unless its reading
    already has them, a ``gemini-5h`` row at ``active_session`` percent is added, and a ``3p-5h``
    row at ``active_third_party_session`` percent is added beside a ``3p-weekly`` row that is not
    used up (Orca leaves ``3p-5h`` out at 100 percent). Pass ``MISSING`` for either to leave the
    active account without that row.
    """
    rate_rows: list[dict[str, Any]] = []
    for account_id, row in rows.items():
        if row is MISSING:
            continue
        if account_id == active and isinstance(row, dict) and isinstance(row.get("buckets"), list):
            added: list[dict[str, Any]] = []
            if active_session is not MISSING and not _has_row(row, SESSION):
                added.append(_bucket(SESSION, active_session))
            if (
                active_third_party_session is not MISSING
                and _has_row(row, THIRD_PARTY)
                and not _has_row(row, THIRD_PARTY_SESSION)
                and not _third_party_weekly_is_used_up(row)
            ):
                added.append(_bucket(THIRD_PARTY_SESSION, active_third_party_session))
            if added:
                row = {**row, "buckets": [*row["buckets"], *added]}
        rate_rows.append({"accountId": account_id, "rateLimits": row})
    return {
        "ok": True,
        "result": {
            "antigravity": {
                "activeAccountId": active,
                "accounts": [
                    {"id": account_id, "email": f"{account_id}@example.com"} for account_id in rows
                ],
            },
            "rateLimits": {"antigravityAccounts": rate_rows},
        },
    }


def _evaluate(
    rows: dict[str, Any],
    *,
    active_session: Any = 4,
    active_third_party_session: Any = 0,
    **kwargs: Any,
) -> dict[str, Any]:
    payload = _payload(
        rows,
        active_session=active_session,
        active_third_party_session=active_third_party_session,
    )
    return failover.evaluate_antigravity_health(payload, now_ms=NOW_MS, **kwargs)


def _candidate(decision: dict[str, Any], account_id: str) -> dict[str, Any]:
    return next(c for c in decision["candidates"] if c["account_id"] == account_id)


def _states(decision: dict[str, Any], account_id: str) -> dict[str, tuple[str, str | None]]:
    buckets = _candidate(decision, account_id)["quota_buckets"]
    return {bucket_id: (doc["state"], doc["reason"]) for bucket_id, doc in buckets.items()}


def _assert_all_unknown(decision: dict[str, Any], account_id: str, reason: str) -> None:
    assert _states(decision, account_id) == {
        GEMINI: ("unknown", reason),
        THIRD_PARTY: ("unknown", reason),
    }, account_id
    assert _candidate(decision, account_id)["headroom_buckets"] == []
    # The roll-up names an account by the first eight characters of its id, and nothing else.
    prefix = account_id[:8]
    for bucket_id in (GEMINI, THIRD_PARTY):
        report = decision["bucket_report"][bucket_id]
        assert prefix not in report["headroom_account_id_prefixes"]
        assert prefix in report["unknown_account_id_prefixes"]
    unknown = next(u for u in decision["unknown_accounts"] if u["account_id_prefix"] == prefix)
    assert unknown["reasons"] == [f"{GEMINI}:{reason}", f"{THIRD_PARTY}:{reason}"]
    assert set(unknown) == {"account_id_prefix", "is_active", "reading_age_s", "reasons"}


# --- Antigravity per-bucket reporting ---------------------------------------------------------


def test_gemini_exhausted_with_third_party_headroom_and_the_reverse() -> None:
    decision = _evaluate(
        {
            "agy-a": _reading(gemini=95, third_party=10),
            "agy-b": _reading(gemini=10, third_party=95),
        }
    )
    assert _states(decision, "agy-a") == {
        GEMINI: ("exhausted", "watermark_threshold"),
        THIRD_PARTY: ("headroom", None),
    }
    assert _states(decision, "agy-b") == {
        GEMINI: ("headroom", None),
        THIRD_PARTY: ("exhausted", "watermark_threshold"),
    }
    assert _candidate(decision, "agy-a")["headroom_buckets"] == [THIRD_PARTY]
    assert _candidate(decision, "agy-b")["headroom_buckets"] == [GEMINI]

    gemini_report = decision["bucket_report"][GEMINI]
    assert gemini_report["active_state"] == "exhausted"
    assert gemini_report["active_used_pct"] == 95.0
    assert gemini_report["headroom_account_id_prefixes"] == ["agy-b"]
    assert gemini_report["exhausted_account_id_prefixes"] == ["agy-a"]
    third_report = decision["bucket_report"][THIRD_PARTY]
    assert third_report["active_state"] == "headroom"
    assert third_report["headroom_account_id_prefixes"] == ["agy-a"]
    assert third_report["exhausted_account_id_prefixes"] == ["agy-b"]
    assert decision["unknown_accounts"] == []
    assert decision["unknown_accounts_count"] == 0


def test_both_buckets_exhausted_and_the_watermark_boundary() -> None:
    decision = _evaluate(
        {
            "agy-a": _reading(gemini=100, third_party=92),
            "agy-b": _reading(gemini=82, third_party=81.99),
        }
    )
    assert _states(decision, "agy-a") == {
        GEMINI: ("exhausted", "watermark_threshold"),
        THIRD_PARTY: ("exhausted", "watermark_threshold"),
    }
    # Exactly at the watermark counts as exhausted; just below it is headroom.
    assert _states(decision, "agy-b") == {
        GEMINI: ("exhausted", "watermark_threshold"),
        THIRD_PARTY: ("headroom", None),
    }
    assert decision["bucket_report"][GEMINI]["headroom_count"] == 0
    assert decision["bucket_report"][GEMINI]["exhausted_count"] == 2
    assert decision["bucket_report"][THIRD_PARTY]["headroom_account_id_prefixes"] == ["agy-b"]

    raised = _evaluate({"agy-a": _reading(gemini=90, third_party=92)}, threshold_pct=95.0)
    assert _candidate(raised, "agy-a")["headroom_buckets"] == [GEMINI, THIRD_PARTY]


def test_status_error_account_is_unknown_and_never_headroom() -> None:
    decision = _evaluate(
        {
            "agy-a": _reading(gemini=95, third_party=95),
            "agy-error": _reading(gemini=1, third_party=1, status="error"),
            "agy-stale-login": _reading(
                gemini=1, third_party=1, usageMetadata={"failureKind": "stale-token"}
            ),
            "agy-text-error": _reading(gemini=1, third_party=1, error="quota fetch failed"),
            "agy-unavailable": _reading(gemini=1, third_party=1, status="unavailable"),
        }
    )
    _assert_all_unknown(decision, "agy-error", "status_error")
    _assert_all_unknown(decision, "agy-stale-login", "account_unhealthy")
    _assert_all_unknown(decision, "agy-text-error", "account_unhealthy")
    _assert_all_unknown(decision, "agy-unavailable", "status_unavailable")
    for bucket_id in (GEMINI, THIRD_PARTY):
        assert decision["bucket_report"][bucket_id]["headroom_count"] == 0
    # The headline decision never points at an error-status account either.
    assert decision["recommended_target"] is None
    assert decision["healthy_alternates_count"] == 0


def test_null_missing_and_non_object_rate_limits_are_unknown_not_empty() -> None:
    decision = _evaluate(
        {
            "agy-a": _reading(gemini=95, third_party=95),
            "agy-null": None,
            "agy-missing": MISSING,
            "agy-text": "not-an-object",
            "agy-list": [],
        }
    )
    for account_id, reason in (
        ("agy-null", "rate_limits_null"),
        ("agy-missing", "rate_limits_missing"),
        ("agy-text", "rate_limits_invalid"),
        ("agy-list", "rate_limits_invalid"),
    ):
        _assert_all_unknown(decision, account_id, reason)
        cand = _candidate(decision, account_id)
        assert cand["usage_state"] == "unknown"
        assert cand["usage_unknown_reason"] == reason
        assert cand["reading_age_s"] is None
        assert cand["healthy"] is False
        for doc in cand["quota_buckets"].values():
            assert doc["used_pct"] is None
            assert doc["reading_age_s"] is None
    assert _candidate(decision, "agy-a")["usage_state"] == "known"
    assert decision["unknown_accounts_count"] == 4
    assert decision["recommended_target"] is None


def test_reading_without_buckets_is_unknown_even_with_a_low_headline_weekly() -> None:
    headline_only = {
        "status": "ok",
        "updatedAt": FRESH_MS,
        "weekly": {"usedPercent": 5, "resetsAt": RESET_AHEAD_MS},
    }
    decision = _evaluate(
        {
            "agy-a": _reading(gemini=95, third_party=95),
            "agy-headline": headline_only,
            "agy-empty": _reading(),
            "agy-gemini-only": _reading(gemini=5),
        }
    )
    _assert_all_unknown(decision, "agy-headline", "buckets_not_reported")
    _assert_all_unknown(decision, "agy-empty", "bucket_not_reported")
    # A bucket that is reported is still judged on its own when the other one is absent.
    assert _states(decision, "agy-gemini-only") == {
        GEMINI: ("headroom", None),
        THIRD_PARTY: ("unknown", "bucket_not_reported"),
    }
    assert decision["bucket_report"][THIRD_PARTY]["headroom_count"] == 0


@pytest.mark.parametrize(
    ("reading", "reason"),
    [
        (_reading(gemini=5, third_party=5, updated_at=NOW_MS - DAY_MS - 1_000), "snapshot_expired"),
        (_reading(gemini=5, third_party=5, updated_at=MISSING), "reading_age_unknown"),
        (_reading(gemini=5, third_party=5, updated_at="not-a-timestamp"), "invalid_updated_at"),
        ({**_reading(), "buckets": "oops"}, "invalid_buckets"),
        ({**_reading(), "buckets": [_bucket(GEMINI, 5), "row"]}, "invalid_buckets"),
        (
            {**_reading(), "buckets": [_bucket(GEMINI, 5), _bucket(GEMINI, 6)]},
            "invalid_buckets",
        ),
    ],
    ids=["stale", "undated", "bad-timestamp", "non-list", "non-object-row", "repeated-id"],
)
def test_stale_undated_or_malformed_readings_are_unknown(reading: dict, reason: str) -> None:
    decision = _evaluate({"agy-a": _reading(gemini=95, third_party=95), "agy-b": reading})
    _assert_all_unknown(decision, "agy-b", reason)


def test_reading_at_the_age_limit_is_still_current() -> None:
    decision = _evaluate({"agy-a": _reading(gemini=5, third_party=5, updated_at=NOW_MS - DAY_MS)})
    assert _candidate(decision, "agy-a")["headroom_buckets"] == [GEMINI, THIRD_PARTY]
    tighter = _evaluate(
        {"agy-a": _reading(gemini=5, third_party=5, updated_at=NOW_MS - 3_601_000)},
        max_snapshot_age_s=3600.0,
    )
    _assert_all_unknown(tighter, "agy-a", "snapshot_expired")


def test_bucket_row_with_its_own_stale_or_bad_timestamp_is_unknown_on_its_own() -> None:
    for own_updated_at, reason in (
        (NOW_MS - DAY_MS - 1_000, "snapshot_expired"),
        ("not-a-timestamp", "invalid_updated_at"),
    ):
        reading = _reading(third_party=5)
        reading["buckets"].append(_bucket(GEMINI, 5, updatedAt=own_updated_at))
        decision = _evaluate({"agy-a": reading})
        # The snapshot as a whole is fresh, so only the row with the bad timestamp is unknown.
        assert _states(decision, "agy-a") == {
            GEMINI: ("unknown", reason),
            THIRD_PARTY: ("headroom", None),
        }


def test_over_watermark_reading_from_an_ended_window_is_unknown() -> None:
    reading = _reading(third_party=5)
    reading["buckets"].append(_bucket(GEMINI, 100, resets_at=NOW_MS - 1_000))
    decision = _evaluate({"agy-a": reading})
    assert _states(decision, "agy-a") == {
        GEMINI: ("unknown", "expired_reset_window"),
        THIRD_PARTY: ("headroom", None),
    }
    assert _candidate(decision, "agy-a")["quota_buckets"][GEMINI]["reset_window_expired"] is True


@pytest.mark.parametrize(
    "bad_pct",
    [float("nan"), float("inf"), float("-inf"), None, "50", True, -1, 100.5, MISSING],
    ids=["nan", "inf", "-inf", "null", "string", "bool", "negative", "over-100", "absent"],
)
def test_non_finite_or_missing_percentage_is_rejected_per_bucket(bad_pct: Any) -> None:
    reading = _reading(third_party=10)
    bad_row = _bucket(GEMINI, bad_pct)
    if bad_pct is MISSING:
        del bad_row["usedPercent"]
    reading["buckets"].append(bad_row)
    decision = _evaluate({"agy-a": reading})
    # Only the bucket with the bad percentage is unknown; the other is judged on its own.
    assert _states(decision, "agy-a") == {
        GEMINI: ("unknown", "invalid_usage_percent"),
        THIRD_PARTY: ("headroom", None),
    }
    assert _candidate(decision, "agy-a")["quota_buckets"][GEMINI]["used_pct"] is None


def test_gemini_session_window_gates_only_the_gemini_bucket() -> None:
    decision = _evaluate({"agy-a": _reading(gemini=10, third_party=10, session=95)})
    assert _states(decision, "agy-a") == {
        GEMINI: ("exhausted", "watermark_threshold"),
        THIRD_PARTY: ("headroom", None),
    }
    gemini_doc = _candidate(decision, "agy-a")["quota_buckets"][GEMINI]
    assert gemini_doc["limiting_bucket"] == SESSION
    assert gemini_doc["used_pct"] == 10.0
    assert gemini_doc["session_used_pct"] == 95.0

    under = _evaluate({"agy-a": _reading(gemini=10, third_party=10, session=4)})
    assert _candidate(under, "agy-a")["headroom_buckets"] == [GEMINI, THIRD_PARTY]

    ended = _reading(gemini=10, third_party=10)
    ended["buckets"].append(_bucket(SESSION, 95, resets_at=NOW_MS - 1_000))
    assert _states(_evaluate({"agy-a": ended}), "agy-a")[GEMINI] == (
        "unknown",
        "expired_reset_window",
    )


def test_gemini_5h_row_watermark_boundary() -> None:
    at_line = _evaluate({"agy-a": _reading(gemini=10, third_party=10, session=82)})
    assert _states(at_line, "agy-a")[GEMINI] == ("exhausted", "watermark_threshold")
    assert _candidate(at_line, "agy-a")["quota_buckets"][GEMINI]["limiting_bucket"] == SESSION
    below = _evaluate({"agy-a": _reading(gemini=10, third_party=10, session=81.99)})
    assert _states(below, "agy-a")[GEMINI] == ("headroom", None)
    # The five-hour row never moves the third-party bucket.
    assert _states(at_line, "agy-a")[THIRD_PARTY] == ("headroom", None)


def _headline_session(used: Any) -> dict[str, Any]:
    return {"usedPercent": used, "windowMinutes": 300, "resetsAt": NOW_MS + 3_600_000}


@pytest.mark.parametrize(
    ("headline_used", "expected"),
    [
        (95, ("exhausted", "watermark_threshold")),
        (82, ("exhausted", "watermark_threshold")),
        (81.99, ("headroom", None)),
        (4, ("headroom", None)),
    ],
)
def test_active_account_without_a_5h_row_is_judged_on_the_headline_session(
    headline_used: float, expected: tuple[str, str | None]
) -> None:
    reading = _reading(gemini=10, third_party=10, session=MISSING)
    reading["session"] = _headline_session(headline_used)
    decision = _evaluate({"agy-a": reading}, active_session=MISSING)
    assert _states(decision, "agy-a") == {GEMINI: expected, THIRD_PARTY: ("headroom", None)}
    gemini_doc = _candidate(decision, "agy-a")["quota_buckets"][GEMINI]
    assert gemini_doc["session_used_pct"] == float(headline_used)
    assert gemini_doc["limiting_bucket"] == ("session" if expected[0] == "exhausted" else None)


@pytest.mark.parametrize(
    ("row_used", "headline_used", "expected_state", "limiting"),
    [
        (95, 4, "exhausted", "gemini-5h"),
        (4, 95, "exhausted", "session"),
        (82, 82, "exhausted", "gemini-5h"),
        (4, 82, "exhausted", "session"),
        (40, 81.99, "headroom", None),
        (81.99, 40, "headroom", None),
    ],
)
def test_the_5h_row_and_the_headline_session_are_both_judged(
    row_used: float, headline_used: float, expected_state: str, limiting: str | None
) -> None:
    # When both are reported and disagree, the higher one decides: neither hides the other.
    for is_active in (True, False):
        reading = _reading(gemini=10, third_party=10, session=row_used)
        reading["session"] = _headline_session(headline_used)
        rows = {"agy-a": reading} if is_active else {"agy-x": _reading(), "agy-a": reading}
        decision = failover.evaluate_antigravity_health(
            _payload(rows, active="agy-a" if is_active else "agy-x"), now_ms=NOW_MS
        )
        gemini_doc = _candidate(decision, "agy-a")["quota_buckets"][GEMINI]
        assert gemini_doc["state"] == expected_state, is_active
        assert gemini_doc["limiting_bucket"] == limiting, is_active
        assert gemini_doc["session_used_pct"] == float(max(row_used, headline_used)), is_active
        assert _states(decision, "agy-a")[THIRD_PARTY] == ("headroom", None), is_active


def test_inactive_account_with_a_headline_session_is_judged_on_it_too() -> None:
    reading = _reading(gemini=10, third_party=10, session=MISSING)
    reading["session"] = _headline_session(95)
    decision = _evaluate({"agy-a": _reading(gemini=10, third_party=10), "agy-b": reading})
    gemini_doc = _candidate(decision, "agy-b")["quota_buckets"][GEMINI]
    assert (gemini_doc["state"], gemini_doc["limiting_bucket"]) == ("exhausted", "session")
    # A malformed headline session is a malformed reading: nothing is guessed from the rest.
    reading["session"] = {"usedPercent": "95"}
    malformed = _evaluate({"agy-a": _reading(gemini=10, third_party=10), "agy-b": reading})
    _assert_all_unknown(malformed, "agy-b", "invalid_usage_percent")


def test_active_account_with_no_session_figure_at_all_is_unknown_for_gemini() -> None:
    for gemini_used in (10, 95):
        decision = _evaluate(
            {
                "agy-a": _reading(gemini=gemini_used, third_party=10),
                "agy-b": _reading(gemini=10, third_party=10),
            },
            active_session=MISSING,
        )
        # No five-hour row and a null headline session: the account in use cannot be given room.
        assert _states(decision, "agy-a") == {
            GEMINI: ("unknown", "session_window_not_reported"),
            THIRD_PARTY: ("headroom", None),
        }
        assert decision["bucket_report"][GEMINI]["active_state"] == "unknown"
        # An inactive account is not in use and is reported without a session window, as before.
        assert _states(decision, "agy-b")[GEMINI] == ("headroom", None)
    # An empty headline session object is "not reported" too.
    empty = _reading(gemini=10, third_party=10)
    empty["session"] = {}
    assert _states(_evaluate({"agy-a": empty}, active_session=MISSING), "agy-a")[GEMINI] == (
        "unknown",
        "session_window_not_reported",
    )


@pytest.mark.parametrize(
    "new_id",
    [
        "gemini-daily",
        "3p-daily",
        "Gemini-Monthly",
        " 3p-weekly-v2",
        # The group name with another separator, or none, is the same group.
        "gemini_5h",
        "geminiWeekly",
        "gemini",
        "3p_weekly",
        "3P",
    ],
)
def test_unrecognized_bucket_in_a_known_group_makes_the_account_unknown(new_id: str) -> None:
    reading = _reading(gemini=5, third_party=5)
    reading["buckets"].append(_bucket(new_id, 100))
    decision = _evaluate({"agy-a": _reading(gemini=95, third_party=95), "agy-b": reading})
    _assert_all_unknown(decision, "agy-b", "unrecognized_bucket")
    assert _candidate(decision, "agy-b")["unrecognized_bucket_count"] == 1
    assert json.dumps(new_id) not in json.dumps(decision)  # never a key and never a value
    # A malformed list is still reported as malformed when both problems are present.
    reading["buckets"].append("row")
    both = _evaluate({"agy-a": _reading(gemini=95, third_party=95), "agy-b": reading})
    _assert_all_unknown(both, "agy-b", "invalid_buckets")


@pytest.mark.parametrize("other_id", ["claude-weekly", "weekly", "FutureBucketId", ""])
def test_bucket_id_in_no_known_group_is_only_counted(other_id: str) -> None:
    reading = _reading(gemini=5, third_party=5)
    reading["buckets"].append(_bucket(other_id, 100))
    decision = _evaluate({"agy-a": _reading(gemini=95, third_party=95), "agy-b": reading})
    assert _candidate(decision, "agy-b")["headroom_buckets"] == [GEMINI, THIRD_PARTY]
    assert _candidate(decision, "agy-b")["unrecognized_bucket_count"] == 1


@pytest.mark.parametrize(
    "bad_id",
    [MISSING, None, 7, True, ["gemini-5h"], {"id": "gemini-5h"}],
    ids=["absent", "null", "number", "bool", "list", "object"],
)
def test_bucket_row_without_a_string_id_makes_the_account_unknown(bad_id: Any) -> None:
    # A row at 100% that names no bucket could be the Gemini five-hour window: it is not skipped.
    row: dict[str, Any] = {"usedPercent": 100, "resetsAt": RESET_AHEAD_MS}
    if bad_id is not MISSING:
        row["id"] = bad_id
    reading = _reading(gemini=5, third_party=5)
    reading["buckets"].append(row)
    decision = _evaluate({"agy-a": _reading(gemini=95, third_party=95), "agy-b": reading})
    _assert_all_unknown(decision, "agy-b", "invalid_buckets")
    assert _candidate(decision, "agy-b")["unrecognized_bucket_count"] == 1


def test_reading_age_is_reported_for_every_bucket() -> None:
    old_ms = NOW_MS - 6_872_000
    reading = _reading(third_party=10, updated_at=old_ms)
    reading["buckets"].append(_bucket(GEMINI, 10, updatedAt=NOW_MS - 30_000))
    decision = _evaluate({"agy-a": reading})
    cand = _candidate(decision, "agy-a")
    assert cand["reading_age_s"] == 6872.0
    third_doc = cand["quota_buckets"][THIRD_PARTY]
    assert third_doc["reading_age_s"] == 6872.0
    assert third_doc["reading_updated_at_ms"] == old_ms
    assert third_doc["reading_updated_at_utc"] is not None
    # A bucket row that carries its own timestamp is dated by it.
    assert cand["quota_buckets"][GEMINI]["reading_age_s"] == 30.0
    assert decision["bucket_report"][THIRD_PARTY]["active_reading_age_s"] == 6872.0
    assert decision["bucket_report"][GEMINI]["active_reading_age_s"] == 30.0

    # A reading stamped slightly in the future is reported as age zero, never negative.
    ahead = _evaluate({"agy-a": _reading(gemini=10, third_party=10, updated_at=NOW_MS + 5_000)})
    assert _candidate(ahead, "agy-a")["reading_age_s"] == 0.0


def test_upstream_bucket_text_and_emails_are_never_echoed() -> None:
    unknown_id_canary = "FutureBucketIdCanary2204"
    reading = _reading(gemini=10, third_party=10)
    reading["buckets"].append(_bucket(unknown_id_canary, 100))
    decision = _evaluate({"agy-a": reading, "agy-b": None})
    assert _candidate(decision, "agy-a")["unrecognized_bucket_count"] == 1
    # A row whose id is in no known model group is counted, never used and never named.
    assert _candidate(decision, "agy-a")["headroom_buckets"] == [GEMINI, THIRD_PARTY]
    rendered = json.dumps(decision)
    for canary in (NAME_CANARY, GROUP_CANARY, WINDOW_CANARY, unknown_id_canary):
        assert canary not in rendered
    assert "agy-a@example.com" not in rendered
    assert "agy-b@example.com" not in rendered


# --- The four-bucket layout of a live account list ---------------------------------------------

SKEW_MS = 300_000
HOUR_AHEAD_MS = NOW_MS + 3_600_000


def _four_bucket_reading(
    gemini: Any = 20,
    gemini_5h: Any = 10,
    third_party: Any = 50,
    third_party_5h: Any = 0,
    **kwargs: Any,
) -> dict[str, Any]:
    """A reading in the shape a live account list has; the defaults are the review's own input.

    Four rows with their upstream text fields. A five-hour row that has not been used carries a
    null reset time, a ``3p-5h`` row is left out once ``3p-weekly`` is used up (pass
    ``MISSING``), and the headline ``weekly`` / ``session`` figures repeat the Gemini rows.
    """
    reading = _reading(**kwargs)
    rows = [
        _bucket(GEMINI, gemini),
        _bucket(SESSION, gemini_5h, windowMinutes=300, resets_at=HOUR_AHEAD_MS),
        _bucket(THIRD_PARTY, third_party),
    ]
    if third_party_5h is not MISSING:
        rows.append(
            _bucket(
                THIRD_PARTY_SESSION,
                third_party_5h,
                windowMinutes=300,
                resets_at=None if third_party_5h == 0 else HOUR_AHEAD_MS,
            )
        )
    reading["buckets"] = rows
    reading["weekly"] = {"usedPercent": gemini, "windowMinutes": 10080, "resetsAt": RESET_AHEAD_MS}
    reading["session"] = {"usedPercent": gemini_5h, "windowMinutes": 300, "resetsAt": HOUR_AHEAD_MS}
    return reading


def _evaluate_as(reading: dict[str, Any], *, is_active: bool) -> dict[str, Any]:
    """Evaluate ``reading`` as account ``agy-a``, active or not, exactly as it is written."""
    rows = {"agy-a": reading} if is_active else {"agy-x": _four_bucket_reading(), "agy-a": reading}
    payload = _payload(
        rows,
        active="agy-a" if is_active else "agy-x",
        active_session=MISSING,
        active_third_party_session=MISSING,
    )
    return failover.evaluate_antigravity_health(payload, now_ms=NOW_MS)


def test_known_bucket_tables_are_exactly_the_four_live_ids() -> None:
    # Written out on purpose: a table that loses an id a live account list carries turns every
    # healthy account unknown, and a test that reads the table would not notice.
    assert frozenset({"gemini-weekly", "gemini-5h", "3p-weekly", "3p-5h"}) == (
        failover._ANTIGRAVITY_KNOWN_BUCKETS
    )
    assert failover._ANTIGRAVITY_SESSION_BUCKETS == {
        "gemini-weekly": ("gemini-5h",),
        "3p-weekly": ("3p-5h",),
    }
    assert failover.ANTIGRAVITY_WEEKLY_BUCKETS == ("gemini-weekly", "3p-weekly")
    assert failover._ANTIGRAVITY_HEADLINE_SESSION_BUCKET == "gemini-weekly"


@pytest.mark.parametrize("is_active", [True, False], ids=["active", "inactive"])
def test_healthy_account_in_the_live_four_bucket_layout_has_room_on_both_buckets(
    is_active: bool,
) -> None:
    # The input that turned every fresh, healthy account unknown before 3p-5h was known.
    decision = _evaluate_as(_four_bucket_reading(), is_active=is_active)
    cand = _candidate(decision, "agy-a")
    assert cand["unrecognized_bucket_count"] == 0
    assert _states(decision, "agy-a") == {
        GEMINI: ("headroom", None),
        THIRD_PARTY: ("headroom", None),
    }
    assert cand["headroom_buckets"] == [GEMINI, THIRD_PARTY]
    gemini_doc, third_doc = cand["quota_buckets"][GEMINI], cand["quota_buckets"][THIRD_PARTY]
    assert (gemini_doc["used_pct"], gemini_doc["session_used_pct"]) == (20.0, 10.0)
    assert (third_doc["used_pct"], third_doc["session_used_pct"]) == (50.0, 0.0)
    assert decision["unknown_accounts"] == []
    rendered = json.dumps(decision)
    for canary in (NAME_CANARY, GROUP_CANARY, WINDOW_CANARY):
        assert canary not in rendered


@pytest.mark.parametrize("is_active", [True, False], ids=["active", "inactive"])
def test_three_row_layout_of_an_account_whose_third_party_quota_is_used_up(
    is_active: bool,
) -> None:
    # At 100 percent on 3p-weekly a live row has no 3p-5h: three rows, all of them known.
    reading = _four_bucket_reading(third_party=100, third_party_5h=MISSING)
    decision = _evaluate_as(reading, is_active=is_active)
    cand = _candidate(decision, "agy-a")
    assert [row["id"] for row in reading["buckets"]] == [GEMINI, SESSION, THIRD_PARTY]
    assert cand["unrecognized_bucket_count"] == 0
    assert _states(decision, "agy-a") == {
        GEMINI: ("headroom", None),
        THIRD_PARTY: ("exhausted", "watermark_threshold"),
    }
    assert cand["quota_buckets"][THIRD_PARTY]["limiting_bucket"] == THIRD_PARTY
    assert cand["quota_buckets"][THIRD_PARTY]["session_used_pct"] is None


@pytest.mark.parametrize(
    ("third_party_5h", "expected"),
    [
        (100, ("exhausted", "watermark_threshold")),
        (82, ("exhausted", "watermark_threshold")),
        (81.99, ("headroom", None)),
        (0, ("headroom", None)),
    ],
)
def test_3p_5h_decides_3p_weekly_and_never_gemini_weekly(
    third_party_5h: float, expected: tuple[str, str | None]
) -> None:
    for is_active in (True, False):
        decision = _evaluate_as(
            _four_bucket_reading(third_party_5h=third_party_5h), is_active=is_active
        )
        assert _states(decision, "agy-a") == {GEMINI: ("headroom", None), THIRD_PARTY: expected}
        buckets = _candidate(decision, "agy-a")["quota_buckets"]
        assert buckets[THIRD_PARTY]["session_used_pct"] == float(third_party_5h)
        assert buckets[THIRD_PARTY]["limiting_bucket"] == (
            THIRD_PARTY_SESSION if expected[0] == "exhausted" else None
        )
        # The Gemini bucket still shows its own five-hour figure, not the third-party one.
        assert buckets[GEMINI]["session_used_pct"] == 10.0
        assert buckets[GEMINI]["limiting_bucket"] is None
    # And the other way round: a spent gemini-5h leaves 3p-weekly with room.
    mirrored = _evaluate_as(_four_bucket_reading(gemini_5h=100), is_active=True)
    assert _states(mirrored, "agy-a") == {
        GEMINI: ("exhausted", "watermark_threshold"),
        THIRD_PARTY: ("headroom", None),
    }


def test_malformed_or_repeated_3p_5h_row_is_never_room() -> None:
    reading = _four_bucket_reading(third_party_5h="12")
    decision = _evaluate_as(reading, is_active=True)
    assert _states(decision, "agy-a") == {
        GEMINI: ("headroom", None),
        THIRD_PARTY: ("unknown", "invalid_usage_percent"),
    }
    repeated = _four_bucket_reading()
    repeated["buckets"].append(_bucket(THIRD_PARTY_SESSION, 100))
    _assert_all_unknown(_evaluate_as(repeated, is_active=True), "agy-a", "invalid_buckets")


@pytest.mark.parametrize("with_gemini_5h_row", [True, False], ids=["row-present", "row-absent"])
def test_headline_session_never_reaches_3p_weekly(with_gemini_5h_row: bool) -> None:
    # The headline session figure is built from the Gemini rows: at 95 percent it exhausts
    # gemini-weekly and says nothing about the third-party quota.
    for is_active in (True, False):
        reading = _four_bucket_reading(gemini_5h=4, third_party=50, third_party_5h=0)
        reading["session"] = _headline_session(95)
        if not with_gemini_5h_row:
            reading["buckets"] = [row for row in reading["buckets"] if row["id"] != SESSION]
        decision = _evaluate_as(reading, is_active=is_active)
        buckets = _candidate(decision, "agy-a")["quota_buckets"]
        assert (buckets[GEMINI]["state"], buckets[GEMINI]["limiting_bucket"]) == (
            "exhausted",
            "session",
        )
        assert buckets[GEMINI]["session_used_pct"] == 95.0
        assert _states(decision, "agy-a")[THIRD_PARTY] == ("headroom", None)
        assert buckets[THIRD_PARTY]["session_used_pct"] == 0.0
        assert buckets[THIRD_PARTY]["limiting_bucket"] is None

    # With no 3p-5h row either, the headline figure does not stand in for it.
    bare = _four_bucket_reading(third_party=50, third_party_5h=MISSING)
    bare["session"] = _headline_session(95)
    inactive = _candidate(_evaluate_as(bare, is_active=False), "agy-a")["quota_buckets"]
    assert (inactive[THIRD_PARTY]["state"], inactive[THIRD_PARTY]["session_used_pct"]) == (
        "headroom",
        None,
    )
    # On the active account the missing 3p-5h row is "not reported", not "95 percent".
    active = _candidate(_evaluate_as(bare, is_active=True), "agy-a")["quota_buckets"]
    assert (active[THIRD_PARTY]["state"], active[THIRD_PARTY]["reason"]) == (
        "unknown",
        "session_window_not_reported",
    )
    assert active[THIRD_PARTY]["session_used_pct"] is None


@pytest.mark.parametrize(
    ("third_party", "expected"),
    [
        (100, ("exhausted", "watermark_threshold")),
        (82, ("exhausted", "watermark_threshold")),
        (81.99, ("unknown", "session_window_not_reported")),
        (50, ("unknown", "session_window_not_reported")),
    ],
)
def test_active_3p_weekly_without_a_3p_5h_row(
    third_party: float, expected: tuple[str, str | None]
) -> None:
    # Orca leaves 3p-5h out once 3p-weekly is used up. A weekly figure at or over the watermark
    # is conclusive on its own, so the account stays exhausted; under the watermark the account
    # in use has no session figure and cannot be given room.
    reading = _four_bucket_reading(third_party=third_party, third_party_5h=MISSING)
    decision = _evaluate_as(reading, is_active=True)
    assert _states(decision, "agy-a") == {GEMINI: ("headroom", None), THIRD_PARTY: expected}
    doc = _candidate(decision, "agy-a")["quota_buckets"][THIRD_PARTY]
    assert doc["limiting_bucket"] == (THIRD_PARTY if expected[0] == "exhausted" else None)
    assert decision["bucket_report"][THIRD_PARTY]["active_state"] == expected[0]
    # An inactive account is not in use: with no 3p-5h row it is judged on the weekly figure.
    inactive = _evaluate_as(reading, is_active=False)
    assert _states(inactive, "agy-a")[THIRD_PARTY] == (
        ("exhausted", "watermark_threshold") if third_party >= 82 else ("headroom", None)
    )


def test_active_3p_weekly_used_up_still_needs_a_current_reading_and_an_open_window() -> None:
    stale = _four_bucket_reading(
        third_party=100, third_party_5h=MISSING, updated_at=NOW_MS - DAY_MS - 1_000
    )
    _assert_all_unknown(_evaluate_as(stale, is_active=True), "agy-a", "snapshot_expired")
    ended = _four_bucket_reading(third_party=100, third_party_5h=MISSING)
    ended["buckets"][2]["resetsAt"] = NOW_MS - 1_000
    assert _states(_evaluate_as(ended, is_active=True), "agy-a")[THIRD_PARTY] == (
        "unknown",
        "expired_reset_window",
    )
    # The Gemini rule is unchanged: with no session figure at all it is unknown at any level.
    no_session = _four_bucket_reading(gemini=100)
    no_session["buckets"] = [row for row in no_session["buckets"] if row["id"] != SESSION]
    no_session["session"] = None
    assert _states(_evaluate_as(no_session, is_active=True), "agy-a")[GEMINI] == (
        "unknown",
        "session_window_not_reported",
    )


# --- Readings from the future and duplicated rows ------------------------------------------------


@pytest.mark.parametrize(
    ("ahead_ms", "fresh"),
    [(5_000, True), (SKEW_MS, True), (SKEW_MS + 1, False), (365 * DAY_MS, False)],
    ids=["5s", "at-the-allowance", "just-past-it", "a-year"],
)
def test_antigravity_reading_stamped_past_the_clock_skew_allowance_is_unknown(
    ahead_ms: int, fresh: bool
) -> None:
    assert failover.MAX_READING_CLOCK_SKEW_S * 1000 == SKEW_MS
    decision = _evaluate_as(_four_bucket_reading(updated_at=NOW_MS + ahead_ms), is_active=True)
    if fresh:
        assert _candidate(decision, "agy-a")["headroom_buckets"] == [GEMINI, THIRD_PARTY]
        assert _candidate(decision, "agy-a")["reading_age_s"] == 0.0
    else:
        _assert_all_unknown(decision, "agy-a", "reading_from_future")
    # Two timestamps on the reading itself, one normal and one ahead: the newest one decides.
    two_stamps = _four_bucket_reading(fetchedAt=NOW_MS + ahead_ms)
    two_states = _states(_evaluate_as(two_stamps, is_active=True), "agy-a")
    assert two_states[GEMINI] == (
        ("headroom", None) if fresh else ("unknown", "reading_from_future")
    )
    # "Exhausted" is a conclusion too: a spent account with such a reading is unknown as well.
    spent = _four_bucket_reading(gemini=100, third_party=100, updated_at=NOW_MS + ahead_ms)
    spent_states = _states(_evaluate_as(spent, is_active=True), "agy-a")
    assert {state for state, _ in spent_states.values()} == {"exhausted" if fresh else "unknown"}


@pytest.mark.parametrize("row_id", [GEMINI, SESSION, THIRD_PARTY, THIRD_PARTY_SESSION])
def test_one_bucket_row_stamped_in_the_future_beside_a_normal_reading(row_id: str) -> None:
    # The reading itself is dated normally; one row carries a timestamp a year ahead. The newest
    # timestamp decides, so that row cannot hide behind the reading's.
    weekly_id = GEMINI if row_id in (GEMINI, SESSION) else THIRD_PARTY
    for ahead_ms, fresh in ((SKEW_MS, True), (SKEW_MS + 1, False), (365 * DAY_MS, False)):
        reading = _four_bucket_reading()
        next(row for row in reading["buckets"] if row["id"] == row_id)["updatedAt"] = (
            NOW_MS + ahead_ms
        )
        states = _states(_evaluate_as(reading, is_active=True), "agy-a")
        assert states[weekly_id] == (
            ("headroom", None) if fresh else ("unknown", "reading_from_future")
        )
        other_id = THIRD_PARTY if weekly_id == GEMINI else GEMINI
        assert states[other_id] == ("headroom", None)


def test_duplicated_antigravity_rate_limit_rows_make_that_account_unknown() -> None:
    for first, second in ((100, 20), (20, 100), (20, 20)):
        payload = _payload(
            {
                "agy-a": _four_bucket_reading(),
                "agy-b": _four_bucket_reading(gemini=first, third_party=first),
            }
        )
        payload["result"]["rateLimits"]["antigravityAccounts"].append(
            {
                "accountId": "agy-b",
                "rateLimits": _four_bucket_reading(gemini=second, third_party=second),
            }
        )
        decision = failover.evaluate_antigravity_health(payload, now_ms=NOW_MS)
        # Neither row is believed: not the first, and not the last one listed.
        _assert_all_unknown(decision, "agy-b", "rate_limits_duplicated")
        assert _candidate(decision, "agy-b")["usage_state"] == "unknown"
        assert _candidate(decision, "agy-a")["headroom_buckets"] == [GEMINI, THIRD_PARTY]
        assert decision["bucket_report"][GEMINI]["headroom_account_id_prefixes"] == ["agy-a"]


# --- Nothing about switching changes ----------------------------------------------------------

_LEGACY_CANDIDATE_KEYS = frozenset(
    {
        "account_id",
        "label",
        "plan_type",
        "status",
        "failure_kind",
        "is_stale_token",
        "is_auth_failure",
        "needs_reauth",
        "recovery_action",
        "session_used_pct",
        "weekly_used_pct",
        "monthly_used_pct",
        "fable_weekly_used_pct",
        "usage_telemetry_valid",
        "resets_at_ms",
        "resets_at_utc",
        "future_resets_at_ms",
        "reset_window_expired",
        "reset_description",
        "reset_bucket",
        "updated_at_ms",
        "updated_at_utc",
        "snapshot_stale",
        "needs_refresh",
        "telemetry_issues",
        "rate_limit_reset_credits",
        "extra_usage",
        "is_active",
        "needs_switch",
        "healthy",
    }
)
_BUCKET_CANDIDATE_KEYS = frozenset(
    {
        "usage_state",
        "usage_unknown_reason",
        "reading_age_s",
        "quota_buckets",
        "headroom_buckets",
        "unrecognized_bucket_count",
    }
)
_BUCKET_DECISION_KEYS = frozenset({"bucket_report", "unknown_accounts", "unknown_accounts_count"})


def _native_rl(
    weekly: Any = 20, *, session: Any = MISSING, updated_at: Any = FRESH_MS, **extra: Any
) -> dict[str, Any]:
    """A Claude or Codex ``rateLimits`` reading; a ``None`` figure is a null bucket."""
    reading: dict[str, Any] = {
        "status": "ok",
        "error": None,
        "weekly": None if weekly is None else {"usedPercent": weekly, "resetsAt": RESET_AHEAD_MS},
        **extra,
    }
    if session is not MISSING:
        reading["session"] = (
            None if session is None else {"usedPercent": session, "resetsAt": NOW_MS + 3_600_000}
        )
    if updated_at is not MISSING:
        reading["updatedAt"] = updated_at
    return reading


def _three_agent_payload(
    *,
    claude_weekly: float = 20,
    codex_weekly: float = 20,
    codex_alt_weekly: float = 10,
    agy_rows: dict[str, Any] | None = None,
    agy_active: str = "agy-a",
    claude_rl: dict[str, Any] | None = None,
    codex_rl: dict[str, Any] | None = None,
    codex_alt_rl: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = _payload(
        agy_rows
        if agy_rows is not None
        else {"agy-a": _reading(gemini=95, third_party=95), "agy-b": _reading(gemini=5)},
        active=agy_active,
    )
    result = payload["result"]
    result["claude"] = {
        "activeAccountId": "cl-1",
        "accounts": [{"id": "cl-1", "email": "cl-1@example.com"}],
    }
    result["codex"] = {
        "activeAccountId": "cx-1",
        "accounts": [
            {"id": "cx-1", "email": "cx-1@example.com"},
            {"id": "cx-2", "email": "cx-2@example.com"},
        ],
    }
    result["rateLimits"]["claude"] = claude_rl or _native_rl(claude_weekly)
    result["rateLimits"]["codex"] = codex_rl or _native_rl(codex_weekly)
    result["rateLimits"]["inactiveCodexAccounts"] = [
        {"accountId": "cx-2", "rateLimits": codex_alt_rl or _native_rl(codex_alt_weekly)}
    ]
    return payload


def test_antigravity_is_not_a_failover_agent_and_apply_never_selects_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert failover.FAILOVER_AGENTS == ("claude", "codex")
    assert failover.SUPPORTED_AGENTS == ("claude", "codex", "antigravity")

    # Active Antigravity account is exhausted on Gemini and an alternate has Gemini headroom:
    # the headline decision still recommends it, and --apply still must not act on it.
    payload = _three_agent_payload(codex_weekly=95)
    payload["result"]["rateLimits"]["antigravityAccounts"][0]["rateLimits"]["weekly"] = {
        "usedPercent": 95,
        "resetsAt": RESET_AHEAD_MS,
    }
    payload["result"]["rateLimits"]["antigravityAccounts"][1]["rateLimits"]["weekly"] = {
        "usedPercent": 5,
        "resetsAt": RESET_AHEAD_MS,
    }
    orca_calls: list[list[str]] = []

    def _fake_orca(args: list[str]) -> dict[str, Any]:
        orca_calls.append(list(args))
        return payload if args == ["account", "list"] else {"ok": True}

    monkeypatch.setattr(failover, "_run_orca_json", _fake_orca)
    report = failover.run_failover_check(
        agents=list(failover.SUPPORTED_AGENTS), apply=True, probe_gateway=False, now_ms=NOW_MS
    )
    agy = report["agents"]["antigravity"]
    assert agy["needs_switch"] is True
    assert agy["recommended_target"] == "agy-b"
    assert agy["switched"] is False
    assert agy["switch_result"] is None
    # Codex --apply behaves as before: it is the only agent a select call is made for.
    assert report["agents"]["codex"]["switched"] is True
    assert orca_calls == [
        ["account", "list"],
        ["account", "select", "--agent", "codex", "--account", "cx-2"],
    ]


def test_claude_and_codex_documents_carry_no_bucket_keys() -> None:
    payload = _three_agent_payload()
    for agent in ("claude", "codex"):
        decision = failover.evaluate_agent_failover(payload, agent, now_ms=NOW_MS)
        assert not (_BUCKET_DECISION_KEYS & decision.keys()), agent
        assert decision["candidates"], agent
        for cand in decision["candidates"]:
            assert cand.keys() == _LEGACY_CANDIDATE_KEYS, agent
    agy = failover.evaluate_agent_failover(payload, "antigravity", now_ms=NOW_MS)
    assert agy.keys() >= _BUCKET_DECISION_KEYS
    for cand in agy["candidates"]:
        assert cand.keys() == _LEGACY_CANDIDATE_KEYS | _BUCKET_CANDIDATE_KEYS


def test_signals_out_does_not_change_the_candidate_document() -> None:
    kwargs: dict[str, Any] = {
        "label": "",
        "plan_type": None,
        "rate_limits": {
            "status": "ok",
            "updatedAt": FRESH_MS,
            "weekly": {"usedPercent": 90, "resetsAt": RESET_AHEAD_MS},
        },
        "is_active": True,
        "threshold_pct": 82.0,
        "include_fable": False,
        "agent": "codex",
        "now_ms": NOW_MS,
    }
    signals: dict[str, Any] = {}
    with_signals = failover._parse_candidate_health("cx-1", signals_out=signals, **kwargs)
    assert with_signals == failover._parse_candidate_health("cx-1", **kwargs)
    assert signals == {
        "account_ok": True,
        "has_invalid_usage": False,
        "snapshot_staleness_reason": None,
        "usage_reading_ts_ms": FRESH_MS,
        "usage_reading_latest_ts_ms": FRESH_MS,
    }


def test_signals_collector_does_not_change_the_claude_and_codex_decisions() -> None:
    payload = _three_agent_payload(codex_weekly=95)
    for agent, account_ids in (("claude", {"cl-1"}), ("codex", {"cx-1", "cx-2"})):
        collected: dict[str, dict[str, Any]] = {}
        with_collector = failover.evaluate_agent_failover(
            payload, agent, now_ms=NOW_MS, signals_by_account_out=collected
        )
        assert with_collector == failover.evaluate_agent_failover(payload, agent, now_ms=NOW_MS)
        assert set(collected) == account_ids
        assert all(sig["usage_reading_ts_ms"] == FRESH_MS for sig in collected.values())


def test_antigravity_headline_fields_still_follow_the_headline_weekly() -> None:
    """The pre-existing single-number fields are untouched; buckets are reported beside them."""
    reading = _reading(gemini=95, third_party=10)
    reading["weekly"] = {"usedPercent": 95, "resetsAt": RESET_AHEAD_MS}
    decision = _evaluate({"agy-a": reading})
    cand = _candidate(decision, "agy-a")
    assert cand["weekly_used_pct"] == 95.0
    assert cand["healthy"] is False
    assert cand["needs_switch"] is True
    assert decision["active_weekly_used_pct"] == 95.0
    assert decision["switch_reason"] == "watermark_threshold"
    # The same account is still reported as having third-party headroom.
    assert cand["headroom_buckets"] == [THIRD_PARTY]


# --- Reviewer picker: rows built from the account list -----------------------------------------

_ROW_KEYS = {
    "agent",
    "account_id",
    "is_active",
    "bucket",
    "used_pct",
    "state",
    "reason",
    "reading_age_s",
}


def _family_rows(payload: dict[str, Any], **kwargs: Any) -> dict[str, list[dict[str, Any]]]:
    return failover.build_reviewer_family_headroom(payload, now_ms=NOW_MS, **kwargs)


def _by_id(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {row["account_id"]: row for row in rows}


def _verdict(row: dict[str, Any]) -> tuple[str, str | None]:
    return (row["state"], row["reason"])


def _row(
    account_id: Any,
    used_pct: Any,
    *,
    state: Any = "headroom",
    is_active: bool = False,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "agent": "synthetic",
        "account_id": account_id,
        "is_active": is_active,
        "bucket": None,
        "used_pct": used_pct,
        "state": state,
        "reason": None,
        "reading_age_s": 12.0,
        **extra,
    }


def _gemini_row(account_id: Any, used_pct: Any, **extra: Any) -> dict[str, Any]:
    """A row for the Gemini family: it names the one bucket that meters Gemini models."""
    row = _row(account_id, used_pct, **extra)
    if "bucket" not in extra:
        row["bucket"] = GEMINI
    return row


def test_family_headroom_counts_only_the_gemini_bucket_for_gemini() -> None:
    payload = _three_agent_payload(
        agy_rows={
            # Third-party headroom is Claude/GPT quota: it must not count as Gemini capacity.
            "agy-a": _reading(gemini=95, third_party=5),
            "agy-b": _reading(gemini=20, third_party=100, session=40),
            "agy-c": None,
        }
    )
    headroom = _family_rows(payload)
    assert set(headroom) == {"claude", "openai", "gemini"}
    assert all(set(row) == _ROW_KEYS for rows in headroom.values() for row in rows)
    gemini_rows = _by_id(headroom["gemini"])
    assert _verdict(gemini_rows["agy-a"]) == ("exhausted", "watermark_threshold")
    assert gemini_rows["agy-a"]["used_pct"] == 95.0
    assert _verdict(gemini_rows["agy-b"]) == ("headroom", None)
    assert gemini_rows["agy-b"]["used_pct"] == 40.0  # the higher of weekly and five-hour
    assert gemini_rows["agy-b"]["bucket"] == GEMINI
    assert gemini_rows["agy-b"]["reading_age_s"] == 60.0
    assert _verdict(gemini_rows["agy-c"]) == ("unknown", "rate_limits_null")
    assert gemini_rows["agy-c"]["used_pct"] is None
    assert {row["agent"] for row in headroom["gemini"]} == {"antigravity"}

    openai_rows = _by_id(headroom["openai"])
    assert {row["agent"] for row in headroom["openai"]} == {"codex"}
    assert openai_rows["cx-1"]["is_active"] is True
    assert _verdict(openai_rows["cx-1"]) == ("headroom", None)
    assert openai_rows["cx-1"]["used_pct"] == 20.0
    assert openai_rows["cx-1"]["reading_age_s"] == 60.0
    assert headroom["claude"][0]["agent"] == "claude"

    pick = failover.pick_opposite_family_reviewer("claude", headroom)
    assert pick["decision"] == "selected"
    assert (pick["reviewer_family"], pick["account_id"]) == ("openai", "cx-1")
    assert pick["required_model_family"] == "openai"
    gemini_pick = failover.pick_opposite_family_reviewer("claude", {"gemini": headroom["gemini"]})
    assert (gemini_pick["reviewer_family"], gemini_pick["agent"]) == ("gemini", "antigravity")
    assert gemini_pick["account_id"] == "agy-b"
    assert gemini_pick["bucket"] == GEMINI
    assert gemini_pick["requires_account_select"] is True
    # The Antigravity agent also runs Claude and GPT models: the pick says which family to start.
    assert gemini_pick["required_model_family"] == "gemini"


def test_family_headroom_separates_exhausted_from_unknown_for_claude_and_codex() -> None:
    stale_token = _native_rl(10, status="error", usageMetadata={"failureKind": "stale-token"})
    payload = _three_agent_payload(claude_weekly=95, codex_weekly=95, codex_alt_rl=stale_token)
    headroom = _family_rows(payload)
    # Over the watermark on a current reading is "exhausted"; a stale-token row is "unknown".
    assert [_verdict(row) for row in headroom["claude"]] == [("exhausted", "watermark_threshold")]
    openai_rows = _by_id(headroom["openai"])
    assert _verdict(openai_rows["cx-1"]) == ("exhausted", "watermark_threshold")
    assert _verdict(openai_rows["cx-2"]) == ("unknown", "auth_failure")
    pick = failover.pick_opposite_family_reviewer("gemini", headroom)
    assert pick["decision"] == "none_available"
    assert pick["reason"] == "no_other_family_under_watermark"
    assert pick["families"]["claude"]["state"] == "exhausted"
    assert pick["families"]["openai"] == {
        "agent": "codex",
        "is_author_family": False,
        "state": "exhausted",
        "account_count": 2,
        "eligible_count": 0,
        "over_watermark_count": 1,
        "unknown_count": 1,
        "unknown_reasons": {"auth_failure": 1},
    }
    # A rate-limited account is out of quota now: it counts as exhausted, not unknown.
    limited = _three_agent_payload(
        codex_rl=_native_rl(10, usageMetadata={"failureKind": "rate-limited"}),
        codex_alt_rl=stale_token,
    )
    limited_rows = _by_id(_family_rows(limited)["openai"])
    assert _verdict(limited_rows["cx-1"]) == ("exhausted", "rate_limited")
    assert _verdict(limited_rows["cx-2"]) == ("unknown", "auth_failure")
    # Any other error status is unknown, with the status named.
    errored = _three_agent_payload(codex_rl=_native_rl(10, status="error"))
    assert _verdict(_by_id(_family_rows(errored)["openai"])["cx-1"]) == ("unknown", "status_error")


def test_family_headroom_always_counts_the_claude_fable_weekly_bucket() -> None:
    payload = _three_agent_payload(
        claude_rl=_native_rl(20, fableWeekly={"usedPercent": 97, "resetsAt": RESET_AHEAD_MS})
    )
    # Evaluated without --include-fable, the failover decision still calls the account healthy.
    without_fable = failover.evaluate_agent_failover(payload, "claude", now_ms=NOW_MS)
    assert without_fable["candidates"][0]["healthy"] is True
    rows = _family_rows(payload)["claude"]
    assert _verdict(rows[0]) == ("exhausted", "watermark_threshold")
    assert rows[0]["used_pct"] == 97.0
    # The picker counts the Fable bucket regardless, so it does not offer that account.
    pick = failover.pick_opposite_family_reviewer("gemini", {"claude": rows})
    assert pick["decision"] == "none_available"
    assert pick["families"]["claude"]["over_watermark_count"] == 1


def test_native_row_without_a_valid_weekly_figure_is_never_room() -> None:
    # Session at 5% and a null weekly bucket: the failover flag calls it healthy, the picker
    # does not, because a session figure says nothing about the weekly quota.
    payload = _three_agent_payload(codex_rl=_native_rl(None, session=5))
    codex = failover.evaluate_agent_failover(payload, "codex", now_ms=NOW_MS)
    assert _candidate(codex, "cx-1")["healthy"] is True
    row = _by_id(_family_rows(payload)["openai"])["cx-1"]
    assert _verdict(row) == ("unknown", "weekly_not_reported")
    assert row["used_pct"] == 5.0
    pick = failover.pick_opposite_family_reviewer("claude", {"openai": [row]})
    assert pick["decision"] == "none_available"
    assert pick["reason"] == "other_family_readings_unknown"
    assert pick["families"]["openai"]["unknown_reasons"] == {"weekly_not_reported": 1}

    # No usage figure at all is the same: unknown, not room.
    empty = _three_agent_payload(codex_rl=_native_rl(None))
    assert _verdict(_by_id(_family_rows(empty)["openai"])["cx-1"]) == (
        "unknown",
        "weekly_not_reported",
    )
    # A session figure at the watermark is still conclusive: that account is out for now.
    over = _three_agent_payload(codex_rl=_native_rl(None, session=95))
    assert _verdict(_by_id(_family_rows(over)["openai"])["cx-1"]) == (
        "exhausted",
        "watermark_threshold",
    )


@pytest.mark.parametrize(
    ("figures", "expected"),
    [
        ({"weekly": 82}, ("exhausted", "watermark_threshold")),
        ({"weekly": 81.99}, ("headroom", None)),
        ({"weekly": 20, "session": 82}, ("exhausted", "watermark_threshold")),
        ({"weekly": 20, "session": 81.99}, ("headroom", None)),
    ],
    ids=["weekly-at-82", "weekly-just-under", "session-at-82", "session-just-under"],
)
def test_native_row_watermark_boundary(
    figures: dict[str, float], expected: tuple[str, str | None]
) -> None:
    reading = _native_rl(figures["weekly"], session=figures.get("session", MISSING))
    payload = _three_agent_payload(claude_rl=reading, codex_rl=reading, codex_alt_rl=reading)
    rows = _family_rows(payload)
    # The row itself says so, before the picker applies the watermark a second time.
    assert [_verdict(row) for row in rows["claude"]] == [expected]
    assert [_verdict(row) for row in rows["openai"]] == [expected, expected]
    assert {row["used_pct"] for row in rows["claude"] + rows["openai"]} == {max(figures.values())}


@pytest.mark.parametrize(
    ("fable_weekly", "expected"),
    [
        (MISSING, ("headroom", None)),
        (None, ("headroom", None)),
        ({"usedPercent": 10, "resetsAt": RESET_AHEAD_MS}, ("headroom", None)),
        ({"resetsAt": RESET_AHEAD_MS}, ("unknown", "invalid_usage_percent")),
        ({"usedPercent": "10"}, ("unknown", "invalid_usage_percent")),
        ("not-a-bucket", ("unknown", "invalid_usage_percent")),
    ],
    ids=["absent", "null", "valid", "no-percentage", "string-percentage", "not-an-object"],
)
def test_claude_fable_weekly_must_be_valid_where_it_is_reported(
    fable_weekly: Any, expected: tuple[str, str | None]
) -> None:
    extra = {} if fable_weekly is MISSING else {"fableWeekly": fable_weekly}
    payload = _three_agent_payload(claude_rl=_native_rl(20, **extra))
    assert _verdict(_family_rows(payload)["claude"][0]) == expected


def test_native_reading_must_be_dated_by_usage_telemetry_and_fresh() -> None:
    # No usage timestamp on the reading: only the account record and the payload root are dated.
    payload = _three_agent_payload(codex_rl=_native_rl(20, updated_at=MISSING))
    payload["result"]["codex"]["accounts"][0]["updatedAt"] = FRESH_MS
    payload["result"]["updatedAt"] = FRESH_MS
    codex = failover.evaluate_agent_failover(payload, "codex", now_ms=NOW_MS)
    undated = _candidate(codex, "cx-1")
    assert undated["healthy"] is True
    assert undated["updated_at_ms"] == FRESH_MS  # dated by metadata, which is not a usage reading
    row = _by_id(_family_rows(payload)["openai"])["cx-1"]
    assert _verdict(row) == ("unknown", "reading_age_unknown")
    assert row["reading_age_s"] is None

    # With no timestamp anywhere it is just as unknown.
    bare = _three_agent_payload(codex_rl=_native_rl(20, updated_at=MISSING))
    assert _verdict(_by_id(_family_rows(bare)["openai"])["cx-1"]) == (
        "unknown",
        "reading_age_unknown",
    )

    for updated_at, expected, age in (
        (NOW_MS - DAY_MS, ("headroom", None), 86_400.0),
        (NOW_MS - DAY_MS - 1_000, ("unknown", "snapshot_expired"), 86_401.0),
        ("not-a-timestamp", ("unknown", "invalid_updated_at"), None),
    ):
        dated = _three_agent_payload(codex_rl=_native_rl(20, updated_at=updated_at))
        dated_row = _by_id(_family_rows(dated)["openai"])["cx-1"]
        assert _verdict(dated_row) == expected, updated_at
        assert dated_row["reading_age_s"] == age, updated_at

    # A stale reading cannot say "exhausted" either: old news is unknown.
    stale_limited = _three_agent_payload(
        codex_rl=_native_rl(
            10, updated_at=NOW_MS - 2 * DAY_MS, usageMetadata={"failureKind": "rate-limited"}
        )
    )
    assert _verdict(_by_id(_family_rows(stale_limited)["openai"])["cx-1"]) == (
        "unknown",
        "snapshot_expired",
    )

    # An inactive row is dated by the timestamp of its own row in the account list.
    wrapped = _three_agent_payload(codex_alt_rl=_native_rl(10, updated_at=MISSING))
    assert _verdict(_by_id(_family_rows(wrapped)["openai"])["cx-2"]) == (
        "unknown",
        "reading_age_unknown",
    )
    wrapped["result"]["rateLimits"]["inactiveCodexAccounts"][0]["updatedAt"] = NOW_MS - 30_000
    wrapped_row = _by_id(_family_rows(wrapped)["openai"])["cx-2"]
    assert _verdict(wrapped_row) == ("headroom", None)
    assert wrapped_row["reading_age_s"] == 30.0


def test_one_bucket_timestamp_never_dates_another_bucket() -> None:
    def openai_row(reading: dict[str, Any]) -> dict[str, Any]:
        return _by_id(_family_rows(_three_agent_payload(codex_rl=reading))["openai"])["cx-1"]

    # Only the session bucket is dated: that says nothing about when the weekly figure was read.
    session_dated = _native_rl(20, session=5, updated_at=MISSING)
    session_dated["session"]["updatedAt"] = FRESH_MS
    assert _verdict(openai_row(session_dated)) == ("unknown", "reading_age_unknown")
    session_dated["weekly"]["updatedAt"] = NOW_MS - 90_000
    both_dated = openai_row(session_dated)
    assert _verdict(both_dated) == ("headroom", None)
    assert both_dated["reading_age_s"] == 90.0  # the older of the two bucket readings

    # A weekly bucket that carries its own timestamp is dated by it.
    weekly_dated = _native_rl(20, updated_at=MISSING)
    weekly_dated["weekly"]["updatedAt"] = NOW_MS - 30_000
    assert _verdict(openai_row(weekly_dated)) == ("headroom", None)
    assert openai_row(weekly_dated)["reading_age_s"] == 30.0

    # With a dated reading, an older bucket timestamp still wins: the oldest figure sets the age.
    older_bucket = _native_rl(20)
    older_bucket["weekly"]["updatedAt"] = NOW_MS - 7_200_000
    assert openai_row(older_bucket)["reading_age_s"] == 7200.0
    older_bucket["weekly"]["updatedAt"] = NOW_MS - DAY_MS - 1_000
    assert _verdict(openai_row(older_bucket)) == ("unknown", "snapshot_expired")

    # The Fable bucket is one of Claude's reported buckets, so it needs a date too.
    fable = _native_rl(
        20, updated_at=MISSING, fableWeekly={"usedPercent": 5, "resetsAt": RESET_AHEAD_MS}
    )
    fable["weekly"]["updatedAt"] = FRESH_MS
    claude_row = _family_rows(_three_agent_payload(claude_rl=fable))["claude"][0]
    assert _verdict(claude_row) == ("unknown", "reading_age_unknown")
    fable["fableWeekly"]["updatedAt"] = FRESH_MS
    assert _verdict(_family_rows(_three_agent_payload(claude_rl=fable))["claude"][0]) == (
        "headroom",
        None,
    )


def test_system_default_accounts_reach_the_picker_with_their_own_reading() -> None:
    # Claude: no managed account is active, so the system default login is the active one.
    payload = _three_agent_payload()
    payload["result"]["claude"] = {
        "activeAccountId": None,
        "accounts": [],
        "systemDefaultEmail": "system-default@example.com",
    }
    claude_rows = _family_rows(payload)["claude"]
    assert [(row["account_id"], row["is_active"]) for row in claude_rows] == [("system", True)]
    assert _verdict(claude_rows[0]) == ("headroom", None)
    assert claude_rows[0]["reading_age_s"] == 60.0

    # Codex: the system default login is an inactive alternate with a row of its own.
    payload["result"]["codex"]["systemDefault"] = {
        "hasAuth": True,
        "email": "system-default@example.com",
    }
    payload["result"]["rateLimits"]["inactiveCodexAccounts"].append(
        {"accountId": "codex-system-default", "rateLimits": _native_rl(10, updated_at=MISSING)}
    )
    system_row = _by_id(_family_rows(payload)["openai"])["system"]
    assert _verdict(system_row) == ("unknown", "reading_age_unknown")
    payload["result"]["rateLimits"]["inactiveCodexAccounts"][-1]["rateLimits"]["updatedAt"] = (
        NOW_MS - 45_000
    )
    system_row = _by_id(_family_rows(payload)["openai"])["system"]
    assert _verdict(system_row) == ("headroom", None)
    assert system_row["reading_age_s"] == 45.0


def test_two_candidates_with_one_account_id_never_share_a_reading() -> None:
    # A managed account whose id is literally "system" beside the system default login: the
    # facts of one must not be read as the other's, so neither can be given room.
    payload = _three_agent_payload(codex_alt_rl=_native_rl(10))
    codex = payload["result"]["codex"]
    codex["accounts"].append({"id": "system", "email": "managed-system@example.com"})
    codex["systemDefault"] = {"hasAuth": True, "email": "system-default@example.com"}
    payload["result"]["rateLimits"]["inactiveCodexAccounts"] += [
        {"accountId": "system", "rateLimits": _native_rl(10, updated_at=MISSING)},
        {"accountId": "codex-system-default", "rateLimits": _native_rl(10)},
    ]
    collected: dict[str, dict[str, Any]] = {}
    decision = failover.evaluate_agent_failover(
        payload, "codex", now_ms=NOW_MS, signals_by_account_out=collected
    )
    assert [cand["account_id"] for cand in decision["candidates"]].count("system") == 2
    assert set(collected) == {"cx-1", "cx-2"}
    shared = [row for row in _family_rows(payload)["openai"] if row["account_id"] == "system"]
    assert [_verdict(row) for row in shared] == [("unknown", "reading_age_unknown")] * 2
    assert [row["reading_age_s"] for row in shared] == [None, None]


@pytest.mark.parametrize(
    ("reading", "expected"),
    [
        (_native_rl(95, status="error"), ("unknown", "status_error")),
        (_native_rl(95, error="quota fetch failed"), ("unknown", "account_unhealthy")),
        (_native_rl(95, session="95"), ("unknown", "invalid_usage_percent")),
        (_native_rl(95, updated_at=NOW_MS - 2 * DAY_MS), ("unknown", "snapshot_expired")),
        (
            _native_rl(10, status="error", usageMetadata={"failureKind": "stale-token"}),
            ("unknown", "auth_failure"),
        ),
    ],
    ids=["error-status", "error-text", "malformed-session", "stale", "stale-token"],
)
def test_native_row_over_the_watermark_is_still_unknown_when_the_reading_is_not_trusted(
    reading: dict[str, Any], expected: tuple[str, str | None]
) -> None:
    # "Exhausted" is a conclusion too: it needs the same trusted reading that "headroom" does.
    row = _by_id(_family_rows(_three_agent_payload(codex_rl=reading))["openai"])["cx-1"]
    assert _verdict(row) == expected


def test_native_row_over_the_watermark_in_an_ended_window_is_unknown() -> None:
    ended = _native_rl(95)
    ended["weekly"]["resetsAt"] = NOW_MS - 1_000
    row = _by_id(_family_rows(_three_agent_payload(codex_rl=ended))["openai"])["cx-1"]
    assert _verdict(row) == ("unknown", "expired_reset_window")


@pytest.mark.parametrize(
    ("ahead_ms", "expected"),
    [
        (5_000, ("headroom", None)),
        (SKEW_MS, ("headroom", None)),
        (SKEW_MS + 1, ("unknown", "reading_from_future")),
        (365 * DAY_MS, ("unknown", "reading_from_future")),
    ],
    ids=["5s", "at-the-allowance", "just-past-it", "a-year"],
)
def test_native_reading_stamped_past_the_clock_skew_allowance_is_unknown(
    ahead_ms: int, expected: tuple[str, str | None]
) -> None:
    def openai_row(reading: dict[str, Any]) -> dict[str, Any]:
        return _by_id(_family_rows(_three_agent_payload(codex_rl=reading))["openai"])["cx-1"]

    row = openai_row(_native_rl(20, updated_at=NOW_MS + ahead_ms))
    assert _verdict(row) == expected
    assert row["reading_age_s"] == 0.0
    # One bucket stamped ahead beside a normally dated reading: the newest timestamp decides.
    mixed = _native_rl(20)
    mixed["weekly"]["updatedAt"] = NOW_MS + ahead_ms
    assert _verdict(openai_row(mixed)) == expected
    # Over the watermark it is not "exhausted" either: the reading cannot be dated.
    over = openai_row(_native_rl(95, updated_at=NOW_MS + ahead_ms))
    assert _verdict(over) == (
        ("exhausted", "watermark_threshold") if expected[0] == "headroom" else expected
    )


def test_future_reading_rule_leaves_the_failover_decision_alone() -> None:
    # Only the bucket report and the picker read the allowance. The flags that --apply follows
    # are computed as before.
    payload = _three_agent_payload(codex_rl=_native_rl(20, updated_at=NOW_MS + 365 * DAY_MS))
    codex = failover.evaluate_agent_failover(payload, "codex", now_ms=NOW_MS)
    assert _candidate(codex, "cx-1")["healthy"] is True
    assert codex["needs_switch"] is False


def test_duplicated_inactive_rate_limit_rows_make_that_account_unknown_for_the_picker() -> None:
    for first, second in ((100, 20), (20, 100)):
        payload = _three_agent_payload(codex_weekly=95, codex_alt_rl=_native_rl(first))
        payload["result"]["rateLimits"]["inactiveCodexAccounts"].append(
            {"accountId": "cx-2", "rateLimits": _native_rl(second)}
        )
        rows = _by_id(_family_rows(payload)["openai"])
        assert _verdict(rows["cx-2"]) == ("unknown", "rate_limits_duplicated")
        assert _verdict(rows["cx-1"]) == ("exhausted", "watermark_threshold")
        # The failover decision still reads the last row listed, as it did before this change.
        codex = failover.evaluate_agent_failover(payload, "codex", now_ms=NOW_MS)
        assert _candidate(codex, "cx-2")["weekly_used_pct"] == float(second)

    # Claude's inactive list is read the same way.
    claude = _three_agent_payload()
    claude["result"]["claude"]["accounts"].append({"id": "cl-2", "email": "cl-2@example.com"})
    claude["result"]["rateLimits"]["inactiveClaudeAccounts"] = [
        {"accountId": "cl-2", "rateLimits": _native_rl(100)},
        {"accountId": "cl-2", "rateLimits": _native_rl(20)},
    ]
    claude_rows = _by_id(_family_rows(claude)["claude"])
    assert _verdict(claude_rows["cl-2"]) == ("unknown", "rate_limits_duplicated")
    assert _verdict(claude_rows["cl-1"]) == ("headroom", None)
    del claude["result"]["rateLimits"]["inactiveClaudeAccounts"][0]
    assert _verdict(_by_id(_family_rows(claude)["claude"])["cl-2"]) == ("headroom", None)

    # So is the row of the system default login.
    system = _three_agent_payload()
    system["result"]["codex"]["systemDefault"] = {"hasAuth": True, "email": "sys@example.com"}
    system["result"]["rateLimits"]["inactiveCodexAccounts"] += [
        {"accountId": "codex-system-default", "rateLimits": _native_rl(100)},
        {"accountId": "codex-system-default", "rateLimits": _native_rl(20)},
    ]
    assert _verdict(_by_id(_family_rows(system)["openai"])["system"]) == (
        "unknown",
        "rate_limits_duplicated",
    )


def test_duplicated_antigravity_rate_limit_rows_are_unknown_for_the_picker() -> None:
    payload = _three_agent_payload(
        codex_weekly=95,
        codex_alt_weekly=95,
        agy_rows={"agy-a": _four_bucket_reading(gemini=100), "agy-b": _four_bucket_reading()},
    )
    assert failover.pick_opposite_family_reviewer("claude", _family_rows(payload))[
        "account_id"
    ] == ("agy-b")
    payload["result"]["rateLimits"]["antigravityAccounts"].append(
        {"accountId": "agy-b", "rateLimits": _four_bucket_reading()}
    )
    rows = _by_id(_family_rows(payload)["gemini"])
    assert _verdict(rows["agy-b"]) == ("unknown", "rate_limits_duplicated")
    pick = failover.pick_opposite_family_reviewer("claude", _family_rows(payload))
    assert pick["decision"] == "none_available"


def test_signed_out_antigravity_chat_makes_every_gemini_row_unknown_for_the_picker() -> None:
    payload = _three_agent_payload(
        codex_weekly=95,
        codex_alt_weekly=95,
        agy_rows={"agy-a": _reading(gemini=5, third_party=5), "agy-b": _reading(gemini=5)},
    )
    signed_in = _family_rows(payload)
    assert [_verdict(row) for row in signed_in["gemini"]] == [("headroom", None)] * 2
    assert failover.pick_opposite_family_reviewer("claude", signed_in)["agent"] == "antigravity"

    payload["result"]["antigravity"]["chatAgySignedOut"] = True
    signed_out = _family_rows(payload)
    assert [_verdict(row) for row in signed_out["gemini"]] == [
        ("unknown", "chat_agy_signed_out")
    ] * 2
    pick = failover.pick_opposite_family_reviewer("claude", signed_out)
    assert pick["decision"] == "none_available"
    assert pick["families"]["gemini"]["unknown_reasons"] == {"chat_agy_signed_out": 2}
    # Only the picker reads the flag: the bucket report still shows what the readings say.
    report = failover.evaluate_antigravity_health(payload, now_ms=NOW_MS)
    assert report["chat_agy_signed_out"] is True
    assert report["bucket_report"][GEMINI]["headroom_count"] == 2


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        (MISSING, ("headroom", None)),
        (None, ("headroom", None)),
        (False, ("headroom", None)),
        (True, ("unknown", "chat_agy_signed_out")),
        ("", ("unknown", "chat_agy_sign_in_state_invalid")),
        (0, ("unknown", "chat_agy_sign_in_state_invalid")),
        (1, ("unknown", "chat_agy_sign_in_state_invalid")),
        ("false", ("unknown", "chat_agy_sign_in_state_invalid")),
        ([], ("unknown", "chat_agy_sign_in_state_invalid")),
        ({}, ("unknown", "chat_agy_sign_in_state_invalid")),
    ],
    ids=["absent", "null", "false", "true", "empty", "zero", "one", "text", "list", "object"],
)
def test_antigravity_sign_in_flag_must_be_a_boolean_to_read_as_signed_in(
    flag: Any, expected: tuple[str, str | None]
) -> None:
    payload = _three_agent_payload(agy_rows={"agy-a": _reading(gemini=5, third_party=5)})
    if flag is not MISSING:
        payload["result"]["antigravity"]["chatAgySignedOut"] = flag
    assert [_verdict(row) for row in _family_rows(payload)["gemini"]] == [expected]


_INCOMPLETE_ACCOUNT_LISTS: list[tuple[str, Any, str]] = [
    ("empty-result", {"ok": True, "result": {}}, "reviewer_pick_payload_missing_sections"),
    ("no-result", {"ok": True}, "reviewer_pick_payload_missing_result"),
    ("null-result", {"ok": True, "result": None}, "reviewer_pick_payload_missing_result"),
    ("list-result", {"ok": True, "result": []}, "reviewer_pick_payload_missing_result"),
    ("not-an-object", ["ok"], "reviewer_pick_payload_missing_result"),
]


def _incomplete_account_lists() -> list[tuple[str, Any, str]]:
    cases = list(_INCOMPLETE_ACCOUNT_LISTS)
    for agent in ("claude", "codex", "antigravity"):
        missing = _three_agent_payload()
        del missing["result"][agent]
        cases.append((f"no-{agent}-section", missing, "reviewer_pick_payload_missing_sections"))
        reshaped = _three_agent_payload()
        reshaped["result"][agent]["accounts"] = {"renamed": True}
        cases.append(
            (f"{agent}-accounts-reshaped", reshaped, "reviewer_pick_payload_missing_sections")
        )
        no_active_key = _three_agent_payload()
        del no_active_key["result"][agent]["activeAccountId"]
        cases.append(
            (f"{agent}-no-active-key", no_active_key, "reviewer_pick_payload_missing_sections")
        )
        # A non-empty list the evaluators would read as zero accounts, or as nobody's reading.
        bad_entries: list[tuple[str, Any]] = [
            ("string-entry", "an-account-id"),
            ("null-entry", None),
            ("renamed-id-key", {"uuid": "an-account-id", "email": "renamed@example.com"}),
            ("number-id", {"id": 7}),
            ("blank-id", {"id": "   "}),
            ("padded-id", {"id": " an-account-id "}),
        ]
        for name, entry in bad_entries:
            invalid = _three_agent_payload()
            invalid["result"][agent]["accounts"].append(entry)
            cases.append((f"{agent}-{name}", invalid, "reviewer_pick_payload_invalid_accounts"))
        dangling: list[tuple[str, Any]] = [("unlisted-active-id", "not-a-listed-id"), ("number", 7)]
        for name, active_id in dangling:
            unlisted = _three_agent_payload()
            unlisted["result"][agent]["activeAccountId"] = active_id
            cases.append(
                (f"{agent}-active-{name}", unlisted, "reviewer_pick_payload_invalid_accounts")
            )
    no_limits = _three_agent_payload()
    del no_limits["result"]["rateLimits"]
    cases.append(("no-rate-limits", no_limits, "reviewer_pick_payload_missing_sections"))
    return cases


def test_account_list_shapes_orca_really_emits_are_accepted() -> None:
    # No active account (a null id), Antigravity's two spellings of the id keys, and an empty
    # account list are all ordinary: none of them is a reshaped payload.
    payload = _three_agent_payload()
    agy = payload["result"]["antigravity"]
    agy["accounts"] = [{"accountId": acc["id"], "email": acc["email"]} for acc in agy["accounts"]]
    agy["selectedAccountId"] = agy.pop("activeAccountId")
    payload["result"]["claude"]["activeAccountId"] = None
    payload["result"]["codex"]["activeAccountId"] = ""
    rows = _family_rows(payload)
    assert [row["account_id"] for row in rows["gemini"]] == ["agy-a", "agy-b"]
    assert [row["is_active"] for row in rows["gemini"]] == [True, False]
    # With no managed account active, the system default login is the active one.
    assert {row["account_id"]: row["is_active"] for row in rows["openai"]} == {
        "system": True,
        "cx-1": False,
        "cx-2": False,
    }
    assert {row["account_id"]: row["is_active"] for row in rows["claude"]} == {
        "system": True,
        "cl-1": False,
    }


@pytest.mark.parametrize(
    ("payload", "code"),
    [case[1:] for case in _incomplete_account_lists()],
    ids=[case[0] for case in _incomplete_account_lists()],
)
def test_incomplete_account_list_is_an_error_not_an_empty_pool(payload: Any, code: str) -> None:
    with pytest.raises(failover.ReviewerPickInputError) as excinfo:
        failover.build_reviewer_family_headroom(payload, now_ms=NOW_MS)
    assert excinfo.value.code == code
    assert str(excinfo.value) == code


def test_reviewer_pick_error_codes_are_a_fixed_set() -> None:
    assert failover._format_cli_error_code(
        failover.ReviewerPickInputError("reviewer_pick_no_other_family_accounts")
    ) == ("reviewer_pick_no_other_family_accounts")
    with pytest.raises(ValueError, match="Unknown reviewer pick error code"):
        failover.ReviewerPickInputError("something else")


# --- Reviewer picker: pure selection ----------------------------------------------------------

# Written out here on purpose: the tests must not take their expectation from the table they test.
EXPECTED_AUTHOR_ALIASES = {
    "claude": "claude",
    "anthropic": "claude",
    "openai": "openai",
    "codex": "openai",
    "gpt": "openai",
    "gemini": "gemini",
    "google": "gemini",
}
EXPECTED_FAMILY_AGENTS = {"claude": "claude", "openai": "codex", "gemini": "antigravity"}


def test_author_alias_and_agent_tables_are_exactly_the_expected_mapping() -> None:
    assert failover._REVIEWER_FAMILY_ALIASES == EXPECTED_AUTHOR_ALIASES
    assert failover._REVIEWER_FAMILY_AGENTS == EXPECTED_FAMILY_AGENTS
    assert failover.REVIEWER_FAMILIES == ("claude", "openai", "gemini")
    assert failover._normalize_reviewer_family("  Anthropic ") == "claude"


@pytest.mark.parametrize(("author", "author_family"), sorted(EXPECTED_AUTHOR_ALIASES.items()))
def test_picker_never_returns_the_author_family(author: str, author_family: str) -> None:
    families = ("claude", "openai", "gemini")
    for available_flags in itertools.product((False, True), repeat=len(families)):
        available = {family for family, flag in zip(families, available_flags, strict=True) if flag}
        headroom = {
            family: [
                (_gemini_row if family == "gemini" else _row)(
                    f"{family}-acct", 10.0 if family in available else 99.0
                )
            ]
            for family in families
        }
        pick = failover.pick_opposite_family_reviewer(author, headroom)
        assert pick["author_family"] == author_family
        assert pick["reviewer_family"] != author_family
        others = available - {author_family}
        if others:
            assert pick["decision"] == "selected"
            assert pick["reviewer_family"] in others
            assert pick["account_id"] == f"{pick['reviewer_family']}-acct"
            assert pick["agent"] == EXPECTED_FAMILY_AGENTS[pick["reviewer_family"]]
            assert pick["required_model_family"] == pick["reviewer_family"]
        else:
            assert pick["decision"] == "none_available"
            assert pick["reviewer_family"] is None
            assert pick["required_model_family"] is None
        assert pick["families"][author_family]["is_author_family"] is True


@pytest.mark.parametrize("agent_name", ["antigravity", "Antigravity", " agy "])
def test_an_agent_that_runs_several_families_is_refused_as_the_author(agent_name: str) -> None:
    # Antigravity also runs Claude and GPT models: mapping it to Gemini could hand a pull request
    # written by Claude inside Antigravity to a Claude reviewer.
    headroom = {"claude": [_row("cl-1", 10.0)], "openai": [_row("cx-1", 10.0)]}
    with pytest.raises(ValueError, match="not a model family") as excinfo:
        failover.pick_opposite_family_reviewer(agent_name, headroom)
    assert "claude, openai or gemini" in str(excinfo.value)
    assert "antigravity" not in EXPECTED_AUTHOR_ALIASES


def test_picker_none_available_is_explicit() -> None:
    headroom = {
        "claude": [_row("cl-1", 5.0, is_active=True)],
        "openai": [_row("cx-1", 82.0), _row("cx-2", 100.0, state="exhausted")],
        "gemini": [_gemini_row("agy-1", None, state="unknown")],
    }
    pick = failover.pick_opposite_family_reviewer("claude", headroom)
    assert pick == {
        "schema_version": "tier0.orca-reviewer-pick.v1",
        "author_family": "claude",
        "threshold_pct": 82.0,
        "decision": "none_available",
        "reason": "no_other_family_under_watermark",
        "reviewer_family": None,
        "agent": None,
        "required_model_family": None,
        "account_id": None,
        "bucket": None,
        "used_pct": None,
        "reading_age_s": None,
        "is_active": None,
        "requires_account_select": None,
        "families": {
            "claude": {
                "agent": "claude",
                "is_author_family": True,
                "state": "headroom",
                "account_count": 1,
                "eligible_count": 1,
                "over_watermark_count": 0,
                "unknown_count": 0,
                "unknown_reasons": {},
            },
            "openai": {
                "agent": "codex",
                "is_author_family": False,
                "state": "exhausted",
                "account_count": 2,
                "eligible_count": 0,
                "over_watermark_count": 2,
                "unknown_count": 0,
                "unknown_reasons": {},
            },
            "gemini": {
                "agent": "antigravity",
                "is_author_family": False,
                "state": "unknown",
                "account_count": 1,
                "eligible_count": 0,
                "over_watermark_count": 0,
                "unknown_count": 1,
                "unknown_reasons": {"state_unknown": 1},
            },
        },
    }


def test_picker_separates_unknown_readings_from_accounts_over_the_watermark() -> None:
    unknown_rows = {
        "openai": [_row("cx-1", 10.0, state="unknown", reason="reading_age_unknown")],
        "gemini": [
            _gemini_row("agy-1", None, state="unknown", reason="chat_agy_signed_out"),
            _gemini_row("agy-2", 5.0, state="unknown", reason="chat_agy_signed_out"),
        ],
    }
    # Other families have accounts, but no reading can be trusted: that is not "over the line".
    all_unknown = failover.pick_opposite_family_reviewer("claude", unknown_rows)
    assert all_unknown["decision"] == "none_available"
    assert all_unknown["reason"] == "other_family_readings_unknown"
    assert all_unknown["families"]["openai"]["unknown_reasons"] == {"reading_age_unknown": 1}
    assert all_unknown["families"]["gemini"]["unknown_reasons"] == {"chat_agy_signed_out": 2}

    # One other-family account with a current reading over the watermark keeps the old reason.
    mixed = {**unknown_rows, "openai": [_row("cx-1", 90.0), *unknown_rows["openai"]]}
    over = failover.pick_opposite_family_reviewer("claude", mixed)
    assert over["decision"] == "none_available"
    assert over["reason"] == "no_other_family_under_watermark"
    # An over-the-line account in the author's own family does not count towards that reason.
    own = {**unknown_rows, "claude": [_row("cl-1", 99.0)]}
    assert failover.pick_opposite_family_reviewer("claude", own)["reason"] == (
        "other_family_readings_unknown"
    )


@pytest.mark.parametrize(
    ("author", "headroom"),
    [
        ("gemini", {}),
        ("claude", {"claude": [_row("cl-1", 5.0, is_active=True)]}),
        ("openai", {"openai": [_row("cx-1", 5.0)], "claude": [], "gemini": None}),
    ],
    ids=["no-rows", "author-family-only", "others-empty"],
)
def test_no_account_in_any_other_family_is_an_error_not_a_decision(
    author: str, headroom: Any
) -> None:
    with pytest.raises(failover.ReviewerPickInputError) as excinfo:
        failover.pick_opposite_family_reviewer(author, headroom)
    assert excinfo.value.code == "reviewer_pick_no_other_family_accounts"


@pytest.mark.parametrize(
    "bad_pct",
    [float("nan"), float("inf"), float("-inf"), None, "10", True, -5.0, 100.01],
    ids=["nan", "inf", "-inf", "missing", "string", "bool", "negative", "over-100"],
)
def test_picker_rejects_non_finite_or_missing_percentages(bad_pct: Any) -> None:
    headroom = {"openai": [_row("cx-1", bad_pct, is_active=True)]}
    pick = failover.pick_opposite_family_reviewer("claude", headroom)
    assert pick["decision"] == "none_available"
    assert pick["reason"] == "other_family_readings_unknown"
    assert pick["families"]["openai"]["unknown_reasons"] == {"invalid_usage_percent": 1}
    assert pick["families"]["openai"]["eligible_count"] == 0

    mixed = {"openai": [_row("cx-1", bad_pct, is_active=True), _row("cx-2", 30.0)]}
    assert failover.pick_opposite_family_reviewer("claude", mixed)["account_id"] == "cx-2"

    absent = _row("cx-3", 10.0)
    del absent["used_pct"]
    without_key = failover.pick_opposite_family_reviewer("claude", {"openai": [absent]})
    assert without_key["decision"] == "none_available"


@pytest.mark.parametrize(
    "bad_age",
    [None, MISSING, "12", True, float("nan"), float("inf"), -1.0],
    ids=["null", "absent", "string", "bool", "nan", "inf", "negative"],
)
def test_picker_rejects_rows_without_a_dated_reading(bad_age: Any) -> None:
    for state, used in (("headroom", 10.0), ("exhausted", 100.0)):
        row = _row("cx-1", used, state=state, is_active=True, reading_age_s=bad_age)
        if bad_age is MISSING:
            del row["reading_age_s"]
        pick = failover.pick_opposite_family_reviewer("claude", {"openai": [row]})
        assert pick["decision"] == "none_available", state
        assert pick["reason"] == "other_family_readings_unknown", state
        assert pick["families"]["openai"]["unknown_reasons"] == {"reading_age_unknown": 1}, state


def test_picker_rejects_readings_older_than_the_age_limit() -> None:
    def pick(age: float, **kwargs: Any) -> dict[str, Any]:
        return failover.pick_opposite_family_reviewer(
            "claude", {"openai": [_row("cx-1", 10.0, reading_age_s=age)]}, **kwargs
        )

    assert pick(86_400.0)["decision"] == "selected"
    stale = pick(86_400.5)
    assert stale["decision"] == "none_available"
    assert stale["families"]["openai"]["unknown_reasons"] == {"snapshot_expired": 1}
    assert pick(60.0, max_reading_age_s=60.0)["decision"] == "selected"
    assert pick(61.0, max_reading_age_s=60.0)["decision"] == "none_available"
    for bad_limit in (0, -1, float("nan"), True, "86400"):
        with pytest.raises(ValueError, match="max_snapshot_age_s"):
            pick(1.0, max_reading_age_s=bad_limit)


def test_picker_dates_an_exhausted_row_and_never_echoes_a_free_text_reason() -> None:
    # An "exhausted" row with an old reading is not known to be over the line.
    stale = _row("cx-1", 100.0, state="exhausted", reading_age_s=86_400.5)
    pick = failover.pick_opposite_family_reviewer("claude", {"openai": [stale]})
    assert pick["reason"] == "other_family_readings_unknown"
    assert pick["families"]["openai"]["unknown_reasons"] == {"snapshot_expired": 1}
    assert pick["families"]["openai"]["over_watermark_count"] == 0

    bad_reasons: list[Any] = ["person@mail-domain.example", "two words", ["headroom"], 7, ""]
    for bad_reason in bad_reasons:
        row = _row("cx-1", 10.0, state="unknown", reason=bad_reason)
        pick = failover.pick_opposite_family_reviewer("claude", {"openai": [row]})
        assert pick["families"]["openai"]["unknown_reasons"] == {"state_unknown": 1}
        assert "mail-domain.example" not in json.dumps(pick)


@pytest.mark.parametrize(
    "state", ["unknown", None, "HEADROOM", True, "available", ["headroom"], MISSING]
)
def test_picker_treats_unknown_as_not_available(state: Any) -> None:
    row = _gemini_row("agy-1", 10.0, state=state)
    if state is MISSING:
        del row["state"]
    pick = failover.pick_opposite_family_reviewer("claude", {"gemini": [row]})
    assert pick["decision"] == "none_available"
    assert pick["families"]["gemini"] == {
        "agent": "antigravity",
        "is_author_family": False,
        "state": "unknown",
        "account_count": 1,
        "eligible_count": 0,
        "over_watermark_count": 0,
        "unknown_count": 1,
        "unknown_reasons": {"state_unknown": 1},
    }


@pytest.mark.parametrize("bad_account_id", ["", "   ", None, 7, "someone@example.com"])
def test_picker_rejects_rows_without_a_usable_account_id(bad_account_id: Any) -> None:
    rows: list[Any] = [_row(bad_account_id, 10.0), "not-a-row"]
    pick = failover.pick_opposite_family_reviewer("claude", {"openai": rows})
    assert pick["decision"] == "none_available"
    assert pick["families"]["openai"]["unknown_reasons"] == {
        "invalid_account_id": 1,
        "invalid_row": 1,
    }
    assert "someone@example.com" not in json.dumps(pick)


def test_picker_order_is_active_first_then_lowest_usage_then_family_order() -> None:
    # Within a family: the active account wins over a less-used inactive one.
    within = failover.pick_opposite_family_reviewer(
        "gemini", {"claude": [_row("cl-low", 5.0), _row("cl-active", 60.0, is_active=True)]}
    )
    assert within["account_id"] == "cl-active"
    assert within["is_active"] is True
    assert within["requires_account_select"] is False

    # Across families: a family whose active account is available beats one needing a select.
    across = failover.pick_opposite_family_reviewer(
        "gemini",
        {"claude": [_row("cl-low", 5.0)], "openai": [_row("cx-active", 70.0, is_active=True)]},
    )
    assert (across["reviewer_family"], across["account_id"]) == ("openai", "cx-active")

    # Then the lowest usage, with no account active anywhere.
    lowest = failover.pick_opposite_family_reviewer(
        "claude", {"openai": [_row("cx-1", 50.0)], "gemini": [_gemini_row("agy-1", 20.0)]}
    )
    assert (lowest["reviewer_family"], lowest["account_id"]) == ("gemini", "agy-1")
    assert lowest["requires_account_select"] is True

    # A full tie falls back to REVIEWER_FAMILIES order and the account id, deterministically.
    tie = failover.pick_opposite_family_reviewer(
        "gemini",
        {"openai": [_row("cx-b", 20.0), _row("cx-a", 20.0)], "claude": [_row("cl-1", 20.0)]},
    )
    assert (tie["reviewer_family"], tie["account_id"]) == ("claude", "cl-1")
    openai_tie = failover.pick_opposite_family_reviewer(
        "claude", {"openai": [_row("cx-b", 20.0), _row("cx-a", 20.0)]}
    )
    assert openai_tie["account_id"] == "cx-a"


def test_picker_honours_the_threshold_and_validates_its_arguments() -> None:
    headroom = {"openai": [_row("cx-1", 85.0)]}
    assert failover.pick_opposite_family_reviewer("claude", headroom)["decision"] == (
        "none_available"
    )
    raised = failover.pick_opposite_family_reviewer("claude", headroom, threshold_pct=90.0)
    assert raised["decision"] == "selected"
    assert raised["threshold_pct"] == 90.0

    bad_thresholds: list[Any] = [float("nan"), float("inf"), 0, -1, 101, True, "82"]
    for bad_threshold in bad_thresholds:
        with pytest.raises(ValueError, match="threshold_pct"):
            failover.pick_opposite_family_reviewer("claude", headroom, threshold_pct=bad_threshold)
    bad_families: list[Any] = ["", "mistral", None, 3, "claude gemini"]
    for bad_family in bad_families:
        with pytest.raises(ValueError, match="Unknown model family"):
            failover.pick_opposite_family_reviewer(bad_family, headroom)
    not_a_mapping: Any = [headroom]
    with pytest.raises(ValueError, match="family_headroom"):
        failover.pick_opposite_family_reviewer("claude", not_a_mapping)


def test_picker_output_has_no_label_and_names_the_bucket_only_for_gemini() -> None:
    row = _gemini_row("agy-1", 10.0, label="reviewer.person@example.com")
    pick = failover.pick_opposite_family_reviewer("claude", {"gemini": [row]})
    assert pick["decision"] == "selected"
    assert pick["account_id"] == "agy-1"
    assert "label" not in pick
    assert pick["bucket"] == GEMINI
    assert "example.com" not in json.dumps(pick)
    # Claude and Codex are not metered by bucket: whatever a row says, the pick names none.
    native = failover.pick_opposite_family_reviewer(
        "gemini", {"claude": [_row("cl-1", 10.0, bucket=THIRD_PARTY)]}
    )
    assert (native["decision"], native["bucket"]) == ("selected", None)


@pytest.mark.parametrize(
    "bucket",
    [THIRD_PARTY, SESSION, THIRD_PARTY_SESSION, None, MISSING, "", "Gemini-Weekly", [GEMINI], 7],
    ids=["3p-weekly", "gemini-5h", "3p-5h", "null", "absent", "empty", "case", "list", "number"],
)
def test_a_gemini_pick_needs_a_row_for_the_gemini_weekly_bucket(bucket: Any) -> None:
    # Third-party headroom on an Antigravity account is Claude/GPT quota. A caller that hands
    # the picker such a row under the Gemini family must not get a Gemini pick out of it.
    row = _row("agy-1", 10.0, is_active=True)
    if bucket is MISSING:
        del row["bucket"]
    else:
        row["bucket"] = bucket
    pick = failover.pick_opposite_family_reviewer("claude", {"gemini": [row]})
    assert pick["decision"] == "none_available"
    assert pick["reason"] == "other_family_readings_unknown"
    assert pick["families"]["gemini"]["unknown_reasons"] == {"bucket_mismatch": 1}
    # An over-the-line row for another bucket says nothing about Gemini either.
    row.update(state="exhausted", used_pct=100.0)
    over = failover.pick_opposite_family_reviewer("claude", {"gemini": [row]})
    assert over["families"]["gemini"]["over_watermark_count"] == 0
    # A proper Gemini row beside it is still picked.
    mixed = failover.pick_opposite_family_reviewer(
        "claude", {"gemini": [row, _gemini_row("agy-2", 30.0)]}
    )
    assert (mixed["account_id"], mixed["bucket"]) == ("agy-2", GEMINI)


# --- Reviewer picker: command line ------------------------------------------------------------


@pytest.fixture(autouse=True)
def _default_manifest_is_never_the_host_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """No test in this file may touch the host: not its manifest, not its orca command."""
    default_path = tmp_path / "default-manifest-must-stay-absent.json"
    monkeypatch.setattr(failover, "DEFAULT_MANIFEST_PATH", default_path)

    def _no_real_orca(args: list[str]) -> Any:
        raise AssertionError(f"a test reached the real orca command: {args!r}")

    monkeypatch.setattr(failover, "_run_orca_json", _no_real_orca)
    return default_path


def _install_fake_orca(
    monkeypatch: pytest.MonkeyPatch, payload: Any | Exception
) -> list[list[str]]:
    orca_calls: list[list[str]] = []

    def _fake_orca(args: list[str]) -> Any:
        orca_calls.append(list(args))
        if isinstance(payload, Exception):
            raise payload
        return payload

    monkeypatch.setattr(failover, "_run_orca_json", _fake_orca)
    monkeypatch.setattr(failover, "_resolve_eval_now_ms", lambda _now_ms: NOW_MS)
    return orca_calls


def _pick_cli(tmp_path: Path, author: str, *extra: str) -> int:
    """Run the picker from the command line with a manifest path under ``tmp_path``."""
    manifest_path = tmp_path / "picker-must-not-write-this.json"
    rc = failover.main(["--pick-reviewer-for", author, "--manifest", str(manifest_path), *extra])
    assert not manifest_path.exists()
    return rc


def test_cli_pick_reviewer_prints_one_json_decision_and_changes_nothing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    _default_manifest_is_never_the_host_path: Path,
) -> None:
    orca_calls = _install_fake_orca(monkeypatch, _three_agent_payload())

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the reviewer picker must not write a manifest or probe a gateway")

    monkeypatch.setattr(failover, "_atomic_write_json", _forbid)
    monkeypatch.setattr(failover, "probe_bifrost_health", _forbid)

    rc = _pick_cli(tmp_path, "claude")
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    pick = json.loads(captured.out)
    assert pick["schema_version"] == "tier0.orca-reviewer-pick.v1"
    assert pick["decision"] == "selected"
    assert pick["reason"] == "opposite_family_under_watermark"
    assert pick["author_family"] == "claude"
    assert (pick["reviewer_family"], pick["agent"], pick["account_id"]) == (
        "openai",
        "codex",
        "cx-1",
    )
    assert pick["required_model_family"] == "openai"
    assert pick["requires_account_select"] is False
    assert pick["reading_age_s"] == 60.0
    assert pick["evaluated_at_ms"] == NOW_MS
    assert orca_calls == [["account", "list"]]
    # The account is named by its id only: no label and nothing derived from an email.
    assert "label" not in pick
    assert "@" not in captured.out
    assert "example.com" not in captured.out
    assert not _default_manifest_is_never_the_host_path.exists()

    # The alias used by the task ("codex") is the OpenAI family: it never reviews itself.
    assert _pick_cli(tmp_path, "codex") == 0
    assert json.loads(capsys.readouterr().out)["reviewer_family"] == "claude"


def test_cli_pick_reviewer_none_available_exits_three_with_the_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    over = _three_agent_payload(
        codex_weekly=95,
        codex_alt_weekly=95,
        agy_rows={"agy-a": _reading(gemini=95, third_party=5), "agy-b": None},
    )
    orca_calls = _install_fake_orca(monkeypatch, over)
    assert _pick_cli(tmp_path, "claude") == failover.REVIEWER_PICK_NONE_AVAILABLE_EXIT_CODE == 3
    pick = json.loads(capsys.readouterr().out)
    assert pick["decision"] == "none_available"
    assert pick["reason"] == "no_other_family_under_watermark"
    assert pick["account_id"] is None
    assert pick["families"]["gemini"]["eligible_count"] == 0
    assert orca_calls == [["account", "list"]]

    # Accounts exist in the other families, but none has a reading that can be trusted.
    unknown = _three_agent_payload(
        codex_rl=_native_rl(5, updated_at=MISSING),
        codex_alt_rl=_native_rl(None, session=5),
        agy_rows={"agy-a": None, "agy-b": _reading(gemini=5, status="error")},
    )
    _install_fake_orca(monkeypatch, unknown)
    assert _pick_cli(tmp_path, "claude") == 3
    pick = json.loads(capsys.readouterr().out)
    assert pick["decision"] == "none_available"
    assert pick["reason"] == "other_family_readings_unknown"
    assert pick["families"]["openai"]["unknown_reasons"] == {
        "reading_age_unknown": 1,
        "weekly_not_reported": 1,
    }
    assert pick["families"]["gemini"]["unknown_reasons"] == {
        "rate_limits_null": 1,
        "status_error": 1,
    }


@pytest.mark.parametrize(
    ("payload", "code"),
    [case[1:] for case in _incomplete_account_lists()],
    ids=[case[0] for case in _incomplete_account_lists()],
)
def test_cli_pick_reviewer_incomplete_account_list_exits_one(
    payload: Any,
    code: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _install_fake_orca(monkeypatch, payload)
    assert _pick_cli(tmp_path, "claude") == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == f"ORCA_ACCOUNT_FAILOVER_ERR: {code}"


def test_cli_pick_reviewer_with_no_account_in_another_family_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _three_agent_payload(agy_rows={})
    payload["result"]["antigravity"]["activeAccountId"] = None
    payload["result"]["codex"] = {"activeAccountId": None, "accounts": []}
    del payload["result"]["rateLimits"]["codex"]
    payload["result"]["rateLimits"]["inactiveCodexAccounts"] = []
    _install_fake_orca(monkeypatch, payload)
    # Claude wrote it and this host has no Codex and no Antigravity account: nothing to decide.
    assert _pick_cli(tmp_path, "claude") == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == (
        "ORCA_ACCOUNT_FAILOVER_ERR: reviewer_pick_no_other_family_accounts"
    )
    # The same host can still answer for a pull request Codex wrote.
    assert _pick_cli(tmp_path, "codex") == 0
    assert json.loads(capsys.readouterr().out)["reviewer_family"] == "claude"


@pytest.mark.parametrize(
    ("claude_weekly", "codex_weekly", "expected"),
    [
        (82, 82, (3, None, "no_other_family_under_watermark")),
        (81.99, 82, (0, "claude", "opposite_family_under_watermark")),
        (82, 81.99, (0, "openai", "opposite_family_under_watermark")),
    ],
    ids=["both-at-82", "claude-just-under", "codex-just-under"],
)
def test_cli_pick_reviewer_watermark_boundary_for_claude_and_codex_rows(
    claude_weekly: float,
    codex_weekly: float,
    expected: tuple[int, str | None, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = _three_agent_payload(
        claude_weekly=claude_weekly, codex_weekly=codex_weekly, codex_alt_weekly=82
    )
    _install_fake_orca(monkeypatch, payload)
    exit_code, reviewer_family, reason = expected
    assert _pick_cli(tmp_path, "gemini") == exit_code
    pick = json.loads(capsys.readouterr().out)
    assert (pick["reviewer_family"], pick["reason"]) == (reviewer_family, reason)
    assert pick["threshold_pct"] == 82.0


def test_cli_pick_reviewer_honours_the_threshold_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _three_agent_payload(claude_weekly=85, codex_weekly=95, codex_alt_weekly=95)
    orca_calls = _install_fake_orca(monkeypatch, payload)
    assert _pick_cli(tmp_path, "gemini") == 3
    assert json.loads(capsys.readouterr().out)["threshold_pct"] == 82.0
    assert _pick_cli(tmp_path, "gemini", "--threshold-pct", "90") == 0
    raised = json.loads(capsys.readouterr().out)
    assert (raised["reviewer_family"], raised["threshold_pct"]) == ("claude", 90.0)
    assert raised["used_pct"] == 85.0

    # An out-of-range threshold is an error (exit 1), not an argparse refusal (exit 2).
    del orca_calls[:]
    for bad_threshold in ("0", "200", "nan"):
        assert _pick_cli(tmp_path, "gemini", "--threshold-pct", bad_threshold) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.strip() == "ORCA_ACCOUNT_FAILOVER_ERR: invalid_arguments"
    assert orca_calls == []


def test_cli_pick_reviewer_evaluates_claude_with_the_fable_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _three_agent_payload(codex_weekly=95, codex_alt_weekly=95)
    _install_fake_orca(monkeypatch, payload)
    assert _pick_cli(tmp_path, "gemini") == 0
    assert json.loads(capsys.readouterr().out)["reviewer_family"] == "claude"

    # A Fable row with no percentage is malformed usage: the Claude account becomes unknown.
    payload["result"]["rateLimits"]["claude"]["fableWeekly"] = {"resetsAt": RESET_AHEAD_MS}
    assert _pick_cli(tmp_path, "gemini") == 3
    pick = json.loads(capsys.readouterr().out)
    assert pick["decision"] == "none_available"
    assert pick["families"]["claude"]["unknown_reasons"] == {"invalid_usage_percent": 1}


def test_cli_pick_reviewer_refuses_apply_and_unknown_families_with_exit_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    orca_calls = _install_fake_orca(monkeypatch, _three_agent_payload())
    for author, extra, needle in (
        ("claude", ("--apply",), "selection only"),
        ("mistral", (), "Unknown model family"),
        ("antigravity", (), "not a model family"),
        ("agy", (), "not a model family"),
    ):
        with pytest.raises(SystemExit) as excinfo:
            _pick_cli(tmp_path, author, *extra)
        assert excinfo.value.code == 2
        captured = capsys.readouterr()
        assert captured.out == ""
        assert needle in captured.err
    # The refusal of an agent name asks for the model family that wrote the pull request.
    with pytest.raises(SystemExit):
        _pick_cli(tmp_path, "antigravity")
    assert "claude, openai or gemini" in capsys.readouterr().err
    assert orca_calls == []


def test_cli_pick_reviewer_selects_a_healthy_account_in_the_four_bucket_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Round-1 review, P1-1: with 3p-5h unknown to the script this account was turned away and
    # the answer was "none available". Claude wrote the pull request, Codex is over the line,
    # and the only reviewer left is the healthy Antigravity account.
    for is_active in (True, False):
        rows = {"agy-a": _four_bucket_reading()}
        if not is_active:
            rows = {"agy-x": _four_bucket_reading(gemini=100, gemini_5h=100), **rows}
        payload = _three_agent_payload(
            codex_weekly=95,
            codex_alt_weekly=95,
            agy_rows=rows,
            agy_active="agy-a" if is_active else "agy-x",
        )
        _install_fake_orca(monkeypatch, payload)
        assert _pick_cli(tmp_path, "claude") == 0
        pick = json.loads(capsys.readouterr().out)
        assert (pick["decision"], pick["reviewer_family"], pick["agent"]) == (
            "selected",
            "gemini",
            "antigravity",
        )
        assert (pick["account_id"], pick["bucket"], pick["used_pct"]) == ("agy-a", GEMINI, 20.0)
        assert pick["required_model_family"] == "gemini"
        assert pick["requires_account_select"] is (not is_active)
        assert pick["families"]["gemini"]["unknown_reasons"] == {}


@pytest.mark.parametrize(
    "raw",
    [
        "person@mail-domain.example",
        "sk-abcdefghijklmnop",
        "mistral-canary-7731",
        "  Claude Fable  ",
    ],
    ids=["email", "credential", "unknown-name", "label"],
)
def test_family_refusal_never_echoes_what_was_passed(
    raw: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected = (
        "Unknown model family; expected one of "
        "anthropic, claude, codex, gemini, google, gpt, openai"
    )
    not_strings: list[Any] = [[raw], {"family": raw}, None]
    for value in (raw, *not_strings):
        with pytest.raises(ValueError, match="Unknown model family") as excinfo:
            failover._normalize_reviewer_family(value)
        assert str(excinfo.value) == expected
    with pytest.raises(ValueError, match="Unknown model family") as picked:
        failover.pick_opposite_family_reviewer(raw, {"openai": [_row("cx-1", 10.0)]})
    assert raw.strip() not in str(picked.value)

    orca_calls = _install_fake_orca(monkeypatch, _three_agent_payload())
    with pytest.raises(SystemExit) as exit_info:
        _pick_cli(tmp_path, raw)
    assert exit_info.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected in captured.err
    assert raw.strip() not in captured.err
    assert "mail-domain" not in captured.err
    assert orca_calls == []


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (FileNotFoundError("orca-ide unavailable"), "orca_cli_not_found"),
        (RuntimeError("orca_cli_timeout"), "orca_cli_timeout"),
        (RuntimeError("orca_cli_failed exit_code=1"), "orca_cli_failed exit_code=1"),
        (
            RuntimeError("orca_cli_not_ok exit_code=0 error=unauthorized"),
            "orca_cli_not_ok exit_code=0 error=unauthorized",
        ),
        (RuntimeError("orca_cli_invalid_json exit_code=0"), "orca_cli_invalid_json exit_code=0"),
        (RuntimeError("orca_cli_failed: person@mail-domain.example"), "runtime_error"),
        (RuntimeError("anything else"), "runtime_error"),
        (ValueError("bad value from person@mail-domain.example"), "invalid_arguments"),
        (KeyError("result"), "internal_error"),
        (OSError("disk"), "internal_error"),
    ],
    ids=[
        "not-found",
        "timeout",
        "failed",
        "not-ok",
        "invalid-json",
        "unsafe-runtime-text",
        "other-runtime",
        "value-error",
        "key-error",
        "os-error",
    ],
)
def test_cli_pick_reviewer_error_paths_exit_one_with_a_safe_code(
    failure: Exception,
    code: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    orca_calls = _install_fake_orca(monkeypatch, failure)
    assert _pick_cli(tmp_path, "claude") == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == f"ORCA_ACCOUNT_FAILOVER_ERR: {code}"
    assert "mail-domain.example" not in captured.err
    assert orca_calls == [["account", "list"]]


def test_cli_pick_reviewer_never_falls_back_to_a_cached_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "status.json"
    _install_fake_orca(monkeypatch, _three_agent_payload())
    assert failover.main(["--no-gateway", "--json", "--manifest", str(manifest_path)]) == 0
    capsys.readouterr()
    assert manifest_path.is_file()

    _install_fake_orca(monkeypatch, FileNotFoundError("orca-ide unavailable"))
    rc = failover.main(["--pick-reviewer-for", "claude", "--manifest", str(manifest_path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert captured.out == ""
    assert captured.err.strip() == "ORCA_ACCOUNT_FAILOVER_ERR: orca_cli_not_found"


# --- Status report: lines, identity and cached replay -----------------------------------------


def _report_lines(human: str) -> list[str]:
    return [line for line in human.splitlines() if line.startswith(("  [bucket]", "  [reading]"))]


def test_cli_status_output_reports_buckets_and_readings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "status.json"
    unrecognized = _reading(gemini=5, third_party=5)
    unrecognized["buckets"].append(_bucket("gemini-daily", 100))
    rows = {"agy-a": _reading(gemini=95, third_party=10), "agy-b": None, "agy-c": unrecognized}
    orca_calls = _install_fake_orca(monkeypatch, _three_agent_payload(agy_rows=rows))
    argv = ["--agent", "antigravity", "--no-gateway", "--manifest", str(manifest_path)]

    assert failover.main(argv) == 0
    assert _report_lines(capsys.readouterr().out) == [
        "  [bucket] antigravity gemini-weekly: active=exhausted used=95.0% "
        "reading_age_s=60.0 headroom=0 exhausted=1 unknown=2",
        "  [bucket] antigravity 3p-weekly: active=headroom used=10.0% "
        "reading_age_s=60.0 headroom=1 exhausted=0 unknown=2",
        # Every account gets a line with the age of its reading and why a bucket is unknown.
        "  [reading] antigravity agy-a active=True reading_age_s=60.0 unrecognized_buckets=0 "
        "gemini-weekly=exhausted(95.0%) 3p-weekly=headroom(10.0%)",
        "  [reading] antigravity agy-b active=False reading_age_s=None unrecognized_buckets=0 "
        "gemini-weekly=unknown(None% rate_limits_null) 3p-weekly=unknown(None% rate_limits_null)",
        "  [reading] antigravity agy-c active=False reading_age_s=60.0 unrecognized_buckets=1 "
        "gemini-weekly=unknown(5.0% unrecognized_bucket) "
        "3p-weekly=unknown(5.0% unrecognized_bucket)",
    ]
    assert orca_calls == [["account", "list"]]

    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    agy = written["agents"]["antigravity"]
    assert agy["bucket_report"][THIRD_PARTY]["headroom_account_id_prefixes"] == ["agy-a"]
    assert [u["account_id_prefix"] for u in agy["unknown_accounts"]] == ["agy-b", "agy-c"]


def test_new_report_output_names_no_email_domain_and_no_full_account_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    full_ids = ["0a1b2c3d-1111-4222-8333-444455556666", "9f8e7d6c-aaaa-4bbb-8ccc-ddddeeeeffff"]
    domain = "mail-domain.example"
    payload = _three_agent_payload(
        agy_rows={full_ids[0]: _reading(gemini=95, third_party=10), full_ids[1]: None},
        agy_active=full_ids[0],
    )
    for index, account in enumerate(payload["result"]["antigravity"]["accounts"]):
        account["email"] = f"person.number{index}@{domain}"
    _install_fake_orca(monkeypatch, payload)
    argv = [
        "--agent",
        "antigravity",
        "--no-gateway",
        "--manifest",
        str(tmp_path / "status.json"),
    ]

    def _assert_anonymous(text: str) -> None:
        assert domain not in text
        assert "@" not in text
        assert "person" not in text
        for full_id in full_ids:
            assert full_id not in text
            assert full_id[:9] not in text

    assert failover.main(argv) == 0
    lines = _report_lines(capsys.readouterr().out)
    assert len(lines) == 4
    for line in lines:
        _assert_anonymous(line)
    # A reading line names its account by the first eight characters of the id, and only those.
    assert lines[2].startswith("  [reading] antigravity 0a1b2c3d active=True ")
    assert lines[3].startswith("  [reading] antigravity 9f8e7d6c active=False ")

    assert failover.main([*argv, "--json"]) == 0
    agy = json.loads(capsys.readouterr().out)["agents"]["antigravity"]
    for new_block in (agy["bucket_report"], agy["unknown_accounts"]):
        _assert_anonymous(json.dumps(new_block))
        assert "label" not in json.dumps(new_block)
    assert agy["bucket_report"][GEMINI]["exhausted_account_id_prefixes"] == ["0a1b2c3d"]
    assert agy["unknown_accounts"][0]["account_id_prefix"] == "9f8e7d6c"
    for cand in agy["candidates"]:
        _assert_anonymous(json.dumps({key: cand[key] for key in _BUCKET_CANDIDATE_KEYS}))


def test_picker_json_keeps_the_full_account_id_and_nothing_from_the_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The one place a full id belongs: a later `orca account select` needs it.
    full_ids = ["0a1b2c3d-1111-4222-8333-444455556666", "9f8e7d6c-aaaa-4bbb-8ccc-ddddeeeeffff"]
    payload = _three_agent_payload(
        codex_weekly=95,
        codex_alt_weekly=95,
        agy_rows={full_ids[0]: _reading(gemini=95, third_party=5), full_ids[1]: _reading(gemini=5)},
        agy_active=full_ids[0],
    )
    for account in payload["result"]["antigravity"]["accounts"]:
        account["email"] = f"person.{account['id'][:4]}@mail-domain.example"
    _install_fake_orca(monkeypatch, payload)
    assert _pick_cli(tmp_path, "claude") == 0
    out = capsys.readouterr().out
    pick = json.loads(out)
    assert (pick["agent"], pick["account_id"]) == ("antigravity", full_ids[1])
    assert pick["requires_account_select"] is True
    assert full_ids[0] not in out
    assert "mail-domain.example" not in out
    assert "person" not in out
    assert "@" not in out


def test_account_id_prefix_is_blank_for_anything_that_is_not_a_plain_id() -> None:
    assert failover._account_id_prefix("0a1b2c3d-1111-4222-8333-444455556666") == "0a1b2c3d"
    assert failover._account_id_prefix("  agy-a ") == "agy-a"
    not_ids: list[Any] = [
        "person@mail-domain.example",
        # The local part alone is eight characters or more: no part of an address is a prefix.
        "longlocalpart@mail-domain.example",
        "longlocalpart@host",
        "a@b",
        # Shaped like a credential: not even its first characters are printed.
        "sk-abcdefghijklmnop",
        "account-token-0001",
        None,
        7,
        ["x"],
        "",
        "naïve id",
        "a b",
    ]
    for not_an_id in not_ids:
        assert failover._account_id_prefix(not_an_id) == ""


def test_bounded_pct_is_none_for_anything_but_a_percentage() -> None:
    assert failover._bounded_pct(0) == 0.0
    assert failover._bounded_pct(100) == 100.0
    assert failover._bounded_pct(81.99) == 81.99
    not_pcts: list[Any] = [
        -0.01,
        100.01,
        101,
        -1,
        10**400,  # too large for a float: must not raise
        -(10**400),
        float("nan"),
        float("inf"),
        True,
        "50",
        None,
        [50],
    ]
    for not_a_pct in not_pcts:
        assert failover._bounded_pct(not_a_pct) is None


def test_bucket_roll_up_allowlists_whatever_it_is_given() -> None:
    full_id = "0a1b2c3d-1111-4222-8333-444455556666"
    dirty = [
        {
            "account_id": full_id,
            "label": "person@mail-domain.example",
            "is_active": True,
            "reading_age_s": "5",
            "quota_buckets": {
                GEMINI: {
                    "state": "HEADROOM",
                    "reason": "free text reason 9917",
                    "used_pct": "95",
                    "reading_age_s": "5",
                },
                THIRD_PARTY: {"state": ["headroom"], "reason": None, "used_pct": 10**400},
            },
        },
        {"account_id": "person@mail-domain.example", "is_active": "yes"},
        {"account_id": 7, "quota_buckets": "not-a-mapping"},
    ]
    summary = failover._summarize_antigravity_buckets(dirty)
    for bucket_id in (GEMINI, THIRD_PARTY):
        assert summary["bucket_report"][bucket_id] == {
            "bucket": bucket_id,
            "active_state": "unknown",
            "active_reason": None,
            "active_used_pct": None,
            "active_reading_age_s": None,
            "headroom_account_id_prefixes": [],
            "headroom_count": 0,
            "exhausted_account_id_prefixes": [],
            "exhausted_count": 0,
            "unknown_account_id_prefixes": ["0a1b2c3d", "", ""],
            "unknown_count": 3,
        }
    assert summary["unknown_accounts_count"] == 3
    assert summary["unknown_accounts"][0] == {
        "account_id_prefix": "0a1b2c3d",
        "is_active": True,
        "reading_age_s": None,
        "reasons": [f"{GEMINI}:unknown", f"{THIRD_PARTY}:unknown"],
    }
    assert [u["account_id_prefix"] for u in summary["unknown_accounts"][1:]] == ["", ""]
    rendered = json.dumps(summary)
    for canary in (full_id, "mail-domain.example", "9917", "HEADROOM"):
        assert canary not in rendered


def test_cached_replay_reports_every_bucket_as_unknown_and_marks_it_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "status.json"
    rows = {
        "agy-a": _reading(gemini=95, third_party=10),
        "agy-b": _reading(gemini=5, third_party=5),
    }
    _install_fake_orca(monkeypatch, _three_agent_payload(agy_rows=rows))
    argv = ["--agent", "antigravity", "--no-gateway", "--manifest", str(manifest_path)]

    assert failover.main([*argv, "--json"]) == 0
    live = json.loads(capsys.readouterr().out)["agents"]["antigravity"]
    assert live["bucket_report"][THIRD_PARTY]["headroom_count"] == 2
    assert _candidate(live, "agy-b")["headroom_buckets"] == [GEMINI, THIRD_PARTY]
    assert _candidate(live, "agy-b")["reading_age_s"] == 60.0
    on_disk = manifest_path.read_text(encoding="utf-8")

    # The orca command is gone: the manifest is replayed read-only, whatever its age.
    _install_fake_orca(monkeypatch, FileNotFoundError("orca-ide unavailable"))
    assert failover.main([*argv, "--json"]) == 0
    replayed = json.loads(capsys.readouterr().out)
    assert replayed["source"] == "cached_manifest_readonly"
    agy = replayed["agents"]["antigravity"]
    for cand in agy["candidates"]:
        assert cand["headroom_buckets"] == []
        assert (cand["usage_state"], cand["usage_unknown_reason"]) == (
            "unknown",
            "cached_manifest_readonly",
        )
        assert cand["reading_age_s"] is None
        for doc in cand["quota_buckets"].values():
            assert (doc["state"], doc["reason"]) == ("unknown", "cached_manifest_readonly")
            assert doc["reading_age_s"] is None
            assert doc["reset_window_expired"] is None
            assert doc["limiting_bucket"] is None
            # The reading keeps its absolute timestamp, so its real age can be worked out.
            assert doc["reading_updated_at_ms"] == FRESH_MS
    stored = _candidate(agy, "agy-a")["quota_buckets"]
    assert (stored[GEMINI]["cached_state"], stored[GEMINI]["used_pct"]) == ("exhausted", 95.0)
    assert (stored[THIRD_PARTY]["cached_state"], stored[THIRD_PARTY]["used_pct"]) == (
        "headroom",
        10.0,
    )
    for bucket_id in (GEMINI, THIRD_PARTY):
        report = agy["bucket_report"][bucket_id]
        assert (report["active_state"], report["active_reason"]) == (
            "unknown",
            "cached_manifest_readonly",
        )
        assert report["active_reading_age_s"] is None
        assert (report["headroom_count"], report["exhausted_count"], report["unknown_count"]) == (
            0,
            0,
            2,
        )
        assert report["headroom_account_id_prefixes"] == []
    assert agy["unknown_accounts_count"] == 2
    for unknown in agy["unknown_accounts"]:
        assert unknown["reading_age_s"] is None
        assert unknown["reasons"] == [
            f"{GEMINI}:cached_manifest_readonly",
            f"{THIRD_PARTY}:cached_manifest_readonly",
        ]

    assert failover.main(argv) == 0
    human = capsys.readouterr().out
    assert _report_lines(human) == [
        "  [bucket] antigravity gemini-weekly: active=unknown used=95.0% reading_age_s=None "
        "headroom=0 exhausted=0 unknown=2 source=cached_manifest_readonly",
        "  [bucket] antigravity 3p-weekly: active=unknown used=10.0% reading_age_s=None "
        "headroom=0 exhausted=0 unknown=2 source=cached_manifest_readonly",
        "  [reading] antigravity agy-a active=True reading_age_s=None unrecognized_buckets=0 "
        "gemini-weekly=unknown(95.0% cached_manifest_readonly cached_state=exhausted) "
        "3p-weekly=unknown(10.0% cached_manifest_readonly cached_state=headroom) "
        "source=cached_manifest_readonly",
        "  [reading] antigravity agy-b active=False reading_age_s=None unrecognized_buckets=0 "
        "gemini-weekly=unknown(5.0% cached_manifest_readonly cached_state=headroom) "
        "3p-weekly=unknown(5.0% cached_manifest_readonly cached_state=headroom) "
        "source=cached_manifest_readonly",
    ]
    assert "reading_age_s=60.0" not in human
    # Replay is read-only: the manifest on disk is never rewritten.
    assert manifest_path.read_text(encoding="utf-8") == on_disk


def test_cached_replay_allowlists_states_and_guards_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    full_id = "0a1b2c3d-1111-4222-8333-444455556666"
    state_canary = "HEADROOM-STATE-CANARY"
    reason_canary = "reason canary with spaces 4471"
    poisoned_bucket = {
        "state": ["headroom"],
        "reason": reason_canary,
        "used_pct": "95",
        "session_used_pct": 250,
        "limiting_bucket": reason_canary,
        "reading_age_s": 1.0,
        "reading_updated_at_ms": "not-a-timestamp",
        "resets_at_ms": {"when": "soon"},
    }
    manifest = {
        "schema_version": "tier0.orca-account-failover.v1",
        "generated_at_utc": "2026-04-01T00:00:00+00:00",
        "threshold_pct": 82.0,
        "strategy": "pre-reset-drain",
        "agents": {
            "antigravity": {
                "agent": "antigravity",
                "active_account_id": full_id,
                "bucket_report": {
                    GEMINI: {
                        "active_state": state_canary,
                        "active_used_pct": "12",
                        "active_reading_age_s": 3.0,
                        "headroom_count": 9,
                        "headroom_account_ids": [full_id],
                    },
                    "injected-bucket": {"active_state": "headroom", "headroom_count": 1},
                },
                "unknown_accounts": [{"account_id": full_id, "label": "person@mail.example"}],
                "candidates": [
                    {
                        "account_id": full_id,
                        "is_active": True,
                        "reading_age_s": 5.0,
                        "headroom_buckets": [GEMINI, THIRD_PARTY],
                        "unrecognized_bucket_count": "7",
                        "quota_buckets": {
                            GEMINI: poisoned_bucket,
                            THIRD_PARTY: {"state": state_canary, "used_pct": 40},
                            "injected-bucket": {"state": "headroom", "used_pct": 1},
                        },
                    },
                    "not-a-candidate",
                    {"account_id": "second-account-id-0002", "is_active": "yes"},
                ],
            }
        },
    }
    manifest_path = tmp_path / "poisoned.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _install_fake_orca(monkeypatch, FileNotFoundError("orca-ide unavailable"))
    argv = ["--agent", "antigravity", "--no-gateway", "--manifest", str(manifest_path)]

    assert failover.main([*argv, "--json"]) == 0
    agy = json.loads(capsys.readouterr().out)["agents"]["antigravity"]
    assert len(agy["candidates"]) == 2
    first = agy["candidates"][0]
    assert first["headroom_buckets"] == []
    assert first["unrecognized_bucket_count"] == 0
    assert set(first["quota_buckets"]) == {GEMINI, THIRD_PARTY}
    gemini_doc = first["quota_buckets"][GEMINI]
    assert (gemini_doc["state"], gemini_doc["cached_state"]) == ("unknown", "unknown")
    assert (gemini_doc["used_pct"], gemini_doc["session_used_pct"]) == (None, None)
    assert (gemini_doc["reading_updated_at_ms"], gemini_doc["resets_at_ms"]) == (None, None)
    assert first["quota_buckets"][THIRD_PARTY]["cached_state"] == "unknown"
    assert first["quota_buckets"][THIRD_PARTY]["used_pct"] == 40.0
    # A candidate with no bucket keys of its own is rebuilt as unknown too, never left out.
    assert agy["candidates"][1]["quota_buckets"][GEMINI]["state"] == "unknown"
    assert set(agy["bucket_report"]) == {GEMINI, THIRD_PARTY}
    assert agy["bucket_report"][GEMINI]["headroom_count"] == 0
    assert agy["bucket_report"][GEMINI]["unknown_account_id_prefixes"] == ["0a1b2c3d", "second-a"]
    assert [u["account_id_prefix"] for u in agy["unknown_accounts"]] == ["0a1b2c3d", "second-a"]
    new_blocks = json.dumps([agy["bucket_report"], agy["unknown_accounts"]])
    for canary in (full_id, state_canary, reason_canary, "mail.example", "injected-bucket"):
        assert canary not in new_blocks

    assert failover.main(argv) == 0
    lines = _report_lines(capsys.readouterr().out)
    assert lines == [
        "  [bucket] antigravity gemini-weekly: active=unknown used=None% reading_age_s=None "
        "headroom=0 exhausted=0 unknown=2 source=cached_manifest_readonly",
        "  [bucket] antigravity 3p-weekly: active=unknown used=40.0% reading_age_s=None "
        "headroom=0 exhausted=0 unknown=2 source=cached_manifest_readonly",
        "  [reading] antigravity 0a1b2c3d active=True reading_age_s=None unrecognized_buckets=0 "
        "gemini-weekly=unknown(None% cached_manifest_readonly cached_state=unknown) "
        "3p-weekly=unknown(40.0% cached_manifest_readonly cached_state=unknown) "
        "source=cached_manifest_readonly",
        "  [reading] antigravity second-a active=False reading_age_s=None unrecognized_buckets=0 "
        "gemini-weekly=unknown(None% cached_manifest_readonly cached_state=unknown) "
        "3p-weekly=unknown(None% cached_manifest_readonly cached_state=unknown) "
        "source=cached_manifest_readonly",
    ]


@pytest.mark.parametrize(
    "bucket_key",
    ["quota_buckets", "headroom_buckets", "usage_state", "usage_unknown_reason", "reading_age_s"],
)
def test_cached_replay_downgrades_a_candidate_that_carries_any_bucket_key(bucket_key: str) -> None:
    stored: dict[str, Any] = {
        "quota_buckets": {GEMINI: {"state": "headroom", "used_pct": 5, "reading_age_s": 1.0}},
        "headroom_buckets": [GEMINI, THIRD_PARTY],
        "usage_state": "known",
        "usage_unknown_reason": "see person@mail-domain.example",
        "reading_age_s": 1.0,
    }
    cached = {
        "agent": "antigravity",
        "candidates": [{"account_id": "agy-a", "is_active": True, bucket_key: stored[bucket_key]}],
    }
    cleaned = failover._sanitize_cached_agent_decision(cached)
    cand = cleaned["candidates"][0]
    assert cand["headroom_buckets"] == []
    assert (cand["usage_state"], cand["usage_unknown_reason"]) == (
        "unknown",
        "cached_manifest_readonly",
    )
    assert cand["reading_age_s"] is None
    assert cand["quota_buckets"][GEMINI]["state"] == "unknown"
    assert cand["quota_buckets"][GEMINI]["cached_state"] == (
        "headroom" if bucket_key == "quota_buckets" else "unknown"
    )
    assert cleaned["bucket_report"][GEMINI]["headroom_count"] == 0
    assert cleaned["unknown_accounts_count"] == 1
    assert "mail-domain.example" not in json.dumps(cleaned)


@pytest.mark.parametrize(
    "decision_key", ["bucket_report", "unknown_accounts", "unknown_accounts_count"]
)
def test_cached_replay_rebuilds_a_roll_up_stored_without_candidates(decision_key: str) -> None:
    full_id = "0a1b2c3d-1111-4222-8333-444455556666"
    stored: dict[str, Any] = {
        "bucket_report": {
            GEMINI: {
                "active_state": "headroom",
                "headroom_count": 9,
                "headroom_account_ids": [full_id],
            }
        },
        "unknown_accounts": [{"account_id": full_id, "label": "person@mail-domain.example"}],
        "unknown_accounts_count": 9,
    }
    cleaned = failover._sanitize_cached_agent_decision(
        {"agent": "antigravity", decision_key: stored[decision_key]}
    )
    assert set(cleaned["bucket_report"]) == {GEMINI, THIRD_PARTY}
    assert cleaned["bucket_report"][GEMINI]["headroom_count"] == 0
    assert cleaned["bucket_report"][GEMINI]["active_state"] is None
    assert (cleaned["unknown_accounts"], cleaned["unknown_accounts_count"]) == ([], 0)
    rendered = json.dumps(cleaned)
    assert full_id not in rendered
    assert "mail-domain.example" not in rendered


def test_cached_replay_adds_no_bucket_keys_to_a_decision_that_had_none() -> None:
    legacy = {"agent": "codex", "candidates": [{"account_id": "cx-1", "status": "ok"}]}
    cleaned = failover._sanitize_cached_agent_decision(legacy)
    assert not (_BUCKET_DECISION_KEYS & cleaned.keys())
    assert not (_BUCKET_CANDIDATE_KEYS & cleaned["candidates"][0].keys())
