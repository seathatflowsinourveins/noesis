"""Item 291: Antigravity per-bucket reporting and the opposite-family reviewer picker.

Offline only. Every row is synthetic: no network, no real ``orca`` call, no account switch. The
``status=error`` and null-``rateLimits`` rows in particular are synthetic, because no live
Antigravity row showed either shape when this was written.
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
    status: str = "ok",
    updated_at: Any = FRESH_MS,
    **extra: Any,
) -> dict[str, Any]:
    """One account's ``rateLimits`` object in the shape Orca 1.4.302 reports for Antigravity."""
    buckets = [
        _bucket(bucket_id, used)
        for bucket_id, used in ((GEMINI, gemini), (SESSION, session), (THIRD_PARTY, third_party))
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


def _payload(rows: dict[str, Any], *, active: str = "agy-a") -> dict[str, Any]:
    """Orca ``account list --json`` payload; a row is a reading, ``None`` (null) or ``MISSING``."""
    return {
        "ok": True,
        "result": {
            "antigravity": {
                "activeAccountId": active,
                "accounts": [
                    {"id": account_id, "email": f"{account_id}@example.com"} for account_id in rows
                ],
            },
            "rateLimits": {
                "antigravityAccounts": [
                    {"accountId": account_id, "rateLimits": row}
                    for account_id, row in rows.items()
                    if row is not MISSING
                ]
            },
        },
    }


def _evaluate(rows: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return failover.evaluate_antigravity_health(_payload(rows), now_ms=NOW_MS, **kwargs)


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
    for bucket_id in (GEMINI, THIRD_PARTY):
        report = decision["bucket_report"][bucket_id]
        assert account_id not in report["headroom_account_ids"]
        assert account_id in report["unknown_account_ids"]
    unknown = next(u for u in decision["unknown_accounts"] if u["account_id"] == account_id)
    assert unknown["reasons"] == [f"{GEMINI}:{reason}", f"{THIRD_PARTY}:{reason}"]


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
    assert gemini_report["headroom_account_ids"] == ["agy-b"]
    assert gemini_report["exhausted_account_ids"] == ["agy-a"]
    third_report = decision["bucket_report"][THIRD_PARTY]
    assert third_report["active_state"] == "headroom"
    assert third_report["headroom_account_ids"] == ["agy-a"]
    assert third_report["exhausted_account_ids"] == ["agy-b"]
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
    assert decision["bucket_report"][THIRD_PARTY]["headroom_account_ids"] == ["agy-b"]

    raised = _evaluate({"agy-a": _reading(gemini=90, third_party=92)}, threshold_pct=95.0)
    assert _candidate(raised, "agy-a")["headroom_buckets"] == [GEMINI, THIRD_PARTY]


def test_status_error_account_is_unknown_and_never_headroom() -> None:
    decision = _evaluate(
        {
            "agy-a": _reading(gemini=95, third_party=95),
            "agy-error": _reading(gemini=1, third_party=1, status="error"),
            "agy-stale-token": _reading(
                gemini=1, third_party=1, usageMetadata={"failureKind": "stale-token"}
            ),
            "agy-error-text": _reading(gemini=1, third_party=1, error="quota fetch failed"),
            "agy-unavailable": _reading(gemini=1, third_party=1, status="unavailable"),
        }
    )
    _assert_all_unknown(decision, "agy-error", "status_error")
    _assert_all_unknown(decision, "agy-stale-token", "account_unhealthy")
    _assert_all_unknown(decision, "agy-error-text", "account_unhealthy")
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
    reading["buckets"].append({"usedPercent": 100})
    decision = _evaluate({"agy-a": reading, "agy-b": None})
    assert _candidate(decision, "agy-a")["unrecognized_bucket_count"] == 2
    # Rows with an id outside the allowlist are counted, never used and never named.
    assert _candidate(decision, "agy-a")["headroom_buckets"] == [GEMINI, THIRD_PARTY]
    rendered = json.dumps(decision)
    for canary in (NAME_CANARY, GROUP_CANARY, WINDOW_CANARY, unknown_id_canary):
        assert canary not in rendered
    assert "agy-a@example.com" not in rendered
    assert "agy-b@example.com" not in rendered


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


def _three_agent_payload(
    *,
    claude_weekly: float = 20,
    codex_weekly: float = 20,
    codex_alt_weekly: float = 10,
    agy_rows: dict[str, Any] | None = None,
) -> dict[str, Any]:
    usage_meta = {"updatedAt": FRESH_MS}
    payload = _payload(
        agy_rows
        if agy_rows is not None
        else {"agy-a": _reading(gemini=95, third_party=95), "agy-b": _reading(gemini=5)}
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
    result["rateLimits"]["claude"] = {
        "status": "ok",
        "weekly": {"usedPercent": claude_weekly, "resetsAt": RESET_AHEAD_MS},
        **usage_meta,
    }
    result["rateLimits"]["codex"] = {
        "status": "ok",
        "weekly": {"usedPercent": codex_weekly, "resetsAt": RESET_AHEAD_MS},
        **usage_meta,
    }
    result["rateLimits"]["inactiveCodexAccounts"] = [
        {
            "accountId": "cx-2",
            "rateLimits": {
                "status": "ok",
                "weekly": {"usedPercent": codex_alt_weekly, "resetsAt": RESET_AHEAD_MS},
                **usage_meta,
            },
        }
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
    }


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


# --- Reviewer picker: family headroom projection ----------------------------------------------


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
        "label": "",
        "is_active": is_active,
        "bucket": None,
        "used_pct": used_pct,
        "state": state,
        "reading_age_s": 12.0,
        **extra,
    }


def test_family_headroom_counts_only_the_gemini_bucket_for_gemini() -> None:
    payload = _three_agent_payload(
        agy_rows={
            # Third-party headroom is Claude/GPT quota: it must not count as Gemini capacity.
            "agy-a": _reading(gemini=95, third_party=5),
            "agy-b": _reading(gemini=20, third_party=100, session=40),
            "agy-c": None,
        }
    )
    decisions = {
        agent: failover.evaluate_agent_failover(payload, agent, now_ms=NOW_MS)
        for agent in failover.SUPPORTED_AGENTS
    }
    headroom = failover.build_reviewer_family_headroom(decisions)
    assert set(headroom) == {"claude", "openai", "gemini"}
    gemini_rows = {row["account_id"]: row for row in headroom["gemini"]}
    assert gemini_rows["agy-a"]["state"] == "exhausted"
    assert gemini_rows["agy-a"]["used_pct"] == 95.0
    assert gemini_rows["agy-b"]["state"] == "headroom"
    assert gemini_rows["agy-b"]["used_pct"] == 40.0  # the higher of weekly and five-hour
    assert gemini_rows["agy-b"]["bucket"] == GEMINI
    assert gemini_rows["agy-b"]["reading_age_s"] == 60.0
    assert gemini_rows["agy-c"]["state"] == "unknown"
    assert gemini_rows["agy-c"]["used_pct"] is None
    assert {row["agent"] for row in headroom["gemini"]} == {"antigravity"}

    openai_rows = {row["account_id"]: row for row in headroom["openai"]}
    assert {row["agent"] for row in headroom["openai"]} == {"codex"}
    assert openai_rows["cx-1"]["is_active"] is True
    assert openai_rows["cx-1"]["state"] == "headroom"
    assert openai_rows["cx-1"]["used_pct"] == 20.0
    assert openai_rows["cx-1"]["reading_age_s"] == 60.0
    assert headroom["claude"][0]["agent"] == "claude"

    pick = failover.pick_opposite_family_reviewer("claude", headroom)
    assert pick["decision"] == "selected"
    assert (pick["reviewer_family"], pick["account_id"]) == ("openai", "cx-1")
    gemini_pick = failover.pick_opposite_family_reviewer(
        "claude", {"gemini": headroom["gemini"], "openai": []}
    )
    assert (gemini_pick["reviewer_family"], gemini_pick["agent"]) == ("gemini", "antigravity")
    assert gemini_pick["account_id"] == "agy-b"
    assert gemini_pick["bucket"] == GEMINI
    assert gemini_pick["requires_account_select"] is True


def test_family_headroom_separates_exhausted_from_unknown_for_claude_and_codex() -> None:
    payload = _three_agent_payload(claude_weekly=95, codex_weekly=95, codex_alt_weekly=10)
    inactive_codex = payload["result"]["rateLimits"]["inactiveCodexAccounts"][0]["rateLimits"]
    inactive_codex["status"] = "error"
    inactive_codex["usageMetadata"] = {"failureKind": "stale-token"}
    decisions = {
        agent: failover.evaluate_agent_failover(payload, agent, now_ms=NOW_MS)
        for agent in failover.SUPPORTED_AGENTS
    }
    headroom = failover.build_reviewer_family_headroom(decisions)
    # Over the watermark on a current reading is "exhausted"; a stale-token row is "unknown".
    assert [row["state"] for row in headroom["claude"]] == ["exhausted"]
    assert {row["account_id"]: row["state"] for row in headroom["openai"]} == {
        "cx-1": "exhausted",
        "cx-2": "unknown",
    }
    pick = failover.pick_opposite_family_reviewer("gemini", headroom)
    assert pick["decision"] == "none_available"
    assert pick["families"]["claude"]["state"] == "exhausted"
    assert pick["families"]["openai"] == {
        "agent": "codex",
        "is_author_family": False,
        "state": "exhausted",
        "eligible_count": 0,
        "over_watermark_count": 1,
        "unknown_count": 1,
    }
    # A rate-limited account is out of quota now: it counts as exhausted, not unknown.
    payload["result"]["rateLimits"]["codex"]["usageMetadata"] = {"failureKind": "rate-limited"}
    payload["result"]["rateLimits"]["codex"]["weekly"]["usedPercent"] = 10
    limited = failover.evaluate_agent_failover(payload, "codex", now_ms=NOW_MS)
    limited_rows = failover.build_reviewer_family_headroom({"codex": limited})["openai"]
    assert {row["account_id"]: row["state"] for row in limited_rows} == {
        "cx-1": "exhausted",
        "cx-2": "unknown",
    }
    # Malformed input is treated as "no accounts", never as headroom.
    malformed = failover.build_reviewer_family_headroom(
        {"claude": "oops", "codex": {"candidates": 7}}
    )
    assert malformed == {"claude": [], "openai": [], "gemini": []}


def test_family_headroom_always_counts_the_claude_fable_weekly_bucket() -> None:
    payload = _three_agent_payload(claude_weekly=20)
    payload["result"]["rateLimits"]["claude"]["fableWeekly"] = {
        "usedPercent": 97,
        "resetsAt": RESET_AHEAD_MS,
    }
    # Evaluated without --include-fable, the failover decision still calls the account healthy.
    without_fable = failover.evaluate_agent_failover(payload, "claude", now_ms=NOW_MS)
    assert without_fable["candidates"][0]["healthy"] is True
    rows = failover.build_reviewer_family_headroom({"claude": without_fable})["claude"]
    assert rows[0]["used_pct"] == 97.0
    # The picker counts the Fable bucket regardless, so it does not offer that account.
    pick = failover.pick_opposite_family_reviewer("gemini", {"claude": rows})
    assert pick["decision"] == "none_available"
    assert pick["families"]["claude"]["over_watermark_count"] == 1


# --- Reviewer picker: pure selection ----------------------------------------------------------


@pytest.mark.parametrize("author", sorted(failover._REVIEWER_FAMILY_ALIASES))
def test_picker_never_returns_the_author_family(author: str) -> None:
    author_family = failover._REVIEWER_FAMILY_ALIASES[author]
    families = failover.REVIEWER_FAMILIES
    for available_flags in itertools.product((False, True), repeat=len(families)):
        available = {family for family, flag in zip(families, available_flags, strict=True) if flag}
        headroom = {
            family: [_row(f"{family}-acct", 10.0 if family in available else 99.0)]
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
            assert pick["agent"] == failover._REVIEWER_FAMILY_AGENTS[pick["reviewer_family"]]
        else:
            assert pick["decision"] == "none_available"
            assert pick["reviewer_family"] is None
        assert pick["families"][author_family]["is_author_family"] is True


def test_picker_none_available_is_explicit() -> None:
    headroom = {
        "claude": [_row("cl-1", 5.0, is_active=True)],
        "openai": [_row("cx-1", 82.0), _row("cx-2", 100.0, state="exhausted")],
        "gemini": [_row("agy-1", None, state="unknown")],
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
        "account_id": None,
        "label": None,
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
                "eligible_count": 1,
                "over_watermark_count": 0,
                "unknown_count": 0,
            },
            "openai": {
                "agent": "codex",
                "is_author_family": False,
                "state": "exhausted",
                "eligible_count": 0,
                "over_watermark_count": 2,
                "unknown_count": 0,
            },
            "gemini": {
                "agent": "antigravity",
                "is_author_family": False,
                "state": "unknown",
                "eligible_count": 0,
                "over_watermark_count": 0,
                "unknown_count": 1,
            },
        },
    }
    # No rows at all, or families missing from the input, is also "none available".
    empty = failover.pick_opposite_family_reviewer("gemini", {})
    assert empty["decision"] == "none_available"
    assert all(doc["state"] == "unknown" for doc in empty["families"].values())


@pytest.mark.parametrize(
    "bad_pct",
    [float("nan"), float("inf"), float("-inf"), None, "10", True, -5.0, 100.01],
    ids=["nan", "inf", "-inf", "missing", "string", "bool", "negative", "over-100"],
)
def test_picker_rejects_non_finite_or_missing_percentages(bad_pct: Any) -> None:
    headroom = {"openai": [_row("cx-1", bad_pct, is_active=True)]}
    pick = failover.pick_opposite_family_reviewer("claude", headroom)
    assert pick["decision"] == "none_available"
    assert pick["families"]["openai"]["unknown_count"] == 1
    assert pick["families"]["openai"]["eligible_count"] == 0

    mixed = {"openai": [_row("cx-1", bad_pct, is_active=True), _row("cx-2", 30.0)]}
    assert failover.pick_opposite_family_reviewer("claude", mixed)["account_id"] == "cx-2"

    absent = _row("cx-3", 10.0)
    del absent["used_pct"]
    without_key = failover.pick_opposite_family_reviewer("claude", {"openai": [absent]})
    assert without_key["decision"] == "none_available"


@pytest.mark.parametrize("state", ["unknown", None, "HEADROOM", True, "available", MISSING])
def test_picker_treats_unknown_as_not_available(state: Any) -> None:
    row = _row("agy-1", 10.0, state=state)
    if state is MISSING:
        del row["state"]
    pick = failover.pick_opposite_family_reviewer("claude", {"gemini": [row]})
    assert pick["decision"] == "none_available"
    assert pick["families"]["gemini"] == {
        "agent": "antigravity",
        "is_author_family": False,
        "state": "unknown",
        "eligible_count": 0,
        "over_watermark_count": 0,
        "unknown_count": 1,
    }


@pytest.mark.parametrize("bad_account_id", ["", "   ", None, 7, "someone@example.com"])
def test_picker_rejects_rows_without_a_usable_account_id(bad_account_id: Any) -> None:
    rows: list[Any] = [_row(bad_account_id, 10.0), "not-a-row"]
    pick = failover.pick_opposite_family_reviewer("claude", {"openai": rows})
    assert pick["decision"] == "none_available"
    assert pick["families"]["openai"]["unknown_count"] == 2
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
        "claude", {"openai": [_row("cx-1", 50.0)], "gemini": [_row("agy-1", 20.0)]}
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


def test_picker_output_masks_labels_and_keeps_only_known_buckets() -> None:
    row = _row("agy-1", 10.0, label="reviewer.person@example.com", bucket="SomethingElse")
    pick = failover.pick_opposite_family_reviewer("claude", {"gemini": [row]})
    assert pick["decision"] == "selected"
    assert pick["label"] == "re***@example.com"
    assert pick["bucket"] is None
    assert "reviewer.person@example.com" not in json.dumps(pick)


# --- Reviewer picker: command line ------------------------------------------------------------


def _install_fake_orca(
    monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any] | Exception
) -> list[list[str]]:
    orca_calls: list[list[str]] = []

    def _fake_orca(args: list[str]) -> dict[str, Any]:
        orca_calls.append(list(args))
        if isinstance(payload, Exception):
            raise payload
        return payload

    monkeypatch.setattr(failover, "_run_orca_json", _fake_orca)
    monkeypatch.setattr(failover, "_resolve_eval_now_ms", lambda _now_ms: NOW_MS)
    return orca_calls


def test_cli_pick_reviewer_prints_one_json_decision_and_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    orca_calls = _install_fake_orca(monkeypatch, _three_agent_payload())

    def _forbid(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("the reviewer picker must not write a manifest or probe a gateway")

    monkeypatch.setattr(failover, "_atomic_write_json", _forbid)
    monkeypatch.setattr(failover, "probe_bifrost_health", _forbid)
    manifest_path = tmp_path / "status.json"

    rc = failover.main(["--pick-reviewer-for", "claude", "--manifest", str(manifest_path)])
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.err == ""
    pick = json.loads(captured.out)
    assert pick["schema_version"] == "tier0.orca-reviewer-pick.v1"
    assert pick["decision"] == "selected"
    assert pick["author_family"] == "claude"
    assert (pick["reviewer_family"], pick["agent"], pick["account_id"]) == (
        "openai",
        "codex",
        "cx-1",
    )
    assert pick["requires_account_select"] is False
    assert pick["evaluated_at_ms"] == NOW_MS
    assert orca_calls == [["account", "list"]]
    assert not manifest_path.exists()
    assert "@example.com" not in captured.out.replace("***@example.com", "")

    # The alias used by the task ("codex") is the OpenAI family: it never reviews itself.
    assert failover.main(["--pick-reviewer-for", "codex"]) == 0
    assert json.loads(capsys.readouterr().out)["reviewer_family"] == "claude"


def test_cli_pick_reviewer_none_available_exits_three(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _three_agent_payload(
        codex_weekly=95,
        codex_alt_weekly=95,
        agy_rows={"agy-a": _reading(gemini=95, third_party=5), "agy-b": None},
    )
    orca_calls = _install_fake_orca(monkeypatch, payload)
    rc = failover.main(["--pick-reviewer-for", "claude"])
    captured = capsys.readouterr()
    assert rc == failover.REVIEWER_PICK_NONE_AVAILABLE_EXIT_CODE == 3
    pick = json.loads(captured.out)
    assert pick["decision"] == "none_available"
    assert pick["account_id"] is None
    assert pick["families"]["gemini"]["eligible_count"] == 0
    assert orca_calls == [["account", "list"]]


def test_cli_pick_reviewer_evaluates_claude_with_the_fable_bucket(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload = _three_agent_payload(codex_weekly=95, codex_alt_weekly=95)
    _install_fake_orca(monkeypatch, payload)
    assert failover.main(["--pick-reviewer-for", "gemini"]) == 0
    assert json.loads(capsys.readouterr().out)["reviewer_family"] == "claude"

    # A Fable row with no percentage is malformed usage: the Claude account becomes unknown.
    payload["result"]["rateLimits"]["claude"]["fableWeekly"] = {"resetsAt": RESET_AHEAD_MS}
    assert failover.main(["--pick-reviewer-for", "gemini"]) == 3
    pick = json.loads(capsys.readouterr().out)
    assert pick["decision"] == "none_available"
    assert pick["families"]["claude"]["unknown_count"] == 1


def test_cli_pick_reviewer_refuses_apply_and_unknown_families(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    orca_calls = _install_fake_orca(monkeypatch, _three_agent_payload())
    for argv in (["--pick-reviewer-for", "claude", "--apply"], ["--pick-reviewer-for", "mistral"]):
        with pytest.raises(SystemExit) as excinfo:
            failover.main(argv)
        assert excinfo.value.code == 2
        assert capsys.readouterr().out == ""
    assert orca_calls == []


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


def test_cli_status_output_reports_buckets_and_survives_cached_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest_path = tmp_path / "status.json"
    rows = {"agy-a": _reading(gemini=95, third_party=10), "agy-b": None}
    orca_calls = _install_fake_orca(monkeypatch, _three_agent_payload(agy_rows=rows))
    argv = ["--agent", "antigravity", "--no-gateway", "--manifest", str(manifest_path)]

    assert failover.main(argv) == 0
    human = capsys.readouterr().out
    assert (
        "  [bucket] antigravity gemini-weekly: active=exhausted used=95.0% "
        "reading_age_s=60.0 headroom=0 exhausted=1 unknown=1"
    ) in human
    assert (
        "  [bucket] antigravity 3p-weekly: active=headroom used=10.0% "
        "reading_age_s=60.0 headroom=1 exhausted=0 unknown=1"
    ) in human
    # Every account gets a line with the age of its reading and why a bucket is unknown.
    assert (
        "  [reading] antigravity agy-a(ag***@example.com) active=True reading_age_s=60.0 "
        "gemini-weekly=exhausted(95.0%) 3p-weekly=headroom(10.0%)"
    ) in human
    assert (
        "  [reading] antigravity agy-b(ag***@example.com) active=False reading_age_s=None "
        "gemini-weekly=unknown(None% rate_limits_null) "
        "3p-weekly=unknown(None% rate_limits_null)"
    ) in human
    assert orca_calls == [["account", "list"]]

    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    agy = written["agents"]["antigravity"]
    assert agy["bucket_report"][THIRD_PARTY]["headroom_account_ids"] == ["agy-a"]
    assert agy["unknown_accounts"][0]["account_id"] == "agy-b"
    assert "@example.com" not in json.dumps(written).replace("***@example.com", "")

    # With the CLI gone, the read-only replay of that manifest still shows the bucket report.
    _install_fake_orca(monkeypatch, FileNotFoundError("orca-ide unavailable"))
    assert failover.main([*argv, "--json"]) == 0
    replayed = json.loads(capsys.readouterr().out)
    assert replayed["source"] == "cached_manifest_readonly"
    assert replayed["agents"]["antigravity"]["bucket_report"] == agy["bucket_report"]
    assert replayed["agents"]["antigravity"]["unknown_accounts"] == agy["unknown_accounts"]
