"""Wave 44A regression and adversarial tests for scripts/orca_account_failover.py."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from scripts import orca_account_failover as mod

NOW_MS = 1_797_487_500_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000


class _FakeHttpResp(io.BytesIO):
    def __init__(self, body: bytes, *, status: int = 200) -> None:
        super().__init__(body)
        self.status = status
        self.headers: dict[str, str] = {"Content-Length": str(len(body))}

    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def _base_claude_payload(
    *,
    active_weekly: float = 78.0,
    active_fable: float | None = 100.0,
    alt_weekly: float = 20.0,
    alt_fable: float | None = 10.0,
    sys_weekly: float = 15.0,
    sys_fable: float = 5.0,
    master_alt_id: str | None = None,
) -> dict[str, Any]:
    accounts: list[dict[str, Any]] = [
        {"id": "cla-active-1111", "email": "active@example.invalid"},
        {"id": "cla-backup-2222", "email": "backup@example.invalid"},
    ]
    inact: list[dict[str, Any]] = [
        {
            "accountId": "cla-backup-2222",
            "rateLimits": {
                "status": "ok",
                "planType": "max_20x",
                "updatedAt": NOW_MS - 30_000,
                "weekly": {"usedPercent": alt_weekly, "resetsAt": NOW_MS + 3 * DAY_MS},
                **(
                    {"fableWeekly": {"usedPercent": alt_fable, "resetsAt": NOW_MS + 3 * DAY_MS}}
                    if alt_fable is not None
                    else {}
                ),
            },
        },
        {
            "accountId": "claude-system-default",
            "rateLimits": {
                "status": "ok",
                "planType": "max_20x",
                "updatedAt": NOW_MS - 30_000,
                "weekly": {"usedPercent": sys_weekly, "resetsAt": NOW_MS + DAY_MS},
                "fableWeekly": {"usedPercent": sys_fable, "resetsAt": NOW_MS + DAY_MS},
            },
        },
    ]
    if master_alt_id is not None:
        accounts.append({"id": master_alt_id, "email": "master-excl@example.invalid"})
        inact.append(
            {
                "accountId": master_alt_id,
                "rateLimits": {
                    "status": "ok",
                    "planType": "max_20x",
                    "updatedAt": NOW_MS - 30_000,
                    "weekly": {"usedPercent": 1, "resetsAt": NOW_MS + HOUR_MS},
                    "fableWeekly": {"usedPercent": 1, "resetsAt": NOW_MS + HOUR_MS},
                },
            }
        )
    return {
        "ok": True,
        "result": {
            "claude": {
                "activeAccountId": "cla-active-1111",
                "systemDefaultEmail": "sys-tv@example.invalid",
                "accounts": accounts,
            },
            "rateLimits": {
                "claude": {
                    "status": "ok",
                    "planType": "max_20x",
                    "updatedAt": NOW_MS - 30_000,
                    "weekly": {"usedPercent": active_weekly, "resetsAt": NOW_MS + 4 * DAY_MS},
                    **(
                        {
                            "fableWeekly": {
                                "usedPercent": active_fable,
                                "resetsAt": NOW_MS + 4 * DAY_MS,
                            }
                        }
                        if active_fable is not None
                        else {}
                    ),
                },
                "inactiveClaudeAccounts": inact,
            },
        },
    }


def test_w44a_default_forbids_system_and_externalized_standing_exclusions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Default failover blocks 'system'; host standing exclusions load from env/file/CLI."""
    assert set(mod.MASTER_STANDING_EXCLUSIONS) == {"system"}
    synthetic_prefixes = ("excl-demo-1111", "excl-demo-2222", "excl-demo-3333", "excl-demo-4444")
    monkeypatch.setenv(mod.EXCLUDE_PREFIXES_ENV, ",".join(synthetic_prefixes))

    # Active Claude exhausted (96%); ONLY healthy alternates are 'system' and excluded prefix.
    payload = _base_claude_payload(
        active_weekly=96.0,
        alt_weekly=99.0,
        master_alt_id="excl-demo-1111-2222-3333-444455556666",
    )
    dec = mod.evaluate_agent_failover(payload, "claude", now_ms=NOW_MS)
    assert dec["needs_switch"] is True
    assert dec["recommended_target"] is None
    assert dec["healthy_alternates_count"] == 0
    assert dec["excluded_targets_count"] == 2
    assert dec["master_exclusions_enforced"] is True
    assert dec["allow_system_target"] is False
    assert set(dec["excluded_prefixes"]) >= {"system", *synthetic_prefixes}

    # Verify all 4 externalized prefixes are blocked on Codex too.
    for master_prefix in synthetic_prefixes:
        cdx_payload = {
            "ok": True,
            "result": {
                "codex": {
                    "activeAccountId": "cdx-active-1",
                    "systemDefault": {"hasAuth": True, "email": "sys-tv@example.invalid"},
                    "accounts": [
                        {"id": "cdx-active-1", "email": "active@example.invalid"},
                        {"id": f"{master_prefix}-aaaa-bbbb", "email": "m@example.invalid"},
                    ],
                },
                "rateLimits": {
                    "codex": {
                        "status": "ok",
                        "updatedAt": NOW_MS - 10_000,
                        "weekly": {"usedPercent": 100, "resetsAt": NOW_MS + 2 * DAY_MS},
                    },
                    "inactiveCodexAccounts": [
                        {
                            "accountId": f"{master_prefix}-aaaa-bbbb",
                            "rateLimits": {
                                "status": "ok",
                                "updatedAt": NOW_MS - 10_000,
                                "weekly": {"usedPercent": 0, "resetsAt": NOW_MS + DAY_MS},
                            },
                        },
                        {
                            "accountId": "codex-system-default",
                            "rateLimits": {
                                "status": "ok",
                                "updatedAt": NOW_MS - 10_000,
                                "weekly": {"usedPercent": 5, "resetsAt": NOW_MS + DAY_MS},
                            },
                        },
                    ],
                },
            },
        }
        cdx_dec = mod.evaluate_agent_failover(cdx_payload, "codex", now_ms=NOW_MS)
        assert cdx_dec["needs_switch"] is True
        assert cdx_dec["recommended_target"] is None, master_prefix
        assert cdx_dec["excluded_targets_count"] == 2

    # Negative control: runsOnSystemDefault alias is also forbidden when allow_system_target=False.
    alias_payload = _base_claude_payload(active_weekly=96.0, alt_weekly=10.0)
    alias_payload["result"]["claude"]["accounts"][1]["runsOnSystemDefault"] = True
    alias_dec = mod.evaluate_agent_failover(alias_payload, "claude", now_ms=NOW_MS)
    assert alias_dec["recommended_target"] is None

    # Negative control (R1 P1 #3): --allow-system-target + --exclude system still blocks
    # runsOnSystemDefault=True aliases.
    alias_excl_dec = mod.evaluate_agent_failover(
        alias_payload,
        "claude",
        now_ms=NOW_MS,
        allow_system_target=True,
        exclude_prefixes=("system",),
    )
    assert alias_excl_dec["recommended_target"] is None
    assert (
        mod._target_exclusion_reason(
            "bbbbbbbb-2222",
            frozenset({"system"}),
            allow_system_target=True,
            runs_on_system_default=True,
        )
        == "system_target_forbidden"
    )

    # Explicit opt-in allow_system_target=True permits 'system' ONLY when deliberately requested.
    opt_in = mod.evaluate_agent_failover(payload, "claude", now_ms=NOW_MS, allow_system_target=True)
    assert opt_in["recommended_target"] == "system"

    # Verify --exclude-file parsing (comments/commas/newlines) and fail-closed rejections.
    excl_file = tmp_path / "standing-exclusions.txt"
    excl_file.write_text(
        "# Host local standing exclusions\nexcl-file-aa11, excl-file-bb22\n", encoding="utf-8"
    )
    assert mod._load_exclude_prefixes_file(excl_file) == ("excl-file-aa11", "excl-file-bb22")
    with pytest.raises(ValueError, match="Unable to read exclude-file"):
        mod._load_exclude_prefixes_file(tmp_path / "missing-exclusions.txt")
    monkeypatch.setenv(mod.EXCLUDE_PREFIXES_ENV, "owner@example.invalid")
    with pytest.raises(ValueError, match="no emails or whitespace"):
        mod._normalize_exclude_prefixes()
    monkeypatch.delenv(mod.EXCLUDE_PREFIXES_ENV, raising=False)
    assert opt_in["allow_system_target"] is True

    # Negative controls on exclude_prefixes: reject emails, whitespace, shell metachars, non-str.
    for bad_prefix in ("owner@example.invalid", "bad prefix", "", "a;rm -rf /", "-flag"):
        with pytest.raises(ValueError, match="exclude_prefixes"):
            mod.evaluate_agent_failover(
                payload, "claude", now_ms=NOW_MS, exclude_prefixes=(bad_prefix,)
            )


def test_w44a_decoupled_fable_50pct_cap_leaves_opus_unthrottled() -> None:
    """fableWeekly=100% never triggers Opus failover, while reporting Fable cap independently."""
    for threshold in (50.01, 99, 100):
        with pytest.raises(ValueError, match="fable_threshold_pct"):
            mod._validate_fable_threshold_pct(threshold)

    payload = _base_claude_payload(
        active_weekly=78.0, active_fable=100.0, alt_weekly=20.0, alt_fable=15.0
    )
    dec = mod.evaluate_agent_failover(payload, "claude", now_ms=NOW_MS, strategy="lowest-usage")
    # General Opus (claude-opus-5-5) stays completely unthrottled (78% < 82%).
    assert dec["needs_switch"] is False
    assert dec["recommended_target"] is None
    assert dec["fable_threshold_pct"] == 50.0
    assert dec["active_fable_weekly_used_pct"] == 100.0
    assert dec["active_fable_over_cap"] is True
    assert dec["active_fable_eligible"] is False
    assert dec["fable_eligible_alternates_count"] == 1
    assert dec["fable_recommended_target"] == "cla-backup-2222"

    # Exact 50.0% boundary is eligible; 50.01% is over cap.
    at_cap_payload = _base_claude_payload(
        active_weekly=40.0, active_fable=50.0, alt_weekly=20.0, alt_fable=10.0
    )
    at_cap = mod.evaluate_agent_failover(
        at_cap_payload, "claude", now_ms=NOW_MS, include_fable=True, strategy="lowest-usage"
    )
    assert at_cap["needs_switch"] is False
    assert at_cap["active_fable_eligible"] is True
    assert at_cap["active_fable_over_cap"] is False

    over_cap_payload = _base_claude_payload(
        active_weekly=40.0, active_fable=50.01, alt_weekly=20.0, alt_fable=10.0
    )
    over_cap = mod.evaluate_agent_failover(
        over_cap_payload, "claude", now_ms=NOW_MS, include_fable=True, strategy="lowest-usage"
    )
    assert over_cap["needs_switch"] is True
    assert over_cap["recommended_target"] == "cla-backup-2222"
    assert over_cap["active_fable_eligible"] is False
    assert over_cap["active_fable_over_cap"] is True

    # Negative control: stale or extra-usage Fable seat fails closed on active_fable_eligible.
    stale_fable_payload = _base_claude_payload(
        active_weekly=30.0, active_fable=10.0, alt_weekly=20.0, alt_fable=10.0
    )
    stale_fable_payload["result"]["rateLimits"]["claude"]["fableWeekly"]["updatedAt"] = (
        NOW_MS - 5 * DAY_MS
    )
    stale_dec = mod.evaluate_agent_failover(
        stale_fable_payload, "claude", now_ms=NOW_MS, strategy="lowest-usage"
    )
    assert stale_dec["needs_switch"] is False
    assert stale_dec["active_fable_eligible"] is False

    extra_payload = _base_claude_payload(active_weekly=30.0, active_fable=10.0)
    extra_payload["result"]["rateLimits"]["claude"]["extraUsage"] = {"enabled": True}
    extra_dec = mod.evaluate_agent_failover(
        extra_payload, "claude", now_ms=NOW_MS, strategy="lowest-usage"
    )
    assert extra_dec["active_fable_eligible"] is False

    # Negative control (R1 P0 #1): malformed extraUsage fails CLOSED (active_fable_eligible=False).
    for bad_extra in ("corrupt", {"enabled": "yes"}, {"enabled": None}):
        malformed_extra = _base_claude_payload(active_weekly=30.0, active_fable=10.0)
        malformed_extra["result"]["rateLimits"]["claude"]["extraUsage"] = bad_extra
        mal_dec = mod.evaluate_agent_failover(
            malformed_extra, "claude", now_ms=NOW_MS, strategy="lowest-usage"
        )
        assert mal_dec["active_fable_eligible"] is False, bad_extra

    for bad_fable in (0.0, -5.0, 100.1, True, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="fable_threshold_pct"):
            mod.evaluate_agent_failover(
                payload, "claude", now_ms=NOW_MS, fable_threshold_pct=bad_fable
            )


def test_w44a_antigravity_issue68348_standby_unread_and_expired_reset_guidance() -> None:
    """Antigravity classifies clean #68348 not-read rows, rejects faults, flags expired resets."""
    accounts_list: list[dict[str, Any]] = [
        {"id": "acct1001-active", "email": "act@example.invalid"},
        {"id": "acct1002-clean-unread", "email": "u1@example.invalid"},
        {"id": "acct1003-faulted-unread", "email": "u2@example.invalid"},
        {"id": "acct1004-meta-fault", "email": "u3@example.invalid"},
        {"id": "acct1005-dup-fault", "email": "u4@example.invalid"},
        {"id": "acct1006-expired-cache", "email": "exp@example.invalid"},
    ]
    payload: dict[str, Any] = {
        "ok": True,
        "result": {
            "antigravity": {
                "activeAccountId": "acct1001-active",
                "accounts": accounts_list,
            },
            "rateLimits": {
                "antigravityAccounts": [
                    {
                        "accountId": "acct1001-active",
                        "rateLimits": {
                            "status": "ok",
                            "updatedAt": NOW_MS - 10_000,
                            "buckets": [
                                {
                                    "id": "gemini-weekly",
                                    "usedPercent": 45,
                                    "resetsAt": NOW_MS + 5 * DAY_MS,
                                },
                                {
                                    "id": "gemini-5h",
                                    "usedPercent": 20,
                                    "resetsAt": NOW_MS + 3 * HOUR_MS,
                                },
                                {
                                    "id": "3p-weekly",
                                    "usedPercent": 100,
                                    "resetsAt": NOW_MS + 5 * DAY_MS,
                                },
                            ],
                        },
                    },
                    {"accountId": "acct1002-clean-unread", "rateLimits": None},
                    {"accountId": "acct1003-faulted-unread", "rateLimits": None},
                    {"accountId": "acct1004-meta-fault", "rateLimits": None},
                    {"accountId": "acct1005-dup-fault", "rateLimits": None},
                    {
                        "accountId": "acct1006-expired-cache",
                        "rateLimits": {
                            "status": "ok",
                            "updatedAt": NOW_MS - 6 * DAY_MS,
                            "buckets": [
                                {
                                    "id": "gemini-weekly",
                                    "usedPercent": 100,
                                    "resetsAt": NOW_MS - 4 * DAY_MS,
                                },
                                {
                                    "id": "3p-weekly",
                                    "usedPercent": 100,
                                    "resetsAt": NOW_MS - 4 * DAY_MS,
                                },
                            ],
                        },
                    },
                ],
                "inactiveAntigravityReads": [
                    {"accountId": "acct1002-clean-unread", "status": "not-read"},
                    {
                        "accountId": "acct1003-faulted-unread",
                        "status": "not-read",
                        "failureKind": "stale-token",
                        "signedOutAt": "2026-12-16T00:00:00Z",
                    },
                    {
                        "accountId": "acct1004-meta-fault",
                        "status": "not-read",
                        "usageMetadata": {"authFailureAccount": "acct1004-meta-fault"},
                    },
                    {"accountId": "acct1005-dup-fault", "status": "not-read"},
                    {
                        "accountId": "acct1005-dup-fault",
                        "status": "not-read",
                        "error": "token_expired",
                    },
                ],
            },
        },
    }
    dec = mod.evaluate_antigravity_health(payload, now_ms=NOW_MS)
    # ONLY truly clean acct1002 classifies as standby_unread (8-char prefix only).
    assert dec["standby_unread_accounts"] == ["acct1002"]
    assert dec["standby_unread_count"] == 1
    assert dec["expired_reset_accounts"] == ["acct1006"]
    assert dec["expired_reset_accounts_count"] == 1
    assert any("issue_68348" in g for g in dec["probe_guidance"])
    assert any("expired_post_reset_cached_windows" in g for g in dec["probe_guidance"])

    # Reverse duplicate row order: still fail-closed!
    payload["result"]["rateLimits"]["inactiveAntigravityReads"][-2:] = list(
        reversed(payload["result"]["rateLimits"]["inactiveAntigravityReads"][-2:])
    )
    dec_rev = mod.evaluate_antigravity_health(payload, now_ms=NOW_MS)
    assert dec_rev["standby_unread_accounts"] == ["acct1002"]

    # Account-level hasAuth=False blocks standby_unread even if read row looks clean.
    accounts_list[1]["hasAuth"] = False
    dec_noauth = mod.evaluate_antigravity_health(payload, now_ms=NOW_MS)
    assert dec_noauth["standby_unread_accounts"] == []
    assert dec_noauth["standby_unread_count"] == 0

    # Non-dict usageMetadata fails closed (never classified as standby_unread).
    accounts_list[1]["hasAuth"] = True
    payload["result"]["rateLimits"]["inactiveAntigravityReads"][0]["usageMetadata"] = "corrupt"
    dec_bad_meta = mod.evaluate_antigravity_health(payload, now_ms=NOW_MS)
    assert dec_bad_meta["standby_unread_accounts"] == []
    assert dec_bad_meta["standby_unread_count"] == 0

    # Wrapper-row fault on antigravityAccounts with rateLimits=None also blocks standby_unread.
    payload["result"]["rateLimits"]["inactiveAntigravityReads"][0].pop("usageMetadata")
    payload["result"]["rateLimits"]["antigravityAccounts"][1]["failureKind"] = "stale-token"
    dec_wrap_fault = mod.evaluate_antigravity_health(payload, now_ms=NOW_MS)
    assert dec_wrap_fault["standby_unread_accounts"] == []
    assert dec_wrap_fault["standby_unread_count"] == 0

    # Negative control (R1 P1 #2): flat antigravityAccounts row carrying live buckets is NOT
    # misclassified as standby_unread even if inactiveAntigravityReads says not-read.
    flat_payload: dict[str, Any] = {
        "ok": True,
        "result": {
            "antigravity": {
                "activeAccountId": "acct1001-active",
                "accounts": [
                    {"id": "acct1001-active", "email": "act@example.invalid"},
                    {"id": "direct88-8888", "email": "flat@example.invalid"},
                ],
            },
            "rateLimits": {
                "antigravityAccounts": [
                    {
                        "accountId": "acct1001-active",
                        "rateLimits": {
                            "status": "ok",
                            "updatedAt": NOW_MS - 10_000,
                            "buckets": [
                                {
                                    "id": "gemini-weekly",
                                    "usedPercent": 40,
                                    "resetsAt": NOW_MS + 5 * DAY_MS,
                                },
                                {
                                    "id": "3p-weekly",
                                    "usedPercent": 40,
                                    "resetsAt": NOW_MS + 5 * DAY_MS,
                                },
                            ],
                        },
                    },
                    {
                        "accountId": "direct88-8888",
                        "buckets": [
                            {
                                "id": "gemini-weekly",
                                "usedPercent": 50,
                                "resetsAt": NOW_MS + 4 * DAY_MS,
                            }
                        ],
                    },
                ],
                "inactiveAntigravityReads": [
                    {"accountId": "direct88-8888", "status": "not-read"},
                ],
            },
        },
    }
    dec_flat = mod.evaluate_antigravity_health(flat_payload, now_ms=NOW_MS)
    assert dec_flat["standby_unread_accounts"] == []
    assert dec_flat["standby_unread_count"] == 0


def test_w44a_cli_flags_and_apply_defense_in_depth(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """CLI wires Wave 44A flags (--exclude-file / env) and --apply blocks excluded targets."""
    payload = _base_claude_payload(
        active_weekly=95.0,
        active_fable=100.0,
        alt_weekly=20.0,
        alt_fable=10.0,
        master_alt_id="excl-demo-1111-aaaa-bbbb",
    )
    excl_file = tmp_path / "excludes.txt"
    excl_file.write_text("# local standing exclusion\nexcl-demo-1111\n", encoding="utf-8")
    orca_calls: list[list[str]] = []

    def _fake_orca(args: list[str]) -> dict[str, Any]:
        orca_calls.append(list(args))
        if args == ["account", "list"]:
            return payload
        return {"ok": True}

    monkeypatch.setattr(mod, "_run_orca_json", _fake_orca)
    # Excluding cla-backup + excl-demo-1111 leaves only excluded seats & system -> MUST NOT select!
    rc = mod.main(
        [
            "--agent",
            "claude",
            "--no-gateway",
            "--apply",
            "--exclude",
            "cla-backup",
            "--exclude-file",
            str(excl_file),
            "--fable-threshold-pct",
            "50",
            "--json",
            "--manifest",
            "",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["fable_threshold_pct"] == 50.0
    assert out["master_exclusions_enforced"] is True
    assert out["allow_system_target"] is False
    assert out["agents"]["claude"]["recommended_target"] is None
    assert out["agents"]["claude"]["switched"] is False
    assert orca_calls == [["account", "list"]]

    # Defense-in-depth: even if evaluate_agent_failover were monkeypatched to return "system",
    # run_failover_check(..., apply=True) MUST raise and never call orca account select!
    monkeypatch.setattr(
        mod,
        "evaluate_agent_failover",
        lambda *_a, **_kw: {
            "agent": "claude",
            "needs_switch": True,
            "recommended_target": "system",
            "stale_accounts": [],
            "reset_credits_summary": {},
            "pinned_worker_warning": {},
        },
    )
    orca_calls.clear()
    with pytest.raises(RuntimeError, match="orca_cli_refused_excluded_target"):
        mod.run_failover_check(agents=["claude"], apply=True, probe_gateway=False)
    assert orca_calls == [["account", "list"]]

    # Defense-in-depth (R1 P1 #3): apply=True also refuses a runsOnSystemDefault=True account ID.
    payload["result"]["claude"]["accounts"][1]["runsOnSystemDefault"] = True
    monkeypatch.setattr(
        mod,
        "evaluate_agent_failover",
        lambda *_a, **_kw: {
            "agent": "claude",
            "needs_switch": True,
            "recommended_target": "cla-backup-2222",
            "stale_accounts": [],
            "reset_credits_summary": {},
            "pinned_worker_warning": {},
        },
    )
    orca_calls.clear()
    with pytest.raises(RuntimeError, match="orca_cli_refused_excluded_target"):
        mod.run_failover_check(agents=["claude"], apply=True, probe_gateway=False)
    assert orca_calls == [["account", "list"]]


def test_w44a_default_gateway_probes_omniroute_20128_api_health(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default gateway resolves to loopback OmniRoute :20128 probing /api/health + /v1/models."""
    for env_key in (
        "BIFROST_BASE_URL",
        "NOESIS_GATEWAY_BASE_URL",
        "GATEWAY_BASE_URL",
        "OMNIROUTE_BASE_URL",
    ):
        monkeypatch.delenv(env_key, raising=False)

    assert mod._resolve_default_gateway_base_url() == "http://127.0.0.1:20128"

    seen_urls: list[str] = []

    def _fake_open(req: Any, *, timeout: float) -> _FakeHttpResp:
        assert timeout == 3.0
        seen_urls.append(req.full_url)
        if req.full_url == "http://127.0.0.1:20128/api/health":
            return _FakeHttpResp(b'{"status":"ok","timestamp":"2026-12-17T06:00:00.000Z"}')
        if req.full_url == "http://127.0.0.1:20128/v1/models":
            body = json.dumps(
                {
                    "object": "list",
                    "data": [
                        {"id": "anthropic/claude-opus-5-5", "owned_by": "anthropic"},
                        {"id": "openai/gpt-6.3-astra", "owned_by": "openai"},
                        {"id": "gemini/gemini-4-neon", "owned_by": "gemini"},
                    ],
                }
            ).encode("utf-8")
            return _FakeHttpResp(body)
        raise AssertionError(f"Unexpected URL probed: {req.full_url}")

    monkeypatch.setattr(mod, "_gateway_open", _fake_open)
    res = mod.probe_gateway_health()
    assert seen_urls == [
        "http://127.0.0.1:20128/api/health",
        "http://127.0.0.1:20128/v1/models",
    ]
    assert res["gateway_kind"] == "omniroute"
    assert res["base_url"] == "http://127.0.0.1:20128"
    assert res["reachable"] is True
    assert res["health_endpoint_ok"] is True
    assert res["health_endpoint_path"] == "/api/health"
    assert res["healthy"] is True
    assert res["banked_anthropic_ready"] is True
    assert res["banked_openai_ready"] is True
    assert res["eligible_providers"] == ["anthropic", "gemini", "openai"]

    # Negative control: invalid health_path traversal fails closed without network calls.
    bad_hp = mod.probe_gateway_health("http://127.0.0.1:20128", health_path="/api/../secret")
    assert bad_hp["reachable"] is False
    assert bad_hp["healthy"] is False
    assert bad_hp["error"] == "invalid_health_path"
