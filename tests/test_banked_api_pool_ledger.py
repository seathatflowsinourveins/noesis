"""Item 827: the monthly banked-API pool ledger. One named test per guard.

Every refusal test starts from the `funded_google_pool` fixture, a ledger that reserves and
settles without complaint, and then breaks exactly one thing. Nothing here touches a network.
"""

from __future__ import annotations

import fcntl
import json
import os
import stat
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import evals.banked_api_pool_ledger as pool_ledger
import pytest
from evals.banked_api_pool_ledger import (
    BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD,
    BANKED_API_POOL_MONTHLY_CAP_USD,
    LEDGER_LOCK_FILENAME,
    POOL_LEDGER_SCHEMA,
    POOL_MONTHLY_CAP_ENV,
    POOL_SOFT_ALERT_RATIO,
    USAGE_SOURCE_PROVIDER,
    USAGE_SOURCE_WORST_CASE,
    PoolLedger,
    PoolLedgerCapExceededError,
    PoolLedgerError,
    PoolLedgerLockTimeoutError,
    Reservation,
    compute_pool_rotation_telemetry,
    parse_pool_ledger_text,
    resolve_pool_monthly_cap_usd,
)

JOB = "edgar_catalyst"
OTHER_JOB = "promptfoo_regression"
MODEL = "gemini-3.5-flash-lite"


def _reserve(pool: Any, amount: str, *, now: datetime | None = None, **kwargs: Any) -> Reservation:
    return pool.ledger.reserve(
        job=kwargs.pop("job", JOB),
        provider="google",
        model=MODEL,
        worst_case_usd=Decimal(amount),
        now=now or pool.now,
        **kwargs,
    )


def _rewrite(pool: Any, mutate: Any) -> None:
    """Rewrite the ledger file line by line; `mutate` gets the parsed lines and edits them."""
    lines = pool.lines()
    mutate(lines)
    pool.ledger.path.write_text(
        "".join(json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n" for line in lines)
    )


def _assert_refused_and_unchanged(pool: Any, match: str, **kwargs: Any) -> None:
    """The gate refuses with `match` and leaves the ledger byte-for-byte as it was."""
    before = pool.ledger.path.read_bytes() if pool.ledger.path.exists() else None
    with pytest.raises(PoolLedgerError, match=match):
        _reserve(pool, "0.01", **kwargs)
    after = pool.ledger.path.read_bytes() if pool.ledger.path.exists() else None
    assert after == before


# --- The fixture itself: a ledger that works, so no refusal below is vacuous -----------------


def test_fixture_ledger_reserves_and_settles(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    settlement = pool.ledger.settle(
        reservation,
        amount_usd=Decimal("0.004"),
        usage_source=USAGE_SOURCE_PROVIDER,
        now=pool.now,
    )
    assert pool.kinds() == ["opening", "reserve", "settle"]
    assert settlement.above_reserve is False
    state = pool.ledger.read()
    # A settled reserve counts at what it settled at, not at what was reserved.
    assert state.month_total_usd(pool.now) == Decimal("4.844")
    assert state.job_day_total_usd(JOB, pool.now) == Decimal("0.004")
    assert state.unsettled_reserves() == ()


def test_monthly_cap_is_twenty_five_dollars() -> None:
    assert Decimal("25.00") == BANKED_API_POOL_MONTHLY_CAP_USD


def test_ledger_lines_are_jsonl_with_the_fields_of_their_kind(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    pool.ledger.settle(
        reservation, amount_usd=Decimal("0.01"), usage_source=USAGE_SOURCE_WORST_CASE, now=pool.now
    )
    pool.ledger.adjust(amount_usd=Decimal("-0.50"), reason="credit note", now=pool.now)
    common = {"schema", "entry_id", "kind", "pool", "ts_utc", "month_utc", "amount_usd"}
    opening, reserve, settle, adjustment = pool.lines()
    assert set(opening) == common | {"reason"}
    assert set(reserve) == common | {"job", "provider", "model"}
    assert set(settle) == common | {"job", "provider", "model", "reserve_id", "usage_source"}
    assert set(adjustment) == common | {"reason"}
    assert opening["schema"] == POOL_LEDGER_SCHEMA
    assert opening["amount_usd"] == "4.84"
    assert opening["ts_utc"] == "2026-12-11T20:00:00.000000Z"
    assert opening["month_utc"] == "2026-12"
    assert settle["reserve_id"] == reserve["entry_id"]
    assert settle["usage_source"] == "reserved_worst_case"
    assert adjustment["amount_usd"] == "-0.50"
    # No line holds anything but strings: no float ever reaches the file.
    for line in pool.lines():
        assert all(isinstance(value, str) for value in line.values())


# --- Where the ledger is ----------------------------------------------------------------------


def test_ledger_refuses_when_the_data_root_is_not_set(funded_google_pool: Any) -> None:
    env = {"TIER0_BANKED_API_POOL_LABEL": funded_google_pool.label}
    with pytest.raises(PoolLedgerError, match="TIER0_DATA_ROOT is not set"):
        PoolLedger.from_env(env=env)


@pytest.mark.parametrize("label", [None, "", "unlabeled"])
def test_ledger_refuses_when_the_pool_label_is_unset_or_unlabeled(
    funded_google_pool: Any, label: str | None
) -> None:
    env = {"TIER0_DATA_ROOT": str(funded_google_pool.data_root)}
    if label is not None:
        env["TIER0_BANKED_API_POOL_LABEL"] = label
    with pytest.raises(PoolLedgerError, match="TIER0_BANKED_API_POOL_LABEL is not set"):
        PoolLedger.from_env(env=env)


def test_ledger_refuses_a_pool_label_that_is_not_a_safe_name(funded_google_pool: Any) -> None:
    env = {
        "TIER0_DATA_ROOT": str(funded_google_pool.data_root),
        "TIER0_BANKED_API_POOL_LABEL": "../escape",
    }
    with pytest.raises(PoolLedgerError):
        PoolLedger.from_env(env=env)


def test_ledger_lives_under_manifests_in_the_data_root(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    assert pool.ledger.path == (
        pool.data_root / "manifests" / f"banked_api_pool_ledger.{pool.label}.jsonl"
    )
    assert pool.ledger.lock_path == pool.data_root / "manifests" / LEDGER_LOCK_FILENAME


def test_ledger_refuses_when_the_file_does_not_exist(funded_google_pool: Any) -> None:
    funded_google_pool.ledger.path.unlink()
    _assert_refused_and_unchanged(funded_google_pool, "does not exist")
    assert not funded_google_pool.ledger.path.exists()


def test_ledger_refuses_a_second_ledger_file_in_the_folder(funded_google_pool: Any) -> None:
    """A mistyped label must not open a second cap beside the first."""
    pool = funded_google_pool
    twin = pool.ledger.path.with_name("banked_api_pool_ledger.TEST-G02.jsonl")
    twin.write_bytes(pool.ledger.path.read_bytes())
    twin.chmod(0o600)
    _assert_refused_and_unchanged(pool, "one folder holds exactly one pool ledger")
    mistyped = PoolLedger(path=twin, pool="TEST-G02")
    with pytest.raises(PoolLedgerError, match="one folder holds exactly one pool ledger"):
        mistyped.read()


# --- File mode and file kind ------------------------------------------------------------------


def test_ledger_is_created_with_mode_0600(funded_google_pool: Any) -> None:
    info = os.lstat(funded_google_pool.ledger.path)
    assert stat.S_ISREG(info.st_mode)
    assert stat.S_IMODE(info.st_mode) == 0o600


@pytest.mark.parametrize("mode", [0o640, 0o604, 0o660, 0o644, 0o620, 0o602])
def test_ledger_refuses_a_file_open_to_group_or_others(funded_google_pool: Any, mode: int) -> None:
    funded_google_pool.ledger.path.chmod(mode)
    _assert_refused_and_unchanged(funded_google_pool, "it must be 0600")


def test_ledger_refuses_a_symlink_in_place_of_the_file(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    real = pool.ledger.path.with_name("elsewhere.jsonl")
    pool.ledger.path.rename(real)
    pool.ledger.path.symlink_to(real)
    with pytest.raises(PoolLedgerError, match="is not a regular file"):
        _reserve(pool, "0.01")
    assert len(real.read_text().splitlines()) == 1


# --- Every line must be vouched for -------------------------------------------------------------


def test_ledger_refuses_an_empty_file(funded_google_pool: Any) -> None:
    funded_google_pool.ledger.path.write_text("")
    _assert_refused_and_unchanged(funded_google_pool, "ledger is empty")


def test_ledger_refuses_a_truncated_last_line(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    _reserve(pool, "0.01")
    whole = pool.ledger.path.read_bytes()
    pool.ledger.path.write_bytes(whole[:-1])
    _assert_refused_and_unchanged(pool, "does not end with a newline")


def test_ledger_refuses_a_line_that_is_not_json(funded_google_pool: Any) -> None:
    with funded_google_pool.ledger.path.open("a") as fh:
        fh.write("{not json\n")
    _assert_refused_and_unchanged(funded_google_pool, "line 2 is not valid JSON")


def test_ledger_refuses_a_blank_line(funded_google_pool: Any) -> None:
    with funded_google_pool.ledger.path.open("a") as fh:
        fh.write("\n")
    _assert_refused_and_unchanged(funded_google_pool, "line 2 is not valid JSON")


def test_ledger_refuses_an_unknown_kind(funded_google_pool: Any) -> None:
    _reserve(funded_google_pool, "0.01")
    _rewrite(funded_google_pool, lambda lines: lines[1].update(kind="refund"))
    _assert_refused_and_unchanged(funded_google_pool, "unknown kind 'refund'")


def test_ledger_refuses_a_line_with_a_missing_or_extra_field(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    _reserve(pool, "0.01")
    good = pool.ledger.path.read_bytes()
    _rewrite(pool, lambda lines: lines[1].pop("model"))
    _assert_refused_and_unchanged(pool, "does not have exactly the fields of its kind")
    pool.ledger.path.write_bytes(good)
    _rewrite(pool, lambda lines: lines[1].update(note="extra"))
    _assert_refused_and_unchanged(pool, "does not have exactly the fields of its kind")


def test_ledger_refuses_another_schema(funded_google_pool: Any) -> None:
    _rewrite(funded_google_pool, lambda lines: lines[0].update(schema="tier0.other.v9"))
    _assert_refused_and_unchanged(funded_google_pool, "has schema 'tier0.other.v9'")


def test_ledger_refuses_a_line_of_another_pool(funded_google_pool: Any) -> None:
    _reserve(funded_google_pool, "0.01")
    _rewrite(funded_google_pool, lambda lines: lines[1].update(pool="OTHER-POOL"))
    _assert_refused_and_unchanged(funded_google_pool, "belongs to pool 'OTHER-POOL'")


def test_ledger_refuses_a_repeated_entry_id(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    _reserve(pool, "0.01")
    _reserve(pool, "0.01")
    _rewrite(pool, lambda lines: lines[2].update(entry_id=lines[1]["entry_id"]))
    _assert_refused_and_unchanged(pool, "repeats entry_id")


def test_ledger_refuses_a_file_that_does_not_start_with_an_opening(
    funded_google_pool: Any,
) -> None:
    pool = funded_google_pool
    _reserve(pool, "0.01")
    _rewrite(pool, lambda lines: lines.reverse())
    _assert_refused_and_unchanged(pool, "must start with exactly one opening line")


def test_ledger_refuses_a_second_opening_line(funded_google_pool: Any) -> None:
    pool = funded_google_pool

    def add_opening(lines: list[dict[str, Any]]) -> None:
        lines.append(dict(lines[0], entry_id="second-opening", amount_usd="0"))

    _rewrite(pool, add_opening)
    _assert_refused_and_unchanged(pool, "is a second opening line")


@pytest.mark.parametrize("bad", ["-0.01", "NaN", "Infinity", "one cent", ""])
def test_ledger_refuses_a_reserve_amount_that_is_negative_or_not_a_number(
    funded_google_pool: Any, bad: str
) -> None:
    _reserve(funded_google_pool, "0.01")
    _rewrite(funded_google_pool, lambda lines: lines[1].update(amount_usd=bad))
    _assert_refused_and_unchanged(funded_google_pool, "amount")


def test_ledger_refuses_an_amount_stored_as_a_json_number(funded_google_pool: Any) -> None:
    """A float in the file would be a rounding error waiting to be summed."""
    _reserve(funded_google_pool, "0.01")
    _rewrite(funded_google_pool, lambda lines: lines[1].update(amount_usd=0.01))
    _assert_refused_and_unchanged(funded_google_pool, "must be a decimal string")


def test_ledger_refuses_a_month_that_does_not_match_the_timestamp(
    funded_google_pool: Any,
) -> None:
    """A line cannot be moved out of the month it was spent in by editing `month_utc`."""
    _reserve(funded_google_pool, "0.01")
    _rewrite(funded_google_pool, lambda lines: lines[1].update(month_utc="2026-11"))
    _assert_refused_and_unchanged(funded_google_pool, "does not match its timestamp")


@pytest.mark.parametrize("bad", ["2026-12-11T20:00:00+00:00", "2026-12-11 20:00", "yesterdayZ"])
def test_ledger_refuses_a_timestamp_that_is_not_utc_z(funded_google_pool: Any, bad: str) -> None:
    _reserve(funded_google_pool, "0.01")
    _rewrite(funded_google_pool, lambda lines: lines[1].update(ts_utc=bad))
    _assert_refused_and_unchanged(funded_google_pool, "ts_utc")


def test_ledger_refuses_an_orphan_settle_line(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    pool.ledger.settle(
        reservation, amount_usd=Decimal("0.01"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
    )
    _rewrite(pool, lambda lines: lines.pop(1))
    _assert_refused_and_unchanged(pool, "settles a reserve that is not in the ledger")


def test_ledger_refuses_a_duplicate_settle_line(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    pool.ledger.settle(
        reservation, amount_usd=Decimal("0.01"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
    )

    def duplicate(lines: list[dict[str, Any]]) -> None:
        lines.append(dict(lines[2], entry_id="second-settle", amount_usd="0"))

    _rewrite(pool, duplicate)
    _assert_refused_and_unchanged(pool, "a second time")


def test_ledger_refuses_a_settle_that_names_another_job_or_model(
    funded_google_pool: Any,
) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    pool.ledger.settle(
        reservation, amount_usd=Decimal("0.01"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
    )
    _rewrite(pool, lambda lines: lines[2].update(job=OTHER_JOB))
    _assert_refused_and_unchanged(pool, "does not name the job and model of its reserve")


def test_ledger_refuses_an_unknown_usage_source(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    pool.ledger.settle(
        reservation, amount_usd=Decimal("0.01"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
    )
    _rewrite(pool, lambda lines: lines[2].update(usage_source="guessed"))
    _assert_refused_and_unchanged(pool, "unknown usage_source 'guessed'")


# --- settle() -----------------------------------------------------------------------------------


def test_settle_refuses_a_reserve_that_is_not_in_the_ledger(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    real = _reserve(pool, "0.01")
    phantom = Reservation(
        entry_id="never-written",
        pool=real.pool,
        job=real.job,
        provider=real.provider,
        model=real.model,
        amount_usd=real.amount_usd,
        ts_utc=real.ts_utc,
        month_utc=real.month_utc,
        month_total_after_usd=real.month_total_after_usd,
        job_day_total_after_usd=real.job_day_total_after_usd,
    )
    before = pool.ledger.path.read_bytes()
    with pytest.raises(PoolLedgerError, match="refusing an orphan settle"):
        pool.ledger.settle(
            phantom, amount_usd=Decimal("0"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
        )
    assert pool.ledger.path.read_bytes() == before


def test_settle_refuses_a_second_settle_of_the_same_reserve(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    pool.ledger.settle(
        reservation, amount_usd=Decimal("0.01"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
    )
    before = pool.ledger.path.read_bytes()
    with pytest.raises(PoolLedgerError, match="refusing a duplicate settle"):
        pool.ledger.settle(
            reservation, amount_usd=Decimal("0"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
        )
    assert pool.ledger.path.read_bytes() == before


def test_settle_above_the_reserve_writes_the_actual_amount_and_flags_it(
    funded_google_pool: Any,
) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    settlement = pool.ledger.settle(
        reservation, amount_usd=Decimal("0.03"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
    )
    assert settlement.above_reserve is True
    assert settlement.to_dict()["settle_above_reserve"] is True
    assert pool.lines()[2]["amount_usd"] == "0.03"
    # The month total carries what was spent, not what was hoped.
    assert pool.ledger.read().month_total_usd(pool.now) == Decimal("4.87")


def test_settle_at_exactly_the_reserve_is_not_flagged(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    settlement = pool.ledger.settle(
        reservation, amount_usd=Decimal("0.01"), usage_source=USAGE_SOURCE_WORST_CASE, now=pool.now
    )
    assert settlement.above_reserve is False


def test_settle_refuses_a_negative_amount_and_an_unknown_source(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.01")
    with pytest.raises(PoolLedgerError, match="must not be negative"):
        pool.ledger.settle(
            reservation, amount_usd=Decimal("-1"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
        )
    with pytest.raises(PoolLedgerError, match="unknown usage_source"):
        pool.ledger.settle(
            reservation,
            amount_usd=Decimal("0.01"),
            usage_source="guessed",
            now=pool.now,
        )
    assert pool.kinds() == ["opening", "reserve"]


# --- The monthly cap ------------------------------------------------------------------------------


def _bring_month_total_to(pool: Any, target: str) -> None:
    delta = Decimal(target) - pool.ledger.read().month_total_usd(pool.now)
    pool.ledger.adjust(
        amount_usd=delta, reason="test: set month total", now=pool.now - timedelta(days=1)
    )
    assert pool.ledger.read().month_total_usd(pool.now) == Decimal(target)


@pytest.mark.parametrize("amount", ["0", "0.004", "0.011"])
def test_worst_case_settlement_requires_the_reserved_amount(
    funded_google_pool: Any, amount: str
) -> None:
    pool = funded_google_pool
    reserve = _reserve(pool, "0.010")
    before = pool.ledger.path.read_bytes()
    with pytest.raises(PoolLedgerError, match="reserved_worst_case amount must equal"):
        pool.ledger.settle(
            reserve, amount_usd=Decimal(amount), usage_source=USAGE_SOURCE_WORST_CASE, now=pool.now
        )
    assert pool.ledger.path.read_bytes() == before
    assert pool.ledger.read().unsettled_reserves()[0].entry_id == reserve.entry_id


def test_worst_case_checks_the_persisted_reserve_instead_of_the_caller_copy(
    funded_google_pool: Any,
) -> None:
    pool = funded_google_pool
    reserve = _reserve(pool, "0.010")
    copy = replace(reserve, amount_usd=Decimal("0.004"))
    before = pool.ledger.path.read_bytes()
    with pytest.raises(PoolLedgerError, match="reserved_worst_case amount must equal"):
        pool.ledger.settle(
            copy, amount_usd=copy.amount_usd, usage_source=USAGE_SOURCE_WORST_CASE, now=pool.now
        )
    assert pool.ledger.path.read_bytes() == before


@pytest.mark.parametrize("amount", ["0", "0.004", "0.011"])
def test_ledger_refuses_a_worst_case_line_that_disagrees_with_its_reserve(
    funded_google_pool: Any, amount: str
) -> None:
    pool = funded_google_pool
    reserve = _reserve(pool, "0.010")
    pool.ledger.settle(
        reserve, amount_usd=reserve.amount_usd, usage_source=USAGE_SOURCE_WORST_CASE, now=pool.now
    )
    _rewrite(pool, lambda lines: lines[-1].update(amount_usd=amount))
    _assert_refused_and_unchanged(pool, "reserved_worst_case amount must equal")


@pytest.mark.parametrize("limit", ["day", "month"])
@pytest.mark.parametrize("amount", [None, "0.0100", "0", "0.004"])
def test_unmeasured_use_keeps_the_full_reserve_at_each_limit(
    funded_google_pool: Any, limit: str, amount: str | None
) -> None:
    pool = funded_google_pool
    daily = Decimal("0.010") if limit == "day" else None
    _bring_month_total_to(pool, "0" if limit == "day" else "24.99")
    reserve = _reserve(pool, "0.010", job_daily_budget_usd=daily)
    before = pool.ledger.path.read_bytes()
    if amount == "0.0100":
        pool.ledger.settle(
            reserve, amount_usd=Decimal(amount), usage_source=USAGE_SOURCE_WORST_CASE, now=pool.now
        )
        assert not pool.ledger.read().unsettled_reserves()
    elif amount is not None:
        with pytest.raises(PoolLedgerError, match="reserved_worst_case amount must equal"):
            pool.ledger.settle(
                reserve,
                amount_usd=Decimal(amount),
                usage_source=USAGE_SOURCE_WORST_CASE,
                now=pool.now,
            )
        assert pool.ledger.path.read_bytes() == before
    before = pool.ledger.path.read_bytes()
    reason = "daily budget" if limit == "day" else "monthly cap"
    with pytest.raises(PoolLedgerCapExceededError, match=reason):
        _reserve(pool, "0.006", job_daily_budget_usd=daily)
    assert pool.ledger.path.read_bytes() == before
    state = pool.ledger.read()
    assert state.job_day_total_usd(JOB, pool.now) == Decimal("0.010")
    assert state.month_total_usd(pool.now) == Decimal("0.010" if limit == "day" else "25")


@pytest.mark.parametrize("amount", ["0", "0.004", "0.010", "0.011"])
def test_measured_usage_replaces_the_reserve_at_both_limits(
    funded_google_pool: Any, amount: str
) -> None:
    pool = funded_google_pool
    _bring_month_total_to(pool, "24.99")
    daily = Decimal("0.010")
    reserve = _reserve(pool, "0.010", job_daily_budget_usd=daily)
    cost = Decimal(amount)
    settlement = pool.ledger.settle(
        reserve, amount_usd=cost, usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
    )
    assert settlement.above_reserve == (cost > reserve.amount_usd)
    state = pool.ledger.read()
    assert state.job_day_total_usd(JOB, pool.now) == cost
    assert state.month_total_usd(pool.now) == Decimal("24.99") + cost
    if cost <= Decimal("0.004"):
        following = _reserve(pool, "0.006", job_daily_budget_usd=daily)
        assert following.job_day_total_after_usd == cost + Decimal("0.006")
    else:
        with pytest.raises(PoolLedgerCapExceededError):
            _reserve(pool, "0.006", job_daily_budget_usd=daily)


def test_cap_boundary_24_90_plus_0_11_is_refused(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    _bring_month_total_to(pool, "24.90")
    before = pool.ledger.path.read_bytes()
    with pytest.raises(PoolLedgerCapExceededError, match="past the monthly cap of USD 25.00"):
        _reserve(pool, "0.11")
    assert pool.ledger.path.read_bytes() == before


def test_cap_boundary_24_90_plus_0_10_is_allowed(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    _bring_month_total_to(pool, "24.90")
    reservation = _reserve(pool, "0.10")
    assert reservation.month_total_after_usd == Decimal("25.00")
    # The pool is now exactly at its cap: the smallest further reserve is refused.
    with pytest.raises(PoolLedgerCapExceededError):
        _reserve(pool, "0.0000001")


def test_cap_counts_an_unsettled_reserve_in_full(funded_google_pool: Any) -> None:
    """A crashed call that never settled keeps holding its whole worst case."""
    pool = funded_google_pool
    _bring_month_total_to(pool, "24.00")
    crashed = _reserve(pool, "0.95")
    state = pool.ledger.read()
    assert state.month_total_usd(pool.now) == Decimal("24.95")
    assert state.job_day_total_usd(JOB, pool.now) == Decimal("0.95")
    assert [entry.entry_id for entry in state.unsettled_reserves()] == [crashed.entry_id]
    with pytest.raises(PoolLedgerCapExceededError):
        _reserve(pool, "0.06")
    # Settled far below its reserve, the same call frees the headroom it never used.
    pool.ledger.settle(
        crashed, amount_usd=Decimal("0.01"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
    )
    assert pool.ledger.read().month_total_usd(pool.now) == Decimal("24.01")
    _reserve(pool, "0.06")


def test_cap_counts_spend_of_both_jobs_in_one_pool(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    _bring_month_total_to(pool, "24.00")
    _reserve(pool, "0.60", job=JOB)
    with pytest.raises(PoolLedgerCapExceededError):
        _reserve(pool, "0.41", job=OTHER_JOB)
    _reserve(pool, "0.40", job=OTHER_JOB)


def test_reserve_refuses_a_worst_case_of_zero_or_less(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    for amount in ("0", "-0.01"):
        with pytest.raises(PoolLedgerError):
            _reserve(pool, amount)
    with pytest.raises(PoolLedgerError, match="finite Decimal"):
        pool.ledger.reserve(
            job=JOB,
            provider="google",
            model=MODEL,
            worst_case_usd=0.01,
            now=pool.now,
        )
    assert pool.kinds() == ["opening"]


def test_reserve_refuses_a_naive_timestamp(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    with pytest.raises(PoolLedgerError, match="timezone-aware"):
        _reserve(pool, "0.01", now=datetime(2026, 12, 11, 20, 0))  # noqa: DTZ001
    assert pool.kinds() == ["opening"]


# --- Month and day rollover, with injected timestamps on both sides of midnight UTC -----------

LAST_SECOND_OF_DECEMBER = datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC)
FIRST_SECOND_OF_JANUARY = datetime(2027, 1, 1, 0, 0, 0, tzinfo=UTC)


def test_month_rollover_a_new_utc_month_starts_from_zero(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    _bring_month_total_to(pool, "24.90")
    # One second before midnight UTC the December cap still binds.
    with pytest.raises(PoolLedgerCapExceededError):
        _reserve(pool, "0.11", now=LAST_SECOND_OF_DECEMBER)
    december = _reserve(pool, "0.10", now=LAST_SECOND_OF_DECEMBER)
    assert december.month_utc == "2026-12"
    # At midnight UTC the month is January and nothing has been spent in it.
    january = _reserve(pool, "0.11", now=FIRST_SECOND_OF_JANUARY)
    assert january.month_utc == "2027-01"
    assert january.month_total_after_usd == Decimal("0.11")
    state = pool.ledger.read()
    assert state.month_total_usd(LAST_SECOND_OF_DECEMBER) == Decimal("25.00")
    assert state.month_total_usd(FIRST_SECOND_OF_JANUARY) == Decimal("0.11")


def test_month_rollover_uses_utc_not_the_local_zone_of_the_timestamp(
    funded_google_pool: Any,
) -> None:
    """19:30 on 31 December in New York is already January in UTC."""
    from zoneinfo import ZoneInfo

    pool = funded_google_pool
    local = datetime(2026, 12, 31, 19, 30, tzinfo=ZoneInfo("America/New_York"))
    reservation = _reserve(pool, "0.01", now=local)
    assert reservation.month_utc == "2027-01"
    assert reservation.ts_utc == "2027-01-01T00:30:00.000000Z"
    assert pool.ledger.read().month_total_usd(pool.now) == Decimal("4.84")


def test_month_rollover_a_reserve_settled_after_midnight_stays_in_its_own_month(
    funded_google_pool: Any,
) -> None:
    pool = funded_google_pool
    reservation = _reserve(pool, "0.10", now=LAST_SECOND_OF_DECEMBER)
    pool.ledger.settle(
        reservation,
        amount_usd=Decimal("0.04"),
        usage_source=USAGE_SOURCE_PROVIDER,
        now=FIRST_SECOND_OF_JANUARY,
    )
    state = pool.ledger.read()
    assert state.month_total_usd(LAST_SECOND_OF_DECEMBER) == Decimal("4.88")
    assert state.month_total_usd(FIRST_SECOND_OF_JANUARY) == Decimal("0")
    assert state.job_day_total_usd(JOB, LAST_SECOND_OF_DECEMBER) == Decimal("0.04")
    assert state.job_day_total_usd(JOB, FIRST_SECOND_OF_JANUARY) == Decimal("0")


def test_day_rollover_a_job_day_total_resets_at_midnight_utc(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    before_midnight = datetime(2026, 12, 11, 23, 59, 59, tzinfo=UTC)
    after_midnight = before_midnight + timedelta(seconds=1)
    _reserve(pool, "0.30", now=before_midnight, job_daily_budget_usd=Decimal("0.50"))
    with pytest.raises(PoolLedgerCapExceededError, match="past its daily budget of USD 0.50"):
        _reserve(pool, "0.21", now=before_midnight, job_daily_budget_usd=Decimal("0.50"))
    next_day = _reserve(pool, "0.21", now=after_midnight, job_daily_budget_usd=Decimal("0.50"))
    assert next_day.job_day_total_after_usd == Decimal("0.21")
    state = pool.ledger.read()
    assert state.job_day_total_usd(JOB, before_midnight) == Decimal("0.30")
    assert state.job_day_total_usd(JOB, after_midnight) == Decimal("0.21")
    # The month does not roll over with the day.
    assert state.month_total_usd(after_midnight) == Decimal("5.35")


def test_daily_budget_is_per_job_and_its_boundary_is_inclusive(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    _reserve(pool, "0.50", job=JOB, job_daily_budget_usd=Decimal("0.50"))
    with pytest.raises(PoolLedgerCapExceededError, match="daily budget"):
        _reserve(pool, "0.0000001", job=JOB, job_daily_budget_usd=Decimal("0.50"))
    # The other job has its own day total.
    _reserve(pool, "1.00", job=OTHER_JOB, job_daily_budget_usd=Decimal("1.00"))


# --- The lock -------------------------------------------------------------------------------------

_CHILD_TIMED_OUT = 3
_CHILD_RESERVED = 0
_CHILD_OTHER_ERROR = 4


def _reserve_in_child(ledger_path: str, pool_label: str) -> None:
    """Child process: try one reserve with a short lock wait and report how it ended."""
    ledger = PoolLedger(path=Path(ledger_path), pool=pool_label, lock_timeout_seconds=0.5)
    try:
        ledger.reserve(
            job=JOB,
            provider="google",
            model=MODEL,
            worst_case_usd=Decimal("0.01"),
            now=datetime(2026, 12, 11, 20, 0, tzinfo=UTC),
        )
    except PoolLedgerLockTimeoutError:
        raise SystemExit(_CHILD_TIMED_OUT) from None
    except Exception:
        raise SystemExit(_CHILD_OTHER_ERROR) from None
    raise SystemExit(_CHILD_RESERVED)


def _run_child_reserve(pool: Any) -> int | None:
    ctx = get_context("spawn")
    child = ctx.Process(target=_reserve_in_child, args=(str(pool.ledger.path), pool.label))
    try:
        child.start()
        child.join(timeout=120)
        return child.exitcode
    finally:
        if child.is_alive():
            child.terminate()
            child.join()


def test_lock_held_elsewhere_times_out_and_appends_nothing(funded_google_pool: Any) -> None:
    """Hold the lock here; a reserve in another process gives up and writes nothing."""
    pool = funded_google_pool
    before = pool.ledger.path.read_bytes()
    with pool.ledger.lock_path.open("a+") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        assert _run_child_reserve(pool) == _CHILD_TIMED_OUT
        assert pool.ledger.path.read_bytes() == before
        fcntl.flock(held, fcntl.LOCK_UN)
    # With the lock free the same child reserves: the timeout above was the lock and only it.
    assert _run_child_reserve(pool) == _CHILD_RESERVED
    assert pool.kinds() == ["opening", "reserve"]


def test_lock_file_is_stable_and_is_not_the_ledger(funded_google_pool: Any) -> None:
    """The lock is on a file that is never replaced, so two writers always meet on it."""
    pool = funded_google_pool
    assert pool.ledger.lock_path.name == LEDGER_LOCK_FILENAME
    assert pool.ledger.lock_path != pool.ledger.path
    inode = os.stat(pool.ledger.lock_path).st_ino
    reservation = _reserve(pool, "0.01")
    pool.ledger.settle(
        reservation, amount_usd=Decimal("0.01"), usage_source=USAGE_SOURCE_PROVIDER, now=pool.now
    )
    assert os.stat(pool.ledger.lock_path).st_ino == inode
    assert pool.ledger.lock_path.read_bytes() == b""


def test_reserve_holds_the_lock_until_the_line_is_synced(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    real_fsync = os.fsync
    observed: list[str] = []

    def verify_and_sync(fd: int) -> None:
        with pool.ledger.lock_path.open("a+") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        observed.append(pool.kinds()[-1])
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", verify_and_sync)
    _reserve(pool, "0.01")
    assert observed == ["reserve"]


def test_ledger_refuses_to_write_without_fcntl(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pool_ledger, "_fcntl", None)
    _assert_refused_and_unchanged(funded_google_pool, "fcntl is not available")


def test_a_short_write_is_an_error_and_the_ledger_then_refuses(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    real_write = os.write

    def short_write(fd: int, payload: bytes) -> int:
        return real_write(fd, payload[: len(payload) // 2])

    monkeypatch.setattr(os, "write", short_write)
    with pytest.raises(PoolLedgerError, match="ends in an incomplete line"):
        _reserve(pool, "0.01")
    monkeypatch.setattr(os, "write", real_write)
    # Half a line is in the file. Nothing is spent against it until an operator repairs it.
    _assert_refused_and_unchanged(pool, "does not end with a newline")


# --- Operator commands ----------------------------------------------------------------------------


def test_open_refuses_when_a_ledger_already_exists(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    before = pool.ledger.path.read_bytes()
    with pytest.raises(PoolLedgerError, match="refusing to open another"):
        pool.ledger.open(month_to_date_spend_usd=Decimal("0"), reason="again", now=pool.now)
    other = PoolLedger(
        path=pool.ledger.path.with_name("banked_api_pool_ledger.TEST-G02.jsonl"), pool="TEST-G02"
    )
    with pytest.raises(PoolLedgerError, match="refusing to open another"):
        other.open(month_to_date_spend_usd=Decimal("0"), reason="typo", now=pool.now)
    assert pool.ledger.path.read_bytes() == before
    assert not other.path.exists()


def test_open_and_adjust_refuse_a_missing_reason(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    for reason in ("", "   ", "two\nlines"):
        with pytest.raises(PoolLedgerError, match="reason"):
            pool.ledger.adjust(amount_usd=Decimal("1"), reason=reason, now=pool.now)
    assert pool.kinds() == ["opening"]


def test_adjust_is_signed_and_counts_in_its_own_month(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    pool.ledger.adjust(amount_usd=Decimal("3.00"), reason="other use of the key", now=pool.now)
    pool.ledger.adjust(amount_usd=Decimal("-1.00"), reason="credit", now=pool.now)
    pool.ledger.adjust(amount_usd=Decimal("9.00"), reason="January", now=FIRST_SECOND_OF_JANUARY)
    state = pool.ledger.read()
    assert state.month_total_usd(pool.now) == Decimal("6.84")
    assert state.month_total_usd(FIRST_SECOND_OF_JANUARY) == Decimal("9.00")

    today = FIRST_SECOND_OF_JANUARY.replace(month=2)
    pool.ledger.adjust(amount_usd=Decimal("15"), reason="manual", now=today)
    pool.ledger.adjust(amount_usd=Decimal("-5"), reason="credit", now=today)
    with pytest.raises(PoolLedgerCapExceededError, match="daily cap"):
        _reserve(pool, "10", now=today)
    assert pool.ledger.read().job_day_totals_usd(today) == {}
    _reserve(pool, "5", now=today)
    assert pool.ledger.read().job_day_totals_usd(today) == {JOB: Decimal("5")}
    assert Decimal(pool.ledger.summarize(now=today)["pool_day_total_usd"]) == 20
    _assert_refused_and_unchanged(pool, "daily cap", now=today)


def _cli_env(monkeypatch: pytest.MonkeyPatch, data_root: Path, label: str) -> None:
    monkeypatch.setenv("TIER0_DATA_ROOT", str(data_root))
    monkeypatch.setenv("TIER0_BANKED_API_POOL_LABEL", label)


def test_cli_open_show_and_adjust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path / "cli-root", "CLI-G01")
    now = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)
    assert (
        pool_ledger.main(
            [
                "open",
                "--pool",
                "CLI-G01",
                "--month-to-date-spend-usd",
                "4.84",
                "--reason",
                "spend recorded before the ledger",
            ],
            now=now,
        )
        == 0
    )
    opened = json.loads(capsys.readouterr().out)
    assert opened["pool"] == "CLI-G01"
    assert opened["month_total_usd"] == "4.84"
    assert opened["monthly_cap_usd"] == "25.00"
    assert opened["remaining_under_cap_usd"] == "20.16"
    assert opened["line_count"] == 1
    ledger_file = tmp_path / "cli-root" / "manifests" / "banked_api_pool_ledger.CLI-G01.jsonl"
    assert stat.S_IMODE(os.lstat(ledger_file).st_mode) == 0o600

    assert pool_ledger.main(["adjust", "--amount-usd", "1.16", "--reason", "console"], now=now) == 0
    assert json.loads(capsys.readouterr().out)["month_total_usd"] == "6.00"
    assert pool_ledger.main(["show"], now=now) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["month_total_usd"] == "6.00"
    assert shown["unsettled_reserve_count"] == 0
    assert shown["ledger_file"] == ledger_file.name


def test_cli_open_refuses_a_pool_that_is_not_the_configured_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path / "cli-root", "CLI-G01")
    code = pool_ledger.main(
        ["open", "--pool", "CLI-G10", "--month-to-date-spend-usd", "0", "--reason", "typo"],
        now=datetime(2026, 12, 11, 20, 0, tzinfo=UTC),
    )
    assert code == 2
    assert "does not equal" in capsys.readouterr().err
    assert not (tmp_path / "cli-root" / "manifests").exists()


def test_cli_show_refuses_without_a_ledger_and_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path / "cli-root", "CLI-G01")
    assert pool_ledger.main(["show"], now=datetime(2026, 12, 11, 20, 0, tzinfo=UTC)) == 2
    assert "does not exist" in capsys.readouterr().err


def test_cli_adjust_needs_a_reason(funded_google_pool: Any) -> None:
    with pytest.raises(SystemExit) as raised:
        pool_ledger.main(["adjust", "--amount-usd", "1.00"], now=funded_google_pool.now)
    assert raised.value.code == 2
    assert funded_google_pool.kinds() == ["opening"]


def test_summary_shows_what_is_unsettled_and_holds_no_secret(funded_google_pool: Any) -> None:
    pool = funded_google_pool
    _reserve(pool, "0.25")
    summary = pool.ledger.summarize(now=pool.now)
    assert summary["unsettled_reserve_count"] == 1
    assert summary["unsettled_reserve_usd"] == "0.25"
    assert summary["month_total_usd"] == "5.09"
    assert summary["job_day_totals_usd"] == {JOB: "0.25"}
    assert os.environ["GEMINI_API_KEY"] not in json.dumps(summary)
    assert os.environ["GEMINI_API_KEY"] not in pool.ledger.path.read_text()


def test_parse_pool_ledger_text_is_pure_and_checks_the_pool(funded_google_pool: Any) -> None:
    text = funded_google_pool.ledger.path.read_text()
    assert len(parse_pool_ledger_text(text, pool=funded_google_pool.label).entries) == 1
    with pytest.raises(PoolLedgerError, match="belongs to pool"):
        parse_pool_ledger_text(text, pool="ANOTHER")


# --- Configurable monthly cap ($200 frontier / $25 legacy) & 80% soft rotation alert --------------


def test_resolve_pool_monthly_cap_usd_precedence_and_fail_closed_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(POOL_MONTHLY_CAP_ENV, raising=False)
    assert resolve_pool_monthly_cap_usd() == Decimal("25.00") == BANKED_API_POOL_MONTHLY_CAP_USD
    assert resolve_pool_monthly_cap_usd(env={}) == Decimal("25.00")
    assert resolve_pool_monthly_cap_usd(env={POOL_MONTHLY_CAP_ENV: "   "}) == Decimal("25.00")
    assert (
        resolve_pool_monthly_cap_usd(env={POOL_MONTHLY_CAP_ENV: "200.00"})
        == Decimal("200.00")
        == BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD
    )
    assert resolve_pool_monthly_cap_usd(
        env={POOL_MONTHLY_CAP_ENV: "200.00"}, override=Decimal("150.00")
    ) == Decimal("150.00")
    assert resolve_pool_monthly_cap_usd(
        env={POOL_MONTHLY_CAP_ENV: "200.00"}, override="175.50"
    ) == Decimal("175.50")
    assert resolve_pool_monthly_cap_usd(override="0.01") == Decimal("0.01")

    for bad_env in ("0", "-1", "-25.00", "NaN", "Infinity", "-Infinity", "abc", "200usd"):
        with pytest.raises(PoolLedgerError):
            resolve_pool_monthly_cap_usd(env={POOL_MONTHLY_CAP_ENV: bad_env})

    for bad_override in (
        Decimal("0"),
        Decimal("-0.01"),
        Decimal("NaN"),
        Decimal("Infinity"),
        "",
        "  ",
        "0",
        "-5",
        True,
        200.0,
    ):
        with pytest.raises(PoolLedgerError):
            resolve_pool_monthly_cap_usd(override=bad_override)  # ty: ignore[invalid-argument-type]


def test_frontier_200_pool_cap_and_non_blocking_80_pct_soft_rotation_alert(
    funded_google_pool: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = funded_google_pool
    assert Decimal("0.80") == POOL_SOFT_ALERT_RATIO
    monkeypatch.setenv(POOL_MONTHLY_CAP_ENV, "200.00")

    # Spend past the legacy $25 cap succeeds under the $200 frontier pool cap.
    _bring_month_total_to(pool, "159.90")
    below = pool.ledger.summarize(now=pool.now)
    assert below["monthly_cap_usd"] == "200.00"
    assert below["remaining_under_cap_usd"] == "40.10"
    assert below["utilization_pct"] == "79.95"
    assert below["soft_alert_threshold_usd"] == "160.00"
    assert below["soft_alert_triggered"] is False

    # Pre-rounding check: 159.999 is below 160.00 even when 159.999/200*100 rounds to 80.00.
    just_under = compute_pool_rotation_telemetry(
        month_total_usd=Decimal("159.999"), monthly_cap_usd=Decimal("200.00")
    )
    assert just_under["soft_alert_triggered"] is False

    # Crossing 80% ($160.00) emits non-blocking soft alert telemetry to rotate Pool 1 -> Pool 2.
    res = _reserve(pool, "0.10")
    assert res.month_total_after_usd == Decimal("160.00")
    res_dict = res.to_dict()
    assert res_dict["monthly_cap_usd"] == "200.00"
    assert res_dict["utilization_pct"] == "80.00"
    assert res_dict["soft_alert_threshold_usd"] == "160.00"
    assert res_dict["soft_alert_triggered"] is True

    # Still non-blocking up to the $200.00 cap; strictly refused past $200.00.
    _bring_month_total_to(pool, "199.90")
    at_cap = _reserve(pool, "0.10")
    assert at_cap.month_total_after_usd == Decimal("200.00")
    assert at_cap.to_dict()["utilization_pct"] == "100.00"
    assert at_cap.to_dict()["soft_alert_triggered"] is True
    with pytest.raises(PoolLedgerCapExceededError, match="past the monthly cap of USD 200.00"):
        _reserve(pool, "0.01")


def test_pool_ledger_from_env_fails_closed_on_invalid_monthly_cap_env(
    funded_google_pool: Any,
) -> None:
    env = {
        "TIER0_DATA_ROOT": str(funded_google_pool.data_root),
        "TIER0_BANKED_API_POOL_LABEL": funded_google_pool.label,
        POOL_MONTHLY_CAP_ENV: "NaN",
    }
    with pytest.raises(PoolLedgerError):
        PoolLedger.from_env(env=env)


def test_cli_open_adjust_show_support_monthly_cap_usd_and_rotation_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _cli_env(monkeypatch, tmp_path / "cli-frontier", "CLI-G02")
    monkeypatch.delenv(POOL_MONTHLY_CAP_ENV, raising=False)
    now = datetime(2026, 12, 14, 20, 0, tzinfo=UTC)

    assert (
        pool_ledger.main(
            [
                "open",
                "--pool",
                "CLI-G02",
                "--month-to-date-spend-usd",
                "100.00",
                "--monthly-cap-usd",
                "200.00",
                "--reason",
                "open $200 frontier pool",
            ],
            now=now,
        )
        == 0
    )
    opened = json.loads(capsys.readouterr().out)
    assert opened["monthly_cap_usd"] == "200.00"
    assert opened["remaining_under_cap_usd"] == "100.00"
    assert opened["utilization_pct"] == "50.00"
    assert opened["soft_alert_threshold_usd"] == "160.00"
    assert opened["soft_alert_triggered"] is False

    assert (
        pool_ledger.main(
            [
                "adjust",
                "--amount-usd",
                "60.00",
                "--monthly-cap-usd",
                "200.00",
                "--reason",
                "reach 80% rotation threshold",
            ],
            now=now,
        )
        == 0
    )
    adjusted = json.loads(capsys.readouterr().out)
    assert adjusted["utilization_pct"] == "80.00"
    assert adjusted["soft_alert_triggered"] is True

    assert pool_ledger.main(["show", "--monthly-cap-usd", "200.00"], now=now) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["monthly_cap_usd"] == "200.00"
    assert shown["soft_alert_triggered"] is True

    # Non-positive CLI override fails closed with exit code 2.
    assert pool_ledger.main(["show", "--monthly-cap-usd", "0"], now=now) == 2
    assert "finite positive Decimal" in capsys.readouterr().err
