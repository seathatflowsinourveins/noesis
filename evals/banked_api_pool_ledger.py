"""Monthly spend ledger for one banked-API pool (off the execution hot path).

The two scheduled paid jobs (the EDGAR catalyst run and the Promptfoo regression) spend from one
provider key whose billing page nobody on the host can read. This ledger is their pool guard:

- Every paid call is reserved here at its projected worst case before it is made, and the
  reserve must fit both the monthly cap and the shared UTC-day cap across jobs.
- After the call the reserve is settled, at the amount the provider's usage gives or, when the
  usage is unknown, at the reserved worst case. A reserve that is never settled counts in full.
- The file is append-only JSONL with mode 0600, at
  `$TIER0_DATA_ROOT/manifests/banked_api_pool_ledger.<label>.jsonl`. One file serves all months.
- Every read validates the whole file and every problem is a refusal: a missing file, a missing
  opening line, a line that does not parse, a wrong pool, an orphan or duplicate settle, a
  negative reserve or settle, a month that does not match its timestamp, no `fcntl`, a lock
  timeout or a write error. Nothing here falls back to "no spend recorded".
- Writers serialise on `banked_api_pool_ledger.lock` in the same folder, a file that is never
  replaced, so an atomic replace of the ledger cannot split two writers.

The cap bounds only the calls that go through this module. Any other use of the same key is
unknown to it and has to be entered as an adjustment.

Operator commands: `python -m evals.banked_api_pool_ledger open|adjust|show`.
This module does not import `tier0_sota`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import stat
import sys
import time
import uuid
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal

from evals.decimal_meter import (
    DEFAULT_POOL_LABEL,
    POOL_LABEL_ENV,
    DailyBudgetExceededError,
    resolve_pool_label,
)

try:  # POSIX advisory lock. Without it two writers cannot be serialised, so every use refuses.
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - exercised through monkeypatching on POSIX hosts
    _fcntl = None  # type: ignore[assignment]

POOL_LEDGER_SCHEMA: str = "tier0.banked-api-pool-ledger.v1"
BANKED_API_POOL_MONTHLY_CAP_USD: Decimal = Decimal("25.00")
BANKED_API_POOL_DAILY_CAP_USD: Decimal = Decimal("20.00")
POOL_DAILY_CAP_ENV: str = "TIER0_BANKED_API_POOL_DAILY_CAP_USD"
BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD: Decimal = Decimal("200.00")
POOL_MONTHLY_CAP_ENV: str = "TIER0_BANKED_API_POOL_MONTHLY_CAP_USD"
POOL_SOFT_ALERT_RATIO: Decimal = Decimal("0.80")
DATA_ROOT_ENV: str = "TIER0_DATA_ROOT"
LEDGER_FILENAME_PREFIX: str = "banked_api_pool_ledger."
LEDGER_FILENAME_SUFFIX: str = ".jsonl"
LEDGER_LOCK_FILENAME: str = "banked_api_pool_ledger.lock"
DEFAULT_LOCK_TIMEOUT_SECONDS: float = 10.0
_LOCK_POLL_SECONDS: float = 0.05

UsageSource = Literal["provider_usage", "reserved_worst_case"]
USAGE_SOURCE_PROVIDER: Literal["provider_usage"] = "provider_usage"
USAGE_SOURCE_WORST_CASE: Literal["reserved_worst_case"] = "reserved_worst_case"
ALLOWED_USAGE_SOURCES: frozenset[str] = frozenset({USAGE_SOURCE_PROVIDER, USAGE_SOURCE_WORST_CASE})

_KIND_OPENING = "opening"
_KIND_RESERVE = "reserve"
_KIND_SETTLE = "settle"
_KIND_ADJUSTMENT = "adjustment"
_COMMON_KEYS = frozenset(
    {"schema", "entry_id", "kind", "pool", "ts_utc", "month_utc", "amount_usd"}
)
_KEYS_BY_KIND: Mapping[str, frozenset[str]] = {
    _KIND_OPENING: _COMMON_KEYS | {"reason"},
    _KIND_ADJUSTMENT: _COMMON_KEYS | {"reason"},
    _KIND_RESERVE: _COMMON_KEYS | {"job", "provider", "model"},
    _KIND_SETTLE: _COMMON_KEYS | {"job", "provider", "model", "reserve_id", "usage_source"},
}


class PoolLedgerError(RuntimeError):
    """The ledger cannot vouch for the pool, so the paid call is refused."""


class PoolLedgerCapExceededError(PoolLedgerError, DailyBudgetExceededError):
    """The reserve would exceed the pool's monthly or daily cap or a job's daily budget."""


class PoolLedgerLockTimeoutError(PoolLedgerError):
    """The ledger lock was not obtained within the bounded wait."""


def _require_aware_utc(now: datetime) -> datetime:
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise PoolLedgerError("now must be a timezone-aware datetime")
    return now.astimezone(UTC)


def _format_ts(moment: datetime) -> str:
    return moment.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _month_of(moment: datetime) -> str:
    return moment.strftime("%Y-%m")


def _parse_amount(raw: Any, *, what: str) -> Decimal:
    if not isinstance(raw, str):
        raise PoolLedgerError(f"{what} must be a decimal string")
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise PoolLedgerError(f"{what} is not a decimal number: {raw!r}") from exc
    if not value.is_finite():
        raise PoolLedgerError(f"{what} is not finite: {raw!r}")
    return value


def _require_amount(value: Any, *, what: str, allow_negative: bool = False) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise PoolLedgerError(f"{what} must be a finite Decimal, got {value!r}")
    if not allow_negative and value < Decimal("0"):
        raise PoolLedgerError(f"{what} must not be negative, got {value}")
    return value


def _require_text(value: Any, *, what: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\n" in value or "\r" in value:
        raise PoolLedgerError(f"{what} must be a non-empty single-line string")
    return value.strip()


def resolve_pool_monthly_cap_usd(
    env: Mapping[str, str] | None = None,
    override: Decimal | str | None = None,
) -> Decimal:
    """Resolve the UTC monthly pool cap in USD (strict finite positive Decimal).

    Precedence: explicit `override` -> `TIER0_BANKED_API_POOL_MONTHLY_CAP_USD` -> legacy
    `BANKED_API_POOL_MONTHLY_CAP_USD` (`25.00`). Fails closed on non-positive, NaN, Infinity,
    bool/float, or unparseable values.
    """
    if override is not None:
        if isinstance(override, bool):
            raise PoolLedgerError("monthly_cap_usd must be a finite positive Decimal, got bool")
        if isinstance(override, Decimal):
            value = override
        elif isinstance(override, str):
            cleaned = override.strip()
            if not cleaned:
                raise PoolLedgerError("monthly_cap_usd override must not be empty")
            value = _parse_amount(cleaned, what="monthly_cap_usd")
        else:
            raise PoolLedgerError(
                f"monthly_cap_usd must be a finite positive Decimal, got {override!r}"
            )
    else:
        source = os.environ if env is None else env
        raw = source.get(POOL_MONTHLY_CAP_ENV)
        if raw is None or not raw.strip():
            return BANKED_API_POOL_MONTHLY_CAP_USD
        value = _parse_amount(raw.strip(), what=POOL_MONTHLY_CAP_ENV)
    if not value.is_finite() or value <= Decimal("0"):
        raise PoolLedgerError(f"monthly_cap_usd must be a finite positive Decimal, got {value!r}")
    return value


def resolve_pool_daily_cap_usd(
    env: Mapping[str, str] | None = None,
    override: Decimal | None = None,
    *,
    monthly_cap_usd: Decimal | None = None,
) -> Decimal:
    """Clamp the shared UTC-day cap at min($20.00, monthly_cap, any stricter override)."""
    source = os.environ if env is None else env
    monthly = resolve_pool_monthly_cap_usd(env=env, override=monthly_cap_usd)
    caps: list[Decimal] = [BANKED_API_POOL_DAILY_CAP_USD, monthly]
    if POOL_DAILY_CAP_ENV in source:
        env_cap = _parse_amount(source[POOL_DAILY_CAP_ENV], what=POOL_DAILY_CAP_ENV)
        if env_cap <= 0:
            raise PoolLedgerError(f"{POOL_DAILY_CAP_ENV} must be a finite positive Decimal")
        caps.append(env_cap)
    if override is not None:
        override_cap = _require_amount(override, what="pool_daily_cap_usd")
        if override_cap <= 0:
            raise PoolLedgerError("pool_daily_cap_usd must be a finite positive Decimal")
        caps.append(override_cap)
    return min(caps)


def compute_pool_rotation_telemetry(
    *,
    month_total_usd: Decimal,
    monthly_cap_usd: Decimal,
    soft_alert_ratio: Decimal = POOL_SOFT_ALERT_RATIO,
) -> dict[str, Any]:
    """Compute non-blocking pool utilization & 80% soft rotation alert telemetry."""
    total = _require_amount(month_total_usd, what="month_total_usd", allow_negative=True)
    cap = resolve_pool_monthly_cap_usd(override=monthly_cap_usd)
    ratio = _require_amount(soft_alert_ratio, what="soft_alert_ratio")
    if ratio <= Decimal("0") or ratio > Decimal("1"):
        raise PoolLedgerError(f"soft_alert_ratio must be in (0, 1], got {ratio}")
    raw_threshold = cap * ratio
    scaled = raw_threshold * Decimal("100")
    display_threshold = (
        raw_threshold.quantize(Decimal("0.01"))
        if scaled == scaled.to_integral_value()
        else raw_threshold.normalize()
    )
    utilization_pct = ((total / cap) * Decimal("100")).quantize(Decimal("0.01"))
    return {
        "utilization_pct": str(utilization_pct),
        "soft_alert_threshold_usd": str(display_threshold),
        "soft_alert_triggered": total >= raw_threshold,
    }


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One validated ledger line."""

    kind: str
    entry_id: str
    pool: str
    ts_utc: datetime
    month_utc: str
    amount_usd: Decimal
    job: str | None = None
    provider: str | None = None
    model: str | None = None
    reserve_id: str | None = None
    usage_source: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class Reservation:
    """A reserve line that was appended and synced; the paid call may now be made."""

    entry_id: str
    pool: str
    job: str
    provider: str
    model: str
    amount_usd: Decimal
    ts_utc: str
    month_utc: str
    month_total_after_usd: Decimal
    job_day_total_after_usd: Decimal
    monthly_cap_usd: Decimal = BANKED_API_POOL_MONTHLY_CAP_USD

    def to_dict(self) -> dict[str, Any]:
        rotation = compute_pool_rotation_telemetry(
            month_total_usd=self.month_total_after_usd,
            monthly_cap_usd=self.monthly_cap_usd,
        )
        return {
            "reserve_id": self.entry_id,
            "pool": self.pool,
            "job": self.job,
            "provider": self.provider,
            "model": self.model,
            "reserved_worst_case_usd": str(self.amount_usd),
            "reserved_at_utc": self.ts_utc,
            "month_utc": self.month_utc,
            "monthly_cap_usd": str(self.monthly_cap_usd),
            "month_total_after_reserve_usd": str(self.month_total_after_usd),
            "job_day_total_after_reserve_usd": str(self.job_day_total_after_usd),
            **rotation,
        }


@dataclass(frozen=True, slots=True)
class Settlement:
    """A settle line that was appended and synced."""

    entry_id: str
    reserve_id: str
    amount_usd: Decimal
    reserved_usd: Decimal
    usage_source: str
    ts_utc: str
    above_reserve: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "settle_id": self.entry_id,
            "reserve_id": self.reserve_id,
            "settled_usd": str(self.amount_usd),
            "reserved_worst_case_usd": str(self.reserved_usd),
            "usage_source": self.usage_source,
            "settled_at_utc": self.ts_utc,
            "settle_above_reserve": self.above_reserve,
        }


@dataclass(frozen=True, slots=True)
class LedgerState:
    """The whole ledger, validated line by line."""

    pool: str
    entries: tuple[LedgerEntry, ...]
    settles_by_reserve: Mapping[str, LedgerEntry]

    def _reserve_amount(self, reserve: LedgerEntry) -> Decimal:
        """A reserve counts at its settled amount, or in full while it is unsettled."""
        settle = self.settles_by_reserve.get(reserve.entry_id)
        return settle.amount_usd if settle is not None else reserve.amount_usd

    def month_total_usd(self, now: datetime) -> Decimal:
        """Spend of the UTC calendar month `now` falls in."""
        month = _month_of(_require_aware_utc(now))
        total = Decimal("0")
        for entry in self.entries:
            if entry.month_utc != month:
                continue
            if entry.kind in (_KIND_OPENING, _KIND_ADJUSTMENT):
                total += entry.amount_usd
            elif entry.kind == _KIND_RESERVE:
                total += self._reserve_amount(entry)
        return total

    def job_day_totals_usd(self, now: datetime) -> dict[str, Decimal]:
        """Attribute charges to the reserve's UTC day, counting outstanding holds in full."""
        day = _require_aware_utc(now).date()
        totals: dict[str, Decimal] = {}
        for entry in self.entries:
            if entry.kind == _KIND_RESERVE:
                job = str(entry.job)
                totals.setdefault(job, Decimal("0"))
                if entry.ts_utc.date() == day:
                    totals[job] += self._reserve_amount(entry)
        return totals

    def pool_day_total_usd(self, now: datetime) -> Decimal:
        """Credits affect the monthly balance but cannot replenish the daily breaker."""
        day = _require_aware_utc(now).date()
        return sum(
            (
                entry.amount_usd
                for entry in self.entries
                if entry.kind == _KIND_ADJUSTMENT
                and entry.ts_utc.date() == day
                and entry.amount_usd > 0
            ),
            sum(self.job_day_totals_usd(now).values(), Decimal("0")),
        )

    def job_day_total_usd(self, job: str, now: datetime) -> Decimal:
        return self.job_day_totals_usd(now).get(job, Decimal("0"))

    def unsettled_reserves(self) -> tuple[LedgerEntry, ...]:
        return tuple(
            entry
            for entry in self.entries
            if entry.kind == _KIND_RESERVE and entry.entry_id not in self.settles_by_reserve
        )


def _parse_line(raw: str, *, line_no: int, pool: str) -> LedgerEntry:
    where = f"ledger line {line_no}"
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PoolLedgerError(f"{where} is not valid JSON") from exc
    if not isinstance(doc, dict):
        raise PoolLedgerError(f"{where} is not a JSON object")
    kind = doc.get("kind")
    if kind not in _KEYS_BY_KIND:
        raise PoolLedgerError(f"{where} has an unknown kind {kind!r}")
    if set(doc) != _KEYS_BY_KIND[kind]:
        raise PoolLedgerError(f"{where} ({kind}) does not have exactly the fields of its kind")
    if doc["schema"] != POOL_LEDGER_SCHEMA:
        raise PoolLedgerError(f"{where} has schema {doc['schema']!r}, not {POOL_LEDGER_SCHEMA}")
    if doc["pool"] != pool:
        raise PoolLedgerError(f"{where} belongs to pool {doc['pool']!r}, not {pool!r}")
    entry_id = _require_text(doc["entry_id"], what=f"{where} entry_id")
    raw_ts = doc["ts_utc"]
    if not isinstance(raw_ts, str) or not raw_ts.endswith("Z"):
        raise PoolLedgerError(f"{where} ts_utc must be a UTC timestamp ending in Z")
    try:
        ts = datetime.fromisoformat(f"{raw_ts[:-1]}+00:00")
    except ValueError as exc:
        raise PoolLedgerError(f"{where} ts_utc is not an ISO-8601 timestamp") from exc
    if doc["month_utc"] != _month_of(ts):
        raise PoolLedgerError(
            f"{where} month_utc {doc['month_utc']!r} does not match its timestamp {raw_ts}"
        )
    amount = _parse_amount(doc["amount_usd"], what=f"{where} amount_usd")
    if kind != _KIND_ADJUSTMENT and amount < Decimal("0"):
        raise PoolLedgerError(f"{where} ({kind}) has a negative amount {amount}")
    fields: dict[str, Any] = {}
    if kind in (_KIND_OPENING, _KIND_ADJUSTMENT):
        fields["reason"] = _require_text(doc["reason"], what=f"{where} reason")
    else:
        for name in ("job", "provider", "model"):
            fields[name] = _require_text(doc[name], what=f"{where} {name}")
    if kind == _KIND_SETTLE:
        fields["reserve_id"] = _require_text(doc["reserve_id"], what=f"{where} reserve_id")
        if doc["usage_source"] not in ALLOWED_USAGE_SOURCES:
            raise PoolLedgerError(f"{where} has an unknown usage_source {doc['usage_source']!r}")
        fields["usage_source"] = doc["usage_source"]
    return LedgerEntry(
        kind=kind,
        entry_id=entry_id,
        pool=pool,
        ts_utc=ts,
        month_utc=doc["month_utc"],
        amount_usd=amount,
        **fields,
    )


def _check_worst_case_amount(
    reserve: LedgerEntry, amount: Decimal, usage_source: str | None
) -> None:
    if usage_source == USAGE_SOURCE_WORST_CASE and amount != reserve.amount_usd:
        raise PoolLedgerError(
            f"reserved_worst_case amount must equal the amount of reserve {reserve.entry_id}"
        )


def parse_pool_ledger_text(text: str, *, pool: str) -> LedgerState:
    """Validate ledger text for `pool`; any line that cannot be vouched for is a refusal."""
    if not text:
        raise PoolLedgerError("ledger is empty: it has no opening line")
    if not text.endswith("\n"):
        raise PoolLedgerError("ledger does not end with a newline: its last line is incomplete")
    entries: list[LedgerEntry] = []
    seen_ids: set[str] = set()
    reserves: dict[str, LedgerEntry] = {}
    settles: dict[str, LedgerEntry] = {}
    for line_no, raw in enumerate(text[:-1].split("\n"), start=1):
        entry = _parse_line(raw, line_no=line_no, pool=pool)
        where = f"ledger line {line_no}"
        if entry.entry_id in seen_ids:
            raise PoolLedgerError(f"{where} repeats entry_id {entry.entry_id!r}")
        seen_ids.add(entry.entry_id)
        if (entry.kind == _KIND_OPENING) != (line_no == 1):
            raise PoolLedgerError(
                "ledger must start with exactly one opening line"
                if line_no == 1
                else f"{where} is a second opening line"
            )
        if entry.kind == _KIND_RESERVE:
            reserves[entry.entry_id] = entry
        elif entry.kind == _KIND_SETTLE:
            reserve = reserves.get(str(entry.reserve_id))
            if reserve is None:
                raise PoolLedgerError(f"{where} settles a reserve that is not in the ledger")
            if reserve.entry_id in settles:
                raise PoolLedgerError(f"{where} settles reserve {reserve.entry_id} a second time")
            if (entry.job, entry.provider, entry.model) != (
                reserve.job,
                reserve.provider,
                reserve.model,
            ):
                raise PoolLedgerError(f"{where} does not name the job and model of its reserve")
            _check_worst_case_amount(reserve, entry.amount_usd, entry.usage_source)
            settles[reserve.entry_id] = entry
        entries.append(entry)
    return LedgerState(pool=pool, entries=tuple(entries), settles_by_reserve=settles)


def resolve_pool_ledger_dir(*, env: Mapping[str, str] | None = None) -> Path:
    """`$TIER0_DATA_ROOT/manifests`; refused when the data root is not set."""
    source = os.environ if env is None else env
    root = source.get(DATA_ROOT_ENV, "").strip()
    if not root:
        raise PoolLedgerError(f"{DATA_ROOT_ENV} is not set, so the pool ledger cannot be located")
    return Path(root) / "manifests"


def resolve_pool_ledger_label(*, env: Mapping[str, str] | None = None) -> str:
    """The pool label from `TIER0_BANKED_API_POOL_LABEL`; refused when unset or `unlabeled`."""
    source = os.environ if env is None else env
    try:
        label = resolve_pool_label(env=source)
    except ValueError as exc:
        raise PoolLedgerError(str(exc)) from exc
    if label == DEFAULT_POOL_LABEL:
        raise PoolLedgerError(
            f"{POOL_LABEL_ENV} is not set (or is {DEFAULT_POOL_LABEL!r}), so the pool ledger "
            "cannot be located"
        )
    return label


def pool_ledger_filename(label: str) -> str:
    return f"{LEDGER_FILENAME_PREFIX}{label}{LEDGER_FILENAME_SUFFIX}"


def _ledger_files_in(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(folder.glob(f"{LEDGER_FILENAME_PREFIX}*{LEDGER_FILENAME_SUFFIX}"))


@dataclass(frozen=True, slots=True)
class PoolLedger:
    """The ledger file of one pool and the operations the paid jobs and the operator run on it."""

    path: Path
    pool: str
    lock_timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SECONDS
    monthly_cap_usd: Decimal | None = None
    pool_daily_cap_usd: Decimal | None = None

    def __post_init__(self) -> None:
        if self.monthly_cap_usd is not None:
            resolve_pool_monthly_cap_usd(override=self.monthly_cap_usd)
        if self.pool_daily_cap_usd is not None:
            clamped = resolve_pool_daily_cap_usd(
                env={},
                override=self.pool_daily_cap_usd,
                monthly_cap_usd=(
                    self.monthly_cap_usd
                    if self.monthly_cap_usd is not None
                    else BANKED_API_POOL_DAILY_CAP_USD
                ),
            )
            object.__setattr__(self, "pool_daily_cap_usd", clamped)

    @classmethod
    def from_env(
        cls,
        *,
        env: Mapping[str, str] | None = None,
        lock_timeout_seconds: float = DEFAULT_LOCK_TIMEOUT_SECONDS,
        monthly_cap_usd: Decimal | str | None = None,
        pool_daily_cap_usd: Decimal | None = None,
    ) -> PoolLedger:
        label = resolve_pool_ledger_label(env=env)
        folder = resolve_pool_ledger_dir(env=env)
        resolved_cap = resolve_pool_monthly_cap_usd(env=env, override=monthly_cap_usd)
        daily_cap = resolve_pool_daily_cap_usd(
            env=env, override=pool_daily_cap_usd, monthly_cap_usd=resolved_cap
        )
        pinned_cap = resolved_cap if (monthly_cap_usd is not None or env is not None) else None
        return cls(
            path=folder / pool_ledger_filename(label),
            pool=label,
            lock_timeout_seconds=lock_timeout_seconds,
            monthly_cap_usd=pinned_cap,
            pool_daily_cap_usd=daily_cap,
        )

    def check_daily_cap(
        self,
        totals: Mapping[str, Decimal],
        amount: Decimal,
        *,
        pool_daily_cap_usd: Decimal | None = None,
        monthly_cap_usd: Decimal | None = None,
    ) -> None:
        """Preflight a suite or call. The locked reserve repeats this with fresh totals."""
        checked_amount = _require_amount(amount, what="amount")
        month = self.monthly_cap_usd if monthly_cap_usd is None else monthly_cap_usd
        cap = resolve_pool_daily_cap_usd(override=self.pool_daily_cap_usd, monthly_cap_usd=month)
        if pool_daily_cap_usd is not None:
            cap = min(
                cap, resolve_pool_daily_cap_usd(override=pool_daily_cap_usd, monthly_cap_usd=month)
            )
        projected = sum(totals.values(), Decimal("0")) + checked_amount
        if projected > cap:
            raise PoolLedgerCapExceededError(
                f"pool {self.pool}: jobs would reach USD {projected} today, "
                f"past the daily cap of USD {cap}; the call is refused"
            )

    @property
    def lock_path(self) -> Path:
        return self.path.with_name(LEDGER_LOCK_FILENAME)

    # --- reading -------------------------------------------------------------------------

    def _assert_only_ledger_in_folder(self) -> None:
        """One folder holds one ledger, so a mistyped label cannot open a second cap."""
        others = [found for found in _ledger_files_in(self.path.parent) if found != self.path]
        if others:
            raise PoolLedgerError(
                f"{len(others)} other pool ledger file(s) exist beside {self.path.name}: one "
                "folder holds exactly one pool ledger (check the pool label)"
            )

    def _read_validated(self) -> LedgerState:
        self._assert_only_ledger_in_folder()
        try:
            info = os.lstat(self.path)
        except FileNotFoundError as exc:
            raise PoolLedgerError(
                f"pool ledger {self.path.name} does not exist: an operator opens it with "
                "`python -m evals.banked_api_pool_ledger open`"
            ) from exc
        except OSError as exc:
            raise PoolLedgerError(f"pool ledger cannot be inspected: {exc}") from exc
        if not stat.S_ISREG(info.st_mode):
            raise PoolLedgerError(f"pool ledger {self.path.name} is not a regular file")
        if stat.S_IMODE(info.st_mode) & 0o077:
            raise PoolLedgerError(
                f"pool ledger {self.path.name} is readable or writable beyond its owner "
                f"(mode {stat.S_IMODE(info.st_mode):o}); it must be 0600"
            )
        try:
            text = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise PoolLedgerError(f"pool ledger cannot be read: {exc}") from exc
        return parse_pool_ledger_text(text, pool=self.pool)

    def read(self) -> LedgerState:
        """Validate the whole ledger without changing it."""
        return self._read_validated()

    # --- locking and appending -----------------------------------------------------------

    @contextlib.contextmanager
    def _locked(self) -> Generator[None]:
        if _fcntl is None:
            raise PoolLedgerError(
                "fcntl is not available on this platform, so ledger writers cannot be serialised"
            )
        deadline = time.monotonic() + max(0.0, float(self.lock_timeout_seconds))
        try:
            fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise PoolLedgerError(f"pool ledger lock file cannot be opened: {exc}") from exc
        try:
            while True:
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                    break
                except BlockingIOError as exc:
                    if time.monotonic() >= deadline:
                        raise PoolLedgerLockTimeoutError(
                            f"pool ledger lock not obtained within {self.lock_timeout_seconds} s"
                        ) from exc
                    time.sleep(_LOCK_POLL_SECONDS)
                except OSError as exc:
                    raise PoolLedgerError(f"pool ledger lock failed: {exc}") from exc
            try:
                yield
            finally:
                with contextlib.suppress(OSError):
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _line(self, kind: str, *, amount: Decimal, now: datetime, **fields: str) -> dict[str, str]:
        return {
            "schema": POOL_LEDGER_SCHEMA,
            "entry_id": uuid.uuid4().hex,
            "kind": kind,
            "pool": self.pool,
            "ts_utc": _format_ts(now),
            "month_utc": _month_of(now),
            "amount_usd": str(amount),
            **fields,
        }

    @staticmethod
    def _encode(line: Mapping[str, str]) -> bytes:
        return (json.dumps(dict(line), sort_keys=True, separators=(",", ":")) + "\n").encode()

    def _append(self, line: Mapping[str, str]) -> None:
        """Append one line and sync it. Called only under the lock, after a full validation."""
        payload = self._encode(line)
        try:
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND)
        except OSError as exc:
            raise PoolLedgerError(f"pool ledger cannot be opened for append: {exc}") from exc
        try:
            written = os.write(fd, payload)
            if written != len(payload):
                raise PoolLedgerError(
                    f"pool ledger append wrote {written} of {len(payload)} bytes; the ledger now "
                    "ends in an incomplete line and refuses until an operator repairs it"
                )
            os.fsync(fd)
        except OSError as exc:
            raise PoolLedgerError(f"pool ledger write failed: {exc}") from exc
        finally:
            os.close(fd)

    # --- the gate ------------------------------------------------------------------------

    def reserve(
        self,
        *,
        job: str,
        provider: str,
        model: str,
        worst_case_usd: Decimal,
        now: datetime,
        monthly_cap_usd: Decimal | None = None,
        job_daily_budget_usd: Decimal | None = None,
        pool_daily_cap_usd: Decimal | None = None,
    ) -> Reservation:
        """Gate before one paid call: reserve its worst case, or refuse.

        Under the exclusive lock the whole file is validated, the reserve is refused when the
        month total plus this worst case would pass `monthly_cap_usd` (resolved via
        `resolve_pool_monthly_cap_usd()` when omitted) or the job's day total plus it would pass
        `job_daily_budget_usd`. All jobs combined must fit the pool's UTC daily cap. A call
        may tighten that cap. The reserve is appended and synced before the lock is released.
        """
        moment = _require_aware_utc(now)
        job_name = _require_text(job, what="job")
        provider_name = _require_text(provider, what="provider")
        model_name = _require_text(model, what="model")
        amount = _require_amount(worst_case_usd, what="worst_case_usd")
        if amount <= Decimal("0"):
            raise PoolLedgerError("worst_case_usd must be above zero for a paid call")
        cap = resolve_pool_monthly_cap_usd(
            override=monthly_cap_usd if monthly_cap_usd is not None else self.monthly_cap_usd
        )
        day_budget = (
            _require_amount(job_daily_budget_usd, what="job_daily_budget_usd")
            if job_daily_budget_usd is not None
            else None
        )
        with self._locked():
            state = self._read_validated()
            month_after = state.month_total_usd(moment) + amount
            if month_after > cap:
                raise PoolLedgerCapExceededError(
                    f"pool {self.pool}: month {_month_of(moment)} would reach USD {month_after}, "
                    f"past the monthly cap of USD {cap}; the call is refused"
                )
            totals = state.job_day_totals_usd(moment)
            day_after = totals.get(job_name, Decimal("0")) + amount
            if day_budget is not None and day_after > day_budget:
                raise PoolLedgerCapExceededError(
                    f"pool {self.pool}: job {job_name} would reach USD {day_after} today, past "
                    f"its daily budget of USD {day_budget}; the call is refused"
                )
            self.check_daily_cap(
                {"__pool_day__": state.pool_day_total_usd(moment)},
                amount,
                pool_daily_cap_usd=pool_daily_cap_usd,
                monthly_cap_usd=cap,
            )
            line = self._line(
                _KIND_RESERVE,
                amount=amount,
                now=moment,
                job=job_name,
                provider=provider_name,
                model=model_name,
            )
            self._append(line)
        return Reservation(
            entry_id=line["entry_id"],
            pool=self.pool,
            job=job_name,
            provider=provider_name,
            model=model_name,
            amount_usd=amount,
            ts_utc=line["ts_utc"],
            month_utc=line["month_utc"],
            month_total_after_usd=month_after,
            job_day_total_after_usd=day_after,
            monthly_cap_usd=cap,
        )

    def settle(
        self,
        reservation: Reservation,
        *,
        amount_usd: Decimal,
        usage_source: UsageSource,
        now: datetime,
    ) -> Settlement:
        """Record a measured cost in full, or retain the exact reserve for unmeasured usage.

        The caller flags `above_reserve` in its receipt and stops the job. A reserve that is
        not in the ledger, or is already settled, is a refusal.
        """
        moment = _require_aware_utc(now)
        amount = _require_amount(amount_usd, what="amount_usd")
        if usage_source not in ALLOWED_USAGE_SOURCES:
            raise PoolLedgerError(f"unknown usage_source {usage_source!r}")
        if reservation.pool != self.pool:
            raise PoolLedgerError(
                f"reservation belongs to pool {reservation.pool!r}, not {self.pool!r}"
            )
        with self._locked():
            state = self._read_validated()
            reserve = next(
                (
                    entry
                    for entry in state.entries
                    if entry.kind == _KIND_RESERVE and entry.entry_id == reservation.entry_id
                ),
                None,
            )
            if reserve is None:
                raise PoolLedgerError(
                    f"reserve {reservation.entry_id} is not in the ledger: refusing an orphan "
                    "settle"
                )
            if reserve.entry_id in state.settles_by_reserve:
                raise PoolLedgerError(
                    f"reserve {reservation.entry_id} is already settled: refusing a duplicate "
                    "settle"
                )
            _check_worst_case_amount(reserve, amount, usage_source)
            line = self._line(
                _KIND_SETTLE,
                amount=amount,
                now=moment,
                job=str(reserve.job),
                provider=str(reserve.provider),
                model=str(reserve.model),
                reserve_id=reserve.entry_id,
                usage_source=usage_source,
            )
            self._append(line)
        return Settlement(
            entry_id=line["entry_id"],
            reserve_id=reserve.entry_id,
            amount_usd=amount,
            reserved_usd=reserve.amount_usd,
            usage_source=usage_source,
            ts_utc=line["ts_utc"],
            above_reserve=amount > reserve.amount_usd,
        )

    # --- operator commands ---------------------------------------------------------------

    def open(self, *, month_to_date_spend_usd: Decimal, reason: str, now: datetime) -> None:
        """Create the ledger exclusively with one opening line; refused when any ledger exists."""
        moment = _require_aware_utc(now)
        amount = _require_amount(month_to_date_spend_usd, what="month_to_date_spend_usd")
        why = _require_text(reason, what="reason")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise PoolLedgerError(f"pool ledger folder cannot be created: {exc}") from exc
        with self._locked():
            existing = _ledger_files_in(self.path.parent)
            if existing:
                raise PoolLedgerError(
                    f"a pool ledger already exists in {self.path.parent.name}/ "
                    f"({', '.join(found.name for found in existing)}): refusing to open another"
                )
            payload = self._encode(self._line(_KIND_OPENING, amount=amount, now=moment, reason=why))
            try:
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except OSError as exc:
                raise PoolLedgerError(f"pool ledger cannot be created: {exc}") from exc
            try:
                os.fchmod(fd, 0o600)
                if os.write(fd, payload) != len(payload):
                    raise PoolLedgerError("pool ledger opening line was not written in full")
                os.fsync(fd)
            except OSError as exc:
                raise PoolLedgerError(f"pool ledger opening write failed: {exc}") from exc
            finally:
                os.close(fd)

    def adjust(self, *, amount_usd: Decimal, reason: str, now: datetime) -> None:
        """Append a signed correction to the month `now` falls in. A reason is required."""
        moment = _require_aware_utc(now)
        amount = _require_amount(amount_usd, what="amount_usd", allow_negative=True)
        why = _require_text(reason, what="reason")
        with self._locked():
            self._read_validated()
            self._append(self._line(_KIND_ADJUSTMENT, amount=amount, now=moment, reason=why))

    def summarize(self, *, now: datetime, monthly_cap_usd: Decimal | None = None) -> dict[str, Any]:
        """Month total, headroom, 80% soft rotation alert, and unsettled reserves. Zero secrets."""
        moment = _require_aware_utc(now)
        cap = resolve_pool_monthly_cap_usd(
            override=monthly_cap_usd if monthly_cap_usd is not None else self.monthly_cap_usd
        )
        state = self._read_validated()
        month_total = state.month_total_usd(moment)
        unsettled = state.unsettled_reserves()
        totals = state.job_day_totals_usd(moment)
        rotation = compute_pool_rotation_telemetry(month_total_usd=month_total, monthly_cap_usd=cap)
        return {
            "schema": POOL_LEDGER_SCHEMA,
            "pool": self.pool,
            "ledger_file": self.path.name,
            "as_of_utc": _format_ts(moment),
            "month_utc": _month_of(moment),
            "month_total_usd": str(month_total),
            "monthly_cap_usd": str(cap),
            "remaining_under_cap_usd": str(cap - month_total),
            **rotation,
            "job_day_totals_usd": {job: str(totals[job]) for job in sorted(totals)},
            "pool_day_total_usd": str(state.pool_day_total_usd(moment)),
            "pool_daily_cap_usd": str(
                resolve_pool_daily_cap_usd(override=self.pool_daily_cap_usd, monthly_cap_usd=cap)
            ),
            "line_count": len(state.entries),
            "unsettled_reserve_count": len(unsettled),
            "unsettled_reserve_usd": str(sum((e.amount_usd for e in unsettled), Decimal("0"))),
        }


def _cli_decimal(raw: str) -> Decimal:
    try:
        value = Decimal(raw)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError(f"not a decimal number: {raw!r}") from exc
    if not value.is_finite():
        raise argparse.ArgumentTypeError(f"not a finite number: {raw!r}")
    return value


def main(argv: list[str] | None = None, *, now: datetime | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evals.banked_api_pool_ledger",
        description=(
            "Operate the monthly banked-API pool ledger. The pool comes from "
            f"{POOL_LABEL_ENV} and the folder from {DATA_ROOT_ENV}."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    open_cmd = commands.add_parser("open", help="create the ledger with one opening line")
    open_cmd.add_argument(
        "--pool", required=True, help=f"pool label; must equal {POOL_LABEL_ENV} (guards typos)"
    )
    open_cmd.add_argument(
        "--month-to-date-spend-usd",
        type=_cli_decimal,
        required=True,
        help="spend already recorded for this key in the current UTC month",
    )
    open_cmd.add_argument("--reason", required=True)
    open_cmd.add_argument(
        "--monthly-cap-usd",
        type=_cli_decimal,
        default=None,
        help=(
            f"override UTC monthly cap in USD (default: {POOL_MONTHLY_CAP_ENV} or "
            f"{BANKED_API_POOL_MONTHLY_CAP_USD})"
        ),
    )
    adjust_cmd = commands.add_parser("adjust", help="append a signed correction")
    adjust_cmd.add_argument("--amount-usd", type=_cli_decimal, required=True)
    adjust_cmd.add_argument("--reason", required=True)
    adjust_cmd.add_argument(
        "--monthly-cap-usd",
        type=_cli_decimal,
        default=None,
        help=(
            f"override UTC monthly cap in USD (default: {POOL_MONTHLY_CAP_ENV} or "
            f"{BANKED_API_POOL_MONTHLY_CAP_USD})"
        ),
    )
    show_cmd = commands.add_parser("show", help="print the month total and headroom as JSON")
    show_cmd.add_argument(
        "--monthly-cap-usd",
        type=_cli_decimal,
        default=None,
        help=(
            f"override UTC monthly cap in USD (default: {POOL_MONTHLY_CAP_ENV} or "
            f"{BANKED_API_POOL_MONTHLY_CAP_USD})"
        ),
    )
    args = parser.parse_args(argv)
    moment = datetime.now(UTC) if now is None else now
    try:
        monthly_cap = resolve_pool_monthly_cap_usd(override=args.monthly_cap_usd)
        ledger = PoolLedger.from_env(monthly_cap_usd=monthly_cap)
        if args.command == "open":
            if args.pool != ledger.pool:
                raise PoolLedgerError(
                    f"--pool {args.pool!r} does not equal {POOL_LABEL_ENV}={ledger.pool!r}"
                )
            ledger.open(
                month_to_date_spend_usd=args.month_to_date_spend_usd,
                reason=args.reason,
                now=moment,
            )
        elif args.command == "adjust":
            ledger.adjust(amount_usd=args.amount_usd, reason=args.reason, now=moment)
        print(
            json.dumps(
                ledger.summarize(now=moment, monthly_cap_usd=monthly_cap),
                indent=2,
                sort_keys=True,
            )
        )
    except PoolLedgerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


__all__ = [
    "ALLOWED_USAGE_SOURCES",
    "BANKED_API_POOL_FRONTIER_MONTHLY_CAP_USD",
    "BANKED_API_POOL_MONTHLY_CAP_USD",
    "DEFAULT_LOCK_TIMEOUT_SECONDS",
    "LEDGER_LOCK_FILENAME",
    "LedgerEntry",
    "LedgerState",
    "POOL_LEDGER_SCHEMA",
    "POOL_MONTHLY_CAP_ENV",
    "POOL_SOFT_ALERT_RATIO",
    "PoolLedger",
    "PoolLedgerCapExceededError",
    "PoolLedgerError",
    "PoolLedgerLockTimeoutError",
    "Reservation",
    "Settlement",
    "USAGE_SOURCE_PROVIDER",
    "USAGE_SOURCE_WORST_CASE",
    "UsageSource",
    "compute_pool_rotation_telemetry",
    "main",
    "parse_pool_ledger_text",
    "pool_ledger_filename",
    "resolve_pool_ledger_dir",
    "resolve_pool_ledger_label",
    "resolve_pool_monthly_cap_usd",
]


if __name__ == "__main__":
    raise SystemExit(main())
