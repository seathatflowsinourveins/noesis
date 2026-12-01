"""Closed-loop operational bleed-quarantine, step-down, and TCA feedback policy.

Strictly observational post-wall execution policy (`observational_postwall_only=True`,
`prewall_training_isolated=True`, `paper_only=True`, `live_execution_enabled=False`) that
converts realized Paper Farm + Live 1-share FIFO round-trip attribution and TCA parity
stratum telemetry into deterministic per-symbol/per-lane sizing/quarantine rules and
session-calibrated `BE+fee` / breakeven-activation thresholds.
"""

from __future__ import annotations

import contextlib
import errno
import itertools
import json
import math
import os
import shutil
import tempfile
import threading
import time
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Final, Literal

import duckdb
from pydantic import BaseModel, ConfigDict, Field

TCA_PARITY_MANIFEST_FILENAME: Final[str] = "tca_parity_reconciliation_manifest.json"
SessionBucket = Literal["PRE", "RTH", "AFTER", "OVN"]

COMPOUNDING_FEEDBACK_MANIFEST_FILENAME: Final[str] = "compounding_feedback_policy_manifest.json"
COMPOUNDING_FEEDBACK_SCHEMA: Final[Literal["tier0.compounding-feedback-policy.v1"]] = (
    "tier0.compounding-feedback-policy.v1"
)

FeedbackStatus = Literal["QUARANTINED", "STEPPED_DOWN", "PROMOTED_WINNER", "NEUTRAL"]


def _normalize_session_bucket(raw: Any) -> SessionBucket:
    tok = str(raw or "RTH").strip().upper()
    if tok in {"PRE", "PRE_MARKET", "PREMARKET"} or "PRE" in tok:
        return "PRE"
    if tok in {"AFTER", "AFTER_HOURS", "AFTERHOURS", "POST", "POST_MARKET"} or "AFTER" in tok:
        return "AFTER"
    if tok in {"OVN", "OVERNIGHT", "BOATS", "NIGHT"} or "OVN" in tok or "OVERNIGHT" in tok:
        return "OVN"
    return "RTH"


_DEFAULT_BE_PLUS_FEE_BY_SESSION: Final[dict[SessionBucket, float]] = {
    "PRE": 14.0,
    "RTH": 12.0,
    "AFTER": 15.0,
    "OVN": 18.0,
}
_MIN_BE_BPS: Final[Decimal] = Decimal("10")
_MAX_BE_BPS: Final[Decimal] = Decimal("35")
_MIN_BE_R: Final[Decimal] = Decimal("0.35")
_MAX_BE_R: Final[Decimal] = Decimal("1.50")
DEFAULT_QUARANTINE_DECAY_DAYS: Final[int] = 7
MIN_MARKOUT_ENTRY_FILLS: Final[int] = 10
LIVE_ONLY_QUARANTINE_PNL_USD: Final[float] = -100.0
ADVERSE_MARKOUT_60S_THRESHOLD_BPS: Final[float] = -12.0

_VALID_FEEDBACK_STATUSES: Final[frozenset[str]] = frozenset(
    {"QUARANTINED", "STEPPED_DOWN", "PROMOTED_WINNER", "NEUTRAL"}
)
_VALID_QUARANTINE_SCOPES: Final[frozenset[str]] = frozenset({"NONE", "GLOBAL", "DIRECTIONAL"})

# Process-local stat-signature-keyed cache so hot execution paths avoid repeated JSON parsing
# while revalidating file permissions and metadata changes.
_POLICY_MTIME_CACHE: dict[Path, tuple[tuple[int, int, int, int, int], dict[str, Any]]] = {}


class SymbolFeedbackRuleV1(BaseModel):
    """Per-symbol operational feedback rule with optional per-lane overrides."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    symbol: str = Field(min_length=1)
    status: FeedbackStatus
    notional_multiplier: float = Field(ge=0.0, le=1.0)
    auto_leverage_allowed: bool
    agg_roundtrips: int = Field(default=0, ge=0)
    agg_win_count: int = Field(default=0, ge=0)
    agg_loss_count: int = Field(default=0, ge=0)
    agg_win_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    agg_profit_factor: float | None = Field(default=None, ge=0.0)
    agg_realized_pnl_usd: float = 0.0
    live_roundtrips: int = Field(default=0, ge=0)
    live_win_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    live_profit_factor: float | None = Field(default=None, ge=0.0)
    live_realized_pnl_usd: float = 0.0
    tca_fills_count: int = Field(default=0, ge=0)
    markout_60s_entry_fills_count: int = Field(default=0, ge=0)
    mean_execution_bps: float | None = None
    mean_markout_60s_bps: float | None = None
    lane_overrides: dict[str, FeedbackStatus] = Field(default_factory=dict)
    lane_stats: dict[str, dict[str, Any]] = Field(default_factory=dict)
    side_overrides: dict[str, FeedbackStatus] = Field(default_factory=dict)
    side_stats: dict[str, dict[str, Any]] = Field(default_factory=dict)
    quarantine_scope: Literal["NONE", "GLOBAL", "DIRECTIONAL"] = "NONE"
    probation_active: bool = False
    last_bleed_ts_utc: str | None = None
    reasons: list[str] = Field(default_factory=list)
    disarm_reason: str | None = None


class CounterfactualImpactV1(BaseModel):
    """Exact before-vs-after counterfactual attribution for a lane cohort."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    baseline_pnl_usd: float
    filtered_pnl_usd: float
    avoided_bleed_usd: float
    baseline_pf: float | None = Field(default=None, ge=0.0)
    filtered_pf: float | None = Field(default=None, ge=0.0)
    baseline_expectancy_usd: float
    filtered_expectancy_usd: float
    baseline_roundtrips: int = Field(default=0, ge=0)
    filtered_roundtrips: int = Field(default=0, ge=0)
    blocked_lane_pairs_count: int = Field(default=0, ge=0)
    stepped_down_lane_pairs_count: int = Field(default=0, ge=0)


class CompoundingFeedbackPolicyV1(BaseModel):
    """Auditable closed-loop operational compounding feedback policy manifest."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: Literal["tier0.compounding-feedback-policy.v1"] = COMPOUNDING_FEEDBACK_SCHEMA
    generated_at_utc: str
    observational_postwall_only: bool = True
    prewall_training_isolated: bool = True
    paper_only: bool = True
    live_execution_enabled: bool = False
    risk_kernel_sha256: str = Field(min_length=64, max_length=64)
    be_plus_fee_bps_by_session: dict[SessionBucket, float]
    be_activation_r_multiple: float = Field(gt=0.0)
    symbol_rules: dict[str, SymbolFeedbackRuleV1] = Field(default_factory=dict)
    quarantined_symbols: list[str] = Field(default_factory=list)
    stepped_down_symbols: list[str] = Field(default_factory=list)
    promoted_symbols: list[str] = Field(default_factory=list)
    quarantined_lane_pairs: list[str] = Field(default_factory=list)
    paper_counterfactual: CounterfactualImpactV1
    live_counterfactual: CounterfactualImpactV1
    manifest_path: str | None = None


# Manifest I/O for the whole ``tier0_sota.live`` package lives here because this module is the
# package's import leaf: every writer and reader of a Disk-Z manifest can reach it.
#
# Measured on the 9p ``/mnt/z`` mount: ``os.replace`` never shows a reader part of a file, but
# it is not atomic for existence. For a few milliseconds per replace the target is absent
# (``ENOENT``), unreadable (``ENODATA``) or reads as empty text. A temp name shared by two
# writers (one per process id, or a fixed ``.tmp`` suffix) lets them truncate each other's
# temp file and lose the replace. Hence: a temp name no other write shares, and a bounded
# retry on read.
_ATOMIC_REPLACE_ATTEMPTS: Final[int] = 5
_ATOMIC_REPLACE_RETRY_SECS: Final[float] = 0.01
_ATOMIC_REPLACE_RETRY_ERRNOS: Final[frozenset[int]] = frozenset(
    {errno.EACCES, errno.EPERM, errno.EBUSY, errno.EAGAIN}
)
_JSON_READ_ATTEMPTS: Final[int] = 5
_JSON_READ_RETRY_SECS: Final[float] = 0.015
_ATOMIC_TMP_SEQ = itertools.count()


def atomic_write_text(path: Path, text: str, *, fsync: bool = False) -> None:
    """Write ``text`` so that a reader gets the previous file or the new one, never a part.

    The temp file is created exclusively in the target directory under a name unique to this
    write (process, thread and a per-process sequence), written, closed and moved over the
    target with ``os.replace``. A replace the mount refuses for a moment (the target is held
    open on the Windows side) is retried; any other failure removes the temp file and raises.
    ``fsync`` is for artifacts that must survive a host crash. The seconds-cadence status
    heartbeats leave it off: the next heartbeat replaces them anyway.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{next(_ATOMIC_TMP_SEQ)}.tmp"
    )
    try:
        with tmp.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        for attempt in range(_ATOMIC_REPLACE_ATTEMPTS):
            try:
                os.replace(tmp, path)
                return
            except OSError as exc:
                if (
                    exc.errno not in _ATOMIC_REPLACE_RETRY_ERRNOS
                    or attempt == _ATOMIC_REPLACE_ATTEMPTS - 1
                ):
                    raise
                time.sleep(_ATOMIC_REPLACE_RETRY_SECS * (2**attempt))
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def atomic_write_json(
    path: Path,
    payload: Mapping[str, Any],
    *,
    sort_keys: bool = False,
    allow_nan: bool = True,
    fsync: bool = False,
) -> None:
    """Serialize ``payload`` (indent 2, trailing newline) and write it with ``atomic_write_text``.

    Serialization happens before the temp file exists, so a payload that cannot be encoded
    leaves the target and its directory untouched.
    """
    encoded = json.dumps(payload, indent=2, sort_keys=sort_keys, allow_nan=allow_nan) + "\n"
    atomic_write_text(path, encoded, fsync=fsync)


def read_json_retry(
    path: Path,
    *,
    attempts: int = _JSON_READ_ATTEMPTS,
    retry_secs: float = _JSON_READ_RETRY_SECS,
) -> Any:
    """Parse ``path`` as JSON, riding out the moment a writer is replacing it.

    A missing, unreadable, empty or cut-off file is read again up to ``attempts`` times in
    all. What the last attempt raised propagates unchanged, so a file that really is missing
    still raises ``FileNotFoundError`` and one that really is corrupt ``json.JSONDecodeError``:
    callers keep their own fail-closed handling of both.
    """
    tries = max(1, int(attempts))
    for attempt in range(tries):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            if attempt == tries - 1 or (
                isinstance(exc, FileNotFoundError) and not path.parent.is_dir()
            ):
                raise
            time.sleep(retry_secs)
    raise AssertionError("unreachable")  # pragma: no cover


def read_json_dict_retry(path: Path) -> dict[str, Any] | None:
    """``read_json_retry`` for an optional manifest: ``None`` when missing, corrupt or no dict."""
    try:
        raw = read_json_retry(path)
    except (OSError, ValueError):
        return None
    return raw if isinstance(raw, dict) else None


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    atomic_write_json(path, payload, sort_keys=True)


def _read_json_optional(path: Path) -> dict[str, Any]:
    return read_json_dict_retry(path) or {}


def _safe_opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return out if math.isfinite(out) else None


def _read_duckdb_tca_fills_safe(db_path: Path) -> list[dict[str, Any]]:
    """Read `paper_tca_fills` safely (read-only), copying to temp if writer holds a lock."""
    if not db_path.is_file():
        return []

    def _query(target: Path) -> list[dict[str, Any]]:
        from tier0_sota.live.paper_farm import open_bounded_duckdb

        con = open_bounded_duckdb(target, read_only=True, max_threads=4)
        try:
            tables = {
                str(r[0]).lower()
                for r in con.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
                ).fetchall()
            }
            if "paper_tca_fills" not in tables:
                return []
            cur = con.execute("SELECT * FROM paper_tca_fills")
            cols = [str(d[0]).lower() for d in (cur.description or ())]
            out: list[dict[str, Any]] = []
            for row in cur.fetchall():
                rec = dict(zip(cols, row, strict=True))
                rec.setdefault("account", db_path.stem)
                out.append(rec)
            return out
        finally:
            con.close()

    try:
        return _query(db_path)
    except (OSError, duckdb.Error):
        tmp: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".duckdb", delete=False) as tf:
                tmp = Path(tf.name)
            shutil.copy2(db_path, tmp)
            return _query(tmp)
        except (OSError, duckdb.Error):
            return []
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)


def _extract_be_thresholds(
    tca_parity_doc: Mapping[str, Any],
) -> tuple[dict[SessionBucket, float], float]:
    be_map: dict[SessionBucket, float] = dict(_DEFAULT_BE_PLUS_FEE_BY_SESSION)
    recs = tca_parity_doc.get("recommendations")
    if isinstance(recs, Mapping):
        raw_be = recs.get("recommended_be_plus_fee_bps_by_session")
        if isinstance(raw_be, Mapping):
            for k, v in raw_be.items():
                sess = _normalize_session_bucket(k)
                num = _safe_opt_float(v)
                if num is not None:
                    be_map[sess] = round(min(35.0, max(10.0, num)), 2)

    adverse_exec = _safe_opt_float(tca_parity_doc.get("adverse_execution_cost_bps"))
    within_2x = tca_parity_doc.get("parity_within_2x_envelope")
    be_r = (
        0.50 if (within_2x is False or (adverse_exec is not None and adverse_exec > 8.0)) else 0.65
    )
    return be_map, be_r


def _normalize_trade_side(raw: Any) -> Literal["LONG", "SHORT"] | None:
    tok = str(raw or "").strip().upper()
    if tok in {"BUY", "LONG"}:
        return "LONG"
    if tok in {"SELL", "SHORT", "SELL_SHORT"}:
        return "SHORT"
    return None


def _parse_utc_ts(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        return raw.astimezone(UTC) if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
    tok = str(raw or "").strip()
    if not tok:
        return None
    try:
        dt = datetime.fromisoformat(tok.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _to_dec_safe(val: Any) -> Decimal:
    if val is None or isinstance(val, bool):
        return Decimal("0")
    try:
        d = Decimal(str(val))
    except (InvalidOperation, ValueError):
        return Decimal("0")
    return d if d.is_finite() else Decimal("0")


def _stat_signature(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino, st.st_mode)


def _filter_fills_as_of(
    fills: Sequence[Mapping[str, Any]],
    as_of_ts: datetime | None,
) -> list[dict[str, Any]]:
    """Drop any fill timestamped strictly after ``as_of_ts`` to prevent future leakage."""
    out: list[dict[str, Any]] = []
    for row in fills:
        if as_of_ts is not None:
            ts_dt = _parse_utc_ts(row.get("ts_utc"))
            if ts_dt is not None and ts_dt > as_of_ts:
                continue
        out.append(dict(row))
    return out


def _analyze_symbol_fills(
    sym_fills: Sequence[Mapping[str, Any]],
    *,
    as_of_ts: datetime | None = None,
) -> tuple[
    list[float],
    dict[str, dict[str, Any]],
    dict[tuple[str, str], dict[str, Any]],
    datetime | None,
    dict[str, datetime],
]:
    """Extract entry-only 60s markouts, canonical FIFO side stats, and qualifying bleed timestamps.

    Uses the canonical FIFO side-spelling tables from ``tier0_sota.live.performance`` so closing
    aliases (including ``SELL_TO_CLOSE`` and ``COVER``) stay 100% consistent with FIFO PnL.
    Qualifying bleed timestamps are updated strictly on negative realized roundtrips or adverse
    entry markouts (never on flat ``$0`` or winning trades).
    """
    from tier0_sota.live.performance import _FIFO_BUY_SIDES, _FIFO_SELL_SIDES

    filtered = _filter_fills_as_of(sym_fills, as_of_ts)
    ordered = sorted(
        enumerate(filtered),
        key=lambda pair: (str(pair[1].get("ts_utc") or ""), pair[0]),
    )
    open_lots: dict[str, deque[list[Any]]] = {}
    entry_mk60_vals: list[float] = []
    side_accum: dict[str, dict[str, Any]] = {}
    acct_side_accum: dict[tuple[str, str], dict[str, Any]] = {}
    last_qualifying_loss_ts: datetime | None = None
    lane_last_bleed_ts: dict[str, datetime] = {}

    for _idx, fill in ordered:
        ts_dt = _parse_utc_ts(fill.get("ts_utc"))
        side_tok = str(fill.get("side") or "").strip().upper()
        if side_tok not in _FIFO_BUY_SIDES and side_tok not in _FIFO_SELL_SIDES:
            continue
        qty = _to_dec_safe(fill.get("filled_qty"))
        price = _to_dec_safe(fill.get("fill_price"))
        if qty <= Decimal("0") or price <= Decimal("0"):
            continue

        acct = str(fill.get("account") or "").strip().upper()
        signed_side = 1 if side_tok in _FIFO_BUY_SIDES else -1
        total_fee = _to_dec_safe(fill.get("commission_usd")) + _to_dec_safe(
            fill.get("borrow_fee_usd")
        )
        fee_per_unit = total_fee / qty
        dq = open_lots.setdefault(acct, deque())

        rem_qty = qty
        closed_by_open_side: dict[str, Decimal] = {}
        while rem_qty > Decimal("0") and dq and dq[0][0] != signed_side:
            lot = dq[0]
            lot_side = int(lot[0])
            lot_qty: Decimal = lot[1]
            lot_price: Decimal = lot[2]
            lot_fee_per_unit: Decimal = lot[3]
            slice_qty = rem_qty if rem_qty <= lot_qty else lot_qty
            gross_slice = (
                (price - lot_price) * slice_qty
                if lot_side == 1
                else (lot_price - price) * slice_qty
            )
            fee_slice = (lot_fee_per_unit + fee_per_unit) * slice_qty
            open_side_lbl = "LONG" if lot_side == 1 else "SHORT"
            closed_by_open_side[open_side_lbl] = (
                closed_by_open_side.get(open_side_lbl, Decimal("0")) + gross_slice - fee_slice
            )
            rem_qty -= slice_qty
            if lot_qty - slice_qty <= Decimal("0"):
                dq.popleft()
            else:
                lot[1] = lot_qty - slice_qty

        def _new_bucket() -> dict[str, Any]:
            return {
                "roundtrips": 0,
                "win_count": 0,
                "loss_count": 0,
                "_pnl": Decimal("0"),
                "_gw": Decimal("0"),
                "_gl": Decimal("0"),
            }

        for open_side_lbl, side_pnl in closed_by_open_side.items():
            for rec in (
                side_accum.setdefault(open_side_lbl, _new_bucket()),
                acct_side_accum.setdefault((acct, open_side_lbl), _new_bucket()),
            ):
                rec["roundtrips"] += 1
                rec["_pnl"] += side_pnl
                if side_pnl > Decimal("0"):
                    rec["win_count"] += 1
                    rec["_gw"] += side_pnl
                elif side_pnl < Decimal("0"):
                    rec["loss_count"] += 1
                    rec["_gl"] += abs(side_pnl)
            if side_pnl < Decimal("0") and ts_dt is not None:
                if last_qualifying_loss_ts is None or ts_dt > last_qualifying_loss_ts:
                    last_qualifying_loss_ts = ts_dt
                prev_lane_ts = lane_last_bleed_ts.get(acct)
                if prev_lane_ts is None or ts_dt > prev_lane_ts:
                    lane_last_bleed_ts[acct] = ts_dt

        # Only fills that open or add to inventory count as entry fills for entry-markout gating.
        if rem_qty > Decimal("0"):
            dq.append([signed_side, rem_qty, price, fee_per_unit])
            mk60 = _safe_opt_float(fill.get("markout_60s_bps"))
            if mk60 is not None:
                entry_mk60_vals.append(mk60)
                if (
                    mk60 <= ADVERSE_MARKOUT_60S_THRESHOLD_BPS
                    and ts_dt is not None
                    and (last_qualifying_loss_ts is None or ts_dt > last_qualifying_loss_ts)
                ):
                    last_qualifying_loss_ts = ts_dt

    def _finalize_bucket(rec: Mapping[str, Any]) -> dict[str, Any]:
        rt = int(rec["roundtrips"])
        wins = int(rec["win_count"])
        losses = int(rec["loss_count"])
        gw = float(rec["_gw"])
        gl = float(rec["_gl"])
        pnl = float(rec["_pnl"])
        pf: float | None = (
            round(gw / gl, 4)
            if gl > 0.0
            else (0.0 if wins == 0 and losses > 0 and pnl < 0.0 else None)
        )
        return {
            "roundtrips": rt,
            "win_count": wins,
            "loss_count": losses,
            "win_rate": round(wins / rt, 6) if rt > 0 else 0.0,
            "profit_factor": pf,
            "realized_pnl_usd": round(pnl, 2),
            "gross_win_usd": gw,
            "gross_loss_usd": gl,
        }

    side_stats: dict[str, dict[str, Any]] = {}
    for side_lbl, rec in sorted(side_accum.items()):
        fin = _finalize_bucket(rec)
        side_stats[side_lbl] = {
            "roundtrips": fin["roundtrips"],
            "win_count": fin["win_count"],
            "loss_count": fin["loss_count"],
            "win_rate": fin["win_rate"],
            "profit_factor": fin["profit_factor"],
            "realized_pnl_usd": fin["realized_pnl_usd"],
        }

    acct_side_records: dict[tuple[str, str], dict[str, Any]] = {
        key: _finalize_bucket(rec) for key, rec in sorted(acct_side_accum.items())
    }
    return (
        entry_mk60_vals,
        side_stats,
        acct_side_records,
        last_qualifying_loss_ts,
        lane_last_bleed_ts,
    )


def _is_bleeding_lane(rt: int, pnl: float, pf: float | None, wr: float) -> bool:
    if rt >= 5 and pnl < 0.0 and ((pf is not None and pf < 0.65) or wr < 0.30):
        return True
    return rt >= 3 and wr == 0.0 and pnl <= -500.0


def _is_healthy_winning_lane(rt: int, pnl: float, pf: float | None) -> bool:
    return rt >= 5 and pnl > 0.0 and (pf is None or pf >= 1.25)


def _fifo_to_lane_record(fifo: Mapping[str, Any]) -> dict[str, Any]:
    rt = int(fifo.get("roundtrips") or 0)
    wins = int(fifo.get("win_count") or 0)
    losses = int(fifo.get("loss_count") or 0)
    pnl = float(fifo.get("realized_pnl_usd") or 0.0)
    pf = _safe_opt_float(fifo.get("profit_factor"))
    wr = float(fifo.get("win_rate") or 0.0)
    avg_win = float(fifo.get("avg_win_usd") or 0.0)
    avg_loss = float(fifo.get("avg_loss_usd") or 0.0)
    gross_win = avg_win * wins if wins > 0 else max(0.0, pnl)
    gross_loss = abs(avg_loss) * losses if losses > 0 else max(0.0, -pnl)
    return {
        "roundtrips": rt,
        "win_count": wins,
        "loss_count": losses,
        "win_rate": wr,
        "profit_factor": pf,
        "realized_pnl_usd": round(pnl, 2),
        "gross_win_usd": gross_win,
        "gross_loss_usd": gross_loss,
    }


def _json_sym_to_lane_record(rec: Mapping[str, Any]) -> dict[str, Any]:
    rt = int(rec.get("roundtrips") or 0)
    wins = int(rec.get("win_count") or 0)
    losses = int(rec.get("loss_count") or 0)
    pnl = float(rec.get("realized_pnl_usd") or 0.0)
    raw_wr = rec.get("win_rate")
    wr = float(raw_wr if raw_wr is not None else (wins / rt if rt > 0 else 0.0))
    pf = _safe_opt_float(rec.get("profit_factor"))
    if pf is None and wins == 0 and losses > 0 and pnl < 0.0:
        pf = 0.0
    avg_win = _safe_opt_float(rec.get("avg_win_usd"))
    avg_loss = _safe_opt_float(rec.get("avg_loss_usd"))
    gross_win = avg_win * wins if avg_win is not None and wins > 0 else max(0.0, pnl)
    gross_loss = abs(avg_loss) * losses if avg_loss is not None and losses > 0 else max(0.0, -pnl)
    return {
        "roundtrips": rt,
        "win_count": wins,
        "loss_count": losses,
        "win_rate": wr,
        "profit_factor": pf,
        "realized_pnl_usd": round(pnl, 2),
        "gross_win_usd": gross_win,
        "gross_loss_usd": gross_loss,
    }


def _collect_attribution_inputs(
    manifests_dir: Path,
    *,
    live_manifest_dir: Path | None = None,
    as_of_ts: datetime | None = None,
) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    """Collect read-only per-(lane, sym) stats, live stats, and as-of filtered raw fills."""
    from tier0_sota.live.performance import (
        _resolve_live_lane_duckdb_path,
        compute_fifo_roundtrip_attribution,
    )

    perf_doc = _read_json_optional(manifests_dir / "paper_farm_live_performance_manifest.json")

    paper_fills: list[dict[str, Any]] = []
    if manifests_dir.is_dir():
        for db_path in sorted(manifests_dir.glob("paper_lane_*.duckdb")):
            if db_path.name.lower() == "paper_lane_live1.duckdb":
                continue
            paper_fills.extend(_filter_fills_as_of(_read_duckdb_tca_fills_safe(db_path), as_of_ts))

    live_db = (
        Path(live_manifest_dir) / "paper_lane_live1.duckdb"
        if live_manifest_dir is not None
        else _resolve_live_lane_duckdb_path(manifests_dir)
    )
    live_fills = _filter_fills_as_of(_read_duckdb_tca_fills_safe(live_db), as_of_ts)

    fills_by_acct_sym: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    paper_fills_by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in paper_fills:
        acct = str(row.get("account") or "").strip().upper()
        sym = str(row.get("symbol") or "").strip().upper()
        if acct and sym:
            fills_by_acct_sym[(acct, sym)].append(row)
            paper_fills_by_sym[sym].append(row)

    live_fills_by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in live_fills:
        sym = str(row.get("symbol") or "").strip().upper()
        if sym:
            live_fills_by_sym[sym].append(row)

    lane_sym_records: dict[tuple[str, str], dict[str, Any]] = {}
    for (acct, sym), fl in fills_by_acct_sym.items():
        fifo = compute_fifo_roundtrip_attribution(fl)
        if int(fifo.get("roundtrips") or 0) > 0:
            lane_sym_records[(acct, sym)] = _fifo_to_lane_record(fifo)

    per_lane = perf_doc.get("per_lane")
    if isinstance(per_lane, Mapping):
        for acct_k, lane_doc in per_lane.items():
            if not isinstance(lane_doc, Mapping):
                continue
            acct = str(acct_k).strip().upper()
            per_sym = lane_doc.get("per_symbol_roundtrip_pnl")
            if not isinstance(per_sym, Mapping):
                continue
            for sym_k, rec in per_sym.items():
                if not isinstance(rec, Mapping):
                    continue
                sym = str(sym_k).strip().upper()
                if sym and (acct, sym) not in lane_sym_records:
                    lane_sym_records[(acct, sym)] = _json_sym_to_lane_record(rec)

    live_sym_records: dict[str, dict[str, Any]] = {}
    for sym, fl in live_fills_by_sym.items():
        fifo = compute_fifo_roundtrip_attribution(fl)
        if int(fifo.get("roundtrips") or 0) > 0:
            live_sym_records[sym] = _fifo_to_lane_record(fifo)

    live_perf = perf_doc.get("live_1share_performance")
    if isinstance(live_perf, Mapping):
        live_per_sym = live_perf.get("per_symbol_roundtrip_pnl")
        if isinstance(live_per_sym, Mapping):
            for sym_k, rec in live_per_sym.items():
                if not isinstance(rec, Mapping):
                    continue
                sym = str(sym_k).strip().upper()
                if sym and sym not in live_sym_records:
                    live_sym_records[sym] = _json_sym_to_lane_record(rec)

    all_fills_by_sym: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sym, fl in paper_fills_by_sym.items():
        all_fills_by_sym[sym].extend(fl)
    for sym, fl in live_fills_by_sym.items():
        all_fills_by_sym[sym].extend(fl)

    return (
        lane_sym_records,
        live_sym_records,
        paper_fills_by_sym,
        live_fills_by_sym,
        all_fills_by_sym,
    )


def _build_side_scoped_counterfactual_records(
    lane_sym_records: Mapping[tuple[str, str], dict[str, Any]],
    live_sym_records: Mapping[str, dict[str, Any]],
    paper_fills_by_sym: Mapping[str, list[dict[str, Any]]],
    live_fills_by_sym: Mapping[str, list[dict[str, Any]]],
    *,
    as_of_ts: datetime | None = None,
) -> tuple[
    list[tuple[str, str, str | None, dict[str, Any]]],
    list[tuple[str, str, str | None, dict[str, Any]]],
]:
    """Expand FIFO cohorts into side-attributed records before applying side-scoped policy."""
    paper_acct_side_by_sym: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for sym, fl in paper_fills_by_sym.items():
        _, _, acct_side_recs, _, _ = _analyze_symbol_fills(fl, as_of_ts=as_of_ts)
        if acct_side_recs:
            paper_acct_side_by_sym[sym] = acct_side_recs

    paper_recs: list[tuple[str, str, str | None, dict[str, Any]]] = []
    for (acct, sym), rec in sorted(lane_sym_records.items()):
        side_map = paper_acct_side_by_sym.get(sym, {})
        matched_sides = sorted(
            (side_lbl, side_rec)
            for (r_acct, side_lbl), side_rec in side_map.items()
            if r_acct == acct and int(side_rec.get("roundtrips") or 0) > 0
        )
        if matched_sides:
            for side_lbl, side_rec in matched_sides:
                paper_recs.append((acct, sym, side_lbl, side_rec))
        else:
            paper_recs.append((acct, sym, None, rec))

    live_recs: list[tuple[str, str, str | None, dict[str, Any]]] = []
    for sym, rec in sorted(live_sym_records.items()):
        live_fl = live_fills_by_sym.get(sym)
        matched_live: list[tuple[str, dict[str, Any]]] = []
        if live_fl:
            _, _, acct_side_recs, _, _ = _analyze_symbol_fills(live_fl, as_of_ts=as_of_ts)
            by_side: dict[str, dict[str, Any]] = {}
            for (_r_acct, side_lbl), side_rec in sorted(acct_side_recs.items()):
                if int(side_rec.get("roundtrips") or 0) <= 0:
                    continue
                bucket = by_side.setdefault(
                    side_lbl,
                    {
                        "roundtrips": 0,
                        "win_count": 0,
                        "loss_count": 0,
                        "realized_pnl_usd": 0.0,
                        "gross_win_usd": 0.0,
                        "gross_loss_usd": 0.0,
                    },
                )
                bucket["roundtrips"] += int(side_rec["roundtrips"])
                bucket["win_count"] += int(side_rec["win_count"])
                bucket["loss_count"] += int(side_rec["loss_count"])
                bucket["realized_pnl_usd"] = round(
                    float(bucket["realized_pnl_usd"]) + float(side_rec["realized_pnl_usd"]), 2
                )
                bucket["gross_win_usd"] += float(side_rec["gross_win_usd"])
                bucket["gross_loss_usd"] += float(side_rec["gross_loss_usd"])
            matched_live = sorted(by_side.items())
        if matched_live:
            for side_lbl, side_rec in matched_live:
                live_recs.append(("ALPACA_LIVE1", sym, side_lbl, side_rec))
        else:
            live_recs.append(("ALPACA_LIVE1", sym, None, rec))

    return paper_recs, live_recs


def _compute_counterfactual_from_records(
    records: Sequence[tuple[str, str, str | None, dict[str, Any]]],
    policy: Mapping[str, Any],
) -> CounterfactualImpactV1:
    b_pnl = 0.0
    f_pnl = 0.0
    b_gw = 0.0
    b_gl = 0.0
    f_gw = 0.0
    f_gl = 0.0
    b_rt = 0
    f_rt = 0
    blocked_n = 0
    stepped_n = 0

    for acct, sym, side, rec in records:
        rt = int(rec["roundtrips"])
        pnl = float(rec["realized_pnl_usd"])
        gw = float(rec["gross_win_usd"])
        gl = float(rec["gross_loss_usd"])
        b_pnl += pnl
        b_rt += rt
        b_gw += gw
        b_gl += gl

        gate = evaluate_symbol_feedback_gate(
            None, sym, lane_account=acct, side=side, policy_override=policy
        )
        if not gate["allowed"]:
            blocked_n += 1
            continue
        mult = float(gate["notional_multiplier"])
        if gate["status"] == "STEPPED_DOWN" or mult < 1.0:
            stepped_n += 1
        f_pnl += pnl * mult
        f_rt += rt
        f_gw += gw * mult
        f_gl += gl * mult

    b_pf = round(b_gw / b_gl, 4) if b_gl > 0.0 else None
    f_pf = round(f_gw / f_gl, 4) if f_gl > 0.0 else None
    b_exp = round(b_pnl / b_rt, 4) if b_rt > 0 else 0.0
    f_exp = round(f_pnl / f_rt, 4) if f_rt > 0 else 0.0
    return CounterfactualImpactV1(
        baseline_pnl_usd=round(b_pnl, 2),
        filtered_pnl_usd=round(f_pnl, 2),
        avoided_bleed_usd=round(f_pnl - b_pnl, 2),
        baseline_pf=b_pf,
        filtered_pf=f_pf,
        baseline_expectancy_usd=b_exp,
        filtered_expectancy_usd=f_exp,
        baseline_roundtrips=b_rt,
        filtered_roundtrips=f_rt,
        blocked_lane_pairs_count=blocked_n,
        stepped_down_lane_pairs_count=stepped_n,
    )


def build_compounding_feedback_policy(
    manifests_dir: Path,
    *,
    write_manifest: bool = True,
    now_utc: datetime | None = None,
    quarantine_decay_days: int = DEFAULT_QUARANTINE_DECAY_DAYS,
) -> dict[str, Any]:
    """Build and optionally persist `compounding_feedback_policy_manifest.json`."""
    from tier0_sota.live.performance import compute_fifo_roundtrip_attribution
    from tier0_sota.live.workflow_manifest import verify_risk_kernel_sha256

    m_dir = Path(manifests_dir)
    risk_sha = verify_risk_kernel_sha256()
    tca_parity_doc = _read_json_optional(m_dir / TCA_PARITY_MANIFEST_FILENAME)
    be_fee_by_session, be_r = _extract_be_thresholds(tca_parity_doc)

    # Anchor quarantine decay strictly to explicit decision time (now_utc when supplied, else
    # current UTC wall clock). Never advance the clock from future fills or freeze on inactivity.
    as_of_ts: datetime = (
        (_parse_utc_ts(now_utc) or datetime.now(UTC)) if now_utc is not None else datetime.now(UTC)
    )
    decay_window = timedelta(days=max(1, int(quarantine_decay_days)))

    (
        lane_sym_records,
        live_sym_records,
        paper_fills_by_sym,
        live_fills_by_sym,
        all_fills_by_sym,
    ) = _collect_attribution_inputs(m_dir, as_of_ts=as_of_ts)

    all_symbols = sorted(
        {sym for _, sym in lane_sym_records} | set(live_sym_records) | set(all_fills_by_sym)
    )

    symbol_rules: dict[str, SymbolFeedbackRuleV1] = {}
    quarantined_symbols: list[str] = []
    stepped_down_symbols: list[str] = []
    promoted_symbols: list[str] = []
    quarantined_lane_pairs: list[str] = []

    for sym in all_symbols:
        sym_fills = all_fills_by_sym.get(sym, [])
        fills_n = len(sym_fills)
        exec_vals = [
            v for row in sym_fills if (v := _safe_opt_float(row.get("execution_bps"))) is not None
        ]
        (
            entry_mk60_vals,
            side_stats,
            _acct_side_recs,
            sym_last_bleed_ts,
            lane_last_bleed_ts,
        ) = _analyze_symbol_fills(sym_fills, as_of_ts=as_of_ts)
        all_mk60_vals = [
            v for row in sym_fills if (v := _safe_opt_float(row.get("markout_60s_bps"))) is not None
        ]
        mean_exec = round(sum(exec_vals) / len(exec_vals), 4) if exec_vals else None
        mean_entry_mk60 = (
            round(sum(entry_mk60_vals) / len(entry_mk60_vals), 4) if entry_mk60_vals else None
        )
        mean_mk60 = (
            mean_entry_mk60
            if mean_entry_mk60 is not None
            else (round(sum(all_mk60_vals) / len(all_mk60_vals), 4) if all_mk60_vals else None)
        )

        lane_overrides: dict[str, FeedbackStatus] = {}
        lane_stats: dict[str, dict[str, Any]] = {}
        healthy_winning_lanes: list[str] = []

        sym_paper_lanes = sorted(
            (acct, rec) for (acct, s), rec in lane_sym_records.items() if s == sym
        )
        paper_rt_total = 0
        for acct, rec in sym_paper_lanes:
            l_rt = int(rec["roundtrips"])
            paper_rt_total += l_rt
            l_pnl = float(rec["realized_pnl_usd"])
            l_pf = rec["profit_factor"]
            l_wr = float(rec["win_rate"])
            lane_bleed_ts = lane_last_bleed_ts.get(acct)
            lane_decayed = bool(
                lane_bleed_ts is not None and (as_of_ts - lane_bleed_ts) >= decay_window
            )
            lane_bleeding = _is_bleeding_lane(l_rt, l_pnl, l_pf, l_wr)
            lane_stats[acct] = {
                "roundtrips": l_rt,
                "win_count": int(rec["win_count"]),
                "loss_count": int(rec["loss_count"]),
                "win_rate": round(l_wr, 6),
                "profit_factor": l_pf,
                "realized_pnl_usd": round(l_pnl, 2),
                "last_bleed_ts_utc": lane_bleed_ts.isoformat()
                if lane_bleed_ts is not None
                else None,
                "probation_active": bool(lane_bleeding and lane_decayed),
            }
            if lane_bleeding:
                if lane_decayed:
                    lane_overrides[acct] = "STEPPED_DOWN"
                else:
                    lane_overrides[acct] = "QUARANTINED"
                    quarantined_lane_pairs.append(f"{acct}:{sym}")
            elif _is_healthy_winning_lane(l_rt, l_pnl, l_pf):
                healthy_winning_lanes.append(acct)

        live_rec = live_sym_records.get(sym)
        live_rt = int(live_rec["roundtrips"]) if live_rec else 0
        live_wr = float(live_rec["win_rate"]) if live_rec else 0.0
        live_pf = live_rec["profit_factor"] if live_rec else None
        live_pnl = float(live_rec["realized_pnl_usd"]) if live_rec else 0.0

        if sym_fills:
            agg_fifo = compute_fifo_roundtrip_attribution(sym_fills)
            agg_rt = int(agg_fifo["roundtrips"])
            agg_wins = int(agg_fifo["win_count"])
            agg_losses = int(agg_fifo["loss_count"])
            agg_wr = float(agg_fifo["win_rate"])
            agg_pf = _safe_opt_float(agg_fifo["profit_factor"])
            agg_pnl = float(agg_fifo["realized_pnl_usd"])
        else:
            # JSON-only fallback when DuckDB files are absent.
            all_recs = [rec for _, rec in sym_paper_lanes] + ([live_rec] if live_rec else [])
            agg_rt = sum(int(r["roundtrips"]) for r in all_recs)
            agg_wins = sum(int(r["win_count"]) for r in all_recs)
            agg_losses = sum(int(r["loss_count"]) for r in all_recs)
            agg_wr = round(agg_wins / agg_rt, 6) if agg_rt > 0 else 0.0
            agg_pnl = round(sum(float(r["realized_pnl_usd"]) for r in all_recs), 2)
            gw_sum = sum(float(r["gross_win_usd"]) for r in all_recs)
            gl_sum = sum(float(r["gross_loss_usd"]) for r in all_recs)
            if gl_sum > 0.0:
                agg_pf = round(gw_sum / gl_sum, 4)
            elif agg_wins == 0 and agg_losses > 0 and agg_pnl < 0.0:
                agg_pf = 0.0
            else:
                agg_pf = None

        reasons: list[str] = []
        disarm_reason: str | None = None
        side_overrides: dict[str, FeedbackStatus] = {}
        quarantine_scope: Literal["NONE", "GLOBAL", "DIRECTIONAL"] = "NONE"
        probation_active = False

        # Separate material directional bleed from tiny 1-share live-stage churn when no paper
        # roundtrips exist (e.g., -$6.25 across 21 1-share live roundtrips must step down, not
        # hard-quarantine paper and opposite-direction entries).
        live_only_small_churn = (
            paper_rt_total == 0
            and live_rt >= 5
            and agg_pnl < 0.0
            and agg_pnl > LIVE_ONLY_QUARANTINE_PNL_USD
            and ((agg_pf is not None and agg_pf < 0.65) or agg_wr < 0.30)
        )
        cond_agg_bleed = (
            agg_rt >= 5
            and agg_pnl < 0.0
            and ((agg_pf is not None and agg_pf < 0.65) or agg_wr < 0.30)
            and (paper_rt_total > 0 or agg_pnl <= LIVE_ONLY_QUARANTINE_PNL_USD)
        )
        cond_live_bleed = (
            live_rt >= 5 and live_pnl < LIVE_ONLY_QUARANTINE_PNL_USD and live_wr < 0.35
        )
        cond_zero_win = agg_rt >= 3 and agg_wr == 0.0 and agg_pnl <= -500.0
        # Gate ADVERSE_MARKOUT_60S strictly on markout-bearing ENTRY fills (not total fills or
        # post-exit markouts on closing fills).
        cond_mk60_bleed = (
            len(entry_mk60_vals) >= MIN_MARKOUT_ENTRY_FILLS
            and mean_entry_mk60 is not None
            and mean_entry_mk60 <= ADVERSE_MARKOUT_60S_THRESHOLD_BPS
            and agg_pnl < 0.0
        )

        raw_quarantine = (
            cond_live_bleed
            or cond_zero_win
            or cond_mk60_bleed
            or (cond_agg_bleed and not healthy_winning_lanes)
        )
        decayed_to_probation = bool(
            raw_quarantine
            and sym_last_bleed_ts is not None
            and (as_of_ts - sym_last_bleed_ts) >= decay_window
        )

        if raw_quarantine and not decayed_to_probation:
            status: FeedbackStatus = "QUARANTINED"
            mult = 0.0
            auto_lev = False
            quarantine_scope = "GLOBAL"
            if cond_live_bleed:
                reasons.append(f"LIVE_BLEED(rt={live_rt},pnl={live_pnl:.2f},wr={live_wr:.2f})")
            if cond_zero_win:
                reasons.append(f"ZERO_WIN_BLEED(rt={agg_rt},pnl={agg_pnl:.2f})")
            if cond_mk60_bleed and mean_entry_mk60 is not None:
                reasons.append(
                    f"ADVERSE_MARKOUT_60S(n={len(entry_mk60_vals)},mk60={mean_entry_mk60:.2f}bps)"
                )
            if cond_agg_bleed:
                reasons.append(
                    f"AGG_BLEED(rt={agg_rt},pnl={agg_pnl:.2f},pf={agg_pf},wr={agg_wr:.2f})"
                )
            # Side-scope quarantine whenever FIFO attribution isolates bleed to a single direction.
            # Represent directional-only quarantine with explicit quarantine_scope="DIRECTIONAL"
            # and positive global budget (1.0) so an explicit global 0.0 budget ALWAYS denies both
            # sides while side=None callers still fail closed on status=="QUARANTINED".
            if side_stats:
                bleeding_sides = [
                    s_lbl
                    for s_lbl, s_rec in side_stats.items()
                    if int(s_rec["roundtrips"]) >= 3 and float(s_rec["realized_pnl_usd"]) < 0.0
                ]
                if len(bleeding_sides) == 1:
                    b_side = bleeding_sides[0]
                    other_side = "SHORT" if b_side == "LONG" else "LONG"
                    other_rec = side_stats.get(other_side)
                    if other_rec is None or float(other_rec["realized_pnl_usd"]) >= 0.0:
                        quarantine_scope = "DIRECTIONAL"
                        mult = 1.0
                        side_overrides[b_side] = "QUARANTINED"
                        side_overrides[other_side] = "NEUTRAL"
            disarm_reason = f"FEEDBACK_QUARANTINED:{sym}:{reasons[0]}"
            quarantined_symbols.append(sym)
        elif raw_quarantine and decayed_to_probation:
            status = "STEPPED_DOWN"
            mult = 0.35
            auto_lev = False
            probation_active = True
            age_days = (
                int((as_of_ts - sym_last_bleed_ts).total_seconds() // 86400)
                if sym_last_bleed_ts is not None
                else quarantine_decay_days
            )
            reasons.append(f"QUARANTINE_DECAY_PROBATION(stale_days={age_days},pnl={agg_pnl:.2f})")
            stepped_down_symbols.append(sym)
        elif live_only_small_churn:
            status = "STEPPED_DOWN"
            mult = 0.35
            auto_lev = False
            reasons.append(
                f"MICRO_LIVE_CHURN_STEP_DOWN(rt={live_rt},pnl={live_pnl:.2f},pf={live_pf})"
            )
            if side_stats:
                bleeding_sides = [
                    s_lbl
                    for s_lbl, s_rec in side_stats.items()
                    if int(s_rec["roundtrips"]) >= 3 and float(s_rec["realized_pnl_usd"]) < 0.0
                ]
                if len(bleeding_sides) == 1:
                    b_side = bleeding_sides[0]
                    other_side = "SHORT" if b_side == "LONG" else "LONG"
                    other_rec = side_stats.get(other_side)
                    if other_rec is None or float(other_rec["realized_pnl_usd"]) >= 0.0:
                        side_overrides[b_side] = "STEPPED_DOWN"
                        side_overrides[other_side] = "NEUTRAL"
            stepped_down_symbols.append(sym)
        elif cond_agg_bleed and healthy_winning_lanes:
            status = "STEPPED_DOWN"
            mult = 0.35
            auto_lev = False
            reasons.append(
                f"MIXED_LANE_BLEED_WITH_WINNERS(agg_pnl={agg_pnl:.2f},healthy={','.join(healthy_winning_lanes)})"
            )
            for acct in healthy_winning_lanes:
                if acct not in lane_overrides:
                    lane_overrides[acct] = "PROMOTED_WINNER"
            stepped_down_symbols.append(sym)
        elif (agg_rt >= 4 and agg_pnl < 0.0 and agg_pf is not None and agg_pf < 0.90) or (
            mean_exec is not None and mean_exec >= 10.0
        ):
            status = "STEPPED_DOWN"
            mult = 0.35
            auto_lev = False
            if agg_rt >= 4 and agg_pnl < 0.0 and agg_pf is not None and agg_pf < 0.90:
                reasons.append(f"STEP_DOWN_NEG_PF(rt={agg_rt},pnl={agg_pnl:.2f},pf={agg_pf})")
            if mean_exec is not None and mean_exec >= 10.0:
                reasons.append(f"HIGH_ADVERSE_EXEC(exec_bps={mean_exec:.2f})")
            for acct in healthy_winning_lanes:
                if acct not in lane_overrides:
                    lane_overrides[acct] = "PROMOTED_WINNER"
            stepped_down_symbols.append(sym)
        elif (
            agg_rt >= 3 and agg_pnl > 0.0 and (agg_pf is None or agg_pf >= 1.35) and agg_wr >= 0.50
        ):
            status = "PROMOTED_WINNER"
            mult = 1.0
            auto_lev = True
            reasons.append(
                f"PROMOTED_WINNER(rt={agg_rt},pnl={agg_pnl:.2f},pf={agg_pf},wr={agg_wr:.2f})"
            )
            promoted_symbols.append(sym)
        else:
            status = "NEUTRAL"
            mult = 1.0
            auto_lev = True

        symbol_rules[sym] = SymbolFeedbackRuleV1(
            symbol=sym,
            status=status,
            notional_multiplier=mult,
            auto_leverage_allowed=auto_lev,
            agg_roundtrips=agg_rt,
            agg_win_count=agg_wins,
            agg_loss_count=agg_losses,
            agg_win_rate=round(agg_wr, 6),
            agg_profit_factor=agg_pf,
            agg_realized_pnl_usd=round(agg_pnl, 2),
            live_roundtrips=live_rt,
            live_win_rate=round(live_wr, 6),
            live_profit_factor=live_pf,
            live_realized_pnl_usd=round(live_pnl, 2),
            tca_fills_count=fills_n,
            markout_60s_entry_fills_count=len(entry_mk60_vals),
            mean_execution_bps=mean_exec,
            mean_markout_60s_bps=mean_mk60,
            lane_overrides=lane_overrides,
            lane_stats=lane_stats,
            side_overrides=side_overrides,
            side_stats=side_stats,
            quarantine_scope=quarantine_scope,
            probation_active=probation_active,
            last_bleed_ts_utc=(
                sym_last_bleed_ts.isoformat() if sym_last_bleed_ts is not None else None
            ),
            reasons=reasons,
            disarm_reason=disarm_reason,
        )

    out_path = m_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
    draft_policy = {
        "schema_version": COMPOUNDING_FEEDBACK_SCHEMA,
        "symbol_rules": {k: v.model_dump(mode="json") for k, v in symbol_rules.items()},
    }
    paper_recs, live_recs = _build_side_scoped_counterfactual_records(
        lane_sym_records,
        live_sym_records,
        paper_fills_by_sym,
        live_fills_by_sym,
        as_of_ts=as_of_ts,
    )
    paper_cf = _compute_counterfactual_from_records(paper_recs, draft_policy)
    live_cf = _compute_counterfactual_from_records(live_recs, draft_policy)

    model = CompoundingFeedbackPolicyV1(
        schema_version=COMPOUNDING_FEEDBACK_SCHEMA,
        generated_at_utc=as_of_ts.isoformat(),
        observational_postwall_only=True,
        prewall_training_isolated=True,
        paper_only=True,
        live_execution_enabled=False,
        risk_kernel_sha256=risk_sha,
        be_plus_fee_bps_by_session=be_fee_by_session,
        be_activation_r_multiple=be_r,
        symbol_rules=symbol_rules,
        quarantined_symbols=sorted(quarantined_symbols),
        stepped_down_symbols=sorted(stepped_down_symbols),
        promoted_symbols=sorted(promoted_symbols),
        quarantined_lane_pairs=sorted(quarantined_lane_pairs),
        paper_counterfactual=paper_cf,
        live_counterfactual=live_cf,
        manifest_path=str(out_path) if write_manifest else None,
    )
    payload = model.model_dump(mode="json")
    if write_manifest:
        _write_json_atomic(out_path, payload)
        try:
            st = out_path.stat()
            _POLICY_MTIME_CACHE[out_path.resolve()] = (_stat_signature(st), payload)
        except OSError:
            pass
    return payload


def load_compounding_feedback_policy(manifest_dir: Path | None) -> dict[str, Any] | None:
    """Read-only stat-and-access-validated loader for compounding feedback policy manifest."""
    if manifest_dir is None:
        return None
    path = Path(manifest_dir) / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
    resolved = path.resolve()
    cached = _POLICY_MTIME_CACHE.get(resolved)
    st: os.stat_result | None = None
    # A policy this process has already loaded can only be absent for the instant its writer
    # replaces it: look again before reporting "no policy", which would lift a quarantine. A
    # policy never seen costs one stat, as before.
    for attempt in range(_JSON_READ_ATTEMPTS if cached is not None else 1):
        if attempt:
            time.sleep(_JSON_READ_RETRY_SECS)
        try:
            st = path.stat()
            break
        except OSError:
            continue
    if st is None:
        _POLICY_MTIME_CACHE.pop(resolved, None)
        return None
    sig = _stat_signature(st)
    if cached is not None and cached[0] == sig:
        # Revalidate file read access even on cache hit so revoked permissions fail closed.
        try:
            with path.open("rb"):
                pass
        except OSError:
            _POLICY_MTIME_CACHE.pop(resolved, None)
            return None
        return cached[1]
    try:
        raw = read_json_retry(path)
    except (OSError, ValueError):
        _POLICY_MTIME_CACHE.pop(resolved, None)
        return None
    if not isinstance(raw, dict):
        _POLICY_MTIME_CACHE.pop(resolved, None)
        return None
    if raw.get("schema_version") != COMPOUNDING_FEEDBACK_SCHEMA:
        _POLICY_MTIME_CACHE.pop(resolved, None)
        return None
    raw_rules = raw.get("symbol_rules")
    if raw_rules is not None and not isinstance(raw_rules, Mapping):
        _POLICY_MTIME_CACHE.pop(resolved, None)
        return None
    _POLICY_MTIME_CACHE[resolved] = (sig, raw)
    return raw


def _corrupt_policy_gate(
    disarm_reason: str = "FEEDBACK_POLICY_CORRUPT_OR_SCHEMA_MISMATCH",
    reasons: Sequence[str] = ("POLICY_FILE_PRESENT_BUT_UNREADABLE_OR_INVALID_SCHEMA",),
) -> dict[str, Any]:
    return {
        "allowed": False,
        "status": "POLICY_CORRUPT_FAIL_CLOSED",
        "notional_multiplier": Decimal("0"),
        "auto_leverage_allowed": False,
        "disarm_reason": disarm_reason,
        "reasons": list(reasons),
        "policy_present": True,
    }


def evaluate_symbol_feedback_gate(
    manifest_dir: Path | None,
    symbol: str,
    *,
    lane_account: str | None = None,
    side: str | None = None,
    policy_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate per-symbol (and optional per-lane / per-side) feedback gate fail-safe."""
    policy: Mapping[str, Any] | None = (
        policy_override
        if policy_override is not None
        else load_compounding_feedback_policy(manifest_dir)
    )
    if policy is None:
        if (
            policy_override is None
            and manifest_dir is not None
            and (
                (path := Path(manifest_dir) / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME).exists()
                or path.is_symlink()
            )
        ):
            return _corrupt_policy_gate()
        return {
            "allowed": True,
            "status": "NEUTRAL",
            "notional_multiplier": Decimal("1"),
            "auto_leverage_allowed": True,
            "disarm_reason": None,
            "reasons": [],
            "policy_present": False,
        }

    if not isinstance(policy, Mapping):
        return _corrupt_policy_gate()
    if "schema_version" in policy and policy.get("schema_version") != COMPOUNDING_FEEDBACK_SCHEMA:
        return _corrupt_policy_gate()

    sym = str(symbol or "").strip().upper()
    rules = policy.get("symbol_rules")
    if rules is None:
        return {
            "allowed": True,
            "status": "NEUTRAL",
            "notional_multiplier": Decimal("1"),
            "auto_leverage_allowed": True,
            "disarm_reason": None,
            "reasons": [],
            "policy_present": True,
        }
    if not isinstance(rules, Mapping):
        return _corrupt_policy_gate(
            disarm_reason="FEEDBACK_POLICY_CORRUPT_OR_SCHEMA_MISMATCH",
            reasons=("POLICY_SYMBOL_RULES_NOT_MAPPING",),
        )
    if sym not in rules:
        return {
            "allowed": True,
            "status": "NEUTRAL",
            "notional_multiplier": Decimal("1"),
            "auto_leverage_allowed": True,
            "disarm_reason": None,
            "reasons": [],
            "policy_present": True,
        }
    rule = rules.get(sym)
    if not isinstance(rule, Mapping):
        return _corrupt_policy_gate(
            disarm_reason=f"FEEDBACK_POLICY_RULE_MALFORMED:{sym}",
            reasons=("SYMBOL_RULE_NOT_MAPPING",),
        )

    raw_reasons = rule.get("reasons")
    if raw_reasons is None:
        base_reasons: list[str] = []
    elif isinstance(raw_reasons, (list, tuple)):
        base_reasons = [str(r) for r in raw_reasons]
    else:
        return _corrupt_policy_gate(
            disarm_reason=f"FEEDBACK_POLICY_RULE_MALFORMED:{sym}",
            reasons=("INVALID_REASONS_SHAPE",),
        )

    raw_mult = rule.get("notional_multiplier")
    parsed_mult = _safe_opt_float(raw_mult)
    if raw_mult is not None and (isinstance(raw_mult, bool) or parsed_mult is None):
        return _corrupt_policy_gate(
            disarm_reason=f"FEEDBACK_INVALID_NOTIONAL_MULTIPLIER:{sym}",
            reasons=[*base_reasons, "INVALID_NOTIONAL_MULTIPLIER"],
        )

    raw_status = rule.get("status")
    if raw_status is None:
        status = "NEUTRAL"
    elif isinstance(raw_status, str):
        status = raw_status.strip().upper() or "NEUTRAL"
        if status not in _VALID_FEEDBACK_STATUSES:
            return _corrupt_policy_gate(
                disarm_reason=f"FEEDBACK_POLICY_RULE_MALFORMED:{sym}",
                reasons=[*base_reasons, "INVALID_RULE_STATUS"],
            )
    else:
        return _corrupt_policy_gate(
            disarm_reason=f"FEEDBACK_POLICY_RULE_MALFORMED:{sym}",
            reasons=[*base_reasons, "INVALID_RULE_STATUS"],
        )

    raw_scope = rule.get("quarantine_scope")
    if raw_scope is None:
        quarantine_scope = "NONE"
    elif isinstance(raw_scope, str):
        quarantine_scope = raw_scope.strip().upper() or "NONE"
        if quarantine_scope not in _VALID_QUARANTINE_SCOPES:
            return _corrupt_policy_gate(
                disarm_reason=f"FEEDBACK_POLICY_RULE_MALFORMED:{sym}",
                reasons=[*base_reasons, "INVALID_QUARANTINE_SCOPE"],
            )
    else:
        return _corrupt_policy_gate(
            disarm_reason=f"FEEDBACK_POLICY_RULE_MALFORMED:{sym}",
            reasons=[*base_reasons, "INVALID_QUARANTINE_SCOPE"],
        )

    lane_overrides = rule.get("lane_overrides")
    if lane_overrides is not None and not isinstance(lane_overrides, Mapping):
        return _corrupt_policy_gate(
            disarm_reason=f"FEEDBACK_POLICY_RULE_MALFORMED:{sym}",
            reasons=[*base_reasons, "INVALID_LANE_OVERRIDES_SHAPE"],
        )
    side_overrides = rule.get("side_overrides")
    if side_overrides is not None and not isinstance(side_overrides, Mapping):
        return _corrupt_policy_gate(
            disarm_reason=f"FEEDBACK_POLICY_RULE_MALFORMED:{sym}",
            reasons=[*base_reasons, "INVALID_SIDE_OVERRIDES_SHAPE"],
        )

    # 1. Restrictive lane quarantine always denies first.
    lane_ov = ""
    acct = ""
    if lane_account:
        acct = str(lane_account).strip().upper()
        if isinstance(lane_overrides, Mapping) and acct in lane_overrides:
            lane_ov = str(lane_overrides.get(acct) or "").strip().upper()
        if lane_ov == "QUARANTINED":
            return {
                "allowed": False,
                "status": "QUARANTINED",
                "notional_multiplier": Decimal("0"),
                "auto_leverage_allowed": False,
                "disarm_reason": f"FEEDBACK_LANE_QUARANTINED:{acct}:{sym}",
                "reasons": [*base_reasons, f"LANE_QUARANTINED:{acct}"],
                "policy_present": True,
            }

    # 2. Explicit global nonpositive budget (<= 0.0) ALWAYS hard-denies across BOTH sides and
    #    lanes before any permissive override can run (PR #216 parity).
    if parsed_mult is not None and parsed_mult <= 0.0:
        if status == "QUARANTINED":
            return {
                "allowed": False,
                "status": "QUARANTINED",
                "notional_multiplier": Decimal("0"),
                "auto_leverage_allowed": False,
                "disarm_reason": str(
                    rule.get("disarm_reason") or f"FEEDBACK_SYMBOL_QUARANTINED:{sym}"
                ),
                "reasons": base_reasons,
                "policy_present": True,
            }
        return {
            "allowed": False,
            "status": status,
            "notional_multiplier": Decimal("0"),
            "auto_leverage_allowed": False,
            "disarm_reason": f"FEEDBACK_NOTIONAL_ZERO:{sym}",
            "reasons": base_reasons,
            "policy_present": True,
        }

    # 3. Hard global quarantine (not explicitly scoped as DIRECTIONAL) denies across all sides.
    if status == "QUARANTINED" and quarantine_scope != "DIRECTIONAL":
        return {
            "allowed": False,
            "status": "QUARANTINED",
            "notional_multiplier": Decimal("0"),
            "auto_leverage_allowed": False,
            "disarm_reason": str(rule.get("disarm_reason") or f"FEEDBACK_SYMBOL_QUARANTINED:{sym}"),
            "reasons": base_reasons,
            "policy_present": True,
        }

    # 4. Restrictive directional quarantine denies before any permissive lane override.
    norm_side = _normalize_trade_side(side)
    side_ov = ""
    if (
        norm_side is not None
        and isinstance(side_overrides, Mapping)
        and norm_side in side_overrides
    ):
        side_ov = str(side_overrides.get(norm_side) or "").strip().upper()
    if norm_side is not None and side_ov == "QUARANTINED":
        return {
            "allowed": False,
            "status": "QUARANTINED",
            "notional_multiplier": Decimal("0"),
            "auto_leverage_allowed": False,
            "disarm_reason": f"FEEDBACK_SIDE_QUARANTINED:{sym}:{norm_side}",
            "reasons": [*base_reasons, f"SIDE_QUARANTINED:{norm_side}"],
            "policy_present": True,
        }

    # 5. Permissive lane overrides (only when symbol is not in QUARANTINED status).
    if lane_account and status != "QUARANTINED":
        if lane_ov == "PROMOTED_WINNER":
            return {
                "allowed": True,
                "status": "PROMOTED_WINNER",
                "notional_multiplier": Decimal("1"),
                "auto_leverage_allowed": True,
                "disarm_reason": None,
                "reasons": [*base_reasons, f"LANE_PROMOTED_WINNER:{acct}"],
                "policy_present": True,
            }
        if lane_ov == "STEPPED_DOWN":
            return {
                "allowed": True,
                "status": "STEPPED_DOWN",
                "notional_multiplier": Decimal("0.35"),
                "auto_leverage_allowed": False,
                "disarm_reason": None,
                "reasons": [*base_reasons, f"LANE_STEPPED_DOWN:{acct}"],
                "policy_present": True,
            }

    # 6. Permissive directional overrides (global budget verified positive & not globally
    #    quarantined above).
    if norm_side is not None:
        if side_ov == "STEPPED_DOWN":
            return {
                "allowed": True,
                "status": "STEPPED_DOWN",
                "notional_multiplier": Decimal("0.35"),
                "auto_leverage_allowed": False,
                "disarm_reason": None,
                "reasons": [*base_reasons, f"SIDE_STEPPED_DOWN:{norm_side}"],
                "policy_present": True,
            }
        if side_ov in {"NEUTRAL", "PROMOTED_WINNER"}:
            return {
                "allowed": True,
                "status": side_ov,
                "notional_multiplier": Decimal("1"),
                "auto_leverage_allowed": True,
                "disarm_reason": None,
                "reasons": [*base_reasons, f"SIDE_{side_ov}:{norm_side}"],
                "policy_present": True,
            }

    # 7. Symbol-level fallback (directional quarantine with unknown side=None fails closed here).
    if status == "QUARANTINED":
        return {
            "allowed": False,
            "status": "QUARANTINED",
            "notional_multiplier": Decimal("0"),
            "auto_leverage_allowed": False,
            "disarm_reason": str(rule.get("disarm_reason") or f"FEEDBACK_SYMBOL_QUARANTINED:{sym}"),
            "reasons": base_reasons,
            "policy_present": True,
        }
    default_mult = "0.35" if status == "STEPPED_DOWN" else "1"
    mult = Decimal(str(parsed_mult)) if parsed_mult is not None else Decimal(default_mult)
    return {
        "allowed": mult > 0,
        "status": status,
        "notional_multiplier": max(Decimal("0"), mult),
        "auto_leverage_allowed": mult > 0
        and status != "STEPPED_DOWN"
        and bool(rule.get("auto_leverage_allowed", True)),
        "disarm_reason": None if mult > 0 else f"FEEDBACK_NOTIONAL_ZERO:{sym}",
        "reasons": base_reasons,
        "policy_present": True,
    }


def resolve_session_be_plus_fee_bps(
    manifest_dir: Path | None,
    session: str,
    *,
    default_bps: Decimal = Decimal("10"),
    policy_override: Mapping[str, Any] | None = None,
) -> Decimal:
    """Resolve session-calibrated `BE+fee` bps clamped strictly within `[10, 35]`."""
    sess = _normalize_session_bucket(session)
    policy: Mapping[str, Any] | None = (
        policy_override
        if policy_override is not None
        else load_compounding_feedback_policy(manifest_dir)
    )
    raw_val: Any = None
    if isinstance(policy, Mapping):
        be_map = policy.get("be_plus_fee_bps_by_session")
        if isinstance(be_map, Mapping):
            raw_val = be_map.get(sess)
            if raw_val is None:
                for raw_k, raw_v in be_map.items():
                    if _normalize_session_bucket(raw_k) == sess:
                        raw_val = raw_v
                        break

    if raw_val is None and manifest_dir is not None:
        tca_doc = _read_json_optional(Path(manifest_dir) / TCA_PARITY_MANIFEST_FILENAME)
        recs = tca_doc.get("recommendations")
        if isinstance(recs, Mapping):
            rec_be = recs.get("recommended_be_plus_fee_bps_by_session")
            if isinstance(rec_be, Mapping):
                raw_val = rec_be.get(sess)
                if raw_val is None:
                    for raw_k, raw_v in rec_be.items():
                        if _normalize_session_bucket(raw_k) == sess:
                            raw_val = raw_v
                            break

    num = _safe_opt_float(raw_val)
    dec = Decimal(str(num)) if num is not None else default_bps
    return min(_MAX_BE_BPS, max(_MIN_BE_BPS, dec))


def resolve_be_activation_r_multiple(
    manifest_dir: Path | None,
    *,
    default_r: Decimal = Decimal("0.65"),
    policy_override: Mapping[str, Any] | None = None,
) -> Decimal:
    """Resolve breakeven activation R-multiple from feedback policy or default."""
    policy: Mapping[str, Any] | None = (
        policy_override
        if policy_override is not None
        else load_compounding_feedback_policy(manifest_dir)
    )
    if isinstance(policy, Mapping):
        num = _safe_opt_float(policy.get("be_activation_r_multiple"))
        if num is not None and num > 0.0:
            dec = Decimal(str(num))
            return min(_MAX_BE_R, max(_MIN_BE_R, dec))
    return default_r


def simulate_paper_counterfactual_policy(
    manifests_dir: Path,
    *,
    policy_override: Mapping[str, Any] | None = None,
    live_manifest_dir: Path | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Compute exact before-vs-after `PAPER` and `LIVE_1SHARE` counterfactual impact."""
    m_dir = Path(manifests_dir)
    as_of_ts: datetime | None = _parse_utc_ts(now_utc) if now_utc is not None else None
    policy: Mapping[str, Any] | None = (
        policy_override if policy_override is not None else load_compounding_feedback_policy(m_dir)
    )
    if policy is None:
        policy = build_compounding_feedback_policy(m_dir, write_manifest=False, now_utc=as_of_ts)

    (
        lane_sym_records,
        live_sym_records,
        paper_fills_by_sym,
        live_fills_by_sym,
        _,
    ) = _collect_attribution_inputs(m_dir, live_manifest_dir=live_manifest_dir, as_of_ts=as_of_ts)
    paper_recs, live_recs = _build_side_scoped_counterfactual_records(
        lane_sym_records,
        live_sym_records,
        paper_fills_by_sym,
        live_fills_by_sym,
        as_of_ts=as_of_ts,
    )
    paper_cf = _compute_counterfactual_from_records(paper_recs, policy)
    live_cf = _compute_counterfactual_from_records(live_recs, policy)
    return {
        "paper": paper_cf.model_dump(mode="json"),
        "live_1share": live_cf.model_dump(mode="json"),
    }
