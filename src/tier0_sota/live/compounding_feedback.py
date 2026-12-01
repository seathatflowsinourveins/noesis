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
from collections import defaultdict
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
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

# Process-local mtime-keyed cache so hot execution paths avoid repeated JSON parsing.
_POLICY_MTIME_CACHE: dict[Path, tuple[int, dict[str, Any]]] = {}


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
    mean_execution_bps: float | None = None
    mean_markout_60s_bps: float | None = None
    lane_overrides: dict[str, FeedbackStatus] = Field(default_factory=dict)
    lane_stats: dict[str, dict[str, Any]] = Field(default_factory=dict)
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
) -> tuple[
    dict[tuple[str, str], dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    """Collect read-only per-(lane, sym) stats, live stats, and raw fills."""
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
            paper_fills.extend(_read_duckdb_tca_fills_safe(db_path))

    live_db = (
        Path(live_manifest_dir) / "paper_lane_live1.duckdb"
        if live_manifest_dir is not None
        else _resolve_live_lane_duckdb_path(manifests_dir)
    )
    live_fills = _read_duckdb_tca_fills_safe(live_db)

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


def _compute_counterfactual_from_records(
    records: list[tuple[str, str, dict[str, Any]]],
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

    for acct, sym, rec in records:
        rt = int(rec["roundtrips"])
        pnl = float(rec["realized_pnl_usd"])
        gw = float(rec["gross_win_usd"])
        gl = float(rec["gross_loss_usd"])
        b_pnl += pnl
        b_rt += rt
        b_gw += gw
        b_gl += gl

        gate = evaluate_symbol_feedback_gate(None, sym, lane_account=acct, policy_override=policy)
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
) -> dict[str, Any]:
    """Build and optionally persist `compounding_feedback_policy_manifest.json`."""
    from tier0_sota.live.performance import compute_fifo_roundtrip_attribution
    from tier0_sota.live.workflow_manifest import verify_risk_kernel_sha256

    m_dir = Path(manifests_dir)
    risk_sha = verify_risk_kernel_sha256()
    tca_parity_doc = _read_json_optional(m_dir / TCA_PARITY_MANIFEST_FILENAME)
    be_fee_by_session, be_r = _extract_be_thresholds(tca_parity_doc)

    (
        lane_sym_records,
        live_sym_records,
        _paper_fills_by_sym,
        _live_fills_by_sym,
        all_fills_by_sym,
    ) = _collect_attribution_inputs(m_dir)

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
        mk60_vals = [
            v for row in sym_fills if (v := _safe_opt_float(row.get("markout_60s_bps"))) is not None
        ]
        mean_exec = round(sum(exec_vals) / len(exec_vals), 4) if exec_vals else None
        mean_mk60 = round(sum(mk60_vals) / len(mk60_vals), 4) if mk60_vals else None

        lane_overrides: dict[str, FeedbackStatus] = {}
        lane_stats: dict[str, dict[str, Any]] = {}
        healthy_winning_lanes: list[str] = []

        sym_paper_lanes = sorted(
            (acct, rec) for (acct, s), rec in lane_sym_records.items() if s == sym
        )
        for acct, rec in sym_paper_lanes:
            l_rt = int(rec["roundtrips"])
            l_pnl = float(rec["realized_pnl_usd"])
            l_pf = rec["profit_factor"]
            l_wr = float(rec["win_rate"])
            lane_stats[acct] = {
                "roundtrips": l_rt,
                "win_count": int(rec["win_count"]),
                "loss_count": int(rec["loss_count"]),
                "win_rate": round(l_wr, 6),
                "profit_factor": l_pf,
                "realized_pnl_usd": round(l_pnl, 2),
            }
            if _is_bleeding_lane(l_rt, l_pnl, l_pf, l_wr):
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

        cond_agg_bleed = (
            agg_rt >= 5
            and agg_pnl < 0.0
            and ((agg_pf is not None and agg_pf < 0.65) or agg_wr < 0.30)
        )
        cond_live_bleed = live_rt >= 5 and live_pnl < -100.0 and live_wr < 0.35
        cond_zero_win = agg_rt >= 3 and agg_wr == 0.0 and agg_pnl <= -500.0
        cond_mk60_bleed = (
            fills_n >= 10 and mean_mk60 is not None and mean_mk60 <= -12.0 and agg_pnl < 0.0
        )

        if (
            cond_live_bleed
            or cond_zero_win
            or cond_mk60_bleed
            or (cond_agg_bleed and not healthy_winning_lanes)
        ):
            status: FeedbackStatus = "QUARANTINED"
            mult = 0.0
            auto_lev = False
            if cond_live_bleed:
                reasons.append(f"LIVE_BLEED(rt={live_rt},pnl={live_pnl:.2f},wr={live_wr:.2f})")
            if cond_zero_win:
                reasons.append(f"ZERO_WIN_BLEED(rt={agg_rt},pnl={agg_pnl:.2f})")
            if cond_mk60_bleed:
                reasons.append(f"ADVERSE_MARKOUT_60S(mk60={mean_mk60:.2f}bps)")
            if cond_agg_bleed:
                reasons.append(
                    f"AGG_BLEED(rt={agg_rt},pnl={agg_pnl:.2f},pf={agg_pf},wr={agg_wr:.2f})"
                )
            disarm_reason = f"FEEDBACK_QUARANTINED:{sym}:{reasons[0]}"
            quarantined_symbols.append(sym)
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
            mean_execution_bps=mean_exec,
            mean_markout_60s_bps=mean_mk60,
            lane_overrides=lane_overrides,
            lane_stats=lane_stats,
            reasons=reasons,
            disarm_reason=disarm_reason,
        )

    out_path = m_dir / COMPOUNDING_FEEDBACK_MANIFEST_FILENAME
    draft_policy = {
        "schema_version": COMPOUNDING_FEEDBACK_SCHEMA,
        "symbol_rules": {k: v.model_dump(mode="json") for k, v in symbol_rules.items()},
    }
    paper_recs = [(acct, sym, rec) for (acct, sym), rec in sorted(lane_sym_records.items())]
    live_recs = [("ALPACA_LIVE1", sym, rec) for sym, rec in sorted(live_sym_records.items())]
    paper_cf = _compute_counterfactual_from_records(paper_recs, draft_policy)
    live_cf = _compute_counterfactual_from_records(live_recs, draft_policy)

    model = CompoundingFeedbackPolicyV1(
        schema_version=COMPOUNDING_FEEDBACK_SCHEMA,
        generated_at_utc=datetime.now(UTC).isoformat(),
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
            _POLICY_MTIME_CACHE[out_path.resolve()] = (st.st_mtime_ns, payload)
        except OSError:
            pass
    return payload


def load_compounding_feedback_policy(manifest_dir: Path | None) -> dict[str, Any] | None:
    """Read-only mtime-safe loader for `compounding_feedback_policy_manifest.json`."""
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
    if cached is not None and cached[0] == st.st_mtime_ns:
        return cached[1]
    try:
        raw = read_json_retry(path)
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    if raw.get("schema_version") != COMPOUNDING_FEEDBACK_SCHEMA:
        return None
    _POLICY_MTIME_CACHE[resolved] = (st.st_mtime_ns, raw)
    return raw


def evaluate_symbol_feedback_gate(
    manifest_dir: Path | None,
    symbol: str,
    *,
    lane_account: str | None = None,
    policy_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate per-symbol (and optional per-lane) feedback gate fail-safe."""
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
            return {
                "allowed": False,
                "status": "POLICY_CORRUPT_FAIL_CLOSED",
                "notional_multiplier": Decimal("0"),
                "auto_leverage_allowed": False,
                "disarm_reason": "FEEDBACK_POLICY_CORRUPT_OR_SCHEMA_MISMATCH",
                "reasons": ["POLICY_FILE_PRESENT_BUT_UNREADABLE_OR_INVALID_SCHEMA"],
                "policy_present": True,
            }
        return {
            "allowed": True,
            "status": "NEUTRAL",
            "notional_multiplier": Decimal("1"),
            "auto_leverage_allowed": True,
            "disarm_reason": None,
            "reasons": [],
            "policy_present": False,
        }

    sym = str(symbol or "").strip().upper()
    rules = policy.get("symbol_rules")
    rule = rules.get(sym) if isinstance(rules, Mapping) else None
    if not isinstance(rule, Mapping):
        return {
            "allowed": True,
            "status": "NEUTRAL",
            "notional_multiplier": Decimal("1"),
            "auto_leverage_allowed": True,
            "disarm_reason": None,
            "reasons": [],
            "policy_present": True,
        }

    base_reasons = [str(r) for r in (rule.get("reasons") or [])]
    raw_mult = rule.get("notional_multiplier")
    parsed_mult = _safe_opt_float(raw_mult)
    if raw_mult is not None and (isinstance(raw_mult, bool) or parsed_mult is None):
        return {
            "allowed": False,
            "status": "POLICY_CORRUPT_FAIL_CLOSED",
            "notional_multiplier": Decimal("0"),
            "auto_leverage_allowed": False,
            "disarm_reason": f"FEEDBACK_INVALID_NOTIONAL_MULTIPLIER:{sym}",
            "reasons": [*base_reasons, "INVALID_NOTIONAL_MULTIPLIER"],
            "policy_present": True,
        }
    # A lane promotion cannot reopen a symbol with an explicit zero budget.
    if lane_account and (parsed_mult is None or parsed_mult > 0):
        acct = str(lane_account).strip().upper()
        lane_overrides = rule.get("lane_overrides")
        lane_ov = (
            str(lane_overrides.get(acct) or "").strip().upper()
            if isinstance(lane_overrides, Mapping) and acct in lane_overrides
            else ""
        )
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

    status = str(rule.get("status") or "NEUTRAL").strip().upper()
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
) -> dict[str, Any]:
    """Compute exact before-vs-after `PAPER` and `LIVE_1SHARE` counterfactual impact."""
    m_dir = Path(manifests_dir)
    policy: Mapping[str, Any] | None = (
        policy_override if policy_override is not None else load_compounding_feedback_policy(m_dir)
    )
    if policy is None:
        policy = build_compounding_feedback_policy(m_dir, write_manifest=False)

    lane_sym_records, live_sym_records, _, _, _ = _collect_attribution_inputs(
        m_dir, live_manifest_dir=live_manifest_dir
    )
    paper_recs = [(acct, sym, rec) for (acct, sym), rec in sorted(lane_sym_records.items())]
    live_recs = [("ALPACA_LIVE1", sym, rec) for sym, rec in sorted(live_sym_records.items())]
    paper_cf = _compute_counterfactual_from_records(paper_recs, policy)
    live_cf = _compute_counterfactual_from_records(live_recs, policy)
    return {
        "paper": paper_cf.model_dump(mode="json"),
        "live_1share": live_cf.model_dump(mode="json"),
    }
