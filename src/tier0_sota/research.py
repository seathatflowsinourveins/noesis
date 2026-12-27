"""6-gate statistical falsification & hftbacktest queue markout adapter via pinned upstreams."""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import math
import os
import re
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from functools import lru_cache
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal, TypeIs, get_args
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota.discovery import assert_pre_wall_date, assert_pre_wall_ns
from tier0_sota.engine import run_nautilus_signal_backtest

MIN_CPCV_SAMPLES: int = 16
CPCV_N_FOLDS: int = 8
CPCV_N_TEST_FOLDS: int = 3
CPCV_PURGED_SIZE: int = 2
CPCV_EMBARGO_SIZE: int = 2
FEED_LATENCY_NS: int = 50_000
STRICT_FIT_CUTOFF_ISO: str = disc.FIT_END_ISO
STRICT_FIT_CUTOFF_DATE: date = disc.FIT_END_DATE
_ISO_DATE_STRICT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_strict_fit_cutoff(fit_cutoff_iso: str = STRICT_FIT_CUTOFF_ISO) -> str:
    """Validate an explicit FIT cutoff is a valid ISO date strictly <= 2026-10-01."""
    raw = str(fit_cutoff_iso or "").strip()
    if not _ISO_DATE_STRICT_RE.match(raw):
        raise disc.PreWallViolationError(f"Malformed strict FIT cutoff date: {fit_cutoff_iso!r}")
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise disc.PreWallViolationError(
            f"Malformed strict FIT cutoff date: {fit_cutoff_iso!r}"
        ) from exc
    if parsed > STRICT_FIT_CUTOFF_DATE:
        raise disc.PreWallViolationError(
            f"Refused FIT cutoff {parsed.isoformat()} > strict FIT boundary "
            f"{STRICT_FIT_CUTOFF_ISO} (sealed holdout 2026-10-02..2026-10-15 excluded)"
        )
    return parsed.isoformat()


def _is_valid_iso_date_le(raw: str, cutoff_iso: str) -> bool:
    """Return True iff `raw` is a valid YYYY-MM-DD calendar date <= `cutoff_iso`."""
    if not _ISO_DATE_STRICT_RE.match(raw):
        return False
    try:
        parsed = date.fromisoformat(raw)
        cutoff_d = date.fromisoformat(cutoff_iso)
    except ValueError:
        return False
    return parsed <= cutoff_d


def _assert_strict_fit_frame(
    df: pl.DataFrame,
    *,
    cutoff_iso: str,
    label: str = "frame",
) -> None:
    """Fail closed if any timestamp or trade_date row in `df` exceeds strict FIT `cutoff_iso`."""
    eff_cutoff = _validate_strict_fit_cutoff(cutoff_iso)
    if df.height == 0:
        return
    cutoff_close_ns = disc.et_session_end_close_ns(eff_cutoff)
    for ts_col in ("t_close_ns", "t_ns"):
        if ts_col in df.columns:
            max_val = df.select(pl.col(ts_col).max()).item()
            if isinstance(max_val, int) and max_val > cutoff_close_ns:
                raise disc.PreWallViolationError(
                    f"FIT boundary violation in {label}: max {ts_col}={max_val} > "
                    f"strict FIT close cutoff {cutoff_close_ns} ({eff_cutoff} 20:00 ET)"
                )
    if "trade_date" in df.columns:
        for td in df["trade_date"].unique().to_list():
            if td is None:
                continue
            td_s = str(td).strip()
            if not _is_valid_iso_date_le(td_s, eff_cutoff):
                raise disc.PreWallViolationError(
                    f"FIT boundary violation in {label}: trade_date={td_s!r} > "
                    f"strict FIT cutoff {eff_cutoff}"
                )


class CorruptDuckDBEvidence(ValueError):
    """An optional local evidence file is demonstrably malformed."""


def is_corrupt_duckdb_error(path: Path, exc: BaseException) -> bool:
    import duckdb

    # Main-header checksum failures use the base Error, not IOException. Never
    # classify a BinderException, ParserException, etc. by its user-controlled text.
    if type(exc) is not duckdb.Error and not isinstance(exc, duckdb.IOException):
        return False
    if not path.is_file():
        return False
    try:
        with path.open("rb") as stream:
            header = stream.read(16)
            size = os.fstat(stream.fileno()).st_size
    except OSError:
        return False
    reason = str(exc).replace(f'"{path}"', '""').lower()
    if "not a valid duckdb database file" in reason:
        return header[8:12] != b"DUCK"
    if reason.removeprefix("io error: ").startswith(
        ("corrupt database file:", "checksum mismatch")
    ):
        return True
    # Match the exact local file, not a referenced WAL, spill or external file.
    short = re.fullmatch(
        r'IO Error: Could not read enough bytes from file "(.*)": '
        r"attempted to read (\d+) bytes from location (\d+)",
        str(exc),
        re.DOTALL,
    )
    return bool(
        isinstance(exc, duckdb.IOException)
        and header
        and short
        and Path(short[1]) == path
        and int(short[2]) + int(short[3]) > size
    )


@contextmanager
def optional_duckdb_evidence(path: Path) -> Generator[None]:
    """Classify open AND query errors; metadata-only queries may never touch the torn page."""
    import duckdb

    try:
        yield
        # All DuckDB file headers and storage blocks occupy whole 4 KiB sectors.
        if path.stat().st_size % 4096:
            raise CorruptDuckDBEvidence("incomplete DuckDB storage sector")
    except duckdb.Error as exc:
        if not is_corrupt_duckdb_error(path, exc):
            raise
        raise CorruptDuckDBEvidence(str(exc)) from exc


def _validate_duckdb_spill_directory(temp_dir: Path) -> None:
    try:
        temp_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=temp_dir, prefix="duckdb-spill-probe-") as probe:
            probe.write(b"\0")
    except OSError as exc:
        raise OSError(
            exc.errno, f"Cannot use DuckDB spill directory: {exc.strerror}", str(temp_dir)
        ) from exc


def paper_lane_duckdb_config() -> dict[str, str]:
    """Match open_bounded_duckdb defaults, including DuckDB's native spill path when unset."""
    from tier0_sota.live.paper_farm import duckdb_connect_config

    spill = os.environ.get("DUCKDB_TEMP_DIRECTORY", "").strip()
    if spill:
        _validate_duckdb_spill_directory(Path(spill))
    return duckdb_connect_config(max_threads=4)


def duckdb_runtime_config(
    *,
    default_threads: int = 4,
    default_memory_limit: str = "2GB",
    preserve_insertion_order: bool = False,
) -> dict[str, str | int | bool]:
    """Use bounded research settings and fail closed if the spill directory is unavailable."""
    temp_dir = Path(
        os.environ.get("DUCKDB_TEMP_DIRECTORY", "").strip() or Path.home() / ".cache" / "duckdb-tmp"
    )
    _validate_duckdb_spill_directory(temp_dir)
    return {
        "threads": disc._env_positive_int(
            "TIER0_DUCKDB_THREADS", min(16, max(1, default_threads)), max_val=16
        ),
        "memory_limit": os.environ.get("TIER0_DUCKDB_MEMORY_LIMIT", "").strip()
        or default_memory_limit,
        "temp_directory": str(temp_dir),
        "preserve_insertion_order": preserve_insertion_order,
    }


def study_thread_count(value: str | int | None) -> int:
    """Interpret model/env settings without passing an all-core sentinel to a GBDT runtime."""
    try:
        count = int(value) if value is not None else 4
    except ValueError:
        return 4
    return min(count, 16) if count > 0 else 4


def lgbm_shap_contributions(model: Any, sample: np.ndarray, threads: int) -> np.ndarray:
    """Native exact TreeSHAP for a regressor: one column per feature, then the base value."""
    return np.asarray(model.booster_.predict(sample, pred_contrib=True, num_threads=threads))


_WORKER_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TOKIO_WORKER_THREADS",
    "TIER0_DUCKDB_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def configure_worker_thread_limits(threads: int = 1) -> None:
    """Override workstation defaults, including when invoked as a spawn pool initializer."""
    limit = str(max(1, threads))
    for key in _WORKER_THREAD_VARS:
        os.environ[key] = limit


@contextmanager
def study_pool_environment() -> Generator[None]:
    """Spawn imports NumPy before invoking the initializer; cap the inherited env as well."""
    previous = {key: os.environ.get(key) for key in _WORKER_THREAD_VARS}
    try:
        configure_worker_thread_limits()
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@lru_cache(maxsize=1)
def _cpcv() -> Any:
    """skfolio CPCV with >= MIN_CPCV_SAMPLES OOS paths (8 folds / 3 test -> 56 splits, 21 paths)."""
    from skfolio.model_selection import CombinatorialPurgedCV

    cv = CombinatorialPurgedCV(
        n_folds=CPCV_N_FOLDS,
        n_test_folds=CPCV_N_TEST_FOLDS,
        purged_size=CPCV_PURGED_SIZE,
        embargo_size=CPCV_EMBARGO_SIZE,
    )
    if int(cv.n_test_paths) < MIN_CPCV_SAMPLES:
        raise ValueError(
            f"CPCV must produce >= {MIN_CPCV_SAMPLES} OOS paths, got {int(cv.n_test_paths)}"
        )
    return cv


@lru_cache(maxsize=1)
def cpcv_min_samples() -> int:
    """Smallest sample count upstream skfolio CPCV accepts for all >= 16 OOS paths."""
    cv = _cpcv()
    for n_obs in range(MIN_CPCV_SAMPLES, 100_000):
        try:
            list(cv.split(np.zeros((n_obs, 1))))
        except ValueError:
            continue
        return n_obs
    raise RuntimeError("skfolio CPCV rejected every sample size up to 100_000")


def hlz_t_hurdle(n_trials_total: int) -> float:
    """Project HLZ-inspired one-sided Bonferroni normal critical value for cumulative trials."""
    # Platform-independent evaluation (bit-identical on every OS/CPU). Imported lazily so
    # importing research keeps provenance's DuckDB dependency out of sys.modules (ADR-0026).
    from tier0_sota.provenance import hlz_t_hurdle_exact

    return hlz_t_hurdle_exact(n_trials_total)


def _build_intp_order_latency_array(
    t0_ns: int,
    t_end_ns: int,
    *,
    entry_latency_ns: int = 100_000,
    resp_latency_ns: int = 100_000,
    latency_profile_ns: Sequence[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Build a valid 32-byte hftbacktest `order_latency_dtype` array for `intp_order_latency`."""
    from hftbacktest.data.utils.feed_order_latency import order_latency_dtype

    t0 = int(t0_ns)
    t1 = max(t0 + 1, int(t_end_ns))
    if latency_profile_ns:
        n_pts = max(2, len(latency_profile_ns))
        pts = list(latency_profile_ns)
        if len(pts) == 1:
            pts.append(pts[0])
    else:
        e_ns = max(0, int(entry_latency_ns))
        r_ns = max(0, int(resp_latency_ns))
        # Modulate slightly across the session window (1.0x -> 1.15x -> 1.0x) to exercise
        # empirical interpolated order latency while preserving strictly non-negative latencies.
        pts = [
            (e_ns, r_ns),
            (int(round(e_ns * 1.15)), int(round(r_ns * 1.15))),
            (e_ns, r_ns),
        ]
        n_pts = len(pts)

    arr = np.zeros(n_pts, dtype=order_latency_dtype)
    span = max(1, t1 - t0)
    for i, (e_lat, r_lat) in enumerate(pts):
        req_ts = t0 + int(span * i / max(1, n_pts - 1))
        e_i = max(0, int(e_lat))
        r_i = max(0, int(r_lat))
        arr[i]["req_ts"] = req_ts
        arr[i]["exch_ts"] = req_ts + e_i
        arr[i]["resp_ts"] = req_ts + e_i + r_i
        arr[i]["_padding"] = 0
    return np.ascontiguousarray(arr)


HFTBACKTEST_END_OF_DATA_RC: int = 1
HFTBACKTEST_EXCHANGE_MODELS: tuple[str, ...] = ("NoPartialFillExchange", "PartialFillExchange")
GATE1_REPLAY_STAGES: tuple[str, ...] = ("initial_elapse", "order_submission", "final_elapse")
_GATE1_STAGE_RC_KEYS: tuple[tuple[str, str], ...] = (
    ("initial_elapse", "initial_elapse_rc"),
    ("order_submission", "order_submit_rc"),
    ("final_elapse", "final_elapse_rc"),
)
# R6 F1/F3: per-order direction and the caller's decision time, required alongside
# `GATE1_ORDER_EVIDENCE_KEYS` (single-order results and `order_receipts` carry both).
GATE1_ORDER_BINDING_KEYS: tuple[str, ...] = ("side", "entry_ts_ns", "clock_after_order_submit_ns")
# R7 P1-3: strict builtin-bool submission/fill evidence required on every order receipt.
GATE1_ORDER_SUBMISSION_KEYS: tuple[str, ...] = ("passive_order_submitted", "passive_filled")
# R8 P1-2: affirmative, unrounded cumulative executed quantity required on every order receipt.
GATE1_ORDER_EXECUTION_KEYS: tuple[str, ...] = ("exec_qty",)
# R8 P2-3: endpoint-derived reasons that a different requested horizon explains; primary
# stage/evidence failures keep precedence over `order_horizon_mismatch`.
_GATE1_ENDPOINT_DERIVED_REASONS: frozenset[str] = frozenset(
    {"requested_endpoint_mismatch", "shortened_horizon"}
)
GATE1_ORDER_EVIDENCE_KEYS: tuple[str, ...] = (
    "markout_horizon_ns",
    "horizon_start_ts_ns",
    "requested_horizon_end_ns",
    "replay_clock_end_ns",
    "initial_elapse_rc",
    "order_submit_rc",
    "final_elapse_rc",
    "horizon_best_bid",
    "horizon_best_ask",
    "exchange_model",
)
Gate1IneligibleReason = Literal[
    "missing_replay_evidence",
    "entry_outside_tape",
    "unknown_exchange_model",
    "no_markout_horizon_requested",
    "invalid_markout_horizon",
    "missing_return_code:initial_elapse",
    "missing_return_code:order_submission",
    "missing_return_code:final_elapse",
    "end_of_data:initial_elapse",
    "end_of_data:final_elapse",
    "engine_error:initial_elapse",
    "engine_error:order_submission",
    "engine_error:final_elapse",
    "missing_replay_clock",
    "requested_endpoint_mismatch",
    "shortened_horizon",
    "invalid_horizon_book",
    "order_receipt_count_mismatch",
    "order_horizon_mismatch",
    "order_exchange_model_mismatch",
    "order_receipt_fill_mismatch",
]
# Closed, importable reason vocabulary of `verify_gate1_fixed_horizon_eligibility`.
GATE1_INELIGIBLE_REASONS: tuple[Gate1IneligibleReason, ...] = get_args(Gate1IneligibleReason)


# R9 P1-2 / R10 P1-2: every recognised spelling of the order's requested size. Each one present
# must be a valid quantity and all present spellings must agree (the Rust wrapper emits `qty`).
GATE1_REQUESTED_QTY_KEYS: tuple[str, ...] = ("qty", "order_qty", "requested_qty")
# R10 P1-2/P2-1: quantity fields validated together whenever present on a receipt.
GATE1_ORDER_QUANTITY_KEYS: tuple[str, ...] = (*GATE1_REQUESTED_QTY_KEYS, "fill_ratio")


def _gate1_quantity(val: Any) -> float | None:
    """R10 P2-1: a finite real quantity as a Python float, else `None`.

    Accepts built-in `int`/`float`, `Decimal` and finite NumPy scalars of real numeric kind
    (`i`/`u`/`f`, programmatic receipts); rejects `bool`/`numpy.bool_`, NumPy durations/datetimes
    and other kinds, strings, `None`, other types and NaN/inf.
    """
    if isinstance(val, np.generic):
        # R11 P1-2: only real numeric NumPy kinds (signed, unsigned, floating). `timedelta64` is
        # an `np.integer` subclass but a duration ("m"), never a quantity; datetime ("M"), bool
        # ("b"), complex, string and object scalars are rejected before any float conversion.
        if val.dtype.kind not in ("i", "u", "f"):
            return None
    elif isinstance(val, bool) or not isinstance(val, (int, float, Decimal)):
        return None
    try:
        out = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    return out if math.isfinite(out) else None


def _gate1_quantity_mismatch(evidence: Mapping[str, Any]) -> bool:
    """R9/R10 P1-2: optional requested size and `fill_ratio` must reconcile with `exec_qty`.

    Compact receipts may omit the requested size (`GATE1_REQUESTED_QTY_KEYS`) and `fill_ratio`;
    whenever present they are validated together: every requested-size spelling is a finite real
    `> 0` and all present spellings agree; `0 <= exec_qty <= requested`; and `fill_ratio` is a
    finite real in `[0, 1]` that is positive exactly when `exec_qty` is and equals the unrounded
    `exec_qty / requested` when a requested size is recorded. Finite NumPy scalars are accepted
    (R10 P2-1); `bool`, strings, `None` and non-finite values never are.
    """
    exec_f = _gate1_quantity(evidence.get("exec_qty"))
    if exec_f is None or exec_f < 0.0:
        return True
    qty_f: float | None = None
    for key in GATE1_REQUESTED_QTY_KEYS:
        if key not in evidence:
            continue
        requested = _gate1_quantity(evidence[key])
        if requested is None or requested <= 0.0:
            return True
        if qty_f is not None and not math.isclose(requested, qty_f, rel_tol=1e-9, abs_tol=0.0):
            return True
        qty_f = requested if qty_f is None else qty_f
    if (
        qty_f is not None
        and exec_f > qty_f
        and not math.isclose(exec_f, qty_f, rel_tol=1e-9, abs_tol=0.0)
    ):
        return True
    if "fill_ratio" in evidence:
        ratio = _gate1_quantity(evidence["fill_ratio"])
        if ratio is None or not 0.0 <= ratio <= 1.0:
            return True
        if (ratio > 0.0) is not (exec_f > 0.0):
            return True
        if qty_f is not None and not math.isclose(
            ratio, min(1.0, exec_f / qty_f), rel_tol=1e-6, abs_tol=1e-9
        ):
            return True
    return False


def _order_gate1_ineligibility(evidence: Any) -> Gate1IneligibleReason | None:
    """Return the first fixed-horizon Gate-1 ineligibility reason for one replayed order."""
    if not isinstance(evidence, Mapping):
        return "missing_replay_evidence"
    if evidence.get("entry_outside_tape") is True:
        return "entry_outside_tape"
    for key in GATE1_ORDER_EVIDENCE_KEYS:
        if key not in evidence and not key.endswith("_rc"):
            return "missing_replay_evidence"
    # R6 F1: every order must carry its own direction.
    if evidence.get("side") not in ("BUY", "SELL"):
        return "missing_replay_evidence"
    if evidence["exchange_model"] not in HFTBACKTEST_EXCHANGE_MODELS:
        return "unknown_exchange_model"
    horizon = evidence["markout_horizon_ns"]
    if horizon is None:
        return "no_markout_horizon_requested"
    if not _is_strict_int(horizon) or int(horizon) < 1:
        return "invalid_markout_horizon"
    # R6 F3: a fixed horizon is anchored to the caller's actual decision time.
    if not _is_strict_int(evidence.get("entry_ts_ns")):
        return "missing_replay_evidence"
    codes: list[tuple[str, int]] = []
    for stage, key in _GATE1_STAGE_RC_KEYS:
        rc = evidence.get(key)
        if not _is_strict_int(rc):
            if stage == "initial_elapse":
                return "missing_return_code:initial_elapse"
            if stage == "order_submission":
                return "missing_return_code:order_submission"
            return "missing_return_code:final_elapse"
        codes.append((stage, int(rc)))
    for stage, rc in codes:
        if rc == 0:
            continue
        if rc == HFTBACKTEST_END_OF_DATA_RC and stage == "initial_elapse":
            return "end_of_data:initial_elapse"
        if rc == HFTBACKTEST_END_OF_DATA_RC and stage == "final_elapse":
            return "end_of_data:final_elapse"
        if stage == "initial_elapse":
            return "engine_error:initial_elapse"
        if stage == "order_submission":
            return "engine_error:order_submission"
        return "engine_error:final_elapse"
    start_ts = evidence["horizon_start_ts_ns"]
    req_end = evidence["requested_horizon_end_ns"]
    clock_end = evidence["replay_clock_end_ns"]
    if not (_is_strict_int(start_ts) and _is_strict_int(req_end) and _is_strict_int(clock_end)):
        return "missing_replay_clock"
    # R6 F3: the horizon origin is the caller's actual decision time (`entry_ts_ns`).
    if int(start_ts) != int(evidence["entry_ts_ns"]) or int(req_end) != int(start_ts) + int(
        horizon
    ):
        return "requested_endpoint_mismatch"
    if int(clock_end) < int(req_end):
        return "shortened_horizon"
    # R6 F3: a replay whose synchronous order-submission acknowledgement already advanced the
    # clock past the requested endpoint can only observe a LATER book -> never eligible.
    sub_clock = evidence.get("clock_after_order_submit_ns")
    if not _is_strict_int(sub_clock):
        return "missing_replay_clock"
    if int(sub_clock) > int(req_end):
        return "requested_endpoint_mismatch"
    # R8 P1-1: strict causal order entry <= initial clock (if recorded) <= ack <= endpoint; an
    # order acknowledged (or the engine positioned) before the declared decision is never eligible.
    init_clock = evidence.get("clock_after_initial_elapse_ns")
    entry = int(evidence["entry_ts_ns"])
    if int(sub_clock) < entry:
        return "requested_endpoint_mismatch"
    if init_clock is not None and (
        not _is_strict_int(init_clock) or not (entry <= int(init_clock) <= int(sub_clock))
    ):
        return "requested_endpoint_mismatch"
    # R7 P1-1: the book is sampled at EXACTLY the requested endpoint; a later final clock (even
    # +1 ns) may observe a quote that only arrived after the label and is never eligible.
    if int(clock_end) != int(req_end):
        return "requested_endpoint_mismatch"
    # R7 P1-5: the requested label endpoint (and therefore the decision time, the submission
    # acknowledgement and the replay clock, all <= it above) must lie within the pre-wall cutoff.
    if int(req_end) > disc.DISCOVERY_WALL_UTC_NS:
        return "requested_endpoint_mismatch"
    bid, ask = evidence["horizon_best_bid"], evidence["horizon_best_ask"]
    if not (_is_finite_real(bid) and _is_finite_real(ask)):
        return "invalid_horizon_book"
    if not (0.0 < float(bid) <= float(ask)):
        return "invalid_horizon_book"
    # R7 P1-3: strict submission/fill evidence. With all three engine calls returning 0 the order
    # WAS submitted, so `passive_order_submitted` must be exactly True (a filled order denying its
    # submission, or an unfilled order denying an rc=0 submission, is contradictory evidence).
    submitted, filled = evidence.get("passive_order_submitted"), evidence.get("passive_filled")
    if not isinstance(submitted, bool) or not isinstance(filled, bool):
        return "missing_replay_evidence"
    if submitted is not True:
        return "order_receipt_fill_mismatch"
    # R8 P1-2: a fill must be backed by finite, positive, unrounded executed quantity and an
    # unfilled order must have executed nothing (`GATE1_ORDER_EXECUTION_KEYS`).
    executed = _gate1_quantity(evidence.get("exec_qty"))
    if executed is None or executed < 0.0:
        return "order_receipt_fill_mismatch"
    if filled is not (executed > 0.0):
        return "order_receipt_fill_mismatch"
    # R9 P1-2: requested quantity / fill ratio, whenever recorded, agree with the execution.
    if _gate1_quantity_mismatch(evidence):
        return "order_receipt_fill_mismatch"
    # R6 F2: a single-order result describes exactly one order (0 or 1 fill).
    if "passive_fills" in evidence:
        raw_fills = evidence["passive_fills"]
        if not _is_strict_int(raw_fills) or int(raw_fills) != int(filled):
            return "order_receipt_fill_mismatch"
    return None


def verify_gate1_fixed_horizon_eligibility(
    receipt: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> tuple[bool, Gate1IneligibleReason | None]:
    """Shared fail-closed Gate-1 fixed-horizon eligibility verifier (ADR-0016, MASTER R5 ruling).

    Pure function of its argument (no file, environment or default reads; never raises on
    malformed or missing evidence). Accepts:

    - a single-order result of `evaluate_hftbacktest_queue_markout`;
    - a sequence of such per-order results (set verdict); or
    - an aggregate result of `evaluate_hftbacktest_multi_order_markout` (its per-order evidence
      lives in `order_receipts`; counts must match `orders_evaluated` and `passive_fills`).

    Set rule: the set is eligible only when it is non-empty and EVERY order -- filled or
    unfilled -- is eligible with the same horizon and exchange model; the first ineligible order's
    reason is returned. Per order, eligibility is re-derived from primary replay evidence (never
    from summary flags) and requires:

    1. a prespecified markout horizon (`markout_horizon_ns >= 1`; no-horizon end-of-tape
       diagnostics are always ineligible with `no_markout_horizon_requested`);
    2. all three hftbacktest calls (initial `elapse()`, order submission, final `elapse()`)
       recorded and returning `0` (`1` from an `elapse()` is end-of-data, any other non-zero
       code -- including `14` -- is an engine error at that stage);
    3. the replay clock sitting EXACTLY at the originally requested endpoint
       (`replay_clock_end_ns == requested_horizon_end_ns == horizon_start_ts_ns + horizon`,
       where `horizon_start_ts_ns` is the caller's `entry_ts_ns` when supplied): a shortened
       window is `shortened_horizon` even when the final `elapse()` returned `0`, and a later
       clock (R7 P1-1) or an endpoint past the pre-wall cutoff (R7 P1-5) is
       `requested_endpoint_mismatch`;
    4. a valid two-sided book at that point (finite `0 < best_bid <= best_ask`); and
    5. a recorded exchange model in `HFTBACKTEST_EXCHANGE_MODELS` (either model is eligible);
    6. (R6) its own `side` (`BUY`/`SELL`) equal to the aggregate's/set's side, the caller's
       `entry_ts_ns` equal to `horizon_start_ts_ns`, a recorded `clock_after_order_submit_ns`
       not past the requested endpoint (else `requested_endpoint_mismatch`: the book could only
       be sampled later), and, for a single-order
       result, `passive_fills == int(passive_filled)` (`order_receipt_fill_mismatch`);
    7. (R7 P1-3) builtin-bool `passive_order_submitted`/`passive_filled`
       (`GATE1_ORDER_SUBMISSION_KEYS`, else `missing_replay_evidence`) with
       `passive_order_submitted is True` for every order whose three calls returned 0 (else
       `order_receipt_fill_mismatch`). In a set, an order with a different valid horizon is
       reported as `order_horizon_mismatch` before its own endpoint-level reason.

    Returns `(True, None)` or `(False, reason)` with `reason` from the closed vocabulary
    `GATE1_INELIGIBLE_REASONS` (`Gate1IneligibleReason`); both elements are builtin types.
    """
    if isinstance(receipt, Mapping):
        if "order_receipts" not in receipt:
            reason = _order_gate1_ineligibility(receipt)
            return reason is None, reason
        orders: Any = receipt["order_receipts"]
        n_eval = receipt.get("orders_evaluated")
        if (
            not isinstance(orders, Sequence)
            or isinstance(orders, (str, bytes))
            or not _is_strict_int(n_eval)
            or int(n_eval) != len(orders)
        ):
            return False, "order_receipt_count_mismatch"
        horizon, exch = receipt.get("markout_horizon_ns"), receipt.get("exchange_model")
        side: Any = receipt.get("side")
        expected_fills: Any = receipt.get("passive_fills")
    elif isinstance(receipt, Sequence) and not isinstance(receipt, (str, bytes)):
        orders = receipt
        first = orders[0] if orders and isinstance(orders[0], Mapping) else {}
        horizon, exch = first.get("markout_horizon_ns"), first.get("exchange_model")
        side = first.get("side")
        expected_fills = None
    else:
        return False, "missing_replay_evidence"
    if not orders:
        return False, "missing_replay_evidence"
    fills_sum = 0
    for evidence in orders:
        reason = _order_gate1_ineligibility(evidence)
        # An order requesting a different (valid) horizon than the set cannot share the set's
        # endpoint: that root cause is reported before an endpoint-derived reason, while primary
        # stage/evidence failures (engine error, end of data, missing codes ...) keep precedence
        # (R8 P2-3).
        if isinstance(evidence, Mapping) and (
            reason is None or reason in _GATE1_ENDPOINT_DERIVED_REASONS
        ):
            o_h = evidence.get("markout_horizon_ns")
            if (
                _is_strict_int(o_h)
                and int(o_h) >= 1
                and _is_strict_int(horizon)
                and int(o_h) != int(horizon)
            ):
                return False, "order_horizon_mismatch"
        if reason is not None:
            return False, reason
        if evidence["markout_horizon_ns"] != horizon:
            return False, "order_horizon_mismatch"
        if evidence["exchange_model"] != exch:
            return False, "order_exchange_model_mismatch"
        # R6 F1: every nested order must state the same direction as the aggregate/set.
        if evidence["side"] != side:
            return False, "missing_replay_evidence"
        filled = evidence.get("passive_filled")
        if not isinstance(filled, bool):
            return False, "missing_replay_evidence"
        fills_sum += int(filled)
    if isinstance(receipt, Mapping) and (
        not _is_strict_int(expected_fills) or int(expected_fills) != fills_sum
    ):
        return False, "order_receipt_fill_mismatch"
    return True, None


def _single_order_replay_audit(
    *,
    horizon_ns: int | None,
    horizon_start_ts_ns: int | None,
    replay_clock_end_ns: int | None,
    clock_after_initial_elapse_ns: int | None,
    clock_after_order_submit_ns: int | None,
    initial_elapse_rc: int | None,
    order_submit_rc: int | None,
    final_elapse_rc: int | None,
    horizon_best_bid: float | None,
    horizon_best_ask: float | None,
    exchange_model: str,
    side: str,
    entry_ts_ns: int | None,
    passive_order_submitted: bool,
    passive_filled: bool,
    exec_qty: float = 0.0,
    entry_outside_tape: bool = False,
) -> dict[str, Any]:
    """Record the three-call return codes, clocks, failing stage, requested endpoint & book."""
    requested_end = (
        int(horizon_start_ts_ns) + int(horizon_ns)
        if horizon_ns is not None and horizon_start_ts_ns is not None
        else None
    )
    evidence: dict[str, Any] = {
        "side": side,
        "entry_ts_ns": int(entry_ts_ns) if entry_ts_ns is not None else None,
        "markout_horizon_ns": int(horizon_ns) if horizon_ns is not None else None,
        "horizon_start_ts_ns": horizon_start_ts_ns,
        "requested_horizon_end_ns": requested_end,
        "replay_clock_end_ns": replay_clock_end_ns,
        "clock_after_initial_elapse_ns": clock_after_initial_elapse_ns,
        "clock_after_order_submit_ns": clock_after_order_submit_ns,
        "initial_elapse_rc": initial_elapse_rc,
        "order_submit_rc": order_submit_rc,
        "final_elapse_rc": final_elapse_rc,
        "horizon_best_bid": horizon_best_bid,
        "horizon_best_ask": horizon_best_ask,
        "exchange_model": exchange_model,
        "entry_outside_tape": bool(entry_outside_tape),
        "passive_order_submitted": bool(passive_order_submitted),
        "passive_filled": bool(passive_filled),
        "exec_qty": float(exec_qty),
    }
    failing_stage: str | None = None
    end_of_data = False
    engine_error = False
    for stage, rc in (
        ("initial_elapse", initial_elapse_rc),
        ("order_submission", order_submit_rc),
        ("final_elapse", final_elapse_rc),
    ):
        if rc is None or rc == 0:
            continue
        failing_stage = failing_stage or stage
        if rc == HFTBACKTEST_END_OF_DATA_RC and stage != "order_submission":
            end_of_data = True
        else:
            engine_error = True
    reason = _order_gate1_ineligibility(evidence)
    return evidence | {
        "failing_stage": failing_stage,
        "end_of_data": end_of_data,
        "engine_error": engine_error,
        "horizon_reached": bool(
            requested_end is not None
            and replay_clock_end_ns is not None
            and replay_clock_end_ns >= requested_end
        ),
        "gate1_eligible": reason is None,
        "gate1_ineligible_reason": reason,
    }


_LOSSLESS_T_NS_DTYPES: tuple[Any, ...] = (pl.Int64, pl.UInt64)


def _lossless_prewall_t_ns(df: pl.DataFrame, *, frame: str) -> pl.DataFrame:
    """R6 F9: strict lossless `t_ns` dtype allowlist + exact pre-wall check before any replay.

    Accepts `Int64`, `UInt64` or `Datetime("ns")` (converted to integer ns); every other dtype,
    including `Float32`/`Float64`, is rejected with `ValueError` before conversion or engine/asset
    construction. The maximum is always checked against the wall as an exact Python integer.
    """
    if "t_ns" not in df.columns:
        raise ValueError(f"{frame} is missing the required 't_ns' column")
    dtype = df.schema["t_ns"]
    if isinstance(dtype, pl.Datetime):
        if dtype.time_unit != "ns":
            raise ValueError(f"{frame}.t_ns Datetime must use 'ns' precision, got {dtype!r}")
        df = df.with_columns(pl.col("t_ns").dt.epoch("ns").alias("t_ns"))
    elif dtype not in _LOSSLESS_T_NS_DTYPES:
        raise ValueError(
            f"{frame}.t_ns must be a lossless Int64/UInt64/Datetime('ns') timestamp, got {dtype!r}"
        )
    if df["t_ns"].null_count() > 0:
        raise ValueError(f"{frame}.t_ns contains null timestamps")
    mx = df.select(pl.col("t_ns").max()).item()
    if mx is not None:
        assert_pre_wall_ns(int(mx))
        # R7 P1-5: every row becomes locally observable at `t_ns + FEED_LATENCY_NS`; the latest
        # local availability time must also be within the pre-wall cutoff.
        assert_pre_wall_ns(int(mx) + FEED_LATENCY_NS)
    return df


def _require_positive_qty(qty: Any) -> float:
    """R8 P1-2: a replayed passive order must request a finite, positive quantity."""
    if not _is_finite_real(qty) or float(qty) <= 0.0:
        raise ValueError(f"qty must be a finite positive real quantity, got {qty!r}")
    return float(qty)


def _assert_prewall_request(entry_ts_ns: int | None, horizon_ns: int | None) -> None:
    """R7 P1-5: the decision time and requested label endpoint must be pre-wall (before replay)."""
    if entry_ts_ns is None:
        return
    assert_pre_wall_ns(int(entry_ts_ns))
    if horizon_ns is not None:
        assert_pre_wall_ns(int(entry_ts_ns) + int(horizon_ns))


def evaluate_hftbacktest_queue_markout(
    quotes_df: pl.DataFrame,
    trades_df: pl.DataFrame,
    *,
    symbol: str,
    side: str = "BUY",
    qty: float = 1.0,
    entry_ts_ns: int | None = None,
    horizon_ns: int | None = None,
    maker_fee_rate: float = 0.0,
    taker_fee_rate: float = 0.0004,
    queue_model: Literal["risk_adverse", "power_prob", "log_prob"] = "risk_adverse",
    prob_queue_power: float = 2.0,
    partial_fill: bool = False,
    order_entry_latency_ns: int = 100_000,
    order_resp_latency_ns: int = 100_000,
    use_intp_order_latency: bool = True,
    latency_profile_ns: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Run Rust hftbacktest RiskAdverse/ProbQueueModel passive GTX limit markout on pre-wall L1."""
    import hftbacktest as hft

    # R9 NB-1: pinned upstream `Status::PartiallyFilled` (a live order with a partial execution;
    # its `exec_qty` is the LAST execution, `qty - leaves_qty` the cumulative one), imported lazily
    # with the engine so ADR-0026 cold imports stay free of `hftbacktest`.
    from hftbacktest.order import PARTIALLY_FILLED

    if side not in ("BUY", "SELL"):
        raise ValueError(f"Unsupported side {side!r}; expected 'BUY' or 'SELL'")
    if queue_model not in ("risk_adverse", "power_prob", "log_prob"):
        raise ValueError(f"Unsupported queue_model {queue_model!r}")
    qty = _require_positive_qty(qty)
    if quotes_df.is_empty() or trades_df.is_empty():
        raise ValueError("quotes_df and trades_df must be non-empty")
    q_s = _lossless_prewall_t_ns(quotes_df, frame="quotes_df").sort("t_ns")
    t_s = _lossless_prewall_t_ns(trades_df, frame="trades_df").sort("t_ns")
    _assert_prewall_request(entry_ts_ns, horizon_ns)
    q_ts, bp, bs, ap, as_ = (q_s[col].to_numpy() for col in ("t_ns", "bp", "bs", "ap", "as"))
    t_ts, tp, tq = (t_s[col].to_numpy() for col in ("t_ns", "p", "s"))
    nq, nt = q_s.height, t_s.height
    bchg, achg = np.flatnonzero(bp[1:] != bp[:-1]) + 1, np.flatnonzero(ap[1:] != ap[:-1]) + 1
    ev: Any = np.zeros(2 * nq + int(bchg.size) + int(achg.size) + nt, dtype=hft.event_dtype)
    evs, ets, lts, pxs, qts = ev["ev"], ev["exch_ts"], ev["local_ts"], ev["px"], ev["qty"]
    base, pos, l_q = hft.EXCH_EVENT | hft.LOCAL_EVENT, 0, q_ts + FEED_LATENCY_NS
    for eside, pxa, qta, chg in ((hft.BUY_EVENT, bp, bs, bchg), (hft.SELL_EVENT, ap, as_, achg)):
        kind = hft.DEPTH_EVENT | base | eside
        if nc := int(chg.size):
            sc = slice(pos, pos + nc)
            evs[sc], ets[sc], lts[sc], pxs[sc] = kind, q_ts[chg], l_q[chg], pxa[chg - 1]
            pos += nc
        sq = slice(pos, pos + nq)
        evs[sq], ets[sq], lts[sq], pxs[sq], qts[sq] = kind, q_ts, l_q, pxa, qta
        pos += nq
    qi = np.clip(np.searchsorted(q_ts, t_ts, side="right") - 1, 0, nq - 1)
    t_side = np.where(tp >= 0.5 * (bp[qi] + ap[qi]), hft.BUY_EVENT, hft.SELL_EVENT)
    evs[pos:], pxs[pos:], qts[pos:] = hft.TRADE_EVENT | base | t_side, tp, tq
    ets[pos:], lts[pos:] = t_ts, t_ts + FEED_LATENCY_NS
    ev = np.ascontiguousarray(ev[np.argsort(ets, kind="mergesort")])
    t0, t_end = int(ev[0]["local_ts"]), int(ev[-1]["local_ts"])
    qm_label = (
        "RiskAdverseQueueModel"
        if queue_model == "risk_adverse"
        else (
            f"PowerProbQueueModel(n={prob_queue_power:g})"
            if queue_model == "power_prob"
            else "LogProbQueueModel"
        )
    )
    exch_label = "PartialFillExchange" if partial_fill else "NoPartialFillExchange"
    lat_label = (
        f"IntpOrderLatency({int(order_entry_latency_ns)}ns/{int(order_resp_latency_ns)}ns)"
        if use_intp_order_latency or latency_profile_ns is not None
        else f"ConstantLatency({int(order_entry_latency_ns)}ns/{int(order_resp_latency_ns)}ns)"
    )
    out: dict[str, Any] = {
        "symbol": symbol.upper(),
        "side": side,
        "qty": float(qty),
        "events_replayed": len(ev),
        "queue_model": qm_label,
        "exchange_model": exch_label,
        "latency_model": lat_label,
        "entry_ts_ns": entry_ts_ns,
        "markout_horizon_ns": int(horizon_ns) if horizon_ns is not None else None,
        "maker_fee_rate": maker_fee_rate,
        "taker_fee_rate": taker_fee_rate,
    }
    if entry_ts_ns is not None and not (t0 <= entry_ts_ns < t_end):
        return (
            out
            | {
                "passive_filled": False,
                "passive_fills": 0,
                "passive_order_submitted": False,
                "partially_filled": False,
                "exec_qty": 0.0,
                "fill_ratio": 0.0,
                "fill_price": None,
                "markout_bps": None,
                "markout_bps_display": None,
                "markout_observable": False,
            }
            | _single_order_replay_audit(
                horizon_ns=horizon_ns,
                horizon_start_ts_ns=int(entry_ts_ns),
                replay_clock_end_ns=None,
                clock_after_initial_elapse_ns=None,
                clock_after_order_submit_ns=None,
                entry_outside_tape=True,
                initial_elapse_rc=None,
                order_submit_rc=None,
                final_elapse_rc=None,
                horizon_best_bid=None,
                horizon_best_ask=None,
                exchange_model=exch_label,
                side=side,
                entry_ts_ns=entry_ts_ns,
                passive_order_submitted=False,
                passive_filled=False,
            )
        )
    # R8 P1-1: the native clock starts at the first EXCHANGE timestamp (FEED_LATENCY_NS before the
    # first local arrival), so the initial elapse is measured from there and lands exactly on the
    # declared decision; no trade before the decision can fill an order placed at the decision.
    engine_start = int(ev[0]["exch_ts"])
    dflt_el = min(10**10, max(1, (t_end - t0) // 4))
    decision_ts = int(entry_ts_ns) if entry_ts_ns is not None else engine_start + dflt_el
    if entry_ts_ns is None:
        # R8 P2-2: an implicit decision and its fixed-horizon label are pre-wall checked before
        # any native asset is built.
        _assert_prewall_request(decision_ts, horizon_ns)
    tk = 0.0001 if float(np.min(bp)) < 1.0 else 0.01
    asset = hft.BacktestAsset().linear_asset(1.0).tick_size(tk).lot_size(1.0)
    if use_intp_order_latency or latency_profile_ns is not None:
        lat_arr = _build_intp_order_latency_array(
            t0,
            t_end,
            entry_latency_ns=order_entry_latency_ns,
            resp_latency_ns=order_resp_latency_ns,
            latency_profile_ns=latency_profile_ns,
        )
        asset = asset.intp_order_latency(lat_arr)
    else:
        asset = asset.constant_order_latency(
            max(0, int(order_entry_latency_ns)),
            max(0, int(order_resp_latency_ns)),
        )
    if queue_model == "risk_adverse":
        asset = asset.risk_adverse_queue_model()
    elif queue_model == "power_prob":
        asset = asset.power_prob_queue_model(float(prob_queue_power))
    else:
        asset = asset.log_prob_queue_model()
    asset = asset.partial_fill_exchange() if partial_fill else asset.no_partial_fill_exchange()
    asset = asset.trading_value_fee_model(maker_fee_rate, taker_fee_rate).data(ev)
    hbt = hft.HashMapMarketDepthBacktest([asset])
    try:
        # Three-call stage audit (initial elapse, order submission, final elapse). Every
        # return code is recorded separately; replay progress is never inferred from the input
        # length (`events_replayed`), which is fixed before the replay starts.
        init_rc = int(hbt.elapse(max(0, decision_ts - engine_start)))
        clock_init = int(hbt.current_timestamp)
        # The horizon is measured from the caller's decision time (`entry_ts_ns`), so the
        # originally requested endpoint is `entry_ts_ns + horizon_ns` (else the clock at decision).
        horizon_start = decision_ts
        d0, sfn = hbt.depth(0), hbt.submit_buy_order if side == "BUY" else hbt.submit_sell_order
        px0 = float(d0.best_bid if side == "BUY" else d0.best_ask)
        submit_rc: int | None = None
        if math.isfinite(px0) and px0 > 0.0:
            submit_rc = int(sfn(0, 1, px0, float(qty), hft.GTX, hft.LIMIT, True))
        sub_ok = bool(submit_rc == 0)
        submit_ts = int(hbt.current_timestamp)
        if horizon_ns is not None:
            # Fixed-horizon markout: elapse to the full requested endpoint (never clamp it to the
            # remaining tape) so a shortened window is observable against that endpoint. R7 P1-1:
            # when the acknowledgement already sits exactly on the endpoint, `elapse(0)` keeps the
            # clock there (a real engine call whose code is recorded) and the book reflects only
            # events locally available at the endpoint -- never a quote arriving 1 ns later.
            requested_end = horizon_start + int(horizon_ns)
            final_rc = int(hbt.elapse(max(0, requested_end - submit_ts)))
        else:
            final_rc = int(hbt.elapse(max(1, t_end - submit_ts)))
        clock_end = int(hbt.current_timestamp)
        dep, order = hbt.depth(0), hbt.orders(0).get(1)
        # R8 P1-2: cumulative, unrounded executed quantity (`qty - leaves_qty` on a live, filled or
        # cancelled order; never inferred from a FILLED status with nothing executed, and never
        # from an expired/rejected GTX order). Only positive execution is a fill.
        exec_qty = 0.0
        if order is not None and int(order.status) in (
            int(hft.NEW),
            int(hft.FILLED),
            int(hft.CANCELED),
            int(PARTIALLY_FILLED),
        ):
            cum = float(order.qty) - float(order.leaves_qty)
            exec_qty = cum if math.isfinite(cum) and cum > 0.0 else 0.0
        fully_filled = bool(
            order is not None and int(order.status) == int(hft.FILLED) and exec_qty > 0.0
        )
        filled = bool(exec_qty > 0.0)
        partial_filled = bool(filled and not fully_filled)
        fill_ratio = min(1.0, exec_qty / qty) if filled else 0.0
        raw_fpx = float(order.exec_price) if (filled and order is not None) else None
        fpx = round(raw_fpx, 4) if raw_fpx is not None else None
        ebid, eask = float(dep.best_bid), float(dep.best_ask)
        ebid_qty, eask_qty = float(dep.best_bid_qty), float(dep.best_ask_qty)
        book_observable = bool(
            math.isfinite(ebid)
            and math.isfinite(eask)
            and math.isfinite(ebid_qty)
            and math.isfinite(eask_qty)
            and ebid > 0.0
            and eask > 0.0
            and ebid <= eask
            and ebid_qty > 0.0
            and eask_qty > 0.0
        )
        audit = _single_order_replay_audit(
            horizon_ns=horizon_ns,
            horizon_start_ts_ns=horizon_start,
            replay_clock_end_ns=clock_end,
            clock_after_initial_elapse_ns=clock_init,
            clock_after_order_submit_ns=submit_ts,
            initial_elapse_rc=init_rc,
            order_submit_rc=submit_rc,
            final_elapse_rc=final_rc,
            horizon_best_bid=ebid if book_observable else None,
            horizon_best_ask=eask if book_observable else None,
            exchange_model=exch_label,
            side=side,
            entry_ts_ns=entry_ts_ns,
            passive_order_submitted=sub_ok,
            passive_filled=filled,
            exec_qty=exec_qty,
        )
        # A fixed-horizon markout is only observable when the replay truly reached the requested
        # endpoint with all three calls returning 0. No-horizon runs keep an end-of-tape markout
        # strictly as a diagnostic (never promotion-eligible).
        horizon_ok = horizon_ns is None or audit["gate1_eligible"] is True
        mbps: float | None = None
        markout_observable = False
        if filled and raw_fpx is not None and raw_fpx > 0.0 and book_observable and horizon_ok:
            emid = 0.5 * (ebid + eask)
            diff = (emid - raw_fpx) if side == "BUY" else (raw_fpx - emid)
            # P1-5: carry the raw, unrounded markout; rounding is display-only.
            cand_mbps = (diff / raw_fpx - maker_fee_rate) * 1e4
            if math.isfinite(cand_mbps):
                mbps = float(cand_mbps)
                markout_observable = True
        return (
            out
            | {
                "passive_order_submitted": sub_ok,
                "passive_filled": filled,
                "passive_fills": 1 if filled else 0,
                "partially_filled": partial_filled,
                "exec_qty": exec_qty,
                "fill_ratio": fill_ratio,
                "fill_price": fpx,
                "markout_bps": mbps,
                "markout_bps_display": round(mbps, 2) if mbps is not None else None,
                "markout_observable": markout_observable,
            }
            | audit
        )
    finally:
        hbt.close()


def evaluate_hftbacktest_multi_order_markout(
    slices: Sequence[
        tuple[str, pl.DataFrame, pl.DataFrame] | tuple[str, pl.DataFrame, pl.DataFrame, int | None]
    ]
    | None = None,
    *,
    quotes_df: pl.DataFrame | None = None,
    trades_df: pl.DataFrame | None = None,
    symbol: str | None = None,
    entry_timestamps_ns: Sequence[int] | None = None,
    side: str = "BUY",
    qty: float = 1.0,
    horizon_ns: int = 30_000_000_000,
    maker_fee_rate: float = 0.0,
    taker_fee_rate: float = 0.0004,
    include_prob_queue_sensitivity: bool = True,
    prob_queue_power: float = 2.0,
    partial_fill: bool = False,
    order_entry_latency_ns: int = 100_000,
    order_resp_latency_ns: int = 100_000,
    use_intp_order_latency: bool = True,
    include_latency_sensitivity: bool = True,
    latency_sweep_ns: Sequence[int] = (100_000, 1_000_000, 10_000_000),
) -> dict[str, Any]:
    """Replay multiple signal-conditioned passive GTX orders with a latency sweep.

    Defaults to `NoPartialFillExchange` (`partial_fill=False`, ADR-0016); pass
    `partial_fill=True` to select `PartialFillExchange` explicitly.
    """
    if side not in ("BUY", "SELL"):
        raise ValueError(f"Unsupported side {side!r}; expected 'BUY' or 'SELL'")
    qty = _require_positive_qty(qty)

    if slices is not None and entry_timestamps_ns is not None:
        # R10 P1-1: two explicit selections compete; never silently prefer one.
        raise ValueError("Provide either slices or entry_timestamps_ns, not both")
    tasks: list[tuple[str, pl.DataFrame, pl.DataFrame, int | None]] = []
    if slices is not None:
        # R7 P1-2: every explicitly supplied slice (including `[]` and slices with an empty quote
        # or trade frame) is kept 1-to-1 and in order; an empty slice becomes an ineligible
        # `entry_outside_tape` receipt instead of silently disappearing from the set.
        for item in slices:
            if len(item) == 4:
                sym_s, qdf, tdf, sig_ts_raw = item
                sig_ts = int(sig_ts_raw) if sig_ts_raw is not None else None
            elif len(item) == 3:
                sym_s, qdf, tdf = item
                sig_ts = None
            else:
                raise ValueError(f"Slice tuple must have length 3 or 4, got length {len(item)}")
            tasks.append((str(sym_s).upper(), qdf, tdf, sig_ts))
    elif quotes_df is not None and trades_df is not None:
        sym_u = str(symbol or "TEST").upper()
        # R8 P2-1: an empty frame (typed or untyped) carries no rows to validate or sort.
        q_s = (
            quotes_df
            if quotes_df.height == 0
            else _lossless_prewall_t_ns(quotes_df, frame="quotes_df").sort("t_ns")
        )
        t_s = (
            trades_df
            if trades_df.height == 0
            else _lossless_prewall_t_ns(trades_df, frame="trades_df").sort("t_ns")
        )
        cand_ts: list[int] = []
        if entry_timestamps_ns is not None:
            # R6 F4: an explicit request (including `[]`) is replayed 1-to-1 and in order;
            # out-of-tape entries are kept as `entry_outside_tape`, never dropped or replaced.
            cand_ts = [int(t) for t in entry_timestamps_ns]
        elif not q_s.is_empty() and not t_s.is_empty():
            t0_q = int(q_s["t_ns"][0]) + FEED_LATENCY_NS
            t1_q = int(q_s["t_ns"][-1]) + FEED_LATENCY_NS
            span = max(1, t1_q - t0_q)
            n_pts = min(20, max(1, t_s.height))
            cand_ts = [t0_q + int(span * (i + 1) / (n_pts + 2)) for i in range(n_pts)]
        for ts_e in cand_ts:
            tasks.append((sym_u, q_s, t_s, ts_e))
    else:
        raise ValueError("Provide either slices or (quotes_df, trades_df)")
    # R7 P1-5 / P2-3: batch-wide preflight BEFORE any engine work -- every frame's lossless dtype,
    # nulls, raw and feed-latency-shifted local pre-wall availability, and every requested
    # decision time and label endpoint -- so a later invalid slice never lets an earlier one run.
    checked: set[int] = set()
    for _sym, qdf, tdf, ts_e in tasks:
        for frame_name, frame in (("quotes_df", qdf), ("trades_df", tdf)):
            # R8 P2-1: an empty side (typed, untyped `pl.DataFrame()` or inferred-Null) yields an
            # `entry_outside_tape` receipt; every NON-empty counterpart is still fully preflighted.
            if frame.height == 0:
                continue
            if id(frame) not in checked:
                _lossless_prewall_t_ns(frame, frame=frame_name)
                checked.add(id(frame))
        _assert_prewall_request(ts_e, horizon_ns if ts_e is not None else None)

    signal_conditioned_cnt = sum(1 for _s, _q, _t, ts_e in tasks if ts_e is not None)
    # R11 P1-1: bind each order receipt to the exact replayed market-frame content.
    frame_digest: dict[int, str] = {}
    task_digests = [
        _l1_replay_input_sha256(
            sym_d,
            ts_d,
            frame_digest.setdefault(id(q_d), _l1_frame_sha256(q_d)),
            frame_digest.setdefault(id(t_d), _l1_frame_sha256(t_d)),
        )
        for sym_d, q_d, t_d, ts_d in tasks
    ]

    def _run_model(
        qm: Literal["risk_adverse", "power_prob"],
        *,
        entry_lat_ns: int = order_entry_latency_ns,
        resp_lat_ns: int = order_resp_latency_ns,
    ) -> dict[str, Any]:
        submitted = 0
        filled_cnt = 0
        partial_cnt = 0
        fill_ratios: list[float] = []
        markouts: list[float] = []
        events_total = 0
        order_receipts: list[dict[str, Any]] = []
        for task_i, (sym_t, qdf, tdf, ts_e) in enumerate(tasks):
            r: dict[str, Any]
            if qdf.is_empty() or tdf.is_empty():
                # R7 P1-2: no tape for this requested order -> fail-closed receipt, no engine run.
                r = _single_order_replay_audit(
                    horizon_ns=horizon_ns if ts_e is not None else None,
                    horizon_start_ts_ns=ts_e,
                    replay_clock_end_ns=None,
                    clock_after_initial_elapse_ns=None,
                    clock_after_order_submit_ns=None,
                    initial_elapse_rc=None,
                    order_submit_rc=None,
                    final_elapse_rc=None,
                    horizon_best_bid=None,
                    horizon_best_ask=None,
                    exchange_model=(
                        "PartialFillExchange" if partial_fill else "NoPartialFillExchange"
                    ),
                    side=side,
                    entry_ts_ns=ts_e,
                    passive_order_submitted=False,
                    passive_filled=False,
                    entry_outside_tape=True,
                ) | {"events_replayed": 0, "markout_observable": False, "markout_bps": None}
            else:
                r = evaluate_hftbacktest_queue_markout(
                    qdf,
                    tdf,
                    symbol=sym_t,
                    side=side,
                    qty=qty,
                    entry_ts_ns=ts_e,
                    horizon_ns=horizon_ns if ts_e is not None else None,
                    maker_fee_rate=maker_fee_rate,
                    taker_fee_rate=taker_fee_rate,
                    queue_model=qm,
                    prob_queue_power=prob_queue_power,
                    partial_fill=partial_fill,
                    order_entry_latency_ns=entry_lat_ns,
                    order_resp_latency_ns=resp_lat_ns,
                    use_intp_order_latency=use_intp_order_latency,
                )
            events_total += int(r.get("events_replayed", 0))
            order_receipts.append(
                {
                    "symbol": sym_t,
                    "side": r.get("side"),
                    "entry_ts_ns": r.get("entry_ts_ns"),
                    "entry_outside_tape": bool(r.get("entry_outside_tape") is True),
                    "clock_after_order_submit_ns": r.get("clock_after_order_submit_ns"),
                    "passive_order_submitted": bool(r.get("passive_order_submitted") is True),
                    "passive_filled": bool(r.get("passive_filled") is True),
                    "exec_qty": r.get("exec_qty"),
                    "clock_after_initial_elapse_ns": r.get("clock_after_initial_elapse_ns"),
                    "replay_input_sha256": task_digests[task_i],
                }
                | {k: r.get(k) for k in GATE1_ORDER_EVIDENCE_KEYS}
                | {
                    k: r.get(k)
                    for k in (
                        "failing_stage",
                        "end_of_data",
                        "engine_error",
                        "horizon_reached",
                        "gate1_eligible",
                        "gate1_ineligible_reason",
                    )
                }
            )
            if r.get("passive_order_submitted"):
                submitted += 1
            if r.get("passive_filled"):
                filled_cnt += 1
                if r.get("partially_filled"):
                    partial_cnt += 1
                fill_ratios.append(float(r.get("fill_ratio", 1.0)))
                raw_mk = r.get("markout_bps")
                if (
                    r.get("markout_observable") is True
                    and raw_mk is not None
                    and not isinstance(raw_mk, bool)
                    and math.isfinite(float(raw_mk))
                ):
                    markouts.append(float(raw_mk))
        markout_observable = bool(filled_cnt > 0 and len(markouts) == filled_cnt)
        # P1-5: aggregate raw, unrounded per-fill markouts; rounding is display-only.
        mean_mk: float | None = float(np.mean(markouts)) if markout_observable else None
        med_mk: float | None = float(np.median(markouts)) if markout_observable else None
        horizons = {o["markout_horizon_ns"] for o in order_receipts}
        reasons = [o["gate1_ineligible_reason"] for o in order_receipts]
        audit: dict[str, Any] = {
            "markout_horizon_ns": horizons.pop() if len(horizons) == 1 else None,
            "order_receipts": order_receipts,
            "orders_gate1_eligible": sum(1 for o in order_receipts if o["gate1_eligible"]),
            "engine_error_orders": sum(1 for o in order_receipts if o["engine_error"]),
            "end_of_data_orders": sum(1 for o in order_receipts if o["end_of_data"]),
            "missing_return_code_orders": sum(
                1 for rs in reasons if isinstance(rs, str) and rs.startswith("missing_return_code")
            ),
            "shortened_horizon_orders": sum(
                1
                for o in order_receipts
                if o["markout_horizon_ns"] is not None and o["horizon_reached"] is not True
            ),
            "invalid_horizon_book_orders": sum(
                1
                for o in order_receipts
                if o["markout_horizon_ns"] is not None
                and (o["horizon_best_bid"] is None or o["horizon_best_ask"] is None)
            ),
            "no_horizon_orders": sum(1 for o in order_receipts if o["markout_horizon_ns"] is None),
            "failing_stages": sorted(
                {o["failing_stage"] for o in order_receipts if o["failing_stage"] is not None}
            ),
        }
        exch_lbl = "PartialFillExchange" if partial_fill else "NoPartialFillExchange"
        g1_elig, g1_reason = verify_gate1_fixed_horizon_eligibility(
            audit
            | {
                "side": side,
                "orders_evaluated": len(tasks),
                "exchange_model": exch_lbl,
                "passive_fills": filled_cnt,
            }
        )
        return (
            {
                "side": side,
                "queue_model": (
                    "RiskAdverseQueueModel"
                    if qm == "risk_adverse"
                    else f"PowerProbQueueModel(n={prob_queue_power:g})"
                ),
                "exchange_model": exch_lbl,
                "latency_model": (
                    f"IntpOrderLatency({int(entry_lat_ns)}ns/{int(resp_lat_ns)}ns)"
                    if use_intp_order_latency
                    else f"ConstantLatency({int(entry_lat_ns)}ns/{int(resp_lat_ns)}ns)"
                ),
                "orders_evaluated": len(tasks),
                "signal_conditioned_orders": signal_conditioned_cnt,
                "passive_order_submitted": submitted > 0,
                "passive_orders_submitted": submitted,
                "passive_fills": filled_cnt,
                "passive_filled": filled_cnt,
                "partial_fills": partial_cnt,
                # R9 P2-1: unrounded decision ratios (a genuine 1/25,000 partial fill stays 4e-05).
                "mean_fill_ratio": float(np.mean(fill_ratios)) if fill_ratios else 0.0,
                "fill_rate": filled_cnt / submitted if submitted > 0 else 0.0,
                "markout_observable": markout_observable,
                "observable_markout_fills": len(markouts),
                "markout_bps": mean_mk,
                "mean_markout_bps": mean_mk,
                "median_markout_bps": med_mk,
                "mean_markout_bps_display": round(mean_mk, 3) if mean_mk is not None else None,
                "events_replayed": events_total,
            }
            | audit
            | {"gate1_eligible": g1_elig, "gate1_ineligible_reason": g1_reason}
        )

    primary = _run_model("risk_adverse")
    if include_prob_queue_sensitivity:
        primary["prob_queue_sensitivity"] = _run_model("power_prob")
    if include_latency_sensitivity and latency_sweep_ns:
        lat_sens: dict[str, dict[str, Any]] = {}
        for lat_ns in latency_sweep_ns:
            lv = max(0, int(lat_ns))
            rep_l = _run_model("risk_adverse", entry_lat_ns=lv, resp_lat_ns=lv)
            lat_sens[f"{lv}ns"] = {
                "latency_ns": lv,
                "latency_model": rep_l["latency_model"],
                "passive_orders_submitted": rep_l["passive_orders_submitted"],
                "passive_fills": rep_l["passive_fills"],
                "partial_fills": rep_l["partial_fills"],
                "fill_rate": rep_l["fill_rate"],
                "mean_markout_bps": rep_l["mean_markout_bps"],
                "median_markout_bps": rep_l["median_markout_bps"],
                "gate1_eligible": rep_l["gate1_eligible"],
                "gate1_ineligible_reason": rep_l["gate1_ineligible_reason"],
            }
        primary["latency_sensitivity"] = lat_sens
    return primary


def _complete_trial_panel(trial_returns: Sequence[np.ndarray]) -> list[np.ndarray] | None:
    """Every submitted arm, or None when any arm is thin, non-finite, constant or not one series.

    Dropping an unusable arm would compute PBO and trial variance over fewer trials than were run,
    and flattening a matrix would invent a trial that never traded in that order.
    """
    arms = [np.asarray(r, dtype=float) for r in trial_returns]
    if len(arms) < 2 or any(
        a.ndim != 1
        or a.size < MIN_CPCV_SAMPLES
        or not bool(np.all(np.isfinite(a)))
        or not float(np.std(a, ddof=1)) > 1e-12
        for a in arms
    ):
        return None
    return arms


def _compute_cpcv_pbo(trial_returns: Sequence[np.ndarray]) -> float | None:
    """PBO of arms whose rows already refer to the same dates; undefined for an incomplete panel."""
    arms = _complete_trial_panel(trial_returns)
    # Cutting arms to a common prefix would compare returns from different dates.
    if arms is None or len({a.size for a in arms}) != 1 or arms[0].size < cpcv_min_samples():
        return None
    return _cpcv_matrix_pbo(np.column_stack(arms), _verified_cpcv_splits(arms[0].size))


def _verified_cpcv_splits(n_rows: int) -> list[tuple[np.ndarray, list[np.ndarray]]]:
    """Upstream 8/3 CPCV splits, refused unless they are the complete set of disjoint splits.

    Every PBO and path count depends on what the splitter returned, so that output is checked and
    not a second instance: eight contiguous folds partition the rows, each triple of distinct folds
    is tested once and as exactly three arrays, and training is exactly the rows outside the test
    folds, their purge and their embargo.
    """
    splits = [
        (np.asarray(train), [np.asarray(fold) for fold in folds])
        for train, folds in _cpcv().split(np.zeros((n_rows, 1)))
    ]
    edges = sorted(
        {(int(fold[0]), int(fold[-1]) + 1) for _, tests in splits for fold in tests if fold.size}
    )
    starts = [start for start, _ in edges]
    # Every array of a split counts here, so a repeated or empty one cannot equal any fold triple.
    tested = [
        tuple(sorted(int(fold[0]) if fold.size else -1 for fold in tests)) for _, tests in splits
    ]
    complete = (
        len(edges) == CPCV_N_FOLDS
        and starts == [0, *(stop for _, stop in edges[:-1])]
        and edges[-1][1] == n_rows
        and sorted(tested) == list(itertools.combinations(starts, CPCV_N_TEST_FOLDS))
    )
    for train, tests in splits if complete else ():
        outside = np.ones(n_rows, dtype=bool)
        for fold in tests:
            start, stop = int(fold[0]), int(fold[-1]) + 1
            complete &= np.array_equal(fold, np.arange(start, stop))
            outside[max(0, start - CPCV_PURGED_SIZE) : stop] = False
            outside[stop : stop + CPCV_PURGED_SIZE + CPCV_EMBARGO_SIZE] = False
        complete &= np.array_equal(train, np.flatnonzero(outside))
    if not complete:
        raise RuntimeError(
            f"Upstream CPCV did not return the {math.comb(CPCV_N_FOLDS, CPCV_N_TEST_FOLDS)} "
            f"distinct purged and embargoed splits of {n_rows} rows"
        )
    return splits


def _cpcv_matrix_pbo(mat: np.ndarray, splits: Sequence[Any]) -> float | None:
    """PBO of row-aligned arms (columns) over CPCV splits; undefined when a mean overflows."""
    from ml4t.diagnostic.evaluation import stats as mstats

    with np.errstate(over="ignore", invalid="ignore"):
        is_r = np.vstack([np.mean(mat[train], axis=0) for train, _ in splits])
        oos_r = np.vstack([np.mean(mat[np.concatenate(tests)], axis=0) for _, tests in splits])
    if not (np.all(np.isfinite(is_r)) and np.all(np.isfinite(oos_r))):
        return None
    pbo = float(mstats.compute_pbo(is_r, oos_r).pbo)
    return pbo if math.isfinite(pbo) else None


def _cpcv_chronology(splits: Sequence[Any]) -> dict[str, int]:
    """Count how much of the given 8/3 CPCV splits is chronological.

    CPCV is symmetric: most splits train on folds that come after a test fold. The splits that test
    fold 0 have no earlier training data, every recombined path takes its fold 0 from one of them,
    and only one split trains strictly before it tests. CPCV paths are therefore never forward
    out-of-sample evidence (`walk_forward_oos_validation` provides that).
    """
    first_test = [min(int(fold[0]) for fold in tests) for _, tests in splits]
    no_prior = sum(start == 0 for start in first_test)
    return {
        "n_splits": len(splits),
        # Each path uses one test of every fold, so the paths are the tests of any one fold.
        "n_paths": len(splits) * CPCV_N_TEST_FOLDS // CPCV_N_FOLDS,
        "splits_without_prior_training": no_prior,
        "paths_without_prior_training": no_prior,
        "chronological_splits": sum(
            int(train[-1]) < start for (train, _), start in zip(splits, first_test, strict=True)
        ),
    }


def _causal_trade_arrays(trades: pl.DataFrame, *, window_end_ns: int) -> pl.DataFrame:
    """Sorted decision/label/return columns; refuse missing, inverted or post-window evidence.

    Simultaneous decisions are ordered by their clocks and returns, never by the caller's row order.
    """
    # Imported here so that importing research does not load provenance (ADR-0026).
    from tier0_sota.provenance import PREWALL_FIT_MAX_UTC_NS

    # A float cannot hold a nanosecond epoch: the FIT bound itself rounds up into HOLDOUT.
    if not _is_strict_int(window_end_ns) or window_end_ns < 1:
        raise ValueError(f"window_end_ns must be a positive integer, got {window_end_ns!r}")
    if window_end_ns > PREWALL_FIT_MAX_UTC_NS:
        raise disc.PreWallViolationError(
            f"window_end_ns ({window_end_ns}) reads past the FIT window ({PREWALL_FIT_MAX_UTC_NS})"
        )
    want = {
        "decision_ts_ns": pl.Int64,
        "label_end_ts_ns": pl.Int64,
        "return_1x": pl.Float64,
        "return_2x": pl.Float64,
    }
    schema = trades.schema
    if any(schema.get(name) != dtype for name, dtype in want.items()) or schema.get(
        "params_fit_end_ns", pl.Int64
    ) not in (pl.Int64, pl.Null):
        raise ValueError(f"Causal trades need columns {want}, got {dict(schema)}")
    fitted = (
        pl.col("params_fit_end_ns").cast(pl.Int64)
        if "params_fit_end_ns" in schema
        else pl.lit(None, pl.Int64)
    )
    # Every row counts, not only the test rows: a later cutoff read labels that did not exist yet.
    if late := trades.filter(
        (fitted <= 0) | (fitted > pl.col("decision_ts_ns")) | (fitted > window_end_ns)
    ).height:
        raise ValueError(
            f"{late} causal trade(s) have a params_fit_end_ns that is not positive, or that is "
            f"later than their decision or the window ({window_end_ns})"
        )
    bad = trades.filter(
        pl.any_horizontal(pl.col(list(want)).is_null())
        | ~pl.all_horizontal(pl.col("return_1x", "return_2x").is_finite())
        | (pl.col("decision_ts_ns") <= 0)
        | (pl.col("label_end_ts_ns") <= pl.col("decision_ts_ns"))
        | (pl.col("label_end_ts_ns") > window_end_ns)
    )
    if bad.height:
        raise ValueError(
            f"{bad.height} causal trade(s) have a missing value, a label that does not end after "
            f"its decision, or a label that ends after the window ({window_end_ns})"
        )
    order = [*want, *(name for name in ("params_fit_end_ns", "strategy_id") if name in schema)]
    return trades.sort(order, maintain_order=True)


def _exact_sum(returns: Sequence[float] | np.ndarray | pl.Series) -> float:
    """Exactly rounded sum, whatever the row order; infinite when it overflows.

    Polars adds the floats of a group in a varying order. That can change the last bit between two
    runs, and one bit is enough to rank two arms that tie.
    """
    try:
        return math.fsum(returns)
    except OverflowError:
        return math.inf


def mean_return_bps(returns: Sequence[float] | np.ndarray) -> float | None:
    """Exactly rounded mean in basis points, whatever the row order; None when it overflows."""
    bps = _exact_sum(returns) / len(returns) * 1e4
    return bps if math.isfinite(bps) else None


def walk_forward_oos_validation(trades: pl.DataFrame, *, window_end_ns: int) -> dict[str, Any]:
    """Stage A: forward-in-time OOS validation with upstream `skfolio` `WalkForward`.

    The last three eighths of the decisions are the test folds, which is where the one
    chronological CPCV split tests. Decisions made at one instant have no order, so a boundary that
    would divide them moves back to the first of them and tests them all. That membership depends
    on the decision clocks only: no label, however late it ends, and no renamed decision can move a
    loss out of the test set. Each fold drops from its own training end every decision whose label
    is still open when the fold starts, together with the decisions made at the same instant.
    Parameters in force inside a fold (`params_fit_end_ns`, when the column exists) must have been
    fitted on labels the fold trains on, so refits happen at fold boundaries.
    """
    from skfolio.model_selection import WalkForward

    df = _causal_trade_arrays(trades, window_end_ns=window_end_ns)
    n_obs = df.height
    test_size = n_obs // CPCV_N_FOLDS
    first_test = test_size * (CPCV_N_FOLDS - CPCV_N_TEST_FOLDS)
    out: dict[str, Any] = {
        "splitter": "skfolio.model_selection.WalkForward",
        "forward_oos_evidence": False,
        "n_obs": n_obs,
        "n_oos_obs": 0,
        "folds": [],
        "oos_mean_bps": {"1x": None, "2x": None},
        "passed": False,
    }
    if n_obs < cpcv_min_samples():
        return out
    ts = df["decision_ts_ns"].to_numpy()
    label_end = df["label_end_ts_ns"].to_numpy()
    fitted = (
        df["params_fit_end_ns"].cast(pl.Int64).fill_null(0).to_numpy()
        if "params_fit_end_ns" in df.columns
        else np.zeros(n_obs, dtype=np.int64)
    )
    folds: list[dict[str, int]] = []
    # The position of the first decision made at the same instant as each nominal boundary.
    starts = np.unique(np.searchsorted(ts, ts[first_test::test_size])).tolist()
    for start, stop in itertools.pairwise([*starts, n_obs]):
        still_open = np.flatnonzero(label_end[:start] > ts[start])
        train_end = int(np.searchsorted(ts, ts[still_open[0]])) if still_open.size else start
        if train_end == 0:
            return out  # Upstream trims training from its end only, and here nothing is left.
        purge = start - train_end
        ((train, test),) = WalkForward(
            test_size=stop - start,
            train_size=train_end,
            expand_train=True,
            reduce_test=True,
            purged_size=purge,
        ).split(np.zeros((stop, 1)))
        if not (
            np.array_equal(train, np.arange(train_end))
            and np.array_equal(test, np.arange(start, stop))
        ):
            raise RuntimeError(f"WalkForward did not test exactly decisions {start}..{stop - 1}")
        fold = {
            "purged_size": purge,
            "train_max_decision_ns": int(ts[train].max()),
            "train_max_label_end_ns": int(label_end[train].max()),
            "test_min_decision_ns": int(ts[test].min()),
            "test_max_label_end_ns": int(label_end[test].max()),
            "n_train": int(train.size),
            "n_test": int(test.size),
        }
        if int(fitted[test].max()) > fold["train_max_label_end_ns"]:
            raise ValueError(
                f"Causal trades in a test fold use parameters fitted after its training data: "
                f"{int(fitted[test].max())} > {fold}"
            )
        folds.append(fold)
    # The mean of finite returns can still overflow; that is no evidence of an edge.
    bps = {
        panel: mean_return_bps(df[f"return_{panel}"].to_numpy()[starts[0] :])
        for panel in ("1x", "2x")
    }
    out["folds"] = folds
    out["forward_oos_evidence"] = True
    out["n_oos_obs"] = n_obs - starts[0]
    out["oos_mean_bps"] = bps
    out["passed"] = bool(
        out["n_oos_obs"] >= MIN_CPCV_SAMPLES
        and all(mean is not None and mean > 0.0 for mean in bps.values())
    )
    return out


def _cpcv_separation(
    splits: Sequence[Any], first_ns: np.ndarray, last_ns: np.ndarray, label_end_ns: np.ndarray
) -> dict[str, int]:
    """Smallest time separation around every contiguous test block of verified CPCV splits.

    Rows hold their first and last decision and their last label end. The purge runs from the last
    training decision before a block to its first test decision, and the embargo from the block's
    last label end to the next training decision. A negative value is an overlap.
    """
    purge, label_gap, embargo = [], [], []
    for train, tests in splits:
        in_test = np.zeros(first_ns.size, dtype=np.int8)
        in_test[np.concatenate(tests)] = 1
        for start, stop in np.flatnonzero(np.diff(in_test, prepend=0, append=0)).reshape(-1, 2):
            before, after = train[train < start], train[train >= stop]
            if before.size:
                purge.append(int(first_ns[start] - last_ns[before].max()))
                label_gap.append(int(first_ns[start] - label_end_ns[before].max()))
            if after.size:
                embargo.append(int(first_ns[after[0]] - label_end_ns[start:stop].max()))
    return {
        "min_purge_ns": min(purge),
        "min_label_gap_ns": min(label_gap),
        "min_embargo_ns": min(embargo),
    }


def measure_cpcv_separation(
    decision_ts_ns: np.ndarray, label_end_ts_ns: np.ndarray
) -> dict[str, int | float]:
    """The v2 manifest's measured CPCV fields for one leg's decisions in time order.

    All values are zero below the CPCV sample floor, because no split runs there.
    """
    n_obs = int(decision_ts_ns.size)
    if n_obs < cpcv_min_samples():
        splits: list[tuple[np.ndarray, list[np.ndarray]]] = []
        gaps = {"min_purge_ns": 0, "min_embargo_ns": 0}
    else:
        splits = _verified_cpcv_splits(n_obs)
        gaps = _cpcv_separation(splits, decision_ts_ns, decision_ts_ns, label_end_ts_ns)
    return {
        "observed_splits": len(splits),
        "observed_oos_paths": len(splits) * CPCV_N_TEST_FOLDS // CPCV_N_FOLDS,
        "purge_min_ns": gaps["min_purge_ns"],
        "embargo_min_ns": gaps["min_embargo_ns"],
        "min_test_fold_obs_fraction": min(
            (sum(fold.size for fold in tests) / n_obs for _, tests in splits), default=0.0
        ),
    }


def symmetric_cpcv_selection_diagnostic(
    trades: pl.DataFrame, *, arms: Sequence[str], window_end_ns: int
) -> dict[str, Any]:
    """Stage B: cross-arm rank stability (PBO) over frozen returns with upstream 8/3 CPCV.

    `arms` is the complete preregistered set of `strategy_id` values. They are aligned on the
    Eastern trade dates that all of them share, so an arm without trades leaves no common date and
    the diagnostic fails. The 21 paths rearrange one frozen return sequence per arm: they are not
    21 independent samples, and this result is never forward out-of-sample evidence.
    """
    arms = sorted(set(arms))
    if (
        trades.schema.get("strategy_id") != pl.String
        or not trades["strategy_id"].fill_null("").is_in(arms).all()
    ):
        raise ValueError(f"Causal trades need a strategy_id from the preregistered arms {arms}")
    df = _causal_trade_arrays(trades, window_end_ns=window_end_ns)
    daily = (
        df.with_columns(disc._ny_date_expr("decision_ts_ns", "et_date"))
        .group_by("et_date", "strategy_id")
        .agg(
            pl.col("return_1x", "return_2x"),
            pl.col("decision_ts_ns").min().alias("first_ns"),
            pl.col("decision_ts_ns").max().alias("last_ns"),
            pl.col("label_end_ts_ns").max(),
        )
        .filter(pl.len().over("et_date") == len(arms))
        .with_columns(
            pl.col("return_1x", "return_2x").map_elements(_exact_sum, return_dtype=pl.Float64)
        )
    )
    days = (
        daily.group_by("et_date")
        .agg(pl.col("first_ns").min(), pl.col("last_ns", "label_end_ts_ns").max())
        .sort("et_date")
    )
    out: dict[str, Any] = {
        "splitter": "skfolio.model_selection.CombinatorialPurgedCV",
        "forward_oos_evidence": False,
        "independent_return_sequences": 1,
        "arms": arms,
        "n_et_dates": df.select(disc._ny_date_expr("decision_ts_ns", "et_date").n_unique()).item(),
        "n_common_et_dates": days.height,
        "pbo": {"1x": None, "2x": None},
        "passed": False,
    }
    if len(arms) < 2 or days.height < cpcv_min_samples():
        return out
    splits = _verified_cpcv_splits(days.height)
    gaps = _cpcv_separation(
        splits, *(days[name].to_numpy() for name in ("first_ns", "last_ns", "label_end_ts_ns"))
    )
    if gaps["min_label_gap_ns"] < 0 or gaps["min_embargo_ns"] < 0:
        raise ValueError(f"CPCV training data overlaps a test label or its embargo: {gaps}")
    out |= _cpcv_chronology(splits) | gaps
    for panel in ("1x", "2x"):
        matrix = (
            daily.pivot(on="strategy_id", index="et_date", values=f"return_{panel}")
            .sort("et_date")
            .select(arms)
            .to_numpy()
        )
        out["pbo"][panel] = _cpcv_matrix_pbo(matrix, splits)
    out["passed"] = all(pbo is not None and pbo < 0.50 for pbo in out["pbo"].values())
    return out


def _compute_empirical_trial_sr_variance(trial_returns: Sequence[np.ndarray]) -> float | None:
    """Cross-sectional variance of native-frequency trial Sharpe ratios over every submitted arm."""
    arms = _complete_trial_panel(trial_returns)
    if arms is None:
        return None
    var = float(np.var([float(np.mean(a)) / float(np.std(a, ddof=1)) for a in arms], ddof=1))
    return max(1e-6, var) if math.isfinite(var) else None


def newey_west_lags(n_obs: int) -> int:
    """The Newey-West bandwidth that Gate 6 uses for a sample of this size."""
    return max(1, int(4 * (n_obs / 100.0) ** (2.0 / 9.0)))


def return_moments(returns: np.ndarray) -> tuple[float | None, float | None]:
    """The skewness and excess kurtosis that DSR uses; None where the sample has none."""
    from scipy.stats import kurtosis, skew

    if returns.size < 3 or not float(np.std(returns, ddof=1)) > 1e-12:
        return None, None
    return float(skew(returns)), float(kurtosis(returns)) if returns.size > 3 else None


def _reconciled_trial_statistics(
    trial_returns: Sequence[np.ndarray], *, n_trials: int, pbo: Any, variance: Any
) -> tuple[float | None, float | None, bool]:
    """PBO and trial Sharpe variance of a submitted panel, and whether Gate 4 may use them.

    The panel is the evidence. A statistic supplied with it can only repeat what the panel gives,
    to the four and six decimals these are reported with; it never replaces an undefined one. The
    trial count may exceed the panel, which can hold one study of many, but not fall short of it.
    """
    measured = (
        _compute_cpcv_pbo(trial_returns),
        _compute_empirical_trial_sr_variance(trial_returns),
    )
    credible = len(trial_returns) <= n_trials and all(
        value is not None
        and (
            given is None or math.isclose(float(given), value, rel_tol=1e-6, abs_tol=0.5 * 10**-dp)
        )
        for given, value, dp in zip((pbo, variance), measured, (4, 6), strict=True)
    )
    return *measured, credible


def falsify_trade_returns(
    trade_returns: np.ndarray, *, n_trials_total: int, **o: Any
) -> dict[str, Any]:
    """Run skfolio CPCV, ml4t DSR/MinTRL/PBO, arch Hansen SPA & statsmodels HAC gates.

    `trial_returns` holds every trial as one series of at least 48 returns on the same dates. PBO
    and the trial variance then come from it, and a supplied `pbo` or `variance_trials` that
    disagrees fails Gate 4, as does a trial count below the number of series. Without
    `trial_returns` the supplied values are used as given.

    The `cpcv_oos_*` values are symmetric CPCV diagnostics: most splits also train on later data.
    Forward out-of-sample evidence comes from `walk_forward_oos_validation`.
    """
    tr_r = np.asarray(trade_returns, dtype=float)
    n_s, n_t = int(tr_r.size), max(1, int(n_trials_total))
    pbo, variance, trials_ok = o.get("pbo"), o.get("variance_trials"), True
    if (trial_rets := o.get("trial_returns")) is not None:
        pbo, variance, trials_ok = _reconciled_trial_statistics(
            trial_rets, n_trials=n_t, pbo=pbo, variance=variance
        )
    worst_pct = round(float(np.min(tr_r)) * 100.0, 4) if n_s > 0 else 0.0
    hlz_t = hlz_t_hurdle(n_t)
    if n_s < MIN_CPCV_SAMPLES:
        return {
            "n_trades": n_s,
            "worst_trade_pct": worst_pct,
            "cpcv_splits": 0,
            "cpcv_oos_paths": 0,
            "cpcv_min_samples": cpcv_min_samples(),
            "cpcv_oos_mean_bps": 0.0,
            "cpcv_oos_splits_min_bps": 0.0,
            "cpcv_oos_splits_median_bps": 0.0,
            "cpcv_oos_splits_p05_bps": 0.0,
            "dsr": 0.0,
            "min_trl": None,
            "pbo": pbo,
            "hac_t": 0.0,
            "hac_t_raw": 0.0,
            "hlz_t_hurdle": round(hlz_t, 4),
            "hlz_t_hurdle_raw": hlz_t,
            "spa_p": 1.0,
            "spa_p_upper": 1.0,
            "gate_checks": {
                "2_return_positive": False,
                "3_cpcv_oos_positive": False,
                "4_dsr_pbo_credible": False,
                "5_hansen_spa_significant": False,
                "6_hac_t_stat_significant": False,
            },
            "promoted": False,
            "verdict": "DISCARD_INSUFFICIENT_TRADES",
        }
    min_cpcv_n = cpcv_min_samples()
    cpcv_ok = n_s >= min_cpcv_n
    splits = _verified_cpcv_splits(n_s) if cpcv_ok else []
    te_idx = [np.concatenate(tests) for _, tests in splits]
    split_oos_means = [float(np.mean(tr_r[idx])) for idx in te_idx] if cpcv_ok else []
    cpcv_oos_m = float(np.mean(split_oos_means)) if split_oos_means else 0.0
    cpcv_oos_min = float(np.min(split_oos_means)) if split_oos_means else 0.0
    cpcv_oos_med = float(np.median(split_oos_means)) if split_oos_means else 0.0
    cpcv_oos_p05 = float(np.percentile(split_oos_means, 5)) if split_oos_means else 0.0
    mean_r, std_r = float(np.mean(tr_r)), float(np.std(tr_r, ddof=1))
    vt = 0.25 if variance is None else max(1e-6, float(variance))
    dsr_val, min_trl = 0.0, None
    if std_r > 1e-12:
        from ml4t.diagnostic.evaluation import stats as mstats

        skewness, excess_kurtosis = (moment or 0.0 for moment in return_moments(tr_r))
        dsr_res = mstats.deflated_sharpe_ratio_from_statistics(
            mean_r / std_r,
            n_s,
            n_t,
            vt,
            skewness=skewness,
            excess_kurtosis=excess_kurtosis,
            frequency="daily",
        )
        dsr_val = float(dsr_res.probability)
        mt_res = mstats.compute_min_trl(returns=tr_r, target_sharpe=0.0, frequency="daily")
        min_trl = float(mt_res.min_trl) if np.isfinite(mt_res.min_trl) else None
    hac_t, spa_p, spa_pu = 0.0, 1.0, 1.0
    if std_r > 1e-12:
        import statsmodels.api as sm
        from arch.bootstrap import SPA

        ols = sm.OLS(tr_r, np.ones((n_s, 1))).fit(
            cov_type="HAC", cov_kwds={"maxlags": newey_west_lags(n_s)}
        )
        hac_t = float(ols.tvalues[0])
        spa = SPA(np.zeros_like(tr_r), (-tr_r).reshape(-1, 1), block_size=2, reps=300, seed=42)
        spa.compute()
        spa_p, spa_pu = float(spa.pvalues["consistent"]), float(spa.pvalues["upper"])
    # Evaluate all gate booleans ONCE from raw unrounded finite floats (prevents rounding flips).
    n_oos_paths = len(splits) * CPCV_N_TEST_FOLDS // CPCV_N_FOLDS
    mean_ok = bool(math.isfinite(mean_r) and mean_r > 0.0)
    cpcv_oos_ok = bool(
        cpcv_ok
        and n_oos_paths >= MIN_CPCV_SAMPLES
        and math.isfinite(cpcv_oos_m)
        and cpcv_oos_m > 0.0
    )
    pbo_ok = bool(pbo is not None and 0.0 <= float(pbo) < 0.50)
    dsr_pbo_ok = bool(
        math.isfinite(dsr_val)
        and dsr_val >= 0.95
        and min_trl is not None
        and math.isfinite(min_trl)
        and n_s >= min_trl
        and pbo_ok
        and trials_ok
    )
    spa_ok = bool(math.isfinite(spa_p) and math.isfinite(spa_pu) and spa_p < 0.05 and spa_pu < 0.05)
    hac_ok = bool(math.isfinite(hac_t) and math.isfinite(hlz_t) and hac_t >= hlz_t)
    gate_checks = {
        "2_return_positive": mean_ok,
        "3_cpcv_oos_positive": cpcv_oos_ok,
        "4_dsr_pbo_credible": dsr_pbo_ok,
        "5_hansen_spa_significant": spa_ok,
        "6_hac_t_stat_significant": hac_ok,
    }
    prom = all(gate_checks.values())
    return {
        "n_trades": n_s,
        "worst_trade_pct": worst_pct,
        "mean_bps": round(mean_r * 1e4, 3),
        "cpcv_splits": len(splits),
        "cpcv_oos_paths": n_oos_paths,
        "cpcv_min_samples": min_cpcv_n,
        "cpcv_oos_mean_bps": round(cpcv_oos_m * 1e4, 3),
        "cpcv_oos_splits_min_bps": round(cpcv_oos_min * 1e4, 3),
        "cpcv_oos_splits_median_bps": round(cpcv_oos_med * 1e4, 3),
        "cpcv_oos_splits_p05_bps": round(cpcv_oos_p05 * 1e4, 3),
        "dsr": round(dsr_val, 6),
        "min_trl": round(min_trl, 2) if min_trl is not None else None,
        "pbo": round(float(pbo), 4) if pbo is not None else None,
        "hac_t": round(hac_t, 4),
        "hac_t_raw": hac_t,
        "hlz_t_hurdle": round(hlz_t, 4),
        "hlz_t_hurdle_raw": hlz_t,
        "spa_p": round(spa_p, 4),
        "spa_p_upper": round(spa_pu, 4),
        "gate_checks": gate_checks,
        "promoted": prom,
        "verdict": "PROMOTE" if prom else ("DISCARD" if cpcv_ok else "DISCARD_INSUFFICIENT_PATHS"),
    }


def log_falsification_to_mlflow(
    report: dict[str, Any],
    *,
    tracking_uri: str,
    experiment_name: str = "tier0-sota-falsification",
    run_name: str | None = None,
) -> str:
    """Log 6-gate falsification summary & verdict into official MLflow tracking store."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        params = {"verdict": report["verdict"], "n_trials_total": report.get("n_trials_total", 1)}
        mlflow.log_params(params)
        for gate_name, passed in report["gates"].items():
            mlflow.log_metric(f"gate_{gate_name}", float(bool(passed)))
        mlflow.log_metric("promoted", float(bool(report["promoted"])))
        return str(run.info.run_id)


def compute_skfolio_portfolio_weights(
    returns: pl.DataFrame | np.ndarray,
    *,
    asset_names: Sequence[str] | None = None,
    method: Literal["mean_risk_clarabel", "hrp"] = "mean_risk_clarabel",
    risk_measure: Any = None,
    min_weights: float = 0.0,
    max_weights: float = 1.0,
) -> dict[str, Any]:
    """Optimize long-only sleeve weights via upstream skfolio + Clarabel.rs conic solver."""
    from skfolio import RiskMeasure
    from skfolio.optimization import HierarchicalRiskParity, MeanRisk

    resolved_rm = RiskMeasure.VARIANCE if risk_measure is None else risk_measure
    if isinstance(returns, pl.DataFrame):
        names = list(asset_names) if asset_names is not None else list(returns.columns)
        arr = returns.to_numpy().astype(float)
    else:
        arr = np.asarray(returns, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D returns matrix (n_obs, n_assets), got shape {arr.shape}")
        names = (
            list(asset_names)
            if asset_names is not None
            else [f"asset_{idx}" for idx in range(arr.shape[1])]
        )
    if arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"Need >= 2 observations and >= 2 assets, got shape {arr.shape}")
    if len(names) != arr.shape[1]:
        raise ValueError(f"asset_names length {len(names)} != matrix cols {arr.shape[1]}")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("returns matrix contains non-finite values")
    if min_weights < 0.0 or max_weights > 1.0 or min_weights > max_weights:
        raise ValueError(f"Invalid weight bounds [{min_weights}, {max_weights}]")

    if method == "mean_risk_clarabel":
        model: Any = MeanRisk(
            risk_measure=resolved_rm,
            min_weights=min_weights,
            max_weights=max_weights,
            solver="CLARABEL",
        )
        solver_name = "clarabel"
    elif method == "hrp":
        model = HierarchicalRiskParity(
            risk_measure=resolved_rm,
            min_weights=min_weights,
            max_weights=max_weights,
        )
        solver_name = "hrp_hierarchical"
    else:
        raise ValueError(f"Unsupported portfolio method: {method!r}")

    model.fit(arr)
    raw_w = np.asarray(model.weights_, dtype=float)
    if not bool(np.all(np.isfinite(raw_w))):
        raise ValueError("skfolio optimizer returned non-finite weights")
    if float(np.min(raw_w)) < -1e-5:
        raise ValueError(f"Negative weight produced under long-only constraint: {raw_w}")
    clean_w = np.clip(raw_w, 0.0, 1.0)
    total = float(np.sum(clean_w))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Invalid portfolio weight sum: {total}")
    norm_w = clean_w / total

    try:
        clarabel_ver = pkg_version("clarabel")
    except PackageNotFoundError:
        clarabel_ver = "unknown"

    return {
        "method": method,
        "solver": solver_name,
        "clarabel_version": clarabel_ver,
        "risk_measure": str(resolved_rm.value),
        "assets": names,
        "weights": {name: round(float(w), 6) for name, w in zip(names, norm_w, strict=True)},
        "weights_sum": round(float(np.sum(norm_w)), 6),
        "min_weight": round(float(np.min(norm_w)), 6),
        "max_weight": round(float(np.max(norm_w)), 6),
        "n_observations": int(arr.shape[0]),
    }


def fit_conformal_excursion_intervals(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_cal: np.ndarray,
    y_cal: np.ndarray,
    x_eval: np.ndarray,
    *,
    y_eval: np.ndarray | None = None,
    alpha: float = 0.10,
    max_hard_cap_pct: float = 0.02,
    min_trail_floor_pct: float = 0.0025,
    uncertainty_width_threshold: float | None = None,
    estimator: Any | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit distribution-free MAPIE SplitConformalRegressor intervals bounded <= 2.00% risk cap."""
    import lightgbm as lgb
    import mapie
    from mapie.regression import SplitConformalRegressor

    try:
        mapie_ver = pkg_version("mapie")
    except PackageNotFoundError:
        mapie_ver = str(getattr(mapie, "__version__", "unknown"))

    if not (0.0 < float(alpha) < 0.5):
        raise ValueError(f"alpha must lie strictly in (0.0, 0.5), got {alpha}")
    cap = float(max_hard_cap_pct)
    if not (0.0 < cap <= 0.02):
        raise ValueError(
            f"max_hard_cap_pct must lie in (0.0, 0.02] to preserve risk.py 2.00% cap, got {cap}"
        )
    floor = max(0.0, min(float(min_trail_floor_pct), cap))

    x_tr = np.asarray(x_train, dtype=float)
    y_tr = np.asarray(y_train, dtype=float).reshape(-1)
    x_c = np.asarray(x_cal, dtype=float)
    y_c = np.asarray(y_cal, dtype=float).reshape(-1)
    x_ev = np.asarray(x_eval, dtype=float)
    y_ev = np.asarray(y_eval, dtype=float).reshape(-1) if y_eval is not None else None

    if x_tr.ndim != 2 or x_c.ndim != 2 or x_ev.ndim != 2:
        raise ValueError("x_train, x_cal, and x_eval must be 2D feature matrices")
    if x_tr.shape[0] < 10 or x_c.shape[0] < 10 or x_ev.shape[0] < 1:
        raise ValueError("Need >= 10 train rows, >= 10 calibration rows, and >= 1 eval row")
    if x_tr.shape[0] != y_tr.size or x_c.shape[0] != y_c.size:
        raise ValueError("Feature/target row count mismatch in train or calibration splits")
    if not (x_tr.shape[1] == x_c.shape[1] == x_ev.shape[1]):
        raise ValueError("Feature dimension mismatch across train, calibration, and eval splits")
    if y_ev is not None and y_ev.size != x_ev.shape[0]:
        raise ValueError("y_eval length must match x_eval row count")
    arrays_to_check: tuple[np.ndarray, ...] = (
        (x_tr, y_tr, x_c, y_c, x_ev, y_ev) if y_ev is not None else (x_tr, y_tr, x_c, y_c, x_ev)
    )
    if not all(bool(np.all(np.isfinite(a))) for a in arrays_to_check):
        raise ValueError("All conformal input arrays must contain strictly finite values")

    lgbm_threads = disc._env_positive_int("TIER0_LGBM_THREADS", 4)
    base_est = (
        estimator
        if estimator is not None
        else lgb.LGBMRegressor(
            n_estimators=24,
            max_depth=3,
            learning_rate=0.05,
            num_leaves=7,
            min_child_samples=5,
            n_jobs=lgbm_threads,
            random_state=int(random_state),
            verbosity=-1,
        )
    )
    conformal = SplitConformalRegressor(
        estimator=base_est,
        confidence_level=round(1.0 - float(alpha), 6),
        conformity_score="absolute",
        prefit=False,
    )
    conformal.fit(x_tr, y_tr)
    conformal.conformalize(x_c, y_c)

    y_pred_raw, y_pis_raw = conformal.predict_interval(x_ev)
    y_pred = np.asarray(y_pred_raw, dtype=float).reshape(-1)
    y_pis = np.asarray(y_pis_raw, dtype=float)
    lower = y_pis[:, 0, 0].reshape(-1)
    upper = y_pis[:, 1, 0].reshape(-1)
    widths = np.maximum(0.0, upper - lower)

    _, cal_pis_raw = conformal.predict_interval(x_c)
    cal_pis = np.asarray(cal_pis_raw, dtype=float)
    cal_lo = cal_pis[:, 0, 0].reshape(-1)
    cal_hi = cal_pis[:, 1, 0].reshape(-1)
    cal_cov = float(np.mean((y_c >= cal_lo) & (y_c <= cal_hi)))

    eval_cov: float | None = None
    if y_ev is not None:
        eval_cov = float(np.mean((y_ev >= lower) & (y_ev <= upper)))
    emp_cov = eval_cov if eval_cov is not None else cal_cov

    width_thr = (
        float(uncertainty_width_threshold)
        if uncertainty_width_threshold is not None
        else round(cap * 1.5, 6)
    )
    abstain_flags = [bool(w > width_thr) for w in widths.tolist()]
    raw_trails = np.maximum(0.0, np.abs(upper))
    clamped_trails = np.clip(raw_trails, floor, cap)

    return {
        "method": "SplitConformalRegressor",
        "alpha": float(alpha),
        "target_coverage": round(1.0 - float(alpha), 6),
        "n_train": int(x_tr.shape[0]),
        "n_cal": int(x_c.shape[0]),
        "n_eval": int(x_ev.shape[0]),
        "predictions": [round(float(v), 6) for v in y_pred.tolist()],
        "intervals": [
            [round(float(lo), 6), round(float(hi), 6)]
            for lo, hi in zip(lower.tolist(), upper.tolist(), strict=True)
        ],
        "interval_widths": [round(float(w), 6) for w in widths.tolist()],
        "mean_interval_width": round(float(np.mean(widths)), 6),
        "empirical_coverage": round(emp_cov, 6),
        "cal_empirical_coverage": round(cal_cov, 6),
        "eval_empirical_coverage": round(eval_cov, 6) if eval_cov is not None else None,
        "uncertainty_width_threshold": round(width_thr, 6),
        "abstain_high_uncertainty": abstain_flags,
        "abstain_rate": round(float(np.mean(abstain_flags)), 6),
        "max_hard_cap_pct": round(cap, 6),
        "min_trail_floor_pct": round(floor, 6),
        "risk_cap_enforced": True,
        "conformal_trailing_pct": [round(float(v), 6) for v in clamped_trails.tolist()],
        "mean_conformal_trailing_pct": round(float(np.mean(clamped_trails)), 6),
        "max_conformal_trailing_pct": round(float(np.max(clamped_trails)), 6),
        "mapie_version": mapie_ver,
    }


def _min_embargo_gap(train_units: np.ndarray, test_units: np.ndarray) -> int:
    """Return the minimum omitted-unit gap separating any train unit from any test unit."""
    te_sorted = np.sort(np.unique(test_units))
    tr_unique = np.unique(train_units)
    pos = np.searchsorted(te_sorted, tr_unique)
    min_dist = int(10**12)
    has_right = pos < te_sorted.size
    if bool(np.any(has_right)):
        right_dist = int(np.min(np.abs(te_sorted[pos[has_right]] - tr_unique[has_right])))
        min_dist = min(min_dist, right_dist)
    has_left = pos > 0
    if bool(np.any(has_left)):
        left_dist = int(np.min(np.abs(tr_unique[has_left] - te_sorted[pos[has_left] - 1])))
        min_dist = min(min_dist, left_dist)
    return max(0, min_dist - 1)


def _is_missing_cluster_id(cid: Any) -> bool:
    """Return True if a cluster/session identifier is None, empty, NaN/Inf, or NaT."""
    if cid is None:
        return True
    if isinstance(cid, str) and not cid.strip():
        return True
    if isinstance(cid, Decimal):
        return not cid.is_finite()
    if isinstance(cid, float):
        return not math.isfinite(cid)
    if isinstance(cid, np.floating):
        return not bool(np.isfinite(cid))
    if isinstance(cid, (np.datetime64, np.timedelta64)):
        return bool(np.isnat(cid))
    try:
        if bool(cid != cid):
            return True
    except (TypeError, ValueError):
        return True
    return False


def _chronological_cluster_key(cid: Any) -> tuple[str, Any] | None:
    """Return ``(family, normalized_key)`` for unambiguous chronological IDs, else None."""
    if isinstance(cid, bool):
        return None
    if isinstance(cid, (int, float, Decimal)):
        return ("numeric", Decimal(str(cid)))
    if isinstance(cid, (np.integer, np.floating)):
        return ("numeric", Decimal(str(cid)))
    if isinstance(cid, datetime):
        if cid.tzinfo is not None:
            return ("datetime_aware", cid.astimezone(UTC))
        return ("datetime_naive", cid)
    if isinstance(cid, date):
        return ("date", cid)
    if isinstance(cid, np.datetime64):
        return ("np_datetime64", cid.astype("datetime64[ns]"))
    if isinstance(cid, str):
        text = cid.strip()
        if len(text) == 10 and text[4] == "-" and text[7] == "-":
            try:
                return ("iso_date", date.fromisoformat(text))
            except ValueError:
                return None
        if len(text) >= 16 and "-" in text and ("T" in text or " " in text):
            try:
                parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                return None
            if parsed.tzinfo is not None:
                return ("iso_datetime_aware", parsed.astimezone(UTC))
            return ("iso_datetime_naive", parsed)
        return None
    return None


def estimate_doubleml_plr_causal_effect(
    y: np.ndarray,
    d: np.ndarray,
    x: np.ndarray,
    *,
    treatment_name: str = "treatment",
    x_names: Sequence[str] | None = None,
    cluster_ids: Sequence[Any] | np.ndarray | None = None,
    n_folds: int = 5,
    purge_gap: int = 0,
    score: Literal["partialling out", "IV-type"] = "partialling out",
    ml_l: Any | None = None,
    ml_m: Any | None = None,
    smpls: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Estimate causal treatment effect via upstream DoubleMLPLR.

    Supports optional session/cluster-aware cross-fitting and cluster-robust standard errors
    via upstream ``DoubleMLData.from_arrays(..., cluster_vars=...)``, validated temporal
    purging, and deterministic seeded fold generation.
    """
    import doubleml as dml
    import lightgbm as lgb

    try:
        dml_ver = pkg_version("doubleml")
    except PackageNotFoundError:
        dml_ver = str(getattr(dml, "__version__", "unknown"))

    y_arr = np.asarray(y, dtype=float).reshape(-1)
    d_arr = np.asarray(d, dtype=float).reshape(-1)
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    if x_arr.ndim != 2:
        raise ValueError("x confounders must be a 1D or 2D numeric array")
    n_obs, n_x = x_arr.shape
    if y_arr.size != n_obs or d_arr.size != n_obs:
        raise ValueError("y, d, and x must have identical row counts")
    if n_obs < 20 or n_x < 1:
        raise ValueError("Need >= 20 observations and >= 1 confounder column for DoubleMLPLR")
    if not all(bool(np.all(np.isfinite(arr))) for arr in (y_arr, d_arr, x_arr)):
        raise ValueError("All DoubleML inputs (y, d, x) must contain strictly finite values")
    if float(np.ptp(d_arr)) <= 0.0:
        raise ValueError("Treatment d is constant (zero variance); causal effect is unidentified")
    if int(n_folds) < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if int(purge_gap) < 0:
        raise ValueError(f"purge_gap must be >= 0, got {purge_gap}")

    col_names = (
        [str(c) for c in x_names] if x_names is not None else [f"x_{idx}" for idx in range(n_x)]
    )
    if len(col_names) != n_x:
        raise ValueError(f"x_names length ({len(col_names)}) != x columns ({n_x})")

    cluster_codes: np.ndarray | None = None
    n_clusters: int | None = None
    cluster_chronological_valid = False
    if cluster_ids is not None:
        raw_clusters = list(cluster_ids)
        if len(raw_clusters) != n_obs:
            raise ValueError(f"cluster_ids length ({len(raw_clusters)}) != n_obs ({n_obs})")
        for cid in raw_clusters:
            if _is_missing_cluster_id(cid):
                raise ValueError(
                    "cluster_ids must not contain None, empty, NaT, or non-finite values"
                )

        parsed_keys = [_chronological_cluster_key(cid) for cid in raw_clusters]
        families = {pk[0] for pk in parsed_keys if pk is not None}
        if all(pk is not None for pk in parsed_keys) and len(families) == 1:
            norm_keys = [pk[1] for pk in parsed_keys if pk is not None]
            sorted_keys = sorted(set(norm_keys))
            rank_by_key = {k: idx for idx, k in enumerate(sorted_keys)}
            cluster_codes = np.asarray([rank_by_key[k] for k in norm_keys], dtype=int)
            n_clusters = len(sorted_keys)
            cluster_chronological_valid = True
        else:
            if int(purge_gap) > 0:
                raise ValueError(
                    "purge_gap > 0 with cluster_ids requires unambiguous chronological "
                    "session IDs (finite numbers, date/datetime, np.datetime64, or ISO-8601 "
                    "YYYY-MM-DD / ISO datetime strings)"
                )
            norm_cats = [cid.strip() if isinstance(cid, str) else cid for cid in raw_clusters]
            seen_cats: dict[Any, int] = {}
            codes_list: list[int] = []
            for cat in norm_cats:
                if cat not in seen_cats:
                    seen_cats[cat] = len(seen_cats)
                codes_list.append(seen_cats[cat])
            cluster_codes = np.asarray(codes_list, dtype=int)
            n_clusters = len(seen_cats)

        if n_clusters < 2:
            raise ValueError(f"cluster_ids must contain >= 2 unique clusters, got {n_clusters}")
        if smpls is None and n_clusters < int(n_folds):
            raise ValueError(
                f"Need at least n_folds={n_folds} unique cluster_ids, got {n_clusters}"
            )

    lgbm_threads = disc._env_positive_int("TIER0_LGBM_THREADS", 4)
    learner_l = (
        ml_l
        if ml_l is not None
        else lgb.LGBMRegressor(
            n_estimators=32,
            max_depth=3,
            learning_rate=0.05,
            num_leaves=7,
            min_child_samples=5,
            n_jobs=lgbm_threads,
            random_state=int(random_state),
            verbosity=-1,
        )
    )
    learner_m = (
        ml_m
        if ml_m is not None
        else lgb.LGBMRegressor(
            n_estimators=32,
            max_depth=3,
            learning_rate=0.05,
            num_leaves=7,
            min_child_samples=5,
            n_jobs=lgbm_threads,
            random_state=int(random_state),
            verbosity=-1,
        )
    )

    if cluster_codes is not None:
        dml_data = dml.DoubleMLData.from_arrays(x_arr, y_arr, d_arr, cluster_vars=cluster_codes)
    else:
        dml_data = dml.DoubleMLData.from_arrays(x_arr, y_arr, d_arr)

    custom_sample_splitting = smpls is not None
    gap = int(purge_gap)
    resolved_smpls: list[tuple[np.ndarray, np.ndarray]] = []
    if smpls is not None:
        for fold_idx, (tr_raw, te_raw) in enumerate(smpls):
            tr_in = np.asarray(tr_raw)
            te_in = np.asarray(te_raw)
            if tr_in.dtype.kind not in {"i", "u"} or te_in.dtype.kind not in {"i", "u"}:
                raise ValueError(f"Fold {fold_idx} train/test indices must be integer arrays")
            resolved_smpls.append((tr_in.astype(int).reshape(-1), te_in.astype(int).reshape(-1)))
    elif cluster_codes is not None and n_clusters is not None:
        uniq_clusters = np.arange(n_clusters, dtype=int)
        if gap > 0:
            bounds = np.linspace(0, n_clusters, int(n_folds) + 1, dtype=int)
            for fold_idx in range(int(n_folds)):
                lo_te, hi_te = int(bounds[fold_idx]), int(bounds[fold_idx + 1])
                te_c = uniq_clusters[lo_te:hi_te]
                tr_mask_c = np.ones(n_clusters, dtype=bool)
                tr_mask_c[max(0, lo_te - gap) : min(n_clusters, hi_te + gap)] = False
                tr_c = uniq_clusters[tr_mask_c]
                tr_idx = np.flatnonzero(np.isin(cluster_codes, tr_c)).astype(int)
                te_idx = np.flatnonzero(np.isin(cluster_codes, te_c)).astype(int)
                if tr_c.size < 1 or te_c.size < 1 or tr_idx.size < 5 or te_idx.size < 1:
                    raise ValueError(
                        f"Cluster purge_gap={gap} left insufficient train/test sessions "
                        f"in fold {fold_idx}"
                    )
                resolved_smpls.append((tr_idx, te_idx))
        else:
            perm_c = np.random.default_rng(int(random_state)).permutation(uniq_clusters)
            for te_c in np.array_split(perm_c, int(n_folds)):
                te_mask = np.isin(cluster_codes, te_c)
                tr_idx = np.flatnonzero(~te_mask).astype(int)
                te_idx = np.flatnonzero(te_mask).astype(int)
                resolved_smpls.append((tr_idx, te_idx))
    elif gap > 0:
        bounds = np.linspace(0, n_obs, int(n_folds) + 1, dtype=int)
        for fold_idx in range(int(n_folds)):
            lo_te, hi_te = int(bounds[fold_idx]), int(bounds[fold_idx + 1])
            te_idx = np.arange(lo_te, hi_te, dtype=int)
            tr_mask = np.ones(n_obs, dtype=bool)
            tr_mask[max(0, lo_te - gap) : min(n_obs, hi_te + gap)] = False
            tr_idx = np.flatnonzero(tr_mask).astype(int)
            if tr_idx.size < 5 or te_idx.size < 1:
                raise ValueError(
                    f"Temporal purge_gap={gap} left insufficient train/test rows in fold {fold_idx}"
                )
            resolved_smpls.append((tr_idx, te_idx))
    else:
        perm_rows = np.random.default_rng(int(random_state)).permutation(
            np.arange(n_obs, dtype=int)
        )
        for te_idx in np.array_split(perm_rows, int(n_folds)):
            tr_mask = np.ones(n_obs, dtype=bool)
            tr_mask[te_idx] = False
            resolved_smpls.append(
                (np.flatnonzero(tr_mask).astype(int), np.sort(te_idx).astype(int))
            )

    # Validate every fold regardless of source (caller-supplied or generated).
    if len(resolved_smpls) < 2:
        raise ValueError(f"DoubleMLPLR requires >= 2 folds, got {len(resolved_smpls)}")

    seen_test_rows: list[np.ndarray] = []
    seen_test_clusters: list[np.ndarray] = []
    embargoes: list[int] = []
    resolved_smpls_cluster: list[tuple[list[np.ndarray], list[np.ndarray]]] = []
    all_cluster_ids = (
        np.arange(n_clusters, dtype=int) if n_clusters is not None else np.array([], dtype=int)
    )

    for fold_idx, (tr_idx, te_idx) in enumerate(resolved_smpls):
        if tr_idx.size < 5 or te_idx.size < 1:
            raise ValueError(
                f"Fold {fold_idx} has insufficient rows (train={tr_idx.size}, test={te_idx.size})"
            )
        if (
            int(tr_idx.min()) < 0
            or int(tr_idx.max()) >= n_obs
            or int(te_idx.min()) < 0
            or int(te_idx.max()) >= n_obs
        ):
            raise ValueError(f"Fold {fold_idx} contains out-of-range observation indices")
        if np.unique(tr_idx).size != tr_idx.size or np.unique(te_idx).size != te_idx.size:
            raise ValueError(f"Fold {fold_idx} contains duplicate indices")
        if np.intersect1d(tr_idx, te_idx).size > 0:
            raise ValueError(f"Fold {fold_idx} has overlapping train and test indices")
        seen_test_rows.append(te_idx)

        if cluster_codes is not None:
            tr_c = np.unique(cluster_codes[tr_idx])
            te_c = np.unique(cluster_codes[te_idx])
            if np.intersect1d(tr_c, te_c).size > 0:
                raise ValueError(f"Fold {fold_idx} leaks cluster/session IDs across train and test")
            seen_test_clusters.append(te_c)
            if cluster_chronological_valid:
                embargoes.append(_min_embargo_gap(tr_c, te_c))
            else:
                embargoes.append(0)
            non_te_c = np.setdiff1d(all_cluster_ids, te_c, assume_unique=False)
            resolved_smpls_cluster.append(([non_te_c], [te_c]))
        else:
            embargoes.append(_min_embargo_gap(tr_idx, te_idx))

    all_te = np.concatenate(seen_test_rows)
    if all_te.size != n_obs or not np.array_equal(np.sort(all_te), np.arange(n_obs, dtype=int)):
        raise ValueError("smpls test indices must form a disjoint partition of all observations")
    if cluster_codes is not None and n_clusters is not None:
        all_te_c = np.concatenate(seen_test_clusters)
        if all_te_c.size != n_clusters or not np.array_equal(np.sort(all_te_c), all_cluster_ids):
            raise ValueError(
                "Clustered smpls must assign every cluster cleanly to exactly one test fold"
            )

    verified_embargo_gap = min(embargoes) if embargoes else 0
    if gap > 0 and verified_embargo_gap < gap:
        raise ValueError(
            f"Sample splitting violates purge_gap={gap} (verified embargo={verified_embargo_gap})"
        )

    plr = dml.DoubleMLPLR(
        dml_data,
        ml_l=learner_l,
        ml_m=learner_m,
        n_folds=len(resolved_smpls),
        score=score,
        draw_sample_splitting=False,
    )
    if cluster_codes is not None:
        plr.set_sample_splitting([resolved_smpls], all_smpls_cluster=[resolved_smpls_cluster])
    else:
        plr.set_sample_splitting(resolved_smpls)

    plr.fit()
    conf = plr.confint(level=0.95)
    theta = float(plr.coef[0])
    se = float(plr.se[0])
    t_stat = float(plr.t_stat[0])
    pval = float(plr.pval[0])
    ci_lo = float(conf.iloc[0, 0])
    ci_hi = float(conf.iloc[0, 1])

    if not all(math.isfinite(val) for val in (theta, se, t_stat, pval, ci_lo, ci_hi)) or se <= 0.0:
        raise ValueError(
            "DoubleMLPLR produced non-finite estimate or non-positive standard error; "
            "treatment may be unidentified"
        )

    def _nuisance_loss(key: str) -> float | None:
        loss_map = getattr(plr, "nuisance_loss", None)
        if isinstance(loss_map, Mapping) and key in loss_map:
            vals = np.asarray(loss_map[key], dtype=float)
            if vals.size and bool(np.all(np.isfinite(vals))):
                return float(np.mean(vals))
        return None

    loss_metric_l = (
        "log_loss"
        if bool(plr._check_learner(learner_l, "ml_l", regressor=True, classifier=True))
        else "rmse"
    )
    loss_metric_m = (
        "log_loss"
        if bool(plr._check_learner(learner_m, "ml_m", regressor=True, classifier=True))
        else "rmse"
    )

    return {
        "method": "DoubleMLPLR",
        "score": score,
        "doubleml_version": dml_ver,
        "treatment_name": str(treatment_name),
        "n_obs": int(n_obs),
        "n_confounders": int(n_x),
        "n_clusters": int(n_clusters) if n_clusters is not None else None,
        "se_type": "cluster" if cluster_codes is not None else "iid",
        "purge_unit": "cluster" if cluster_codes is not None else "row",
        "n_folds": len(resolved_smpls),
        "purge_gap": int(purge_gap),
        "verified_embargo_gap": int(verified_embargo_gap),
        "custom_sample_splitting": custom_sample_splitting,
        "temporally_purged": bool(verified_embargo_gap > 0),
        "theta_hat": theta,
        "se": se,
        "t_stat": t_stat,
        "p_value": pval,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "causally_significant_p05": bool(math.isfinite(pval) and pval < 0.05),
        "nuisance_loss_l": _nuisance_loss("ml_l"),
        "nuisance_loss_m": _nuisance_loss("ml_m"),
        "nuisance_loss_metric_l": loss_metric_l,
        "nuisance_loss_metric_m": loss_metric_m,
    }


def run_starred_frontier_landscape_benchmark(
    *,
    lake_root: Path = disc.DEFAULT_MARKET_DATA_ROOT,
    manifest_dir: Path = disc.DEFAULT_DATA_ROOT / "manifests",
    output_path: Path | None = None,
    symbols: Sequence[str] = (
        "NVDA",
        "AMD",
        "PLTR",
        "TSLA",
        "INTC",
        "MSTR",
        "AAPL",
        "META",
        "MSFT",
        "AMZN",
    ),
    alpha: float = 0.10,
    max_hard_cap_pct: float = 0.02,
    write_manifest: bool = True,
    fit_cutoff_iso: str = STRICT_FIT_CUTOFF_ISO,
) -> dict[str, Any]:
    """Run all 5 L1/L2/L5/L12/L13 frontier engines on strictly FIT (<= 2026-10-01) data."""
    import lightgbm as lgb

    risk_sha = _verify_risk_kernel_immutable()
    cutoff_iso = _validate_strict_fit_cutoff(fit_cutoff_iso)
    cutoff_utc = f"{cutoff_iso}T23:59:59+00:00"
    sym_list = [str(s).strip().upper() for s in symbols if str(s).strip()]

    # 1. sqlglot PIT DuckDB SQL AST validation + read-only query on pre-wall calibration DB
    safe_sql = (
        "SELECT symbol, category, archetype, rth_min_trailing_pct "
        "FROM per_symbol_min_trailing "
        "WHERE rth_min_trailing_pct <= 0.02 "
        "ORDER BY symbol"
    )
    mutation_sql = "DROP TABLE per_symbol_min_trailing"
    lookahead_sql = "SELECT symbol, CURRENT_TIMESTAMP AS leaked_ts FROM per_symbol_min_trailing"
    sql_safe_res = disc.validate_pit_duckdb_sql(safe_sql, read_only=True, require_pit_safe=True)
    sql_mut_res = disc.validate_pit_duckdb_sql(mutation_sql, read_only=True, require_pit_safe=True)
    sql_look_res = disc.validate_pit_duckdb_sql(
        lookahead_sql, read_only=True, require_pit_safe=True
    )
    duckdb_rows_scanned = 0
    cal_db = manifest_dir / "historical_extreme_mover_calibration.duckdb"
    if sql_safe_res["ok"] and cal_db.is_file():
        import duckdb

        with duckdb.connect(
            str(cal_db),
            read_only=True,
            config=dict(duckdb_runtime_config(preserve_insertion_order=True)),
        ) as con:
            duckdb_rows_scanned = len(con.execute(sql_safe_res["normalized_sql"]).fetchall())

    sqlglot_section: dict[str, Any] = {
        "package": "sqlglot",
        "version": sql_safe_res["sqlglot_version"],
        "license": "MIT",
        "layer": "L1/L12",
        "safe_query_ok": bool(sql_safe_res["ok"]),
        "safe_query_tables": list(sql_safe_res["tables"]),
        "safe_query_rows_verified": int(duckdb_rows_scanned),
        "mutation_refused": not bool(sql_mut_res["ok"]),
        "mutation_violations": list(sql_mut_res["violations"]),
        "lookahead_refused": not bool(sql_look_res["ok"]),
        "lookahead_violations": list(sql_look_res["violations"]),
        "status": (
            "VERIFIED_PASS"
            if (sql_safe_res["ok"] and not sql_mut_res["ok"] and not sql_look_res["ok"])
            else "FAILED"
        ),
    }

    # 2. EdgarTools causal PIT SEC catalysts strictly <= 2026-10-15T23:59:59Z
    pub_dir = lake_root / "public-tables"
    sec_res = disc.load_causal_sec_catalysts(
        sym_list,
        as_of_utc=cutoff_utc,
        allow_network=False,
        lookback_days=45,
        parquet_dir=pub_dir,
    )
    sec_mid_probe = disc.load_causal_sec_catalysts(
        sym_list,
        as_of_utc="2026-10-01T12:00:00+00:00",
        allow_network=False,
        lookback_days=45,
        parquet_dir=pub_dir,
    )
    sec_top = sorted(
        (
            {
                "symbol": sym,
                "catalyst_score": float(info["catalyst_score"]),
                "recent_8k_count": int(info["recent_8k_count"]),
                "recent_10q_10k_count": int(info["recent_10q_10k_count"]),
                "insider_form4_count": int(info["insider_form4_count"]),
                "accepted_filings_count": int(info["accepted_filings_count"]),
                "excluded_future_filings": int(info["excluded_future_filings"]),
                "latest_form": info["latest_form"],
                "latest_accepted_utc": info["latest_accepted_utc"],
            }
            for sym, info in sec_res["by_symbol"].items()
        ),
        key=lambda r: (-float(r["catalyst_score"]), str(r["symbol"])),
    )
    edgar_section: dict[str, Any] = {
        "package": "edgartools",
        "version": sec_res["edgartools_version"],
        "license": "MIT",
        "layer": "L1/L2",
        "source": sec_res["source"],
        "as_of_utc": sec_res["as_of_utc"],
        "pit_safe": bool(sec_res["pit_safe"]),
        "prewall_compliant": bool(sec_res["prewall_compliant"]),
        "symbols_scanned": int(sec_res["symbols_count"]),
        "total_accepted_filings": int(sec_res["total_accepted_filings"]),
        "excluded_future_filings_at_wall": int(sec_res["excluded_future_filings"]),
        "mid_window_pit_future_excluded": int(sec_mid_probe["excluded_future_filings"]),
        "top_catalyst_symbols": sec_top,
        "status": "VERIFIED_PASS" if sec_res["pit_safe"] else "FAILED",
    }

    # 3. skchange structural regime changepoints & CAPA anomaly segments on real pre-wall 1m bars
    skchange_syms = ["SPY", "QQQ", "SOXX", "NVDA"]
    sk_by_sym: dict[str, dict[str, Any]] = {}
    sk_days_used: list[str] = []
    sk_ver = "unknown"
    bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
    avail_days = (
        sorted(
            p.name
            for p in bars_root.iterdir()
            if p.is_dir() and _is_valid_iso_date_le(p.name, cutoff_iso)
        )
        if bars_root.is_dir()
        else []
    )
    target_days = avail_days[-3:] if len(avail_days) >= 3 else avail_days
    bar_frames: list[pl.DataFrame] = []
    for d_str in target_days:
        try:
            df_day = disc.load_minute_bars_day(
                d_str,
                symbols=[*skchange_syms, "SOXL", "TSLA", "AMD"],
                root=lake_root,
                validate=False,
            )
            if df_day.height > 0:
                bar_frames.append(df_day)
                sk_days_used.append(d_str)
        except FileNotFoundError:
            continue

    combined_bars = (
        pl.concat(bar_frames, how="vertical_relaxed").sort(["symbol", "t_ns"])
        if bar_frames
        else pl.DataFrame()
    )
    for sym in skchange_syms:
        if combined_bars.height > 0:
            sdf = combined_bars.filter(pl.col("symbol") == sym).sort("t_ns")
        else:
            sdf = pl.DataFrame()
        if sdf.height >= 30:
            # Cap tail to last 390 pre-wall bars (~1 full RTH session) for crisp fast PELT/CAPA
            tail_c = sdf.tail(390)["c"].to_numpy().astype(float)
            rets = np.diff(np.log(np.maximum(tail_c, 1e-6)))
            res_sk = disc.detect_skchange_regime_anomalies(rets, min_segment_length=5)
            sk_ver = str(res_sk["skchange_version"])
            sk_by_sym[sym] = {
                "n_observations": int(res_sk["n_observations"]),
                "n_changepoints": int(res_sk["n_changepoints"]),
                "changepoints": list(res_sk["changepoints"][:10]),
                "n_anomaly_segments": int(res_sk["n_anomaly_segments"]),
                "anomaly_segments": list(res_sk["anomaly_segments"][:5]),
                "latest_regime_break": bool(res_sk["latest_regime_break"]),
            }

    total_cps = sum(int(v["n_changepoints"]) for v in sk_by_sym.values())
    total_anoms = sum(int(v["n_anomaly_segments"]) for v in sk_by_sym.values())
    skchange_section: dict[str, Any] = {
        "package": "skchange",
        "version": sk_ver,
        "license": "BSD-3-Clause",
        "layer": "L2/L13",
        "prewall_sessions_used": sk_days_used,
        "symbols_analyzed": sorted(sk_by_sym.keys()),
        "total_changepoints": int(total_cps),
        "total_anomaly_segments": int(total_anoms),
        "any_latest_regime_break": any(bool(v["latest_regime_break"]) for v in sk_by_sym.values()),
        "by_symbol": sk_by_sym,
        "status": "VERIFIED_PASS" if sk_by_sym else "INSUFFICIENT_DATA",
    }

    # 4. shapiq k-SII order-2 feature interactions on real pre-wall early-mover GBDT ranker
    audit_path = manifest_dir / "historical_early_mover_audit_manifest.json"
    shapiq_fnames = [
        "abs_daily_move_pct",
        "rvol",
        "vol_buildup_ratio",
        "technical_alignment_score",
        "detect_rank",
        "time_to_first_detect_mins",
    ]
    shapiq_rows: list[tuple[str, list[float], float]] = []
    if audit_path.is_file():
        audit_doc = json.loads(audit_path.read_text(encoding="utf-8"))
        audit_status = str(
            audit_doc.get("status")
            or audit_doc.get("quarantine_status")
            or audit_doc.get("manifest_status")
            or ""
        ).upper()
        if not (audit_doc.get("quarantined") is True or "QUARANTINED" in audit_status):
            tl = list((audit_doc.get("prewall_benchmark") or {}).get("timeline") or [])
            for row in tl:
                d_str = str(row.get("date") or "")
                if not d_str or not _is_valid_iso_date_le(d_str, cutoff_iso):
                    continue
                assert_pre_wall_date(d_str)
                feats = [
                    abs(float(row.get("daily_move_pct") or 0.0)),
                    float(row.get("rvol") or 0.0),
                    float(row.get("vol_buildup_ratio") or 0.0),
                    float(row.get("technical_alignment_score") or 0.0),
                    float(row.get("detect_rank") or 15.0),
                    float(row.get("time_to_first_detect_mins") or 0.0),
                ]
                target = max(0.0, float(row.get("post_detect_mfe_pct") or 0.0)) / 100.0
                if all(math.isfinite(v) for v in feats) and math.isfinite(target):
                    shapiq_rows.append((d_str, feats, target))

    shapiq_rows.sort(key=lambda item: item[0])
    shapiq_section: dict[str, Any]
    if len(shapiq_rows) >= 24:
        x_m = np.asarray([r[1] for r in shapiq_rows], dtype=float)
        y_m = np.asarray([r[2] for r in shapiq_rows], dtype=float)
        split_i = max(16, int(len(shapiq_rows) * 0.70))
        x_tr_s, y_tr_s = x_m[:split_i], y_m[:split_i]
        x_ev_s = x_m[split_i:]
        lgbm_threads = disc._env_positive_int("TIER0_LGBM_THREADS", 4)
        ranker = lgb.LGBMRegressor(
            n_estimators=24,
            max_depth=3,
            learning_rate=0.05,
            num_leaves=7,
            min_child_samples=5,
            n_jobs=lgbm_threads,
            random_state=42,
            verbosity=-1,
        )
        ranker.fit(x_tr_s, y_tr_s)
        sq_res = disc.compute_shapiq_interactions(
            ranker,
            x_tr_s,
            x_ev_s,
            shapiq_fnames,
            max_order=2,
            max_eval_rows=32,
        )
        shapiq_section = {
            "package": "shapiq",
            "version": sq_res["shapiq_version"],
            "license": "MIT",
            "layer": "L2/L13",
            "dataset": "historical_early_mover_audit_manifest.prewall_benchmark",
            "prewall_cutoff": cutoff_iso,
            "fit_cutoff_iso": cutoff_iso,
            "train_rows": int(x_tr_s.shape[0]),
            "eval_rows": int(sq_res["n_eval_rows"]),
            "index": sq_res["index"],
            "max_order": int(sq_res["max_order"]),
            "explainer_backend": sq_res["explainer_backend"],
            "main_effects": sq_res["main_effects"],
            "top_interaction": sq_res["top_interaction"],
            "top_5_interactions": sq_res["pairwise_interactions"][:5],
            "status": "VERIFIED_PASS",
        }
    else:
        shapiq_section = {
            "package": "shapiq",
            "version": "unknown",
            "license": "MIT",
            "layer": "L2/L13",
            "status": "INSUFFICIENT_DATA",
        }

    # 5. MAPIE SplitConformalRegressor on real pre-wall 5-minute noise excursion (bounded <= 2.00%)
    conformal_x: list[list[float]] = []
    conformal_y: list[float] = []
    conformal_syms_used: list[str] = []
    if combined_bars.height > 0:
        for sym in ("NVDA", "SPY", "QQQ", "SOXX", "SOXL", "AMD", "TSLA"):
            sdf = combined_bars.filter(pl.col("symbol") == sym).sort("t_ns")
            if sdf.height < 80:
                continue
            conformal_syms_used.append(sym)
            o_arr = sdf["o"].to_numpy().astype(float)
            h_arr = sdf["h"].to_numpy().astype(float)
            l_arr = sdf["l"].to_numpy().astype(float)
            c_arr = sdf["c"].to_numpy().astype(float)
            v_arr = sdf["v"].to_numpy().astype(float)
            n_b = int(c_arr.size)
            # Sample every 5th bar strictly causally so 5m targets are non-overlapping
            for idx in range(20, n_b - 6, 5):
                c_now = max(1e-6, float(c_arr[idx]))
                ret1 = abs(c_now / max(1e-6, float(c_arr[idx - 1])) - 1.0)
                ret5 = abs(c_now / max(1e-6, float(c_arr[idx - 5])) - 1.0)
                win_c = c_arr[idx - 15 : idx + 1]
                win_rets = np.diff(np.log(np.maximum(win_c, 1e-6)))
                vol15 = float(np.std(win_rets))
                rng_pct = max(0.0, float(h_arr[idx] - l_arr[idx])) / c_now
                v_base = max(1.0, float(np.mean(v_arr[idx - 15 : idx])))
                v_ratio = min(20.0, float(v_arr[idx]) / v_base)
                body_pct = abs(float(c_arr[idx] - o_arr[idx])) / c_now
                # Causal forward 5-bar adverse/noise range fraction relative to entry close
                fwd_hi = float(np.max(h_arr[idx + 1 : idx + 6]))
                fwd_lo = float(np.min(l_arr[idx + 1 : idx + 6]))
                fwd_noise_pct = min(0.05, max(0.0, (fwd_hi - fwd_lo) / c_now))
                row_f = [ret1, ret5, vol15, rng_pct, v_ratio, body_pct]
                if all(math.isfinite(val) for val in row_f) and math.isfinite(fwd_noise_pct):
                    conformal_x.append(row_f)
                    conformal_y.append(fwd_noise_pct)

    mapie_section: dict[str, Any]
    if len(conformal_x) >= 60:
        cx = np.asarray(conformal_x, dtype=float)
        cy = np.asarray(conformal_y, dtype=float)
        n_tot = int(cx.shape[0])
        i_tr = int(n_tot * 0.60)
        i_cal = int(n_tot * 0.80)
        conf_res = fit_conformal_excursion_intervals(
            cx[:i_tr],
            cy[:i_tr],
            cx[i_tr:i_cal],
            cy[i_tr:i_cal],
            cx[i_cal:],
            y_eval=cy[i_cal:],
            alpha=alpha,
            max_hard_cap_pct=max_hard_cap_pct,
        )
        mapie_section = {
            "package": "mapie",
            "version": conf_res["mapie_version"],
            "license": "BSD-3-Clause",
            "layer": "L5/L13",
            "method": conf_res["method"],
            "prewall_sessions_used": sk_days_used,
            "symbols_used": conformal_syms_used,
            "alpha": conf_res["alpha"],
            "target_coverage": conf_res["target_coverage"],
            "n_train": conf_res["n_train"],
            "n_cal": conf_res["n_cal"],
            "n_eval": conf_res["n_eval"],
            "empirical_coverage": conf_res["empirical_coverage"],
            "cal_empirical_coverage": conf_res["cal_empirical_coverage"],
            "eval_empirical_coverage": conf_res["eval_empirical_coverage"],
            "mean_interval_width": conf_res["mean_interval_width"],
            "uncertainty_width_threshold": conf_res["uncertainty_width_threshold"],
            "abstain_rate": conf_res["abstain_rate"],
            "max_hard_cap_pct": conf_res["max_hard_cap_pct"],
            "risk_cap_enforced": bool(
                conf_res["risk_cap_enforced"]
                and float(conf_res["max_conformal_trailing_pct"]) <= 0.02
            ),
            "mean_conformal_trailing_pct": conf_res["mean_conformal_trailing_pct"],
            "max_conformal_trailing_pct": conf_res["max_conformal_trailing_pct"],
            "sample_intervals": conf_res["intervals"][:8],
            "status": (
                "VERIFIED_PASS"
                if float(conf_res["max_conformal_trailing_pct"]) <= 0.02
                else "FAILED"
            ),
        }
    else:
        mapie_section = {
            "package": "mapie",
            "version": "unknown",
            "license": "BSD-3-Clause",
            "layer": "L5/L13",
            "status": "INSUFFICIENT_DATA",
        }

    engines = {
        "sqlglot_pit_sql_guard": sqlglot_section,
        "edgartools_pit_sec_catalysts": edgar_section,
        "skchange_regime_anomalies": skchange_section,
        "shapiq_gbdt_interactions": shapiq_section,
        "mapie_conformal_excursion": mapie_section,
    }
    passed_count = sum(1 for item in engines.values() if item.get("status") == "VERIFIED_PASS")
    manifest: dict[str, Any] = {
        "schema_version": "tier0.starred-frontier-landscape.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "prewall_cutoff": cutoff_iso,
        "prewall_cutoff_iso": cutoff_iso,
        "fit_cutoff_iso": cutoff_iso,
        "risk_kernel_sha256": risk_sha,
        "summary": {
            "engines_total": len(engines),
            "engines_verified_pass": int(passed_count),
            "all_engines_pass": passed_count == len(engines),
            "zero_banned_packages": True,
            "lazy_imports_enforced": True,
            "risk_stop_cap_pct": round(float(max_hard_cap_pct), 6),
        },
        "versions": {
            "mapie": mapie_section.get("version"),
            "skchange": skchange_section.get("version"),
            "shapiq": shapiq_section.get("version"),
            "sqlglot": sqlglot_section.get("version"),
            "edgartools": edgar_section.get("version"),
        },
        "engines": engines,
    }

    if write_manifest:
        dest = output_path or (manifest_dir / "starred_frontier_landscape_manifest.json")
        _atomic_write_json_manifest(dest, manifest)
    return manifest


def _is_strict_int(val: Any) -> TypeIs[int]:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite_real(val: Any) -> bool:
    if isinstance(val, bool) or not isinstance(val, (int, float, Decimal)):
        return False
    try:
        return math.isfinite(float(val))
    except (OverflowError, ValueError, TypeError):
        # R6 F10: e.g. `10**400` cannot be represented as a float -> malformed, never raises.
        return False


def _evaluate_l1_gate1(
    l1: Mapping[str, Any] | None,
    *,
    min_l1_fills: int = MIN_CPCV_SAMPLES,
    expected_side: Literal["BUY", "SELL", "COMBINED"] | None = None,
    require_side: bool = False,
) -> tuple[bool, int]:
    """Fail-closed Gate 1 check: affirmative submission, valid counts & observable markout."""
    if not isinstance(l1, Mapping) or not l1:
        return False, 0
    if l1.get("error"):
        return False, 0
    if not _is_strict_int(min_l1_fills) or min_l1_fills < 1:
        return False, 0
    req_fills = int(min_l1_fills)

    # Affirmative submission evidence required; never infer submission from fill counts.
    if l1.get("passive_order_submitted") is not True:
        return False, 0

    if "passive_fills" in l1:
        raw_fills = l1["passive_fills"]
        if not _is_strict_int(raw_fills) or raw_fills <= 0:
            return False, 0
        fills = int(raw_fills)
        if "passive_filled" in l1:
            raw_filled = l1["passive_filled"]
            if isinstance(raw_filled, bool):
                if raw_filled is not True:
                    return False, 0
            elif _is_strict_int(raw_filled):
                if int(raw_filled) != fills:
                    return False, 0
            else:
                return False, 0
    elif "passive_filled" in l1:
        raw_fills = l1["passive_filled"]
        if not _is_strict_int(raw_fills) or raw_fills <= 0:
            return False, 0
        fills = int(raw_fills)
    else:
        return False, 0

    if "side" in l1:
        raw_side = l1["side"]
        allowed_sides = ("COMBINED",) if expected_side == "COMBINED" else ("BUY", "SELL")
        if not isinstance(raw_side, str) or raw_side.upper() not in allowed_sides:
            return False, fills
        if expected_side is not None and raw_side.upper() != expected_side:
            return False, fills
    elif require_side and expected_side is not None:
        return False, fills

    # Validate receipt count & ratio consistency before evaluating thresholds.
    submitted_cnt: int | None = None
    if "passive_orders_submitted" in l1:
        raw_sub = l1["passive_orders_submitted"]
        if not _is_strict_int(raw_sub) or int(raw_sub) < 1 or fills > int(raw_sub):
            return False, fills
        submitted_cnt = int(raw_sub)

    if "orders_evaluated" in l1:
        raw_eval = l1["orders_evaluated"]
        if not _is_strict_int(raw_eval) or int(raw_eval) < 1 or fills > int(raw_eval):
            return False, fills
        if submitted_cnt is not None and submitted_cnt > int(raw_eval):
            return False, fills

    if "partial_fills" in l1:
        raw_part = l1["partial_fills"]
        if not _is_strict_int(raw_part) or int(raw_part) < 0 or int(raw_part) > fills:
            return False, fills

    if "events_replayed" not in l1:
        return False, fills
    raw_ev = l1["events_replayed"]
    if not _is_strict_int(raw_ev) or int(raw_ev) < 1:
        return False, fills

    if "fill_rate" in l1:
        raw_fr = l1["fill_rate"]
        if not _is_finite_real(raw_fr):
            return False, fills
        fr = float(raw_fr)
        if fr <= 0.0 or fr > 1.0:
            return False, fills
        if submitted_cnt is not None and abs(fr - (fills / submitted_cnt)) > 0.01:
            return False, fills

    for ratio_key in ("fill_ratio", "mean_fill_ratio"):
        if ratio_key in l1:
            # R10 P2-1: finite NumPy scalars are valid ratios; bool / non-finite never are.
            rv = _gate1_quantity(l1[ratio_key])
            if rv is None or rv <= 0.0 or rv > 1.0:
                return False, fills

    if "markout_observable" in l1 and l1["markout_observable"] is not True:
        return False, fills

    if "observable_markout_fills" in l1:
        raw_obs = l1["observable_markout_fills"]
        if not _is_strict_int(raw_obs) or int(raw_obs) != fills:
            return False, fills

    has_mk = "markout_bps" in l1
    has_mean_mk = "mean_markout_bps" in l1
    if not has_mk and not has_mean_mk:
        return False, fills

    primary_markouts: list[float] = []
    for mk_key in ("markout_bps", "mean_markout_bps"):
        if mk_key not in l1:
            continue
        raw_mk = l1[mk_key]
        if not _is_finite_real(raw_mk):
            return False, fills
        primary_markouts.append(float(raw_mk))

    if "median_markout_bps" in l1 and not _is_finite_real(l1["median_markout_bps"]):
        return False, fills

    if not primary_markouts:
        return False, fills
    # R6 F2: a fill count above one must be backed by a complete per-order sequence whose
    # affirmative `passive_filled` flags sum exactly to it (COMBINED counts derive from its
    # BUY/SELL constituents and are verified by the H110 lineage check).
    if fills > 1 and expected_side != "COMBINED":
        orders = l1.get("order_receipts")
        if (
            not isinstance(orders, Sequence)
            or isinstance(orders, (str, bytes))
            or len(orders) < fills
            or not all(isinstance(o, Mapping) for o in orders)
            # R8 P1-2: a counted fill needs positive, finite, unrounded executed quantity.
            or sum(
                1
                for o in orders
                if o.get("passive_filled") is True
                and (_gate1_quantity(o.get("exec_qty")) or 0.0) > 0.0
            )
            != fills
            # R9/R10 P1-2: every recorded requested size / fill ratio reconciles with it.
            or any(
                any(k in o for k in GATE1_ORDER_QUANTITY_KEYS) and _gate1_quantity_mismatch(o)
                for o in orders
            )
        ):
            return False, fills
    return bool(fills >= req_fills and all(mk >= -20.0 for mk in primary_markouts)), fills


def _gate1_promotion_eligibility(
    l1: Mapping[str, Any] | None,
    *,
    diagnostic_gate1: bool,
    expected_side: Literal["BUY", "SELL"] | None,
) -> tuple[bool, str | None]:
    """Promotion-grade Gate 1: directional lineage, >= 16 fills & fixed-horizon eligibility.

    The caller's `min_l1_fills` only drives the diagnostic Gate-1 flag; promotion always requires
    an explicitly sided receipt matching the evaluated direction with `>= MIN_CPCV_SAMPLES` valid
    fills and the shared `verify_gate1_fixed_horizon_eligibility` contract.
    """
    if not diagnostic_gate1:
        return False, "gate1_diagnostic_failed"
    if expected_side is None:
        return False, "gate1_unscoped_side"
    floor_ok, fills = _evaluate_l1_gate1(
        l1, min_l1_fills=MIN_CPCV_SAMPLES, expected_side=expected_side, require_side=True
    )
    if not floor_ok or not isinstance(l1, Mapping):
        if fills < MIN_CPCV_SAMPLES:
            return False, "gate1_promotion_fill_floor"
        return False, "gate1_directional_lineage"
    return verify_gate1_fixed_horizon_eligibility(l1)


def evaluate_six_gate_falsification(
    *,
    bars_df: pl.DataFrame,
    signals_by_ts: dict[int, int] | None,
    n_trials_total: int,
    cost_bps_1x: Decimal = Decimal("4.0"),
    cost_bps_2x: Decimal = Decimal("8.0"),
    l1_quotes_df: pl.DataFrame | None = None,
    l1_trades_df: pl.DataFrame | None = None,
    l1_side: str = "BUY",
    min_l1_fills: int = MIN_CPCV_SAMPLES,
    backtest_kwargs: dict[str, Any] | None = None,
    mlflow_tracking_uri: str | None = None,
    experiment_name: str = "tier0-sota-falsification",
    run_name: str | None = None,
    pbo: float | None = None,
    trial_returns: Sequence[np.ndarray] | None = None,
    precomputed_bt_1x: Any | None = None,
    precomputed_bt_2x: Any | None = None,
    precomputed_l1_markout: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full 6-gate falsification (hftbacktest L1, 1x/2x, CPCV, DSR/PBO, SPA, HAC)."""
    bt_extra = dict(backtest_kwargs or {})
    bt1 = (
        precomputed_bt_1x
        if precomputed_bt_1x is not None
        else run_nautilus_signal_backtest(
            bars_df, signals_by_ts, cost_bps_per_side=cost_bps_1x, **bt_extra
        )
    )
    bt2 = (
        precomputed_bt_2x
        if precomputed_bt_2x is not None
        else run_nautilus_signal_backtest(
            bars_df, signals_by_ts, cost_bps_per_side=cost_bps_2x, **bt_extra
        )
    )
    kw: dict[str, Any] = {
        "n_trials_total": n_trials_total,
        "pbo": pbo,
        "trial_returns": trial_returns,
    }
    f1 = falsify_trade_returns(np.asarray(bt1.trade_returns, float), **kw)
    f2 = falsify_trade_returns(np.asarray(bt2.trade_returns, float), **kw)
    l1: dict[str, Any] | None = None
    if precomputed_l1_markout is not None:
        # R11 P1-1: supplied raw frames are preflighted before any precomputed reuse.
        _preflight_l1_inputs(None, l1_quotes_df, l1_trades_df, None)
        l1 = dict(precomputed_l1_markout)
    elif l1_quotes_df is not None and l1_trades_df is not None:
        sym = str(bars_df["symbol"][0] if "symbol" in bars_df.columns else "TEST").upper()
        l1 = evaluate_hftbacktest_queue_markout(
            l1_quotes_df, l1_trades_df, symbol=sym, side=l1_side
        )
    elif l1_quotes_df is not None or l1_trades_df is not None:
        l1 = {
            "passive_order_submitted": False,
            "passive_fills": 0,
            "markout_bps": float("nan"),
            "error": "partial_l1_evidence_missing_quotes_or_trades",
        }
    exp_side: Literal["BUY", "SELL"] | None = (
        "BUY" if l1_side == "BUY" else ("SELL" if l1_side == "SELL" else None)
    )
    g1, l1_fills = _evaluate_l1_gate1(l1, min_l1_fills=min_l1_fills, expected_side=exp_side)
    g1_prom, g1_prom_reason = _gate1_promotion_eligibility(
        l1, diagnostic_gate1=bool(g1), expected_side=exp_side
    )
    hlz_t = hlz_t_hurdle(n_trials_total)
    c1, c2 = f1["gate_checks"], f2["gate_checks"]
    g2 = (
        math.isfinite(float(bt1.total_return_pct))
        and math.isfinite(float(bt2.total_return_pct))
        and float(bt1.total_return_pct) > 0.0
        and float(bt2.total_return_pct) > 0.0
        and c1["2_return_positive"]
        and c2["2_return_positive"]
    )
    g3 = c1["3_cpcv_oos_positive"] and c2["3_cpcv_oos_positive"]
    g4 = c1["4_dsr_pbo_credible"] and c2["4_dsr_pbo_credible"]
    g5 = c1["5_hansen_spa_significant"] and c2["5_hansen_spa_significant"]
    g6 = c1["6_hac_t_stat_significant"] and c2["6_hac_t_stat_significant"]
    gates = {
        "1_hftbacktest_l1_markout": bool(g1),
        "2_cost_1x_2x_survival": bool(g2),
        "3_cpcv_oos_positive": bool(g3),
        "4_dsr_pbo_credible": bool(g4),
        "5_hansen_spa_significant": bool(g5),
        "6_hac_t_stat_significant": bool(g6),
    }
    promoted = bool(all(gates.values()) and g1_prom)
    rep: dict[str, Any] = {
        "n_trials_total": n_trials_total,
        "hlz_t_hurdle": round(hlz_t, 4),
        "gate1_passive_fills": l1_fills,
        "gate1_min_l1_fills": max(1, int(min_l1_fills)),
        "gate1_promotion_eligible": bool(g1_prom),
        "gate1_promotion_ineligible_reason": g1_prom_reason,
        "gate6_hac_t_1x": float(f1["hac_t_raw"]),
        "gate6_hac_t_2x": float(f2["hac_t_raw"]),
        "gate6_hurdle": hlz_t,
        "gates": gates,
        "promoted": promoted,
        "verdict": "PROMOTE" if promoted else "DISCARD",
        "bt_1x": bt1,
        "bt_2x": bt2,
        "falsification_1x": f1,
        "falsification_2x": f2,
        "l1_markout": l1,
    }
    if mlflow_tracking_uri:
        rep["mlflow_run_id"] = log_falsification_to_mlflow(
            rep,
            tracking_uri=mlflow_tracking_uri,
            experiment_name=experiment_name,
            run_name=run_name,
        )
    return rep


def _l1_frame_sha256(df: pl.DataFrame) -> str:
    """R11 P1-1: content digest of one market frame (schema + values, chunk-layout independent)."""
    buf = io.BytesIO()
    df.rechunk().write_ipc(buf, compression="uncompressed")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _l1_replay_input_sha256(symbol: str, entry_ts_ns: int | None, quotes: str, trades: str) -> str:
    """R11 P1-1: digest binding one replayed order to its symbol, decision and frame contents."""
    body = json.dumps([symbol, entry_ts_ns, quotes, trades], separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _preflight_l1_inputs(
    slices: Any,
    quotes_df: pl.DataFrame | None,
    trades_df: pl.DataFrame | None,
    horizon_ns: int | None,
) -> None:
    """R11 P1-1: lossless pre-wall preflight of every supplied market frame and requested label.

    Runs before any precomputed-cache reuse, so a supplied frame or decision past the cutoff
    raises `PreWallViolationError` whether or not a cache is also supplied.
    """
    frames: list[tuple[str, Any]] = [("quotes_df", quotes_df), ("trades_df", trades_df)]
    requests: list[int] = []
    for item in slices if slices is not None else ():
        if isinstance(item, (tuple, list)) and len(item) in (3, 4):
            frames += [("quotes_df", item[1]), ("trades_df", item[2])]
            if len(item) == 4 and item[3] is not None:
                requests.append(int(item[3]))
    checked: set[int] = set()
    for name, frame in frames:
        if isinstance(frame, pl.DataFrame) and frame.height > 0 and id(frame) not in checked:
            _lossless_prewall_t_ns(frame, frame=name)
            checked.add(id(frame))
    for entry in requests:
        _assert_prewall_request(entry, horizon_ns)


def _l1_cached_horizon_is(doc: Any, horizon_ns: int) -> bool:
    """R11 P1-1: a cached side and every one of its orders carry exactly the requested horizon."""
    if not isinstance(doc, Mapping):
        return False
    raw = doc.get("order_receipts", [doc])
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return False
    horizons = [doc.get("markout_horizon_ns")] + [
        o.get("markout_horizon_ns") if isinstance(o, Mapping) else None for o in raw
    ]
    return all(_is_strict_int(h) and int(h) == horizon_ns for h in horizons)


def _l1_selection_identities(slices: Any) -> list[tuple[str, int]] | None:
    """R10 P1-1: `(SYMBOL, decision ns)` per explicitly selected slice, `None` if unresolvable."""
    out: list[tuple[str, int]] = []
    try:
        for item in slices:
            if len(item) != 4 or not _is_strict_int(item[3]):
                return None
            out.append((str(item[0]).upper(), int(item[3])))
    except TypeError:
        return None
    return out


def _l1_selection_digests(slices: Any) -> list[str] | None:
    """R11 P1-1: replay-input digest per explicitly selected slice, `None` if unresolvable."""
    out: list[str] = []
    memo: dict[int, str] = {}
    try:
        for item in slices:
            sym, quotes, trades, entry = item
            if not (isinstance(quotes, pl.DataFrame) and isinstance(trades, pl.DataFrame)):
                return None
            q_d = memo.setdefault(id(quotes), _l1_frame_sha256(quotes))
            t_d = memo.setdefault(id(trades), _l1_frame_sha256(trades))
            out.append(_l1_replay_input_sha256(str(sym).upper(), int(entry), q_d, t_d))
    except (TypeError, ValueError):
        return None
    return out


def _l1_receipt_matches_selection(
    doc: Any,
    wanted: list[tuple[str, int]] | None,
    digests: list[str] | None = None,
    horizon_ns: int | None = None,
) -> bool:
    """R10/R11 P1-1: a cached side is exactly the selected replay.

    Identity, order and count of the selected signals (R10), plus (R11) the requested horizon on
    the side and every order, and each order's recorded `replay_input_sha256` equal to the digest
    of the explicitly supplied market frames.
    """
    if wanted is None or not isinstance(doc, Mapping):
        return False
    if horizon_ns is not None and not _l1_cached_horizon_is(doc, horizon_ns):
        return False
    raw = doc.get("order_receipts", [doc])
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return False
    got: list[tuple[str, int]] = []
    for o in raw:
        if not isinstance(o, Mapping) or not _is_strict_int(o.get("entry_ts_ns")):
            return False
        got.append((str(o.get("symbol", "")).upper(), int(o["entry_ts_ns"])))
    n_eval = doc.get("orders_evaluated", len(got))
    if (
        digests is not None
        and [o.get("replay_input_sha256") if isinstance(o, Mapping) else None for o in raw]
        != digests
    ):
        return False
    return got == wanted and _is_strict_int(n_eval) and int(n_eval) == len(wanted)


def evaluate_early_second_six_gate_falsification(
    *,
    long_returns_1x: Sequence[float] | np.ndarray,
    short_returns_1x: Sequence[float] | np.ndarray,
    long_returns_2x: Sequence[float] | np.ndarray | None = None,
    short_returns_2x: Sequence[float] | np.ndarray | None = None,
    combined_returns_1x: Sequence[float] | np.ndarray | None = None,
    combined_returns_2x: Sequence[float] | np.ndarray | None = None,
    n_trials_total: int,
    trial_returns: Sequence[np.ndarray] | None = None,
    trial_returns_by_leg: Mapping[str, Sequence[np.ndarray]] | None = None,
    pbo: float | None = None,
    l1_quotes_df: pl.DataFrame | None = None,
    l1_trades_df: pl.DataFrame | None = None,
    l1_slices: Sequence[
        tuple[str, pl.DataFrame, pl.DataFrame] | tuple[str, pl.DataFrame, pl.DataFrame, int | None]
    ]
    | None = None,
    l1_symbol: str = "MRNA",
    l1_side: Literal["BUY", "SELL", "BOTH", "LONG", "SHORT"] | None = None,
    min_l1_fills: int = MIN_CPCV_SAMPLES,
    l1_markout_horizon_ns: int | None = None,
    cost_delta_2x_bps: float = 4.0,
    precomputed_l1_markout: Mapping[str, Any] | None = None,
    precomputed_l1_markout_by_leg: Mapping[str, Mapping[str, Any] | None] | None = None,
    mlflow_tracking_uri: str | None = None,
    experiment_name: str = "tier0-sota-early-second-falsification",
    run_name: str | None = None,
) -> dict[str, Any]:
    """Run independent 6-gate falsification across LONG, SHORT & COMBINED legs (1x/2x + L1).

    Enforces:
    - Gate 1: Rust `hftbacktest` (`RiskAdverseQueueModel`, default `NoPartialFillExchange`,
      `IntpOrderLatency`, `passive_fills >= min_l1_fills` defaulting to `16`, fail-closed on
      missing/partial/unobservable L1 evidence). Directional receipts are strictly bound to their
      own side (`BUY` -> `LONG`, `SELL` -> `SHORT`), and `COMBINED` requires BOTH constituent legs
      to pass Gate 1 independently.
    - Gates 2-6: `falsify_trade_returns` independently on `LONG`, `SHORT`, and `COMBINED` legs at
      both `1x` and `2x` costs (`>= 48` trades/leg, `skfolio` `8/3` CPCV `>= 16` OOS paths,
      `trial_returns` / PBO < 0.50, DSR >= 0.95, Hansen SPA p < 0.05, Newey-West HAC >= HLZ).
    """

    def _missing_dir_l1(side_lbl: str, reason: str) -> dict[str, Any]:
        return {
            "side": side_lbl,
            "passive_order_submitted": False,
            "passive_fills": 0,
            "markout_bps": None,
            "markout_observable": False,
            "error": reason,
        }

    def _extract_dir_map(src: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        raw_l = src["LONG"] if "LONG" in src else src.get("BUY")
        raw_s = src["SHORT"] if "SHORT" in src else src.get("SELL")
        l_doc = (
            dict(raw_l)
            if isinstance(raw_l, Mapping)
            else _missing_dir_l1("BUY", "missing_long_l1_evidence")
        )
        s_doc = (
            dict(raw_s)
            if isinstance(raw_s, Mapping)
            else _missing_dir_l1("SELL", "missing_short_l1_evidence")
        )
        return l_doc, s_doc

    # R11 P1-1: a requested direction / horizon (explicit argument) binds every cached side; the
    # replay paths keep their historical defaults (BUY, 30 s) when the argument is omitted.
    side_requested = l1_side is not None
    side_eff = (
        {"LONG": "BUY", "SHORT": "SELL"}.get(str(l1_side).upper(), str(l1_side).upper())
        if l1_side is not None
        else "BUY"
    )
    horizon_eff = int(l1_markout_horizon_ns) if l1_markout_horizon_ns is not None else 30 * 10**9
    has_cache = precomputed_l1_markout_by_leg is not None or precomputed_l1_markout is not None
    if has_cache:
        # R11 P1-1: every supplied market frame and requested label is preflighted BEFORE reuse.
        _preflight_l1_inputs(l1_slices, l1_quotes_df, l1_trades_df, horizon_eff)

    l1_long: dict[str, Any]
    l1_short: dict[str, Any]
    if precomputed_l1_markout_by_leg is not None:
        l1_long, l1_short = _extract_dir_map(precomputed_l1_markout_by_leg)
    elif precomputed_l1_markout is not None:
        if isinstance(precomputed_l1_markout, Mapping) and any(
            k in precomputed_l1_markout for k in ("LONG", "SHORT", "BUY", "SELL")
        ):
            l1_long, l1_short = _extract_dir_map(precomputed_l1_markout)
        elif isinstance(precomputed_l1_markout, Mapping):
            raw_s = precomputed_l1_markout.get("side")
            side_norm = raw_s.upper() if isinstance(raw_s, str) else None
            if side_norm == "BUY":
                l1_long = (
                    dict(precomputed_l1_markout)
                    if side_eff in ("BUY", "BOTH")
                    else _missing_dir_l1("BUY", "l1_side_mismatch")
                )
                l1_short = _missing_dir_l1("SELL", "missing_short_l1_evidence")
            elif side_norm == "SELL":
                l1_long = _missing_dir_l1("BUY", "missing_long_l1_evidence")
                l1_short = (
                    dict(precomputed_l1_markout)
                    if side_eff in ("SELL", "BOTH")
                    else _missing_dir_l1("SELL", "l1_side_mismatch")
                )
            elif side_norm is None and side_eff == "BUY":
                l1_long = dict(precomputed_l1_markout)
                l1_short = _missing_dir_l1("SELL", "missing_short_l1_evidence")
            elif side_norm is None and side_eff == "SELL":
                l1_long = _missing_dir_l1("BUY", "missing_long_l1_evidence")
                l1_short = dict(precomputed_l1_markout)
            else:
                l1_long = _missing_dir_l1("BUY", "unscoped_l1_side")
                l1_short = _missing_dir_l1("SELL", "unscoped_l1_side")
        else:
            l1_long = _missing_dir_l1("BUY", "invalid_l1_payload")
            l1_short = _missing_dir_l1("SELL", "invalid_l1_payload")
    elif l1_slices is not None:
        # R9 P1-1: an explicitly supplied selection (including `[]` / `()`) is replayed exactly as
        # given (zero orders when empty); raw-tape fallback applies ONLY when it is omitted (None).
        if side_eff not in ("BUY", "SELL", "BOTH"):
            raise ValueError(f"Unsupported l1_side {l1_side!r}; expected 'BUY', 'SELL', or 'BOTH'")
        l1_long = (
            evaluate_hftbacktest_multi_order_markout(l1_slices, side="BUY", horizon_ns=horizon_eff)
            if side_eff in ("BUY", "BOTH")
            else _missing_dir_l1("BUY", "missing_long_l1_evidence")
        )
        l1_short = (
            evaluate_hftbacktest_multi_order_markout(l1_slices, side="SELL", horizon_ns=horizon_eff)
            if side_eff in ("SELL", "BOTH")
            else _missing_dir_l1("SELL", "missing_short_l1_evidence")
        )
    elif l1_quotes_df is not None and l1_trades_df is not None:
        if side_eff not in ("BUY", "SELL", "BOTH"):
            raise ValueError(f"Unsupported l1_side {l1_side!r}; expected 'BUY', 'SELL', or 'BOTH'")
        l1_long = (
            evaluate_hftbacktest_multi_order_markout(
                quotes_df=l1_quotes_df,
                trades_df=l1_trades_df,
                symbol=l1_symbol,
                side="BUY",
                horizon_ns=horizon_eff,
            )
            if side_eff in ("BUY", "BOTH")
            else _missing_dir_l1("BUY", "missing_long_l1_evidence")
        )
        l1_short = (
            evaluate_hftbacktest_multi_order_markout(
                quotes_df=l1_quotes_df,
                trades_df=l1_trades_df,
                symbol=l1_symbol,
                side="SELL",
                horizon_ns=horizon_eff,
            )
            if side_eff in ("SELL", "BOTH")
            else _missing_dir_l1("SELL", "missing_short_l1_evidence")
        )
    elif l1_quotes_df is not None or l1_trades_df is not None:
        l1_long = _missing_dir_l1("BUY", "partial_l1_evidence_missing_quotes_or_trades")
        l1_short = _missing_dir_l1("SELL", "partial_l1_evidence_missing_quotes_or_trades")
    else:
        l1_long = _missing_dir_l1("BUY", "missing_l1_evidence")
        l1_short = _missing_dir_l1("SELL", "missing_l1_evidence")

    # R10/R11 P1-1: an explicit selection (including `[]` / `()` or a narrowed list) outranks a
    # competing precomputed cache. A cached side is reused only when it is exactly the selected
    # replay -- the same signals (symbol, decision, order, count), the requested horizon on every
    # order, and orders whose `replay_input_sha256` matches the supplied market frames -- otherwise
    # the explicit selection itself is replayed, so a cache can never substitute for it.
    if l1_slices is not None and has_cache:
        if side_eff not in ("BUY", "SELL", "BOTH"):
            raise ValueError(f"Unsupported l1_side {l1_side!r}; expected 'BUY', 'SELL', or 'BOTH'")
        wanted = _l1_selection_identities(l1_slices)
        digests = _l1_selection_digests(l1_slices)
        if digests is None or not _l1_receipt_matches_selection(
            l1_long, wanted, digests, horizon_eff
        ):
            l1_long = (
                evaluate_hftbacktest_multi_order_markout(
                    l1_slices, side="BUY", horizon_ns=horizon_eff
                )
                if side_eff in ("BUY", "BOTH")
                else _missing_dir_l1("BUY", "missing_long_l1_evidence")
            )
        if digests is None or not _l1_receipt_matches_selection(
            l1_short, wanted, digests, horizon_eff
        ):
            l1_short = (
                evaluate_hftbacktest_multi_order_markout(
                    l1_slices, side="SELL", horizon_ns=horizon_eff
                )
                if side_eff in ("SELL", "BOTH")
                else _missing_dir_l1("SELL", "missing_short_l1_evidence")
            )
    elif has_cache and l1_markout_horizon_ns is not None:
        # R11 P1-1: an omitted selection reuses a cached side only at the requested horizon.
        if not l1_long.get("error") and not _l1_cached_horizon_is(l1_long, horizon_eff):
            l1_long = _missing_dir_l1("BUY", "precomputed_l1_horizon_mismatch")
        if not l1_short.get("error") and not _l1_cached_horizon_is(l1_short, horizon_eff):
            l1_short = _missing_dir_l1("SELL", "precomputed_l1_horizon_mismatch")
    if side_requested and side_eff == "BUY":
        # R11 P1-1: a requested direction never admits the other side, cached or replayed.
        l1_short = _missing_dir_l1("SELL", "missing_short_l1_evidence")
    elif side_requested and side_eff == "SELL":
        l1_long = _missing_dir_l1("BUY", "missing_long_l1_evidence")

    g1_long, fills_long = _evaluate_l1_gate1(
        l1_long, min_l1_fills=min_l1_fills, expected_side="BUY", require_side=True
    )
    g1_short, fills_short = _evaluate_l1_gate1(
        l1_short, min_l1_fills=min_l1_fills, expected_side="SELL", require_side=True
    )
    g1_combined = bool(g1_long and g1_short)
    # Canonical v2 promotion requires >= MIN_CPCV_SAMPLES (16) validated passive fills per side,
    # even when the caller supplies a lower diagnostic `min_l1_fills` threshold.
    g1_prom_long, g1_prom_reason_long = _gate1_promotion_eligibility(
        l1_long, diagnostic_gate1=bool(g1_long), expected_side="BUY"
    )
    g1_prom_short, g1_prom_reason_short = _gate1_promotion_eligibility(
        l1_short, diagnostic_gate1=bool(g1_short), expected_side="SELL"
    )
    g1_prom_by_leg = {
        "LONG": g1_prom_long,
        "SHORT": g1_prom_short,
        "COMBINED": bool(g1_prom_long and g1_prom_short),
    }
    g1_by_leg = {"LONG": bool(g1_long), "SHORT": bool(g1_short), "COMBINED": g1_combined}
    fills_by_leg = {
        "LONG": fills_long,
        "SHORT": fills_short,
        "COMBINED": fills_long + fills_short if g1_combined else 0,
    }
    l1 = {"LONG": l1_long, "SHORT": l1_short}
    g1 = g1_combined
    l1_fills = fills_by_leg["COMBINED"]

    delta_r = float(cost_delta_2x_bps) / 10_000.0
    l1_arr = np.asarray(long_returns_1x, dtype=float)
    s1_arr = np.asarray(short_returns_1x, dtype=float)
    c1_arr = (
        np.asarray(combined_returns_1x, dtype=float)
        if combined_returns_1x is not None
        else np.concatenate([l1_arr, s1_arr])
    )
    l2_arr = (
        np.asarray(long_returns_2x, dtype=float)
        if long_returns_2x is not None
        else (l1_arr - delta_r)
    )
    s2_arr = (
        np.asarray(short_returns_2x, dtype=float)
        if short_returns_2x is not None
        else (s1_arr - delta_r)
    )
    c2_arr = (
        np.asarray(combined_returns_2x, dtype=float)
        if combined_returns_2x is not None
        else np.concatenate([l2_arr, s2_arr])
    )

    hlz_t = hlz_t_hurdle(n_trials_total)
    legs_out: dict[str, dict[str, Any]] = {}
    for leg_name, r1, r2 in (
        ("LONG", l1_arr, l2_arr),
        ("SHORT", s1_arr, s2_arr),
        ("COMBINED", c1_arr, c2_arr),
    ):
        leg_trials = (
            trial_returns_by_leg.get(leg_name)
            if trial_returns_by_leg is not None and leg_name in trial_returns_by_leg
            else trial_returns
        )
        kw: dict[str, Any] = {
            "n_trials_total": n_trials_total,
            "pbo": pbo,
            "trial_returns": leg_trials,
        }
        f1 = falsify_trade_returns(r1, **kw)
        f2 = falsify_trade_returns(r2, **kw)
        c1, c2 = f1["gate_checks"], f2["gate_checks"]
        leg_g1 = g1_by_leg[leg_name]
        leg_gates = {
            "1_hftbacktest_l1_markout": leg_g1,
            "2_cost_1x_2x_survival": bool(c1["2_return_positive"] and c2["2_return_positive"]),
            "3_cpcv_oos_positive": bool(c1["3_cpcv_oos_positive"] and c2["3_cpcv_oos_positive"]),
            "4_dsr_pbo_credible": bool(c1["4_dsr_pbo_credible"] and c2["4_dsr_pbo_credible"]),
            "5_hansen_spa_significant": bool(
                c1["5_hansen_spa_significant"] and c2["5_hansen_spa_significant"]
            ),
            "6_hac_t_stat_significant": bool(
                c1["6_hac_t_stat_significant"] and c2["6_hac_t_stat_significant"]
            ),
        }
        leg_prom = bool(all(leg_gates.values()) and g1_prom_by_leg[leg_name])
        leg_fail_verdict = str(f2["verdict"]) if str(f2["verdict"]) != "PROMOTE" else "DISCARD"
        legs_out[leg_name] = {
            "n_trades_1x": int(f1["n_trades"]),
            "n_trades_2x": int(f2["n_trades"]),
            "gate1_passive_fills": fills_by_leg[leg_name],
            "gates": leg_gates,
            "promoted": leg_prom,
            "verdict": "PROMOTE" if leg_prom else leg_fail_verdict,
            "falsification_1x": f1,
            "falsification_2x": f2,
        }

    promoted = bool(
        g1
        and g1_prom_by_leg["COMBINED"]
        and all(legs_out[k]["promoted"] for k in ("LONG", "SHORT", "COMBINED"))
    )
    rep: dict[str, Any] = {
        "n_trials_total": n_trials_total,
        "hlz_t_hurdle": round(hlz_t, 4),
        "gate1_l1_markout_passed": bool(g1),
        "gate1_l1_by_leg": g1_by_leg,
        "gate1_passive_fills": l1_fills,
        "gate1_passive_fills_by_leg": fills_by_leg,
        "gate1_min_l1_fills": max(1, int(min_l1_fills)),
        "gate1_promotion_eligible_by_leg": g1_prom_by_leg,
        "gate1_promotion_ineligible_reason_by_leg": {
            "LONG": g1_prom_reason_long,
            "SHORT": g1_prom_reason_short,
        },
        "l1_markout": l1,
        "legs": legs_out,
        "promoted": promoted,
        "verdict": "PROMOTE" if promoted else "DISCARD",
    }
    if mlflow_tracking_uri:
        rep["mlflow_run_id"] = log_falsification_to_mlflow(
            {
                "n_trials_total": n_trials_total,
                "hlz_t_hurdle": rep["hlz_t_hurdle"],
                "gate1_passive_fills": l1_fills,
                "gate6_hac_t_1x": float(legs_out["COMBINED"]["falsification_1x"]["hac_t_raw"]),
                "gate6_hac_t_2x": float(legs_out["COMBINED"]["falsification_2x"]["hac_t_raw"]),
                "gate6_hurdle": hlz_t,
                "gates": legs_out["COMBINED"]["gates"],
                "promoted": promoted,
                "verdict": rep["verdict"],
            },
            tracking_uri=mlflow_tracking_uri,
            experiment_name=experiment_name,
            run_name=run_name,
        )
    return rep


def evaluate_levered_conviction_falsification(
    *,
    unlevered_trade_returns: Sequence[float],
    resolution: Any,
    n_trials_total: int,
    returns_are_unlevered: bool = True,
    pbo: float | None = None,
    trial_returns: Sequence[np.ndarray] | None = None,
    l1_quotes_df: pl.DataFrame | None = None,
    l1_trades_df: pl.DataFrame | None = None,
    l1_side: str = "BUY",
    min_l1_fills: int = MIN_CPCV_SAMPLES,
    precomputed_l1_markout: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run L1 + 1x and 2x 6-gate statistical falsification accounting for financing & ETF decay."""
    from tier0_sota.conviction import AutoLeverageResolution, apply_leverage_costs_to_trade_returns

    resolved = (
        resolution
        if isinstance(resolution, AutoLeverageResolution)
        else AutoLeverageResolution.model_validate(resolution)
    )
    if precomputed_l1_markout is not None:
        l1 = dict(precomputed_l1_markout)
    elif l1_quotes_df is not None and l1_trades_df is not None:
        l1 = evaluate_hftbacktest_queue_markout(
            l1_quotes_df, l1_trades_df, symbol=resolved.resolved_symbol, side=l1_side
        )
    else:
        l1 = {
            "passive_order_submitted": False,
            "passive_fills": 0,
            "markout_bps": None,
            "markout_observable": False,
            "error": "missing_l1_evidence",
        }
    resolved_side: Literal["BUY", "SELL"] = (
        "SELL" if str(resolved.effective_side).upper() == "SHORT" else "BUY"
    )
    g1, l1_fills = _evaluate_l1_gate1(l1, min_l1_fills=min_l1_fills, expected_side=resolved_side)
    g1_prom, g1_prom_reason = _gate1_promotion_eligibility(
        l1, diagnostic_gate1=bool(g1), expected_side=resolved_side
    )

    rets_1x = np.asarray(
        apply_leverage_costs_to_trade_returns(
            unlevered_trade_returns,
            resolved,
            cost_multiplier=1.0,
            returns_are_unlevered=returns_are_unlevered,
        ),
        dtype=float,
    )
    rets_2x = np.asarray(
        apply_leverage_costs_to_trade_returns(
            unlevered_trade_returns,
            resolved,
            cost_multiplier=2.0,
            returns_are_unlevered=returns_are_unlevered,
        ),
        dtype=float,
    )
    kw: dict[str, Any] = {"n_trials_total": n_trials_total}
    if pbo is not None:
        kw["pbo"] = pbo
    if trial_returns is not None:
        kw["trial_returns"] = trial_returns
    f1 = falsify_trade_returns(rets_1x, **kw)
    f2 = falsify_trade_returns(rets_2x, **kw)
    return {
        "underlying_symbol": resolved.underlying_symbol,
        "resolved_symbol": resolved.resolved_symbol,
        "leverage_stage": resolved.leverage_stage,
        "leverage_factor": float(resolved.leverage_factor),
        "is_leveraged_or_inverse": resolved.is_leveraged_or_inverse,
        "total_holding_drag_bps_1x": float(resolved.cost_model.total_holding_drag_bps),
        "total_holding_drag_bps_2x": float(resolved.cost_model.total_holding_drag_bps) * 2.0,
        "gate1_l1_markout_passed": bool(g1),
        "gate1_passive_fills": l1_fills,
        "gate1_promotion_eligible": bool(g1_prom),
        "gate1_promotion_ineligible_reason": g1_prom_reason,
        "l1_markout": l1,
        "falsification_1x": f1,
        "falsification_2x": f2,
        "promoted_1x_and_2x": bool(g1 and g1_prom and f1.get("promoted") and f2.get("promoted")),
    }


def write_conviction_leverage_prewall_dossier(
    *,
    unlevered_trade_returns: Sequence[float],
    resolution: Any,
    n_trials_total: int,
    output_path: Path | None = None,
    data_root: Path | None = None,
    returns_are_unlevered: bool = True,
    pbo: float | None = None,
    trial_returns: Sequence[np.ndarray] | None = None,
    l1_quotes_df: pl.DataFrame | None = None,
    l1_trades_df: pl.DataFrame | None = None,
    l1_side: str = "BUY",
    min_l1_fills: int = MIN_CPCV_SAMPLES,
    precomputed_l1_markout: dict[str, Any] | None = None,
    prewall_cutoff_iso: str = "2026-10-15",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run levered conviction 6-gate falsification and write pre-wall dossier atomically."""
    assert_pre_wall_date(prewall_cutoff_iso)
    risk_sha = _verify_risk_kernel_immutable()
    eval_rep = evaluate_levered_conviction_falsification(
        unlevered_trade_returns=unlevered_trade_returns,
        resolution=resolution,
        n_trials_total=n_trials_total,
        returns_are_unlevered=returns_are_unlevered,
        pbo=pbo,
        trial_returns=trial_returns,
        l1_quotes_df=l1_quotes_df,
        l1_trades_df=l1_trades_df,
        l1_side=l1_side,
        min_l1_fills=min_l1_fills,
        precomputed_l1_markout=precomputed_l1_markout,
    )
    resolved_root = data_root if data_root is not None else disc.DEFAULT_DATA_ROOT
    target_path = (
        Path(output_path)
        if output_path is not None
        else (resolved_root / "manifests" / "dossiers" / "conviction_leverage_prewall_dossier.json")
    )
    f1 = eval_rep["falsification_1x"]
    f2 = eval_rep["falsification_2x"]
    leg_key = (
        "SHORT" if str(getattr(resolution, "requested_side", "LONG")).upper() == "SHORT" else "LONG"
    )
    g1_ok = bool(eval_rep["gate1_l1_markout_passed"])
    g1x = f1.get("gate_checks") or {}
    g2x = f2.get("gate_checks") or {}
    combined_gates = {
        "1_hftbacktest_l1_markout": g1_ok,
        "2_cost_1x_2x_survival": bool(
            g1x.get("2_return_positive") and g2x.get("2_return_positive")
        ),
        "3_cpcv_oos_positive": bool(
            g1x.get("3_cpcv_oos_positive") and g2x.get("3_cpcv_oos_positive")
        ),
        "4_dsr_pbo_credible": bool(g1x.get("4_dsr_pbo_credible") and g2x.get("4_dsr_pbo_credible")),
        "5_hansen_spa_significant": bool(
            g1x.get("5_hansen_spa_significant") and g2x.get("5_hansen_spa_significant")
        ),
        "6_hac_t_stat_significant": bool(
            g1x.get("6_hac_t_stat_significant") and g2x.get("6_hac_t_stat_significant")
        ),
    }
    promoted = bool(eval_rep["promoted_1x_and_2x"])
    dossier: dict[str, Any] = {
        "schema_version": "tier0.conviction-leverage-prewall-dossier.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "prewall_cutoff_iso": prewall_cutoff_iso,
        "dry_run": bool(dry_run),
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": risk_sha,
        "manifest_path": str(target_path),
        **eval_rep,
        "holdout_six_gate": {
            leg_key: {
                "promoted": promoted,
                "verdict": "PROMOTE" if promoted else "DISCARD",
                "gates": combined_gates,
                "falsification_1x": f1,
                "falsification_2x": f2,
            }
        },
    }
    _atomic_write_json_manifest(target_path, dossier)
    return dossier


_NY_TZ = ZoneInfo("America/New_York")
_EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_OBSERVATIONAL_WEEKDAY_REPLAY_DATES: dict[int, date] = {
    0: date(2026, 10, 12),  # Monday (full pre-wall XNYS session)
    1: date(2026, 10, 13),  # Tuesday
    2: date(2026, 10, 14),  # Wednesday
    3: date(2026, 10, 15),  # Thursday
    4: date(2026, 10, 9),  # Friday
}


def _atomic_write_json_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    encoded = json.dumps(payload, indent=2) + "\n"
    try:
        tmp.write_text(encoded, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _verify_risk_kernel_immutable() -> str:
    from tier0_sota import risk as rk

    digest = hashlib.sha256(Path(rk.__file__).read_bytes()).hexdigest()
    if digest != _EXPECTED_RISK_SHA256:
        raise RuntimeError(
            f"Risk kernel SHA-256 mismatch: expected {_EXPECTED_RISK_SHA256}, got {digest}"
        )
    return digest


def _open_bounded_research_duckdb(path: Path, *, max_threads: int = 2) -> Any:
    import duckdb

    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = duckdb_runtime_config(
        default_threads=max_threads, default_memory_limit="1GB", preserve_insertion_order=True
    )
    cfg["threads"] = min(int(cfg["threads"]), max(1, min(max_threads, 4)))
    return duckdb.connect(str(path), config=dict(cfg))


def build_symbol_indicator_interval_profile(
    *,
    symbol: str,
    category: str,
    archetype: str,
    preferred_side: Literal["LONG", "SHORT"],
    natr_pct: float,
    spread_bps: float,
    rth_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Derive deterministic per-symbol indicator & time-interval calibration profile."""
    sym = str(symbol).strip().upper()
    cat = str(category).strip().upper() or "EXTREME_MOVER_CONTINUATION"
    arch = str(archetype).strip().upper() or "EARLY_EP_MOMENTUM_BURST"
    ultra_liquid = bool(rth_spec.get("ultra_liquid_tier", False))
    is_climax_or_scalp = arch in (
        "PARABOLIC_TOP",
        "PARABOLIC_PEAK_REVERSAL",
        "PEAK_REVERSAL",
        "LOSSLESS_TIGHT_SCALP",
        "CRASH_ALIGNMENT",
        "EXTREME_REVERSAL",
    )
    primary_interval = (
        "1m" if (ultra_liquid or is_climax_or_scalp or cat == "PREMARKET_CATALYST_LEADER") else "5m"
    )
    r_lock_preset = (
        "default_tight" if (is_climax_or_scalp or ultra_liquid) else "breathing_compound"
    )
    rvol_window_bars = 10 if cat == "PREMARKET_CATALYST_LEADER" else 15
    return {
        "schema_version": "tier0.symbol-indicator-interval-profile.v1",
        "symbol": sym,
        "category": cat,
        "archetype": arch,
        "preferred_side": preferred_side,
        "primary_bar_interval": primary_interval,
        "confirmation_bar_interval": "5m",
        "atr_period": 14,
        "rvol_window_bars": rvol_window_bars,
        "vwap_anchor": "SESSION_DAILY",
        "r_lock_preset": r_lock_preset,
        "rth_entry_mode": "COLLARED_LIMIT_OTO",
        "emulate_oto_stop": False,
        "min_reentry_lock_tier": 2,
        "reentry_cooldown_secs": 60,
        "climax_natr_vwap_mult": 2.5,
        "climax_min_rvol": 3.0,
        "natr_pct": round(float(natr_pct), 6),
        "spread_bps": round(float(spread_bps), 4),
        "ultra_liquid_tier": ultra_liquid,
        "rth_min_trailing_pct": float(rth_spec["non_noise_min_trail_pct"]),
        "adaptive_breakeven_trigger_pct": float(rth_spec["adaptive_breakeven_trigger_pct"]),
        "fast_sell_non_noise_reversal_pct": float(rth_spec["fast_sell_non_noise_reversal_pct"]),
        "trailing_schedule": str(rth_spec["trailing_schedule"]),
    }


def compute_per_symbol_min_trailing_table(
    latency_rows: Sequence[Mapping[str, Any]],
    *,
    venue_profile: str = "ALPACA_PAPER_1000",
    spread_bps: Decimal = Decimal("5"),
    fit_cutoff_iso: str | None = None,
) -> list[dict[str, Any]]:
    """Compute per-symbol, 4-session Decimal non-noise min trailing & indicator specs via engine."""
    eff_cutoff = _validate_strict_fit_cutoff(fit_cutoff_iso) if fit_cutoff_iso is not None else None
    by_sym: dict[str, Mapping[str, Any]] = {}
    for row in latency_rows:
        if eff_cutoff is not None:
            raw_row_date = row.get("trade_date") or row.get("date")
            if raw_row_date is not None:
                row_d = str(raw_row_date).strip()
                if not _is_valid_iso_date_le(row_d, eff_cutoff):
                    raise disc.PreWallViolationError(
                        f"Calibration trailing-floor row date {row_d!r} exceeds strict FIT "
                        f"cutoff {eff_cutoff}"
                    )
        sym = str(row.get("symbol", "")).strip().upper()
        if not sym:
            continue
        prev = by_sym.get(sym)
        cur_mv = abs(float(row.get("session_peak_move_pct") or 0.0))
        prev_mv = abs(float(prev.get("session_peak_move_pct") or 0.0)) if prev else -1.0
        if prev is None or cur_mv > prev_mv:
            by_sym[sym] = row

    out: list[dict[str, Any]] = []
    for sym, row in sorted(by_sym.items()):
        entry_px = float(
            row.get("first_detect_price")
            or row.get("session_peak_price")
            or row.get("prior_close")
            or 50.0
        )
        entry_px = max(0.0001, entry_px)
        natr_val = float(row.get("natr_pct_at_detect") or 0.015)
        natr_val = max(0.002, min(0.15, natr_val))
        raw_spread = row.get("spread_bps")
        sym_spread_d = (
            Decimal(f"{max(0.5, min(200.0, float(raw_spread))):.4f}")
            if isinstance(raw_spread, (int, float, Decimal))
            and not isinstance(raw_spread, bool)
            and math.isfinite(float(raw_spread))
            and float(raw_spread) > 0.0
            else spread_bps
        )
        side_raw = str(row.get("preferred_side") or "LONG").upper()
        side: Literal["LONG", "SHORT"] = "SHORT" if side_raw == "SHORT" else "LONG"
        arch = str(row.get("archetype") or "EARLY_EP_MOMENTUM_BURST")
        cat = str(row.get("category") or "EXTREME_MOVER_CONTINUATION")
        sessions_map: dict[str, dict[str, Any]] = {}
        rth_raw_spec: dict[str, Any] = {}
        for sess in ("PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"):
            spec = eng.compute_non_noise_min_trail_spec(
                symbol=sym,
                entry_price=Decimal(f"{entry_px:.4f}"),
                side=side,
                session=sess,
                natr_pct=Decimal(f"{natr_val:.6f}"),
                spread_bps=sym_spread_d,
                archetype=arch,
                venue_profile=venue_profile,
            )
            if sess == "RTH":
                rth_raw_spec = spec
            sessions_map[sess] = {
                "order_type": spec["order_type"],
                "execution_mechanism": spec["execution_mechanism"],
                "min_trailing_pct": float(spec["non_noise_min_trail_pct"]),
                "fast_sell_non_noise_reversal_pct": float(spec["fast_sell_non_noise_reversal_pct"]),
                "adaptive_breakeven_trigger_pct": float(spec["adaptive_breakeven_trigger_pct"]),
                "fee_and_spread_noise_floor": float(spec["fee_and_spread_noise_floor"]),
                "peak_climax_reverse_trigger_pct": float(spec["peak_climax_reverse_trigger_pct"]),
                "ultra_liquid_tier": bool(spec["ultra_liquid_tier"]),
                "initial_max_loss_pct": float(spec["initial_max_loss_pct"]),
                "initial_stop_price": float(spec["initial_stop_price"]),
                "collar_bps": float(spec["collar_bps"]),
                "trailing_schedule": spec["trailing_schedule"],
                "reverse_leg_routing": spec["reverse_leg_routing"],
                "reentry_cooldown_secs": int(spec["rapid_reentry_policy"]["reentry_cooldown_secs"]),
            }
        ind_profile = build_symbol_indicator_interval_profile(
            symbol=sym,
            category=cat,
            archetype=arch,
            preferred_side=side,
            natr_pct=natr_val,
            spread_bps=float(sym_spread_d),
            rth_spec=rth_raw_spec,
        )
        out.append(
            {
                "symbol": sym,
                "category": cat,
                "archetype": arch,
                "preferred_side": side,
                "reference_price": round(entry_px, 4),
                "natr_pct": round(natr_val, 6),
                "spread_bps": float(sym_spread_d),
                "rth_min_trailing_pct": sessions_map["RTH"]["min_trailing_pct"],
                "premarket_min_trailing_pct": sessions_map["PRE_MARKET"]["min_trailing_pct"],
                "afterhours_min_trailing_pct": sessions_map["AFTER_HOURS"]["min_trailing_pct"],
                "overnight_min_trailing_pct": sessions_map["OVERNIGHT"]["min_trailing_pct"],
                "indicator_interval_profile": ind_profile,
                "sessions": sessions_map,
            }
        )
    return out


def build_causal_mover_signals(
    sym_features_df: pl.DataFrame,
    *,
    weights: Mapping[str, float] = disc.DEFAULT_EARLY_MOVER_SIMPLEX_WEIGHTS,
    score_threshold: float = 0.38,
    include_peak_reversal: bool = True,
) -> tuple[dict[int, int], list[dict[str, Any]]]:
    """Build strictly causal NautilusTrader v2 entry, auto-reverse & rapid re-entry signals."""
    scored = disc.score_early_mover_features(sym_features_df, weights).sort("t_close_ns")
    signals: dict[int, int] = {}
    milestones: list[dict[str, Any]] = []
    entered = False
    last_dir = 0
    reversed_peak = False
    reentry_count = 0
    last_sig_ts = -1

    for row in scored.iter_rows(named=True):
        ts = int(row["t_close_ns"])
        minute_et = int(row["minute_et"])
        if minute_et >= 1190:
            continue
        score = float(row["mover_score"])
        mv = float(row["move_pct"])
        px = float(row["c"])
        vwap = float(row["vwap"])
        sess = str(row["session_label"])
        et_s, utc_s = disc._fmt_ns_et_utc(ts)

        if not entered and score >= score_threshold and abs(mv) >= 2.0:
            direction = 1 if mv >= 0.0 else -1
            signals[ts] = direction
            entered = True
            last_dir = direction
            last_sig_ts = ts
            cat = disc.classify_extreme_mover_category(
                session=sess,
                move_pct=mv,
                rvol=float(row["rvol"]),
                vbr=float(row["vbr"]),
                hvr=float(row["hvr"]),
                trf_darkpool_ratio=float(row["trf_darkpool_ratio"]),
                range_expansion=float(row["range_expansion"]),
                momentum_roc=float(row["ml4t_roc"]),
                peak_climax_confirmed=bool(row["peak_climax_confirmed"]),
                above_vwap=px >= vwap,
            )
            milestones.append(
                {
                    "event": "EARLY_ENTRY_SIGNAL",
                    "side": "LONG" if direction > 0 else "SHORT",
                    "timestamp_et": et_s,
                    "timestamp_utc": utc_s,
                    "session": sess,
                    "price": round(px, 4),
                    "move_pct": round(mv, 3),
                    "mover_score": round(score, 4),
                    "rvol": round(float(row["rvol"]), 3),
                    "vbr": round(float(row["vbr"]), 3),
                    "category": cat["category"],
                }
            )
            continue

        if not entered:
            continue

        climax_dir = int(row["peak_climax_dir"])
        if (
            include_peak_reversal
            and climax_dir != 0
            and climax_dir == -last_dir
            and (ts - last_sig_ts) >= 300_000_000_000
        ):
            signals[ts] = climax_dir
            last_dir = climax_dir
            last_sig_ts = ts
            reversed_peak = True
            milestones.append(
                {
                    "event": "PEAK_CLIMAX_AUTO_REVERSE",
                    "side": "SHORT" if climax_dir < 0 else "LONG",
                    "timestamp_et": et_s,
                    "timestamp_utc": utc_s,
                    "session": sess,
                    "price": round(px, 4),
                    "move_pct": round(mv, 3),
                    "rvol": round(float(row["rvol"]), 3),
                    "category": "PARABOLIC_CLIMAX_SHORT_REVERSAL",
                }
            )
            continue

        # Causal rapid re-entry signal after a reversal or pullback when trend re-ignites.
        primary_dir = 1 if mv >= 0.0 else -1
        vwap_ok = (primary_dir > 0 and px > vwap) or (primary_dir < 0 and px < vwap)
        if (
            reentry_count < 2
            and score >= score_threshold
            and float(row["vbr"]) >= 1.5
            and vwap_ok
            and (reversed_peak or (ts - last_sig_ts) >= 900_000_000_000)
            and (ts - last_sig_ts) >= 120_000_000_000
        ):
            signals[ts] = primary_dir
            last_dir = primary_dir
            last_sig_ts = ts
            reversed_peak = False
            reentry_count += 1
            milestones.append(
                {
                    "event": "RAPID_REENTRY_SIGNAL",
                    "side": "LONG" if primary_dir > 0 else "SHORT",
                    "timestamp_et": et_s,
                    "timestamp_utc": utc_s,
                    "session": sess,
                    "price": round(px, 4),
                    "move_pct": round(mv, 3),
                    "vbr": round(float(row["vbr"]), 3),
                }
            )

    return signals, milestones


def _map_observational_bars_to_prewall_clock(
    bars_df: pl.DataFrame,
    *,
    bar_duration_ns: int = disc.BAR_DURATION_NS,
) -> tuple[pl.DataFrame, dict[int, int], str]:
    """Preserve exact America/New_York HH:MM session clock on a pre-wall same-weekday date.

    Strictly for isolated post-wall observational replays so NautilusTrader v2 BacktestEngine
    executes unmodified without ever weakening `assert_pre_wall_ns` (<= 2026-10-15).
    """
    dur_ns = int(bar_duration_ns)
    orig_ts = bars_df["t_ns"].to_list()
    first_et = datetime.fromtimestamp(int(orig_ts[0]) / 1e9, tz=UTC).astimezone(_NY_TZ)
    replay_day = _OBSERVATIONAL_WEEKDAY_REPLAY_DATES.get(first_et.weekday(), date(2026, 10, 12))
    mapped_ns: list[int] = []
    orig_close_to_mapped_close: dict[int, int] = {}
    for t_raw in orig_ts:
        et_dt = datetime.fromtimestamp(int(t_raw) / 1e9, tz=UTC).astimezone(_NY_TZ)
        day_offset = (et_dt.date() - first_et.date()).days
        target_day = replay_day + timedelta(days=day_offset)
        if target_day > disc.MAX_PREWALL_DATE:
            target_day = disc.MAX_PREWALL_DATE
        mapped_dt = datetime(
            target_day.year,
            target_day.month,
            target_day.day,
            et_dt.hour,
            et_dt.minute,
            et_dt.second,
            tzinfo=_NY_TZ,
        ).astimezone(UTC)
        m_ns = int(mapped_dt.timestamp()) * 1_000_000_000
        mapped_ns.append(m_ns)
        orig_close_to_mapped_close[int(t_raw) + dur_ns] = m_ns + dur_ns
    mapped_df = bars_df.with_columns(pl.Series("t_ns", mapped_ns, dtype=pl.Int64))
    return mapped_df, orig_close_to_mapped_close, replay_day.isoformat()


def replay_mover_with_nautilus_v2(
    bars_df: pl.DataFrame,
    *,
    symbol: str,
    weights: Mapping[str, float] = disc.DEFAULT_EARLY_MOVER_SIMPLEX_WEIGHTS,
    score_threshold: float = 0.38,
    prior_close: float | None = None,
    baseline_vol: float | None = None,
    short_vol_ratio: float | None = None,
    venue_profile: str = "ALPACA_PAPER_1000",
    starting_cash: Decimal = Decimal("100000"),
    postwall_observational_only: bool = False,
    rth_entry_mode: Literal["MARKET", "COLLARED_LIMIT_OTO"] = "MARKET",
    emulate_oto_stop: bool = False,
    r_lock_preset: str | None = None,
    min_reentry_lock_tier: int = 0,
    min_trailing_pct_override: Decimal | None = None,
    archetype: str = "EARLY_EP_MOMENTUM_BURST",
    enable_non_noise_fast_sell: bool = False,
    bar_duration_ns: int = disc.BAR_DURATION_NS,
    bar_spec: str = "1-MINUTE-LAST-EXTERNAL",
    modules: Sequence[Any] | None = None,
    enable_default_sim_modules: bool = False,
    corporate_actions: Sequence[Any] | None = None,
    mtf_df: pl.DataFrame | None = None,
    use_early_second_signals: bool = False,
    prior_20d_high: float | None = None,
    early_second_min_impulse_ratio: float = 3.0,
    already_pit_adjusted: bool = False,
) -> dict[str, Any]:
    """Replay a single mover end-to-end inside unmodified NautilusTrader v2 BacktestEngine."""
    sym = symbol.strip().upper()
    sdf = bars_df.filter(pl.col("symbol").cast(pl.String).str.to_uppercase() == sym).sort("t_ns")
    if sdf.height == 0:
        raise ValueError(f"No bars available for symbol {sym!r}")
    dur_ns = int(bar_duration_ns)
    if dur_ns <= 0:
        raise ValueError(f"bar_duration_ns must be > 0, got {bar_duration_ns}")

    pit_split_adjusted = bool(already_pit_adjusted)
    if corporate_actions and not already_pit_adjusted:
        from tier0_sota.sim_modules import adjust_bars_df_pit

        sdf = adjust_bars_df_pit(
            sdf,
            corporate_actions,
            enforce_prewall=not postwall_observational_only,
        ).sort("t_ns")
        pit_split_adjusted = True

    is_sub_minute = dur_ns != disc.BAR_DURATION_NS
    feat: pl.DataFrame | None = None
    early_second_signals: list[Any] = []
    if is_sub_minute or use_early_second_signals or mtf_df is not None:
        if mtf_df is not None:
            es_mtf = mtf_df
            if (
                corporate_actions
                and not already_pit_adjusted
                and (
                    "pit_split_adjusted" not in es_mtf.columns
                    or not bool(es_mtf["pit_split_adjusted"].all())
                )
            ):
                es_mtf = _adjust_mtf_df_pit(
                    es_mtf,
                    corporate_actions,
                    enforce_prewall=not postwall_observational_only,
                )
        else:
            from tier0_sota.live.scanner import build_mtf_sync_frame

            es_mtf = build_mtf_sync_frame(
                sdf,
                symbol=sym,
                intervals=("1s", "5s", "15s", "1m", "5m", "15m", "1h", "1D"),
                enforce_prewall=not postwall_observational_only,
                pit_split_adjusted=pit_split_adjusted,
                source_kind="bars",
            )
        early_second_signals = disc.detect_early_second_breaking_points(
            es_mtf,
            symbol=sym,
            prior_20d_high=prior_20d_high,
            enforce_prewall=not postwall_observational_only,
            min_impulse_ratio=early_second_min_impulse_ratio,
        )
        signals_orig = {}
        milestones = []
        for es in early_second_signals:
            if es.as_of_ns is None:
                continue
            ts_sig = int(es.as_of_ns)
            signals_orig[ts_sig] = 1 if es.side == "LONG" else -1
            et_s, utc_s = disc._fmt_ns_et_utc(ts_sig)
            milestones.append(
                {
                    "event": f"EARLY_SECOND_{es.breaking_point_stage}",
                    "breaking_point_stage": es.breaking_point_stage,
                    "trigger_interval": es.trigger_interval,
                    "side": es.side,
                    "timestamp_et": et_s,
                    "timestamp_utc": utc_s,
                    "session": es.session,
                    "volume_impulse_ratio": float(es.volume_impulse_ratio),
                    "mtf_alignment_count": es.mtf_alignment_count,
                    "rule612_boundary_crossed": es.rule612_boundary_crossed,
                }
            )
    else:
        feat = disc.extract_causal_intraday_mover_features(
            sdf,
            prior_close_by_sym={sym: prior_close} if prior_close else None,
            baseline_vol_by_sym={sym: baseline_vol} if baseline_vol else None,
            short_vol_ratio_by_sym={sym: short_vol_ratio} if short_vol_ratio is not None else None,
            enforce_prewall=not postwall_observational_only,
        )
        signals_orig, milestones = build_causal_mover_signals(
            feat, weights=weights, score_threshold=score_threshold, include_peak_reversal=True
        )

    mapped_replay_day: str | None = None
    if postwall_observational_only:
        bt_bars, ts_map, mapped_replay_day = _map_observational_bars_to_prewall_clock(
            sdf, bar_duration_ns=dur_ns
        )
        bt_signals = {ts_map[k]: v for k, v in signals_orig.items() if k in ts_map}
    else:
        bt_bars = disc.validate_causal_bars(sdf, validate=True, bar_duration_ns=dur_ns).drop(
            "t_close_ns"
        )
        bt_signals = signals_orig

    bt_kw: dict[str, Any] = {
        "starting_cash": starting_cash,
        "venue_profile": venue_profile,
        "enable_24x5_trailing": True,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "max_reentries": 3,
        "semi_auto_confirmed": True,
        "shortable": True,
        "rth_entry_mode": rth_entry_mode,
        "emulate_oto_stop": emulate_oto_stop,
        "r_lock_preset": r_lock_preset,
        "min_reentry_lock_tier": min_reentry_lock_tier,
        "min_trailing_pct_override": min_trailing_pct_override,
        "archetype": archetype,
        "enable_non_noise_fast_sell": enable_non_noise_fast_sell,
        "bar_duration_ns": dur_ns,
        "bar_spec": bar_spec,
        "enable_default_sim_modules": enable_default_sim_modules,
    }
    if modules is not None:
        bt_kw["modules"] = modules
    bt_1x = run_nautilus_signal_backtest(
        bt_bars, bt_signals, cost_bps_per_side=Decimal("4.0"), **bt_kw
    )
    if modules is not None:
        for mod in modules:
            reset_fn = getattr(mod, "reset", None)
            if callable(reset_fn):
                reset_fn()
    bt_2x = run_nautilus_signal_backtest(
        bt_bars, bt_signals, cost_bps_per_side=Decimal("8.0"), **bt_kw
    )

    # Trace deterministic 4-tier progressive lossless trailing milestones via engine.py
    trail_milestones: list[dict[str, Any]] = []
    if feat is not None and milestones:
        first_ev = milestones[0]
        entry_d = Decimal(f"{float(first_ev['price']):.4f}")
        side_d: Literal["LONG", "SHORT"] = "SHORT" if first_ev["side"] == "SHORT" else "LONG"
        first_ts = next(iter(signals_orig))
        post_df = feat.filter(pl.col("t_close_ns") >= first_ts).sort("t_close_ns")
        sched_key, sp_map = eng.select_pooled_trailing_schedule(
            Decimal(f"{float(post_df['natr_frac'][0]):.6f}")
        )
        init_prof = eng.get_session_protection_profile(str(first_ev["session"]), sp_map)
        _, init_stop = eng._hard_stop(entry_d, side_d, init_prof)
        cur_stop, fav_ext, max_tier_seen = init_stop, entry_d, 0
        for r in post_df.iter_rows(named=True):
            sess_r = str(r["session_label"])
            if sess_r == "CLOSED":
                continue
            prof_r = eng.get_session_protection_profile(sess_r, sp_map)
            ext_px = Decimal(f"{float(r['h'] if side_d == 'LONG' else r['l']):.4f}")
            fav_ext = max(fav_ext, ext_px) if side_d == "LONG" else min(fav_ext, ext_px)
            new_stop, tier, eff_tr = eng.compute_progressive_trailing_stop(
                entry_price=entry_d,
                side=side_d,
                favorable_extreme=fav_ext,
                current_stop=cur_stop,
                profile=prof_r,
                natr_pct=Decimal(f"{float(r['natr_frac']):.6f}"),
                initial_stop=init_stop,
            )
            if tier > max_tier_seen:
                et_s, utc_s = disc._fmt_ns_et_utc(int(r["t_close_ns"]))
                trail_milestones.append(
                    {
                        "event": f"LOSSLESS_TRAIL_TIER_{tier}",
                        "timestamp_et": et_s,
                        "timestamp_utc": utc_s,
                        "session": sess_r,
                        "favorable_extreme": float(fav_ext),
                        "ratcheted_stop": float(new_stop),
                        "effective_trail_pct": float(eff_tr),
                        "order_mode": prof_r.order_mode,
                        "collar_bps": float(prof_r.limit_collar_bps),
                    }
                )
                max_tier_seen = tier
            cur_stop = new_stop

    if feat is not None:
        ev_eval = disc.evaluate_early_mover_detection(
            feat, weights=weights, score_threshold=score_threshold, top_k=5
        )
        lat_row = ev_eval["latency_table"][0] if ev_eval["latency_table"] else {}
    else:
        lat_row = {
            "symbol": sym,
            "trigger_interval": early_second_signals[0].trigger_interval
            if early_second_signals
            else None,
            "stages": [s.breaking_point_stage for s in early_second_signals],
            "rule612_boundary_crossed": any(
                s.rule612_boundary_crossed for s in early_second_signals
            ),
            "pit_split_adjusted": pit_split_adjusted,
        }
    return {
        "symbol": sym,
        "engine": "NautilusTrader v2 BacktestEngine",
        "venue_profile": venue_profile,
        "bar_spec": bar_spec,
        "bar_duration_ns": dur_ns,
        "pit_split_adjusted": pit_split_adjusted,
        "paper_only": True,
        "live_execution_enabled": False,
        "postwall_observational_only": bool(postwall_observational_only),
        "excluded_from_calibration": bool(postwall_observational_only),
        "nautilus_v2_replay_date_mapped_for_pit_guard": mapped_replay_day,
        "signals_generated": len(signals_orig),
        "early_second_signals_count": len(early_second_signals),
        "detection_summary": lat_row,
        "milestones": sorted(
            [*milestones, *trail_milestones],
            key=lambda m: str(m.get("timestamp_utc") or ""),
        ),
        "nautilus_1x_4bps": {
            "bars_processed": bt_1x.bars_processed,
            "orders_total": bt_1x.orders_total,
            "fills_total": bt_1x.fills_total,
            "stops_attached": bt_1x.stops_attached,
            "trailing_ratchets": bt_1x.trailing_ratchets,
            "session_transitions": bt_1x.session_transitions,
            "auto_reverses": bt_1x.auto_reverses,
            "auto_reentries": bt_1x.auto_reentries,
            "reentry_loser_blocks": bt_1x.reentry_loser_blocks,
            "fast_sell_exits": bt_1x.fast_sell_exits,
            "unprotected_shares_count": bt_1x.unprotected_shares_count,
            "max_lock_tier": bt_1x.max_lock_tier,
            "outside_rth_limit_entries": bt_1x.outside_rth_limit_entries,
            "outside_rth_market_entries": bt_1x.outside_rth_market_entries,
            "rth_market_entries": bt_1x.rth_market_entries,
            "rth_limit_oto_entries": bt_1x.rth_limit_oto_entries,
            "drawdown_halted": bt_1x.halt_triggered,
            "total_return_pct": round(float(bt_1x.total_return_pct), 4),
            "trade_returns": [round(float(x), 6) for x in bt_1x.trade_returns],
        },
        "nautilus_2x_8bps": {
            "bars_processed": bt_2x.bars_processed,
            "orders_total": bt_2x.orders_total,
            "fills_total": bt_2x.fills_total,
            "stops_attached": bt_2x.stops_attached,
            "trailing_ratchets": bt_2x.trailing_ratchets,
            "session_transitions": bt_2x.session_transitions,
            "auto_reverses": bt_2x.auto_reverses,
            "auto_reentries": bt_2x.auto_reentries,
            "reentry_loser_blocks": bt_2x.reentry_loser_blocks,
            "fast_sell_exits": bt_2x.fast_sell_exits,
            "unprotected_shares_count": bt_2x.unprotected_shares_count,
            "max_lock_tier": bt_2x.max_lock_tier,
            "outside_rth_limit_entries": bt_2x.outside_rth_limit_entries,
            "outside_rth_market_entries": bt_2x.outside_rth_market_entries,
            "rth_market_entries": bt_2x.rth_market_entries,
            "rth_limit_oto_entries": bt_2x.rth_limit_oto_entries,
            "drawdown_halted": bt_2x.halt_triggered,
            "total_return_pct": round(float(bt_2x.total_return_pct), 4),
            "trade_returns": [round(float(x), 6) for x in bt_2x.trade_returns],
        },
    }


def _adjust_mtf_df_pit(
    mtf_df: pl.DataFrame,
    corporate_actions: Sequence[Any],
    *,
    enforce_prewall: bool = True,
) -> pl.DataFrame:
    """Apply PIT split adjustment across all intervals in a synced MTF Polars frame."""
    if mtf_df.is_empty() or not corporate_actions:
        return mtf_df
    from tier0_sota.sim_modules import adjust_bars_df_pit

    proxy = mtf_df.select(
        pl.col("symbol"),
        pl.col("timestamp_ns").cast(pl.Int64).alias("t_ns"),
        pl.col("open").cast(pl.Float64).alias("o"),
        pl.col("high").cast(pl.Float64).alias("h"),
        pl.col("low").cast(pl.Float64).alias("l"),
        pl.col("close").cast(pl.Float64).alias("c"),
        pl.col("volume").cast(pl.Float64).alias("v"),
    )
    adj = adjust_bars_df_pit(proxy, corporate_actions, enforce_prewall=enforce_prewall)
    updates: list[pl.Series | pl.Expr] = [
        adj["o"].alias("open"),
        adj["h"].alias("high"),
        adj["l"].alias("low"),
        adj["c"].alias("close"),
        adj["v"].cast(mtf_df.schema["volume"]).alias("volume"),
        pl.lit(True).alias("pit_split_adjusted"),
    ]
    if "vwap" in mtf_df.columns:
        ratio = pl.when(pl.col("close") > 0.0).then(adj["c"] / pl.col("close")).otherwise(1.0)
        updates.append((pl.col("vwap").cast(pl.Float64) * ratio).alias("vwap"))
    return mtf_df.with_columns(updates)


def _adjust_bars_or_trades_pit(
    bars_or_trades: pl.DataFrame,
    corporate_actions: Sequence[Any],
    *,
    symbol: str,
    source_kind: Literal["auto", "bars", "trades"] = "auto",
    enforce_prewall: bool = True,
) -> tuple[pl.DataFrame, bool]:
    """Apply PIT split adjustment to raw bars or trades before MTF resampling."""
    if bars_or_trades.is_empty() or not corporate_actions:
        return bars_or_trades, False
    from tier0_sota.sim_modules import adjust_bars_df_pit

    cols = set(bars_or_trades.columns)
    ts_col = (
        "timestamp_ns" if "timestamp_ns" in cols else ("t_ns" if "t_ns" in cols else "timestamp")
    )
    if ts_col not in cols:
        raise ValueError("Input DataFrame missing timestamp_ns / t_ns / timestamp column")
    if bars_or_trades.schema[ts_col] == pl.Int64:
        t_ns_expr = pl.col(ts_col).cast(pl.Int64)
    elif bars_or_trades.schema[ts_col] == pl.Utf8:
        t_ns_expr = (
            pl.col(ts_col)
            .str.to_datetime(time_unit="ns", time_zone="UTC")
            .dt.epoch("ns")
            .cast(pl.Int64)
        )
    else:
        t_ns_expr = (
            pl.col(ts_col)
            .cast(pl.Datetime(time_unit="ns", time_zone="UTC"))
            .dt.epoch("ns")
            .cast(pl.Int64)
        )
    sym_expr = (
        pl.col("symbol").cast(pl.Utf8).str.strip_chars().str.to_uppercase()
        if "symbol" in cols
        else pl.lit(symbol.strip().upper(), dtype=pl.Utf8)
    )
    is_trades = source_kind == "trades" or (
        source_kind == "auto"
        and bool({"price", "p"} & cols)
        and "close" not in cols
        and ("c" not in cols or isinstance(bars_or_trades.schema.get("c"), pl.List))
    )
    if is_trades and ({"price", "p"} & cols):
        p_col = "price" if "price" in cols else "p"
        s_col = "size" if "size" in cols else ("s" if "s" in cols else None)
        px_expr = pl.col(p_col).cast(pl.Float64)
        sz_expr = (
            pl.col(s_col).cast(pl.Float64).fill_null(0.0)
            if s_col is not None
            else pl.lit(0.0, dtype=pl.Float64)
        )
        proxy = bars_or_trades.select(
            sym_expr.alias("symbol"),
            t_ns_expr.alias("t_ns"),
            px_expr.alias("o"),
            px_expr.alias("h"),
            px_expr.alias("l"),
            px_expr.alias("c"),
            sz_expr.alias("v"),
        )
        adj = adjust_bars_df_pit(proxy, corporate_actions, enforce_prewall=enforce_prewall)
        updates: list[pl.Series | pl.Expr] = [
            adj["c"].cast(bars_or_trades.schema[p_col]).alias(p_col)
        ]
        if s_col is not None:
            updates.append(adj["v"].cast(bars_or_trades.schema[s_col]).alias(s_col))
        return bars_or_trades.with_columns(updates), True

    o_col = "open" if "open" in cols else "o"
    h_col = "high" if "high" in cols else "h"
    l_col = "low" if "low" in cols else "l"
    c_col = "close" if "close" in cols else "c"
    v_col = "volume" if "volume" in cols else ("v" if "v" in cols else None)
    proxy = bars_or_trades.select(
        sym_expr.alias("symbol"),
        t_ns_expr.alias("t_ns"),
        pl.col(o_col).cast(pl.Float64).alias("o"),
        pl.col(h_col).cast(pl.Float64).alias("h"),
        pl.col(l_col).cast(pl.Float64).alias("l"),
        pl.col(c_col).cast(pl.Float64).alias("c"),
        (
            pl.col(v_col).cast(pl.Float64).fill_null(0.0)
            if v_col is not None
            else pl.lit(0.0, dtype=pl.Float64)
        ).alias("v"),
    )
    adj = adjust_bars_df_pit(proxy, corporate_actions, enforce_prewall=enforce_prewall)
    updates = [
        adj["o"].cast(bars_or_trades.schema[o_col]).alias(o_col),
        adj["h"].cast(bars_or_trades.schema[h_col]).alias(h_col),
        adj["l"].cast(bars_or_trades.schema[l_col]).alias(l_col),
        adj["c"].cast(bars_or_trades.schema[c_col]).alias(c_col),
    ]
    if v_col is not None:
        updates.append(adj["v"].cast(bars_or_trades.schema[v_col]).alias(v_col))
    for vw_col in ("vwap", "vw"):
        if vw_col in cols:
            raw_c = pl.col(c_col).cast(pl.Float64)
            ratio = pl.when(raw_c > 0.0).then(adj["c"] / raw_c).otherwise(1.0)
            updates.append(
                (pl.col(vw_col).cast(pl.Float64) * ratio)
                .cast(bars_or_trades.schema[vw_col])
                .alias(vw_col)
            )
    return bars_or_trades.with_columns(updates), True


def replay_early_second_mover_with_nautilus_v2(
    bars_or_trades: pl.DataFrame,
    *,
    symbol: str,
    trigger_interval: Literal["1s", "5s", "15s", "1m"] = "1s",
    source_kind: Literal["auto", "bars", "trades"] = "auto",
    prior_20d_high: float | None = None,
    venue_profile: str = "ALPACA_PAPER_1000",
    starting_cash: Decimal = Decimal("100000"),
    postwall_observational_only: bool = False,
    modules: Sequence[Any] | None = None,
    enable_default_sim_modules: bool = True,
    corporate_actions: Sequence[Any] | None = None,
    min_impulse_ratio: float = 3.0,
) -> dict[str, Any]:
    """Build synced sub-minute MTF frame, detect breaking points, and replay in Nautilus v2."""
    from tier0_sota.live.scanner import build_mtf_sync_frame

    sym = symbol.strip().upper()
    dur_ns, bar_spec = disc.interval_to_bar_spec_and_ns(trigger_interval)
    adj_input = bars_or_trades
    pit_adjusted = False
    if corporate_actions:
        adj_input, pit_adjusted = _adjust_bars_or_trades_pit(
            bars_or_trades,
            corporate_actions,
            symbol=sym,
            source_kind=source_kind,
            enforce_prewall=not postwall_observational_only,
        )
    mtf = build_mtf_sync_frame(
        adj_input,
        symbol=sym,
        intervals=("1s", "5s", "15s", "1m", "5m", "15m", "1h", "1D"),
        enforce_prewall=not postwall_observational_only,
        pit_split_adjusted=pit_adjusted,
        source_kind=source_kind,
    )
    trig_rows = (
        mtf.filter((pl.col("symbol") == sym) & (pl.col("interval") == trigger_interval))
        .sort("timestamp_ns")
        .select(
            pl.col("symbol"),
            pl.col("timestamp_ns").alias("t_ns"),
            pl.col("open").alias("o"),
            pl.col("high").alias("h"),
            pl.col("low").alias("l"),
            pl.col("close").alias("c"),
            pl.col("volume").cast(pl.Float64).alias("v"),
        )
    )
    if trig_rows.height == 0:
        raise ValueError(f"No resampled rows for {sym!r} at interval {trigger_interval!r}")
    return replay_mover_with_nautilus_v2(
        trig_rows,
        symbol=sym,
        venue_profile=venue_profile,
        starting_cash=starting_cash,
        postwall_observational_only=postwall_observational_only,
        bar_duration_ns=dur_ns,
        bar_spec=bar_spec,
        modules=modules,
        enable_default_sim_modules=enable_default_sim_modules,
        corporate_actions=None if pit_adjusted else corporate_actions,
        mtf_df=mtf,
        use_early_second_signals=True,
        prior_20d_high=prior_20d_high,
        early_second_min_impulse_ratio=min_impulse_ratio,
        already_pit_adjusted=pit_adjusted,
    )


OPTUNA_STORAGE_ENV = "TIER0_OPTUNA_STORAGE"


def optuna_storage_url() -> str | None:
    """Return the Optuna storage URL from TIER0_OPTUNA_STORAGE, or None for in-memory."""
    return os.environ.get(OPTUNA_STORAGE_ENV, "").strip() or None


def calibrate_extreme_mover_weights_optuna(
    train_features_df: pl.DataFrame,
    holdout_features_df: pl.DataFrame,
    *,
    n_trials: int = 24,
    top_k: int = 15,
    seed: int = 42,
    fit_cutoff_iso: str | None = None,
) -> dict[str, Any]:
    """Calibrate early-mover signal weights via Optuna strictly on pre-wall/FIT train split."""
    import optuna

    eff_cutoff = _validate_strict_fit_cutoff(fit_cutoff_iso) if fit_cutoff_iso is not None else None
    if train_features_df.height == 0 or holdout_features_df.height == 0:
        raise ValueError("train_features_df and holdout_features_df must be non-empty")
    tr_max_val = train_features_df.select(pl.col("t_close_ns").max()).item()
    ho_min_val = holdout_features_df.select(pl.col("t_close_ns").min()).item()
    ho_max_val = holdout_features_df.select(pl.col("t_close_ns").max()).item()
    if not (
        isinstance(tr_max_val, int) and isinstance(ho_min_val, int) and isinstance(ho_max_val, int)
    ):
        raise ValueError("t_close_ns must be integer nanosecond timestamps")
    tr_max_ns, ho_min_ns, ho_max_ns = tr_max_val, ho_min_val, ho_max_val
    assert_pre_wall_ns(tr_max_ns)
    assert_pre_wall_ns(ho_max_ns)
    if eff_cutoff is not None:
        _assert_strict_fit_frame(
            train_features_df, cutoff_iso=eff_cutoff, label="train_features_df"
        )
        _assert_strict_fit_frame(
            holdout_features_df, cutoff_iso=eff_cutoff, label="holdout_features_df"
        )
    if tr_max_ns >= ho_min_ns:
        raise ValueError(
            f"Chronological PIT split violated: train_max={tr_max_ns} >= holdout_min={ho_min_ns}"
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    baseline_weights = {
        col: round(1.0 / len(disc.EARLY_MOVER_FEATURE_COLS), 6)
        for col in disc.EARLY_MOVER_FEATURE_COLS
    }
    train_base = disc.evaluate_early_mover_detection(
        train_features_df, weights=baseline_weights, score_threshold=0.38, top_k=top_k
    )
    holdout_base = disc.evaluate_early_mover_detection(
        holdout_features_df, weights=baseline_weights, score_threshold=0.38, top_k=top_k
    )

    trial_daily_f1_series: list[np.ndarray] = []

    def _objective(trial: optuna.Trial) -> float:
        raw_w = {col: trial.suggest_float(col, 0.05, 1.0) for col in disc.EARLY_MOVER_FEATURE_COLS}
        thr = trial.suggest_float("score_threshold", 0.25, 0.60)
        norm_w = disc.normalize_early_mover_simplex_weights(raw_w)
        ev = disc.evaluate_early_mover_detection(
            train_features_df, weights=norm_w, score_threshold=thr, top_k=top_k
        )
        f1_arr = np.asarray([float(d["f1_at_k"]) for d in ev["daily_metrics"]], dtype=float)
        if f1_arr.size >= 2:
            trial_daily_f1_series.append(f1_arr)
        lead_bonus = max(0.0, min(1.0, float(ev["median_lead_minutes_to_peak"]) / 180.0))
        return (
            0.45 * float(ev["recall_at_k"]) + 0.35 * float(ev["precision_at_k"]) + 0.20 * lead_bonus
        )

    # Optuna's own storage argument: with TIER0_OPTUNA_STORAGE set (e.g. the SQLite file the
    # Optuna Dashboard on :8080 reads), every trial is written to that store; unset keeps the
    # in-memory default. One study per call, so best_params and n_trials describe this run only.
    storage_url = optuna_storage_url()
    study_name = (
        f"tier0-early-mover-weights-seed{seed}-train{tr_max_ns}-holdout{ho_max_ns}-"
        f"{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
        if storage_url is not None
        else None
    )
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        storage=storage_url,
        study_name=study_name,
    )
    pre_complete = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    study.optimize(_objective, n_trials=max(4, int(n_trials)))
    complete_trials = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    failed_trials = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.FAIL)
    pruned_trials = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.PRUNED)
    complete_trials_this_run = max(0, complete_trials - pre_complete)
    best_params = dict(study.best_params)
    best_thr = round(float(best_params.pop("score_threshold")), 4)
    best_simplex = disc.normalize_early_mover_simplex_weights(best_params)
    scanner_weights = disc.project_calibrated_weights_to_scanner(best_simplex)

    train_cal = disc.evaluate_early_mover_detection(
        train_features_df, weights=best_simplex, score_threshold=best_thr, top_k=top_k
    )
    holdout_cal = disc.evaluate_early_mover_detection(
        holdout_features_df, weights=best_simplex, score_threshold=best_thr, top_k=top_k
    )
    pbo_rank = _compute_cpcv_pbo(trial_daily_f1_series) if len(trial_daily_f1_series) >= 2 else None
    out_cal: dict[str, Any] = {
        "prewall_wall_date": eff_cutoff if eff_cutoff is not None else disc.DISCOVERY_WALL_ISO,
        "optuna": {
            "n_trials": len(study.trials),
            "complete_trials": complete_trials,
            "complete_trials_this_run": complete_trials_this_run,
            "failed_trials": failed_trials,
            "pruned_trials": pruned_trials,
            "trial_states": {
                "COMPLETE": complete_trials,
                "FAIL": failed_trials,
                "PRUNED": pruned_trials,
            },
            "best_objective": round(float(study.best_value), 6),
            "sampler": "TPESampler",
            "seed": seed,
            "storage": "rdb" if storage_url is not None else "in_memory",
            "study_name": study_name,
            "best_score_threshold": best_thr,
            "ranking_cpcv_pbo": round(float(pbo_rank), 4) if pbo_rank is not None else None,
        },
        "baseline_simplex_weights": baseline_weights,
        "calibrated_simplex_weights": best_simplex,
        "calibrated_scanner_weights": scanner_weights,
        "calibrated_weights": {**scanner_weights, **best_simplex},
        "calibrated_score_threshold": best_thr,
        "train_baseline": train_base,
        "train_calibrated": train_cal,
        "holdout_baseline": holdout_base,
        "holdout_calibrated": holdout_cal,
    }
    if eff_cutoff is not None:
        out_cal["fit_cutoff_iso"] = eff_cutoff
    return out_cal


def load_prewall_mover_feature_panel(
    *,
    lake_root: Path = disc.DEFAULT_MARKET_DATA_ROOT,
    max_sessions: int = 20,
    universe_per_day: int = 60,
    min_price: float = 10.0,
    min_dvol: float = 25_000_000.0,
    fit_cutoff_iso: str = STRICT_FIT_CUTOFF_ISO,
) -> tuple[pl.DataFrame, pl.DataFrame, list[str], list[str], dict[str, pl.DataFrame]]:
    """Load strictly causal FIT (<= 2026-10-01) 1-min bars + T-1 baselines & short vol."""
    cutoff_iso = _validate_strict_fit_cutoff(fit_cutoff_iso)
    b20_path = lake_root / "derived" / "df10_daily_20d_baselines.parquet"
    sv_path = lake_root / "public-tables" / "short_volume.parquet"
    bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
    if not b20_path.is_file() or not bars_root.is_dir():
        raise FileNotFoundError(f"Pre-wall lake missing required datasets under {lake_root}")

    b20 = pl.read_parquet(b20_path).filter(
        (pl.col("trade_date") <= cutoff_iso)
        & (pl.col("prev_raw_close") >= float(min_price))
        & (pl.col("mean_20d_dvol") >= float(min_dvol))
    )
    avail_days = sorted(
        d.name
        for d in bars_root.iterdir()
        if d.is_dir() and _is_valid_iso_date_le(d.name, cutoff_iso)
    )
    b20_days = set(b20["trade_date"].unique().to_list())
    selected_days = [d for d in avail_days if d in b20_days][-max(6, int(max_sessions)) :]
    if len(selected_days) < 4:
        raise ValueError(
            f"Insufficient strict-FIT (<= {cutoff_iso}) trading sessions found: "
            f"{len(selected_days)}"
        )
    for d in selected_days:
        assert_pre_wall_date(d)
        if not _is_valid_iso_date_le(d, cutoff_iso):
            raise disc.PreWallViolationError(
                f"FIT boundary violation: {d} exceeds strict FIT cutoff {cutoff_iso}"
            )

    sv_df: pl.DataFrame | None = None
    if sv_path.is_file():
        min_prev = disc.previous_xnys_session(selected_days[0]).isoformat()
        sv_df = (
            pl.scan_parquet(sv_path)
            .filter((pl.col("day") >= min_prev) & (pl.col("day") <= cutoff_iso))
            .group_by(["day", "symbol"])
            .agg(
                pl.col("short_volume").sum().alias("sv"),
                pl.col("total_volume").sum().alias("tv"),
            )
            .with_columns(
                pl.when(pl.col("tv") > 0.0)
                .then((pl.col("sv") / pl.col("tv")).clip(0.0, 1.0))
                .otherwise(0.0)
                .alias("sv_ratio")
            )
            .collect()
        )

    split_idx = max(3, min(len(selected_days) - 2, int(len(selected_days) * 0.65)))
    train_days = selected_days[:split_idx]
    holdout_days = selected_days[split_idx:]
    train_parts: list[pl.DataFrame] = []
    holdout_parts: list[pl.DataFrame] = []
    holdout_raw_by_day: dict[str, pl.DataFrame] = {}
    core_syms = set(disc.EXTREME_MOVER_BASKET_SYMBOLS)

    for day_iso in selected_days:
        day_b20 = b20.filter(pl.col("trade_date") == day_iso)
        top_syms = set(
            day_b20.sort("mean_20d_dvol", descending=True)
            .head(universe_per_day)["symbol"]
            .to_list()
        )
        causal_universe = sorted(top_syms | core_syms)
        prior_close_map: dict[str, float] = {}
        bvol_map: dict[str, float] = {}
        for rec in day_b20.filter(pl.col("symbol").is_in(causal_universe)).iter_rows(named=True):
            sym = str(rec["symbol"]).upper()
            if rec["prev_raw_close"] and float(rec["prev_raw_close"]) > 0.0:
                prior_close_map[sym] = float(rec["prev_raw_close"])
            if rec["mean_20d_vol"] and float(rec["mean_20d_vol"]) > 0.0:
                bvol_map[sym] = float(rec["mean_20d_vol"])

        # Strict T-1 FINRA short volume join (previous XNYS session ONLY).
        t1_iso = disc.previous_xnys_session(day_iso).isoformat()
        sv_map: dict[str, float] = {}
        if sv_df is not None:
            for rec in sv_df.filter(
                (pl.col("day") == t1_iso) & pl.col("symbol").is_in(causal_universe)
            ).iter_rows(named=True):
                sv_map[str(rec["symbol"]).upper()] = float(rec["sv_ratio"])

        day_bars = (
            pl.scan_parquet(str(bars_root / day_iso / "*.parquet"))
            .filter(pl.col("symbol").is_in(causal_universe))
            .select(["symbol", "t_ns", "o", "h", "l", "c", "v"])
            .collect()
        )
        if day_bars.height == 0:
            continue
        feat_day = disc.extract_causal_intraday_mover_features(
            day_bars,
            prior_close_by_sym=prior_close_map,
            baseline_vol_by_sym=bvol_map,
            short_vol_ratio_by_sym=sv_map,
            enforce_prewall=True,
        )
        _assert_strict_fit_frame(feat_day, cutoff_iso=cutoff_iso, label=f"bars[{day_iso}]")
        if day_iso in holdout_days:
            holdout_parts.append(feat_day)
            holdout_raw_by_day[day_iso] = day_bars
        else:
            train_parts.append(feat_day)

    if not train_parts or not holdout_parts:
        raise RuntimeError("Failed to collect non-empty pre-wall train and holdout panels")
    return (
        pl.concat(train_parts, how="vertical"),
        pl.concat(holdout_parts, how="vertical"),
        train_days,
        holdout_days,
        holdout_raw_by_day,
    )


def fetch_alpaca_paper_sip_recent_bars(
    symbols: Sequence[str] = disc.EXTREME_MOVER_BASKET_SYMBOLS,
    *,
    start_et: datetime,
    end_et: datetime,
) -> tuple[pl.DataFrame, dict[str, float], dict[str, float]]:
    """Fetch paper-authenticated Alpaca SIP 1-min bars (zero yfinance) for observational audit."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    key = os.environ.get("APCA_API_KEY_ID") or os.environ.get("ALPACA_PA1_API_KEY") or ""
    sec = (
        os.environ.get("APCA_API_SECRET_KEY")
        or os.environ.get("ALPACA_PA1_SECRET")
        or os.environ.get("ALPACA_PA1_SECRET_KEY")
        or ""
    )
    if not key or not sec:
        raise RuntimeError("Missing Alpaca paper data credentials (run under fnox --profile paper)")
    if key.upper().startswith("AK"):
        raise PermissionError("Refused live AK* Alpaca key in observational SIP fetch")
    cli = StockHistoricalDataClient(key, sec)
    prior_start = start_et - timedelta(days=5)
    req = StockBarsRequest(
        symbol_or_symbols=[s.upper() for s in symbols],
        timeframe=TimeFrame.Minute,
        start=prior_start.astimezone(UTC),
        end=end_et.astimezone(UTC),
        feed=DataFeed.SIP,
    )
    resp_bars = cli.get_stock_bars(req)
    raw = resp_bars if isinstance(resp_bars, Mapping) else getattr(resp_bars, "data", {})
    rows: list[dict[str, Any]] = []
    prior_close_by_day_sym: dict[str, float] = {}
    baseline_vol_by_sym: dict[str, float] = {}
    start_date_iso = start_et.astimezone(_NY_TZ).date().isoformat()
    for sym, bars in raw.items():
        sym_u = str(sym).upper()
        prior_days_vols: dict[str, float] = {}
        prior_rth_close: float | None = None
        for b in sorted(bars, key=lambda x: x.timestamp):
            et = b.timestamp.astimezone(_NY_TZ)
            d_iso = et.date().isoformat()
            if d_iso < start_date_iso:
                prior_days_vols[d_iso] = prior_days_vols.get(d_iso, 0.0) + float(b.volume)
                if (9, 30) <= (et.hour, et.minute) < (16, 0):
                    prior_rth_close = float(b.close)
                continue
            rows.append(
                {
                    "symbol": sym_u,
                    "t_ns": int(b.timestamp.timestamp()) * 1_000_000_000,
                    "o": float(b.open),
                    "h": float(b.high),
                    "l": float(b.low),
                    "c": float(b.close),
                    "v": float(b.volume),
                }
            )
        if prior_rth_close is not None and prior_rth_close > 0.0:
            prior_close_by_day_sym[sym_u] = prior_rth_close
        if prior_days_vols:
            baseline_vol_by_sym[sym_u] = float(np.mean(list(prior_days_vols.values())))
    if not rows:
        raise RuntimeError("Alpaca paper SIP returned 0 bars for observational audit window")
    return pl.DataFrame(rows), prior_close_by_day_sym, baseline_vol_by_sym


_APPEND_ONLY_TABLE_MIGRATIONS: Mapping[str, tuple[str, str, str, str]] = {
    "calibration_runs": (
        "PRAGMA table_info('calibration_runs')",
        "ALTER TABLE calibration_runs "
        "ADD COLUMN compounding_run_id VARCHAR DEFAULT 'legacy-pre-append-only'",
        "ALTER TABLE calibration_runs ADD COLUMN snapshot_ts_utc VARCHAR DEFAULT ''",
        "ALTER TABLE calibration_runs ADD COLUMN snapshot_seq BIGINT DEFAULT 0",
    ),
    "mover_taxonomy": (
        "PRAGMA table_info('mover_taxonomy')",
        "ALTER TABLE mover_taxonomy "
        "ADD COLUMN compounding_run_id VARCHAR DEFAULT 'legacy-pre-append-only'",
        "ALTER TABLE mover_taxonomy ADD COLUMN snapshot_ts_utc VARCHAR DEFAULT ''",
        "ALTER TABLE mover_taxonomy ADD COLUMN snapshot_seq BIGINT DEFAULT 0",
    ),
    "early_detection_latency": (
        "PRAGMA table_info('early_detection_latency')",
        "ALTER TABLE early_detection_latency "
        "ADD COLUMN compounding_run_id VARCHAR DEFAULT 'legacy-pre-append-only'",
        "ALTER TABLE early_detection_latency ADD COLUMN snapshot_ts_utc VARCHAR DEFAULT ''",
        "ALTER TABLE early_detection_latency ADD COLUMN snapshot_seq BIGINT DEFAULT 0",
    ),
    "nvda_monday_replay_timeline": (
        "PRAGMA table_info('nvda_monday_replay_timeline')",
        "ALTER TABLE nvda_monday_replay_timeline "
        "ADD COLUMN compounding_run_id VARCHAR DEFAULT 'legacy-pre-append-only'",
        "ALTER TABLE nvda_monday_replay_timeline ADD COLUMN snapshot_ts_utc VARCHAR DEFAULT ''",
        "ALTER TABLE nvda_monday_replay_timeline ADD COLUMN snapshot_seq BIGINT DEFAULT 0",
    ),
    "per_symbol_min_trailing": (
        "PRAGMA table_info('per_symbol_min_trailing')",
        "ALTER TABLE per_symbol_min_trailing "
        "ADD COLUMN compounding_run_id VARCHAR DEFAULT 'legacy-pre-append-only'",
        "ALTER TABLE per_symbol_min_trailing ADD COLUMN snapshot_ts_utc VARCHAR DEFAULT ''",
        "ALTER TABLE per_symbol_min_trailing ADD COLUMN snapshot_seq BIGINT DEFAULT 0",
    ),
    "per_symbol_indicator_profiles": (
        "PRAGMA table_info('per_symbol_indicator_profiles')",
        "ALTER TABLE per_symbol_indicator_profiles "
        "ADD COLUMN compounding_run_id VARCHAR DEFAULT 'legacy-pre-append-only'",
        "ALTER TABLE per_symbol_indicator_profiles ADD COLUMN snapshot_ts_utc VARCHAR DEFAULT ''",
        "ALTER TABLE per_symbol_indicator_profiles ADD COLUMN snapshot_seq BIGINT DEFAULT 0",
    ),
}

_LATEST_CALIBRATION_VIEW_DDLS: tuple[str, ...] = (
    (
        "CREATE OR REPLACE VIEW latest_mover_taxonomy AS "
        "SELECT * FROM mover_taxonomy "
        "WHERE snapshot_seq = (SELECT COALESCE(MAX(snapshot_seq), 0) FROM mover_taxonomy)"
    ),
    (
        "CREATE OR REPLACE VIEW latest_early_detection_latency AS "
        "SELECT * FROM early_detection_latency "
        "WHERE snapshot_seq = (SELECT COALESCE(MAX(snapshot_seq), 0) FROM early_detection_latency)"
    ),
    (
        "CREATE OR REPLACE VIEW latest_nvda_monday_replay_timeline AS "
        "SELECT * FROM nvda_monday_replay_timeline "
        "WHERE snapshot_seq = "
        "(SELECT COALESCE(MAX(snapshot_seq), 0) FROM nvda_monday_replay_timeline)"
    ),
    (
        "CREATE OR REPLACE VIEW latest_per_symbol_min_trailing AS "
        "SELECT * FROM per_symbol_min_trailing "
        "WHERE snapshot_seq = (SELECT COALESCE(MAX(snapshot_seq), 0) FROM per_symbol_min_trailing)"
    ),
    (
        "CREATE OR REPLACE VIEW latest_per_symbol_indicator_profiles AS "
        "SELECT * FROM per_symbol_indicator_profiles "
        "WHERE snapshot_seq = "
        "(SELECT COALESCE(MAX(snapshot_seq), 0) FROM per_symbol_indicator_profiles)"
    ),
)


def _ensure_append_only_columns(conn: Any, table_name: str) -> None:
    """Non-destructively migrate legacy calibration tables to append-only snapshot keying."""
    pragma_sql, add_run_sql, add_ts_sql, add_seq_sql = _APPEND_ONLY_TABLE_MIGRATIONS[table_name]
    existing = {str(row[1]) for row in conn.execute(pragma_sql).fetchall()}
    if "compounding_run_id" not in existing:
        conn.execute(add_run_sql)
    if "snapshot_ts_utc" not in existing:
        conn.execute(add_ts_sql)
    if "snapshot_seq" not in existing:
        conn.execute(add_seq_sql)


def persist_calibration_to_duckdb(manifest: Mapping[str, Any], duckdb_path: Path) -> dict[str, int]:
    """Persist extreme-mover calibration append-only to bounded DuckDB with `latest_*` views."""
    run_id = str(manifest.get("compounding_run_id") or "").strip() or f"cal-{uuid4().hex[:12]}"
    snap_ts = str(manifest.get("generated_at_utc") or "").strip() or datetime.now(UTC).isoformat()

    with _open_bounded_research_duckdb(duckdb_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS calibration_runs (
                generated_at_utc VARCHAR,
                schema_version VARCHAR,
                prewall_wall_date VARCHAR,
                n_trials INTEGER,
                holdout_recall_at_k DOUBLE,
                holdout_precision_at_k DOUBLE,
                holdout_f1_at_k DOUBLE,
                holdout_median_lead_min DOUBLE,
                mlflow_run_id VARCHAR,
                risk_kernel_sha256 VARCHAR,
                paper_only BOOLEAN,
                live_execution_enabled BOOLEAN,
                compounding_run_id VARCHAR,
                snapshot_ts_utc VARCHAR,
                snapshot_seq BIGINT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS mover_taxonomy (
                category VARCHAR,
                engine_archetype VARCHAR,
                scanner_category VARCHAR,
                min_trail_natr_mult DOUBLE,
                rules_json VARCHAR,
                compounding_run_id VARCHAR,
                snapshot_ts_utc VARCHAR,
                snapshot_seq BIGINT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS early_detection_latency (
                scope VARCHAR,
                trade_date VARCHAR,
                symbol VARCHAR,
                is_true_extreme_mover BOOLEAN,
                first_detect_et VARCHAR,
                first_detect_session VARCHAR,
                first_detect_price DOUBLE,
                session_peak_et VARCHAR,
                session_peak_price DOUBLE,
                session_peak_move_pct DOUBLE,
                lead_minutes_to_peak DOUBLE,
                remaining_move_to_peak_pct DOUBLE,
                peak_reversal_et VARCHAR,
                peak_reversal_price DOUBLE,
                category VARCHAR,
                archetype VARCHAR,
                compounding_run_id VARCHAR,
                snapshot_ts_utc VARCHAR,
                snapshot_seq BIGINT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS nvda_monday_replay_timeline (
                event VARCHAR,
                side VARCHAR,
                timestamp_et VARCHAR,
                timestamp_utc VARCHAR,
                session VARCHAR,
                price DOUBLE,
                details_json VARCHAR,
                compounding_run_id VARCHAR,
                snapshot_ts_utc VARCHAR,
                snapshot_seq BIGINT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS per_symbol_min_trailing (
                symbol VARCHAR,
                category VARCHAR,
                archetype VARCHAR,
                preferred_side VARCHAR,
                reference_price DOUBLE,
                natr_pct DOUBLE,
                rth_min_trailing_pct DOUBLE,
                premarket_min_trailing_pct DOUBLE,
                afterhours_min_trailing_pct DOUBLE,
                overnight_min_trailing_pct DOUBLE,
                compounding_run_id VARCHAR,
                snapshot_ts_utc VARCHAR,
                snapshot_seq BIGINT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS per_symbol_indicator_profiles (
                symbol VARCHAR,
                category VARCHAR,
                archetype VARCHAR,
                preferred_side VARCHAR,
                primary_bar_interval VARCHAR,
                confirmation_bar_interval VARCHAR,
                atr_period INTEGER,
                rvol_window_bars INTEGER,
                r_lock_preset VARCHAR,
                min_reentry_lock_tier INTEGER,
                reentry_cooldown_secs INTEGER,
                rth_min_trailing_pct DOUBLE,
                adaptive_breakeven_trigger_pct DOUBLE,
                fast_sell_non_noise_reversal_pct DOUBLE,
                spread_bps DOUBLE,
                ultra_liquid_tier BOOLEAN,
                profile_json VARCHAR,
                compounding_run_id VARCHAR,
                snapshot_ts_utc VARCHAR,
                snapshot_seq BIGINT
            )
            """
        )

        for tbl in (
            "calibration_runs",
            "mover_taxonomy",
            "early_detection_latency",
            "nvda_monday_replay_timeline",
            "per_symbol_min_trailing",
            "per_symbol_indicator_profiles",
        ):
            _ensure_append_only_columns(conn, tbl)

        max_seq_row = conn.execute(
            "SELECT COALESCE(MAX(snapshot_seq), 0) FROM calibration_runs"
        ).fetchone()
        snap_seq = int(max_seq_row[0] if max_seq_row is not None else 0) + 1

        ho_cal = manifest.get("holdout_metrics", {}).get("calibrated", {})
        opt = manifest.get("optuna", {})
        conn.execute(
            """
            INSERT INTO calibration_runs (
                generated_at_utc, schema_version, prewall_wall_date, n_trials,
                holdout_recall_at_k, holdout_precision_at_k, holdout_f1_at_k,
                holdout_median_lead_min, mlflow_run_id, risk_kernel_sha256,
                paper_only, live_execution_enabled,
                compounding_run_id, snapshot_ts_utc, snapshot_seq
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                snap_ts,
                str(manifest.get("schema_version", "")),
                str(manifest.get("prewall_wall_date", disc.DISCOVERY_WALL_ISO)),
                int(opt.get("n_trials", 0)),
                float(ho_cal.get("recall_at_k", 0.0)),
                float(ho_cal.get("precision_at_k", 0.0)),
                float(ho_cal.get("f1_at_k", 0.0)),
                float(ho_cal.get("median_lead_minutes_to_peak", 0.0)),
                str((manifest.get("mlflow") or {}).get("run_id") or ""),
                str(manifest.get("risk_kernel_sha256", "")),
                bool(manifest.get("paper_only", True)),
                bool(manifest.get("live_execution_enabled", False)),
                run_id,
                snap_ts,
                snap_seq,
            ],
        )

        tax_rows = [
            (
                t["category"],
                t["engine_archetype"],
                t["scanner_category"],
                float(t["natr_trail_multiplier"]),
                json.dumps(t["technical_rules"]),
                run_id,
                snap_ts,
                snap_seq,
            )
            for t in manifest.get("categorized_mover_taxonomy", [])
        ]
        if tax_rows:
            conn.executemany(
                """
                INSERT INTO mover_taxonomy (
                    category, engine_archetype, scanner_category,
                    min_trail_natr_mult, rules_json,
                    compounding_run_id, snapshot_ts_utc, snapshot_seq
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tax_rows,
            )

        lat_inserts: list[tuple[Any, ...]] = []
        for scope, rows_src in (
            ("prewall_holdout", ho_cal.get("latency_table", [])),
            (
                "postwall_observational_current_week",
                (manifest.get("postwall_observational_current_week") or {}).get(
                    "early_detection_latency_table", []
                ),
            ),
        ):
            for r in rows_src:
                lat_inserts.append(
                    (
                        scope,
                        r.get("trade_date"),
                        r.get("symbol"),
                        bool(r.get("is_true_extreme_mover", False)),
                        r.get("first_detect_et"),
                        r.get("first_detect_session"),
                        r.get("first_detect_price"),
                        r.get("session_peak_et"),
                        r.get("session_peak_price"),
                        r.get("session_peak_move_pct"),
                        r.get("lead_minutes_to_peak"),
                        r.get("remaining_move_to_peak_pct"),
                        r.get("peak_reversal_et"),
                        r.get("peak_reversal_price"),
                        r.get("category"),
                        r.get("archetype"),
                        run_id,
                        snap_ts,
                        snap_seq,
                    )
                )
        if lat_inserts:
            conn.executemany(
                """
                INSERT INTO early_detection_latency (
                    scope, trade_date, symbol, is_true_extreme_mover,
                    first_detect_et, first_detect_session, first_detect_price,
                    session_peak_et, session_peak_price, session_peak_move_pct,
                    lead_minutes_to_peak, remaining_move_to_peak_pct,
                    peak_reversal_et, peak_reversal_price, category, archetype,
                    compounding_run_id, snapshot_ts_utc, snapshot_seq
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                lat_inserts,
            )

        nvda_ev = (manifest.get("nvda_monday_premarket_e2e_replay") or {}).get("milestones", [])
        nvda_rows = [
            (
                str(m.get("event", "")),
                str(m.get("side") or ""),
                str(m.get("timestamp_et") or ""),
                str(m.get("timestamp_utc") or ""),
                str(m.get("session") or ""),
                float(m.get("price") or m.get("favorable_extreme") or 0.0),
                json.dumps(m),
                run_id,
                snap_ts,
                snap_seq,
            )
            for m in nvda_ev
        ]
        if nvda_rows:
            conn.executemany(
                """
                INSERT INTO nvda_monday_replay_timeline (
                    event, side, timestamp_et, timestamp_utc, session, price, details_json,
                    compounding_run_id, snapshot_ts_utc, snapshot_seq
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                nvda_rows,
            )

        mt_rows = [
            (
                r["symbol"],
                r["category"],
                r["archetype"],
                r["preferred_side"],
                float(r["reference_price"]),
                float(r["natr_pct"]),
                float(r["rth_min_trailing_pct"]),
                float(r["premarket_min_trailing_pct"]),
                float(r["afterhours_min_trailing_pct"]),
                float(r["overnight_min_trailing_pct"]),
                run_id,
                snap_ts,
                snap_seq,
            )
            for r in manifest.get("per_symbol_min_trailing_floor", [])
        ]
        if mt_rows:
            conn.executemany(
                """
                INSERT INTO per_symbol_min_trailing (
                    symbol, category, archetype, preferred_side, reference_price, natr_pct,
                    rth_min_trailing_pct, premarket_min_trailing_pct,
                    afterhours_min_trailing_pct, overnight_min_trailing_pct,
                    compounding_run_id, snapshot_ts_utc, snapshot_seq
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                mt_rows,
            )

        ind_rows: list[tuple[Any, ...]] = []
        for r in manifest.get("per_symbol_min_trailing_floor", []):
            ip = r.get("indicator_interval_profile")
            if not isinstance(ip, Mapping):
                continue
            ind_rows.append(
                (
                    str(ip.get("symbol", r["symbol"])),
                    str(ip.get("category", r["category"])),
                    str(ip.get("archetype", r["archetype"])),
                    str(ip.get("preferred_side", r["preferred_side"])),
                    str(ip.get("primary_bar_interval", "1m")),
                    str(ip.get("confirmation_bar_interval", "5m")),
                    int(ip.get("atr_period", 14)),
                    int(ip.get("rvol_window_bars", 15)),
                    str(ip.get("r_lock_preset", "breathing_compound")),
                    int(ip.get("min_reentry_lock_tier", 2)),
                    int(ip.get("reentry_cooldown_secs", 60)),
                    float(ip.get("rth_min_trailing_pct", r["rth_min_trailing_pct"])),
                    float(ip.get("adaptive_breakeven_trigger_pct", r["rth_min_trailing_pct"])),
                    float(ip.get("fast_sell_non_noise_reversal_pct", r["rth_min_trailing_pct"])),
                    float(ip.get("spread_bps", r.get("spread_bps", 5.0))),
                    bool(ip.get("ultra_liquid_tier", False)),
                    json.dumps(dict(ip)),
                    run_id,
                    snap_ts,
                    snap_seq,
                )
            )
        if ind_rows:
            conn.executemany(
                """
                INSERT INTO per_symbol_indicator_profiles (
                    symbol, category, archetype, preferred_side,
                    primary_bar_interval, confirmation_bar_interval,
                    atr_period, rvol_window_bars, r_lock_preset,
                    min_reentry_lock_tier, reentry_cooldown_secs,
                    rth_min_trailing_pct, adaptive_breakeven_trigger_pct,
                    fast_sell_non_noise_reversal_pct, spread_bps,
                    ultra_liquid_tier, profile_json,
                    compounding_run_id, snapshot_ts_utc, snapshot_seq
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                ind_rows,
            )

        # Latest-snapshot views preserve O(1) current-state reads while retaining full history.
        for view_sql in _LATEST_CALIBRATION_VIEW_DDLS:
            conn.execute(view_sql)

        return {
            "mover_taxonomy_rows": len(tax_rows),
            "early_detection_latency_rows": len(lat_inserts),
            "nvda_monday_replay_timeline_rows": len(nvda_rows),
            "per_symbol_min_trailing_rows": len(mt_rows),
            "per_symbol_indicator_profiles_rows": len(ind_rows),
            "snapshot_seq": snap_seq,
        }


def log_extreme_mover_calibration_to_mlflow(
    manifest: Mapping[str, Any],
    *,
    tracking_uri: str = "http://127.0.0.1:15000",
    experiment_name: str = "tier0-sota-extreme-mover-calibration",
) -> dict[str, Any]:
    """Log extreme-mover calibration & Nautilus v2 replay metrics via official MLflow SDK."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    wall_lbl = str(manifest.get("prewall_wall_date") or STRICT_FIT_CUTOFF_ISO)
    with mlflow.start_run(run_name=f"extreme-mover-cal-{wall_lbl}") as run:
        opt = manifest.get("optuna", {})
        cal_w = manifest.get("calibrated_simplex_weights", {})
        scan_w = manifest.get("calibrated_scanner_weights", {})
        params: dict[str, Any] = {
            "prewall_wall_date": wall_lbl,
            "n_trials": opt.get("n_trials", 0),
            "score_threshold": manifest.get("calibrated_score_threshold", 0.38),
            "paper_only": True,
            "live_execution_enabled": False,
        }
        for k, v in cal_w.items():
            params[f"simplex_{k}"] = v
        for k, v in scan_w.items():
            params[f"scanner_{k}"] = v
        mlflow.log_params(params)

        ho_b = manifest.get("holdout_metrics", {}).get("baseline", {})
        ho_c = manifest.get("holdout_metrics", {}).get("calibrated", {})
        naut = manifest.get("holdout_nautilus_v2_replay", {})
        metrics: dict[str, float] = {
            "holdout_baseline_recall_at_k": float(ho_b.get("recall_at_k", 0.0)),
            "holdout_calibrated_recall_at_k": float(ho_c.get("recall_at_k", 0.0)),
            "holdout_baseline_precision_at_k": float(ho_b.get("precision_at_k", 0.0)),
            "holdout_calibrated_precision_at_k": float(ho_c.get("precision_at_k", 0.0)),
            "holdout_calibrated_f1_at_k": float(ho_c.get("f1_at_k", 0.0)),
            "holdout_median_lead_minutes": float(ho_c.get("median_lead_minutes_to_peak", 0.0)),
            "holdout_nautilus_1x_mean_return_pct": float(naut.get("mean_return_1x_pct", 0.0)),
            "holdout_nautilus_2x_mean_return_pct": float(naut.get("mean_return_2x_pct", 0.0)),
            "holdout_nautilus_total_ratchets": float(naut.get("total_trailing_ratchets", 0)),
        }
        nvda_rep = manifest.get("nvda_monday_premarket_e2e_replay") or {}
        if isinstance(nvda_rep.get("nautilus_1x_4bps"), Mapping):
            metrics["obs_nvda_mon_1x_return_pct"] = float(
                nvda_rep["nautilus_1x_4bps"].get("total_return_pct", 0.0)
            )
            metrics["obs_nvda_mon_2x_return_pct"] = float(
                nvda_rep["nautilus_2x_8bps"].get("total_return_pct", 0.0)
            )
            metrics["obs_nvda_mon_trailing_ratchets"] = float(
                nvda_rep["nautilus_1x_4bps"].get("trailing_ratchets", 0)
            )
            metrics["obs_nvda_mon_auto_reverses"] = float(
                nvda_rep["nautilus_1x_4bps"].get("auto_reverses", 0)
            )
        mlflow.log_metrics(metrics)
        return {
            "logged": True,
            "tracking_uri": tracking_uri,
            "experiment_name": experiment_name,
            "run_id": str(run.info.run_id),
        }


def _build_categorized_taxonomy_spec() -> list[dict[str, Any]]:
    rules_map: dict[str, list[str]] = {
        "PREMARKET_CATALYST_LEADER": [
            "session == PRE_MARKET (04:00-09:29 ET)",
            "|move_pct| >= 3.0% OR same-session RVOL >= 1.5x OR VBR >= 2.0x",
            "entry collared STOP_LIMIT 35bps outside_rth=True",
        ],
        "SUDDEN_VOLUME_IGNITION": [
            "VBR >= 2.0x OR RVOL >= 2.5x OR (range_expansion >= 1.8x AND RVOL >= 1.5x)",
            "causal ml4t-engineer ROC/RSI directional alignment",
        ],
        "EXTREME_MOVER_CONTINUATION": [
            "sustained trend above/below VWAP with calibrated mover_score >= threshold",
            "4-tier progressive lossless trailing (BE+fee -> +1R -> +2R -> +3R)",
        ],
        "PARABOLIC_CLIMAX_SHORT_REVERSAL": [
            "|move_pct| >= 5.0% extended >= 1% beyond VWAP + climax RVOL >= 1.5x",
            "red breakdown below prior low & pullback >= max(0.45%, 0.25*NATR)",
            "flatten-first auto-reverse -> DIRECT_SHORT_ETB or inverse ETF (SOXS/SQQQ)",
        ],
        "DARKPOOL_ACCUMULATION_BREAKOUT": [
            "FINRA TRF / T-1 short-volume ratio >= 0.35 AND (HVR >= 1.2 OR |move_pct| >= 2.0%)",
            "hidden-volume absorption before directional breakout",
        ],
    }
    return [
        {
            "category": cat,
            "engine_archetype": disc.CATEGORY_TO_ENGINE_ARCHETYPE[cat],
            "scanner_category": disc.CATEGORY_TO_SCANNER_LABEL[cat],
            "natr_trail_multiplier": float(
                eng._ARCHETYPE_TRAIL_MULTS[disc.CATEGORY_TO_ENGINE_ARCHETYPE[cat]]
            ),
            "technical_rules": rules_map[cat],
        }
        for cat in disc.EXTREME_MOVER_CATEGORIES
    ]


def run_historical_extreme_mover_calibration(
    *,
    lake_root: Path = disc.DEFAULT_MARKET_DATA_ROOT,
    manifest_dir: Path = disc.DEFAULT_DATA_ROOT / "manifests",
    max_sessions: int = 28,
    universe_per_day: int = 60,
    n_trials: int = 24,
    top_k: int = 15,
    venue_profile: str = "ALPACA_PAPER_1000",
    mlflow_tracking_uri: str | None = "http://127.0.0.1:15000",
    include_live_postwall_audit: bool = True,
    nvda_monday_date: str = "2026-11-23",
    current_week_end_date: str = "2026-11-26",
    fit_cutoff_iso: str = STRICT_FIT_CUTOFF_ISO,
) -> dict[str, Any]:
    """Run full strict-FIT (<= 2026-10-01) calibration, Nautilus v2 replay & DuckDB/MLflow sync."""
    cutoff_iso = _validate_strict_fit_cutoff(fit_cutoff_iso)
    risk_sha = _verify_risk_kernel_immutable()
    train_feat, holdout_feat, train_days, holdout_days, holdout_raw = (
        load_prewall_mover_feature_panel(
            lake_root=lake_root,
            max_sessions=max_sessions,
            universe_per_day=universe_per_day,
            fit_cutoff_iso=cutoff_iso,
        )
    )
    for split_lbl, split_days in (("train_days", train_days), ("holdout_days", holdout_days)):
        for d_iso in split_days:
            if not _is_valid_iso_date_le(str(d_iso), cutoff_iso):
                raise disc.PreWallViolationError(
                    f"FIT boundary violation in {split_lbl}: {d_iso!r} > strict FIT cutoff "
                    f"{cutoff_iso}"
                )
    _assert_strict_fit_frame(train_feat, cutoff_iso=cutoff_iso, label="train_feat")
    _assert_strict_fit_frame(holdout_feat, cutoff_iso=cutoff_iso, label="holdout_feat")
    cal = calibrate_extreme_mover_weights_optuna(
        train_feat,
        holdout_feat,
        n_trials=n_trials,
        top_k=top_k,
        fit_cutoff_iso=cutoff_iso,
    )
    best_simplex = cal["calibrated_simplex_weights"]
    best_thr = float(cal["calibrated_score_threshold"])

    # Run unmodified NautilusTrader v2 BacktestEngine on top holdout pre-wall extreme movers.
    ho_replays: list[dict[str, Any]] = []
    ho_1x_returns: list[float] = []
    ho_2x_returns: list[float] = []
    ho_long_1x: list[float] = []
    ho_long_2x: list[float] = []
    ho_short_1x: list[float] = []
    ho_short_2x: list[float] = []
    ho_lat = [
        r
        for r in cal["holdout_calibrated"]["latency_table"]
        if r["is_true_extreme_mover"] and r["first_detect_et"] is not None
    ][:12]
    for rec in ho_lat:
        d_iso, sym = str(rec["trade_date"]), str(rec["symbol"])
        if not _is_valid_iso_date_le(d_iso, cutoff_iso):
            raise disc.PreWallViolationError(
                f"FIT boundary violation in holdout replay row: {d_iso!r} > strict FIT cutoff "
                f"{cutoff_iso}"
            )
        raw_d = holdout_raw.get(d_iso)
        if raw_d is None:
            continue
        rep = replay_mover_with_nautilus_v2(
            raw_d,
            symbol=sym,
            weights=best_simplex,
            score_threshold=best_thr,
            prior_close=float(rec["prior_close"]),
            short_vol_ratio=float(rec["trf_ratio"] or 0.0),
            venue_profile=venue_profile,
            postwall_observational_only=False,
        )
        ho_replays.append(
            {
                "trade_date": d_iso,
                "symbol": sym,
                "category": rec["category"],
                "first_detect_et": rec["first_detect_et"],
                "lead_minutes_to_peak": rec["lead_minutes_to_peak"],
                "nautilus_1x_return_pct": rep["nautilus_1x_4bps"]["total_return_pct"],
                "nautilus_2x_return_pct": rep["nautilus_2x_8bps"]["total_return_pct"],
                "trailing_ratchets": rep["nautilus_1x_4bps"]["trailing_ratchets"],
                "auto_reverses": rep["nautilus_1x_4bps"]["auto_reverses"],
                "auto_reentries": rep["nautilus_1x_4bps"]["auto_reentries"],
                "max_lock_tier": rep["nautilus_1x_4bps"]["max_lock_tier"],
            }
        )
        ho_1x_returns.extend(rep["nautilus_1x_4bps"]["trade_returns"])
        ho_2x_returns.extend(rep["nautilus_2x_8bps"]["trade_returns"])
        if rec["preferred_side"] == "SHORT":
            ho_short_1x.extend(rep["nautilus_1x_4bps"]["trade_returns"])
            ho_short_2x.extend(rep["nautilus_2x_8bps"]["trade_returns"])
        else:
            ho_long_1x.extend(rep["nautilus_1x_4bps"]["trade_returns"])
            ho_long_2x.extend(rep["nautilus_2x_8bps"]["trade_returns"])

    pbo_rank = cal["optuna"].get("ranking_cpcv_pbo")
    falsif_kw: dict[str, Any] = {"n_trials_total": max(1, n_trials)}
    if pbo_rank is not None:
        falsif_kw["pbo"] = float(pbo_rank)
    falsif_1x = falsify_trade_returns(np.asarray(ho_1x_returns, dtype=float), **falsif_kw)
    falsif_2x = falsify_trade_returns(np.asarray(ho_2x_returns, dtype=float), **falsif_kw)
    falsif_long_1x = falsify_trade_returns(np.asarray(ho_long_1x, dtype=float), **falsif_kw)
    falsif_long_2x = falsify_trade_returns(np.asarray(ho_long_2x, dtype=float), **falsif_kw)
    falsif_short_1x = falsify_trade_returns(np.asarray(ho_short_1x, dtype=float), **falsif_kw)
    falsif_short_2x = falsify_trade_returns(np.asarray(ho_short_2x, dtype=float), **falsif_kw)
    holdout_nautilus_summary = {
        "engine": "NautilusTrader v2 BacktestEngine",
        "replayed_holdout_movers": len(ho_replays),
        "n_trades_1x": len(ho_1x_returns),
        "n_trades_2x": len(ho_2x_returns),
        "mean_return_1x_pct": round(
            float(np.mean([r["nautilus_1x_return_pct"] for r in ho_replays]))
            if ho_replays
            else 0.0,
            4,
        ),
        "mean_return_2x_pct": round(
            float(np.mean([r["nautilus_2x_return_pct"] for r in ho_replays]))
            if ho_replays
            else 0.0,
            4,
        ),
        "total_trailing_ratchets": sum(int(r["trailing_ratchets"]) for r in ho_replays),
        "total_auto_reverses": sum(int(r["auto_reverses"]) for r in ho_replays),
        "total_auto_reentries": sum(int(r["auto_reentries"]) for r in ho_replays),
        "six_gate_falsification": {
            "combined_1x": falsif_1x,
            "combined_2x": falsif_2x,
            "long_1x": falsif_long_1x,
            "long_2x": falsif_long_2x,
            "short_1x": falsif_short_1x,
            "short_2x": falsif_short_2x,
        },
        "per_mover_replays": ho_replays,
    }

    # Strictly separated post-wall observational audit (NEVER used to tune calibration weights).
    postwall_obs: dict[str, Any] = {
        "postwall_observational_only": True,
        "excluded_from_calibration": True,
        "status": "SKIPPED",
        "early_detection_latency_table": [],
    }
    nvda_replay: dict[str, Any] = {
        "postwall_observational_only": True,
        "excluded_from_calibration": True,
        "status": "SKIPPED",
        "milestones": [],
    }
    # Strict FIT (<= 2026-10-01) calibration rows ONLY; post-wall observational audit MUST NEVER
    # leak into `min_trail_source` / `per_symbol_min_trailing_*` / `scanner_compat`.
    min_trail_source: list[Mapping[str, Any]] = list(
        cal["holdout_calibrated"]["latency_table"][:20]
    )

    if include_live_postwall_audit:
        mon_d = date.fromisoformat(nvda_monday_date)
        end_d = date.fromisoformat(current_week_end_date)
        obs_bars, obs_prior, obs_bvol = fetch_alpaca_paper_sip_recent_bars(
            disc.EXTREME_MOVER_BASKET_SYMBOLS,
            start_et=datetime(mon_d.year, mon_d.month, mon_d.day, 4, 0, tzinfo=_NY_TZ),
            end_et=datetime(end_d.year, end_d.month, end_d.day, 20, 0, tzinfo=_NY_TZ),
        )
        # Process day-by-day carrying causal prior-day RTH close forward across Mon -> Tue -> Wed.
        obs_feat_parts: list[pl.DataFrame] = []
        rolling_prior = dict(obs_prior)
        et_day_col = (
            pl.from_epoch("t_ns", time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
            .dt.date()
            .alias("_d")
        )
        obs_with_day = obs_bars.with_columns(et_day_col)
        nvda_mon_bars: pl.DataFrame | None = None
        nvda_mon_prior: float | None = rolling_prior.get("NVDA")
        for d_val in sorted(obs_with_day["_d"].unique().to_list()):
            d_iso = str(d_val)
            d_bars = obs_with_day.filter(pl.col("_d") == d_val).drop("_d")
            if d_iso == nvda_monday_date:
                nvda_mon_bars = d_bars.filter(pl.col("symbol") == "NVDA")
                nvda_mon_prior = rolling_prior.get("NVDA")
            obs_feat_parts.append(
                disc.extract_causal_intraday_mover_features(
                    d_bars,
                    prior_close_by_sym=rolling_prior,
                    baseline_vol_by_sym=obs_bvol,
                    enforce_prewall=False,
                )
            )
            # Update prior close strictly after day close for next day's causal baseline.
            rth_close_df = (
                d_bars.with_columns(
                    pl.from_epoch("t_ns", time_unit="ns")
                    .dt.replace_time_zone("UTC")
                    .dt.convert_time_zone("America/New_York")
                    .alias("_et")
                )
                .filter(
                    (
                        pl.col("_et").dt.hour().cast(pl.Int32) * 60
                        + pl.col("_et").dt.minute().cast(pl.Int32)
                    ).is_between(570, 959)
                )
                .sort("t_ns")
                .group_by("symbol")
                .agg(pl.col("c").last().alias("rth_c"))
            )
            for rec in rth_close_df.iter_rows(named=True):
                rolling_prior[str(rec["symbol"]).upper()] = float(rec["rth_c"])

        obs_feat = pl.concat(obs_feat_parts, how="vertical")
        obs_eval = disc.evaluate_early_mover_detection(
            obs_feat, weights=best_simplex, score_threshold=best_thr, top_k=top_k
        )
        postwall_obs = {
            "postwall_observational_only": True,
            "excluded_from_calibration": True,
            "data_source": "alpaca_paper_sip_1min",
            "window_et": f"{nvda_monday_date}..{current_week_end_date}",
            "symbols_audited": list(disc.EXTREME_MOVER_BASKET_SYMBOLS),
            "n_sessions": obs_eval["n_sessions"],
            "true_extreme_movers_total": obs_eval["true_extreme_movers_total"],
            "premarket_early_hits": obs_eval["premarket_early_hits"],
            "recall_at_k": obs_eval["recall_at_k"],
            "precision_at_k": obs_eval["precision_at_k"],
            "f1_at_k": obs_eval["f1_at_k"],
            "median_lead_minutes_to_peak": obs_eval["median_lead_minutes_to_peak"],
            "median_remaining_move_to_peak_pct": obs_eval["median_remaining_move_to_peak_pct"],
            "checkpoints_et": obs_eval["checkpoints_et"],
            "early_detection_latency_table": obs_eval["latency_table"],
        }
        if nvda_mon_bars is not None and nvda_mon_bars.height > 0:
            nvda_replay = replay_mover_with_nautilus_v2(
                nvda_mon_bars,
                symbol="NVDA",
                weights=best_simplex,
                score_threshold=best_thr,
                prior_close=nvda_mon_prior,
                baseline_vol=obs_bvol.get("NVDA"),
                venue_profile=venue_profile,
                postwall_observational_only=True,
            )
            nvda_replay["trade_date"] = nvda_monday_date

    min_trail_table = compute_per_symbol_min_trailing_table(
        min_trail_source,
        venue_profile=venue_profile,
        fit_cutoff_iso=cutoff_iso,
    )
    min_trail_by_sym: dict[str, float] = {
        str(row["symbol"]): float(row["rth_min_trailing_pct"]) for row in min_trail_table
    }
    indicator_profiles_by_sym: dict[str, dict[str, Any]] = {
        str(row["symbol"]): dict(row["indicator_interval_profile"])
        for row in min_trail_table
        if isinstance(row.get("indicator_interval_profile"), Mapping)
    }

    manifest: dict[str, Any] = {
        "schema_version": "tier0.historical-extreme-mover-calibration.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "prewall_wall_date": cutoff_iso,
        "prewall_cutoff_iso": cutoff_iso,
        "fit_cutoff_iso": cutoff_iso,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": risk_sha,
        "venue_profile": venue_profile,
        "sessions": {
            "train_count": len(train_days),
            "holdout_count": len(holdout_days),
            "train_start": train_days[0],
            "train_end": train_days[-1],
            "holdout_start": holdout_days[0],
            "holdout_end": holdout_days[-1],
        },
        "optuna": cal["optuna"],
        "calibrated_weights": cal["calibrated_weights"],
        "calibrated_simplex_weights": best_simplex,
        "calibrated_scanner_weights": cal["calibrated_scanner_weights"],
        "calibrated_score_threshold": best_thr,
        "baseline_simplex_weights": cal["baseline_simplex_weights"],
        "categorized_mover_taxonomy": _build_categorized_taxonomy_spec(),
        "per_symbol_min_trailing_pct": min_trail_by_sym,
        "per_symbol_min_trailing_floor": min_trail_table,
        "per_symbol_indicator_interval_profiles": indicator_profiles_by_sym,
        "train_metrics": {
            "baseline": {k: v for k, v in cal["train_baseline"].items() if k != "latency_table"},
            "calibrated": {
                k: v for k, v in cal["train_calibrated"].items() if k != "latency_table"
            },
        },
        "holdout_metrics": {
            "baseline": {k: v for k, v in cal["holdout_baseline"].items() if k != "latency_table"},
            "calibrated": {
                **{k: v for k, v in cal["holdout_calibrated"].items() if k != "latency_table"},
                "latency_table": cal["holdout_calibrated"]["latency_table"][:30],
            },
        },
        "holdout_nautilus_v2_replay": holdout_nautilus_summary,
        "postwall_observational_current_week": postwall_obs,
        "nvda_monday_premarket_e2e_replay": nvda_replay,
        "mlflow": {"logged": False, "run_id": None},
    }

    if mlflow_tracking_uri:
        try:
            manifest["mlflow"] = log_extreme_mover_calibration_to_mlflow(
                manifest, tracking_uri=mlflow_tracking_uri
            )
        except Exception as exc:  # noqa: BLE001
            manifest["mlflow"] = {
                "logged": False,
                "tracking_uri": mlflow_tracking_uri,
                "error": f"{type(exc).__name__}: {exc}",
            }

    primary_json = manifest_dir / "historical_extreme_mover_calibration_manifest.json"
    scanner_json = manifest_dir / "prewall_early_mover_calibration_manifest.json"
    duckdb_path = manifest_dir / "historical_extreme_mover_calibration.duckdb"
    manifest["duckdb_persistence"] = {
        "path": str(duckdb_path),
        "tables": persist_calibration_to_duckdb(manifest, duckdb_path),
    }
    _atomic_write_json_manifest(primary_json, manifest)
    # Write strictly pre-wall scanner-compatible weight manifest for scanner.py consumption.
    scanner_compat = {
        "schema_version": "tier0.prewall-early-mover-calibration.v1",
        "generated_at_utc": manifest["generated_at_utc"],
        "prewall_wall_date": cutoff_iso,
        "prewall_cutoff_iso": cutoff_iso,
        "fit_cutoff_iso": cutoff_iso,
        "paper_only": True,
        "live_execution_enabled": False,
        "risk_kernel_sha256": risk_sha,
        "sessions": manifest["sessions"],
        "calibrated_weights": cal["calibrated_weights"],
        "calibrated_simplex_weights": best_simplex,
        "calibrated_scanner_weights": cal["calibrated_scanner_weights"],
        "calibrated_score_threshold": best_thr,
        "categorized_mover_taxonomy": manifest["categorized_mover_taxonomy"],
        "per_symbol_min_trailing_pct": min_trail_by_sym,
        "per_symbol_min_trailing_floor": min_trail_table,
        "per_symbol_indicator_interval_profiles": indicator_profiles_by_sym,
        "optuna": cal["optuna"],
        "mlflow": manifest["mlflow"],
        "primary_manifest_path": str(primary_json),
    }
    _atomic_write_json_manifest(scanner_json, scanner_compat)
    return manifest


def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Tier-0 SOTA Pre-Wall Extreme-Mover Calibration & Nautilus v2 Replay"
    )
    parser.add_argument("--calibrate-extreme-movers", action="store_true", default=True)
    parser.add_argument("--lake-root", type=Path, default=disc.DEFAULT_MARKET_DATA_ROOT)
    parser.add_argument("--manifest-dir", type=Path, default=disc.DEFAULT_DATA_ROOT / "manifests")
    parser.add_argument("--max-sessions", type=int, default=28)
    parser.add_argument("--universe-per-day", type=int, default=60)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--venue-profile", type=str, default="ALPACA_PAPER_1000")
    parser.add_argument(
        "--mlflow-uri",
        type=str,
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:15000"),
    )
    parser.add_argument("--no-mlflow", action="store_true", default=False)
    parser.add_argument("--no-postwall-audit", action="store_true", default=False)
    parser.add_argument("--fit-cutoff-iso", type=str, default=STRICT_FIT_CUTOFF_ISO)
    args = parser.parse_args(argv)
    doc = run_historical_extreme_mover_calibration(
        lake_root=args.lake_root,
        manifest_dir=args.manifest_dir,
        max_sessions=args.max_sessions,
        universe_per_day=args.universe_per_day,
        n_trials=args.trials,
        top_k=args.top_k,
        venue_profile=args.venue_profile,
        mlflow_tracking_uri=None if args.no_mlflow else args.mlflow_uri,
        include_live_postwall_audit=not args.no_postwall_audit,
        fit_cutoff_iso=args.fit_cutoff_iso,
    )
    print(
        json.dumps(
            {
                "primary_manifest": str(
                    args.manifest_dir / "historical_extreme_mover_calibration_manifest.json"
                ),
                "scanner_manifest": str(
                    args.manifest_dir / "prewall_early_mover_calibration_manifest.json"
                ),
                "duckdb_path": doc["duckdb_persistence"]["path"],
                "holdout_recall_at_k": doc["holdout_metrics"]["calibrated"]["recall_at_k"],
                "holdout_precision_at_k": doc["holdout_metrics"]["calibrated"]["precision_at_k"],
                "holdout_median_lead_min": doc["holdout_metrics"]["calibrated"][
                    "median_lead_minutes_to_peak"
                ],
                "nvda_monday_status": (
                    "OK"
                    if doc["nvda_monday_premarket_e2e_replay"].get("signals_generated")
                    else "SKIPPED"
                ),
                "mlflow_run_id": doc["mlflow"].get("run_id"),
            },
            indent=2,
        )
    )
    return 0


__all__ = [
    "CPCV_EMBARGO_SIZE",
    "CPCV_N_FOLDS",
    "CPCV_N_TEST_FOLDS",
    "CPCV_PURGED_SIZE",
    "FEED_LATENCY_NS",
    "MIN_CPCV_SAMPLES",
    "OPTUNA_STORAGE_ENV",
    "build_causal_mover_signals",
    "build_symbol_indicator_interval_profile",
    "calibrate_extreme_mover_weights_optuna",
    "compute_per_symbol_min_trailing_table",
    "compute_skfolio_portfolio_weights",
    "cpcv_min_samples",
    "estimate_doubleml_plr_causal_effect",
    "evaluate_early_second_six_gate_falsification",
    "evaluate_hftbacktest_multi_order_markout",
    "evaluate_hftbacktest_queue_markout",
    "evaluate_levered_conviction_falsification",
    "evaluate_six_gate_falsification",
    "falsify_trade_returns",
    "fetch_alpaca_paper_sip_recent_bars",
    "fit_conformal_excursion_intervals",
    "hlz_t_hurdle",
    "load_prewall_mover_feature_panel",
    "log_extreme_mover_calibration_to_mlflow",
    "log_falsification_to_mlflow",
    "measure_cpcv_separation",
    "optuna_storage_url",
    "persist_calibration_to_duckdb",
    "replay_early_second_mover_with_nautilus_v2",
    "replay_mover_with_nautilus_v2",
    "run_historical_extreme_mover_calibration",
    "run_starred_frontier_landscape_benchmark",
    "symmetric_cpcv_selection_diagnostic",
    "walk_forward_oos_validation",
    "write_conviction_leverage_prewall_dossier",
]


if __name__ == "__main__":
    raise SystemExit(_cli_main())
