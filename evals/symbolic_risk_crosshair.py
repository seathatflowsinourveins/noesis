#!/usr/bin/env python3
"""L15 pschanely/CrossHair symbolic PEP-316 contract harness for risk.py & engine.py.

Run strictly via isolated `uvx` (never add `crosshair-tool` to `pyproject.toml`,
which would pull in banned `mypy`):

    PYTHONPATH="$PWD/src" uvx --from crosshair-tool==0.0.114 crosshair check \
        --per_condition_timeout=10 evals/symbolic_risk_crosshair.py
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
RISK_PATH = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

_SCALE_TICKS = 10_000
_MAX_STOP_LOSS_BPS = 200
_MAX_DAILY_DRAWDOWN_BPS = 150
_DEFAULT_RISK_BPS = 50
_DEFAULT_MAX_NOTIONAL_BPS = 2_000
_DEFAULT_COST_BPS_X10 = 40
_SESSION_CODES = ("RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT", "CLOSED")
_SESSION_NOISE_BPS_BY_CODE = (0, 5, 5, 10, 10)
_ARCHETYPE_MULTS_BY_CODE = (20, 22, 25, 28, 30, 32, 35)
_ENGINE_RK_LOCK = threading.Lock()  # guards the temporary `engine._rk` rebinding


def _require(cond: bool, msg: str) -> None:
    """Enforce `cond` even under `python -O`, which strips `assert`."""
    if not cond:
        raise AssertionError(msg)


def _load_risk_kernel() -> tuple[ModuleType, str]:
    """Execute the SHA-256-verified bytes of `risk.py` in a fresh, unregistered module."""
    raw = RISK_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_RISK_SHA256:
        raise RuntimeError(
            f"risk.py SHA-256 mismatch: expected {EXPECTED_RISK_SHA256}, got {digest}"
        )
    mod = ModuleType("_tier0_verified_risk_kernel")
    mod.__name__ = __name__  # `@dataclass` resolves annotations via a registered module name
    mod.__file__ = str(RISK_PATH)
    exec(compile(raw, str(RISK_PATH), "exec"), mod.__dict__)  # noqa: S102
    return mod, digest


_RISK, _RISK_SHA256 = _load_risk_kernel()


def _valid_desired_stop(entry_ticks: int, is_long: bool, desired_ticks: int | None) -> bool:
    if desired_ticks is None:
        return True
    return (1 <= desired_ticks < entry_ticks) if is_long else (desired_ticks > entry_ticks)


def _stop_invariants(stop_ticks: int, entry_ticks: int, is_long: bool, cap_bps: int) -> bool:
    if stop_ticks < 1:
        return False
    inward = (stop_ticks < entry_ticks) if is_long else (stop_ticks > entry_ticks)
    if not inward:
        return False
    rule_612_ok = (stop_ticks < _SCALE_TICKS) or (stop_ticks % 100 == 0)
    if not rule_612_ok:
        return False
    loss_ticks = (entry_ticks - stop_ticks) if is_long else (stop_ticks - entry_ticks)
    return (loss_ticks * _SCALE_TICKS <= cap_bps * entry_ticks) and (
        loss_ticks * _SCALE_TICKS <= _MAX_STOP_LOSS_BPS * entry_ticks
    )


def _size_invariants(shares: int, equity_cents: int, entry_ticks: int, stop_ticks: int) -> bool:
    if shares < 0:
        return False
    stop_dist = abs(entry_ticks - stop_ticks)
    if stop_dist == 0:
        return shares == 0
    risk_bound_ok = shares * stop_dist * 100 <= equity_cents * _DEFAULT_RISK_BPS
    notional_bound_ok = shares * entry_ticks * 100 <= equity_cents * _DEFAULT_MAX_NOTIONAL_BPS
    return risk_bound_ok and notional_bound_ok


def _fuse_invariants(
    result: tuple[bool, bool],
    start_equity_cents: int,
    r1: int,
    u1: int,
    r2: int,
    u2: int,
) -> bool:
    allow_1, allow_2 = result
    breach_1 = -(r1 + u1) * _SCALE_TICKS >= _MAX_DAILY_DRAWDOWN_BPS * start_equity_cents
    breach_2 = -(r2 + u2) * _SCALE_TICKS >= _MAX_DAILY_DRAWDOWN_BPS * start_equity_cents
    if allow_1 != (not breach_1):
        return False
    if (not allow_1) and allow_2:
        return False
    return allow_2 == (allow_1 and not breach_2)


def _reserve_invariants(result: tuple[bool, bool, int], max_rpm: int, used_slots: int) -> bool:
    entry_allowed, exit_allowed, reserve_rpm = result
    if reserve_rpm < 1 or reserve_rpm * 10 < max_rpm:
        return False
    entry_limit = max_rpm - reserve_rpm
    if entry_allowed != (used_slots < entry_limit):
        return False
    if exit_allowed != (used_slots < max_rpm):
        return False
    return not (entry_limit <= used_slots < max_rpm and not exit_allowed)


def _trail_invariants(
    result: tuple[int, int, int],
    entry_ticks: int,
    is_long: bool,
    spread_bps: int,
    session_code: int,
) -> bool:
    stop_ticks, cap_ppm, trail_ppm = result
    if not (10_000 <= cap_ppm <= 20_000) or cap_ppm % 100 != 0:
        return False
    if not _stop_invariants(stop_ticks, entry_ticks, is_long, cap_ppm // 100):
        return False
    if not (0 < trail_ppm <= cap_ppm <= 20_000):
        return False
    noise_floor = 1_000 + spread_bps * 150 + _SESSION_NOISE_BPS_BY_CODE[session_code] * 100
    return trail_ppm >= min(cap_ppm, noise_floor)


def quantize_rule_612_stop(
    entry_ticks: int,
    is_long: bool,
    desired_ticks: int | None = None,
) -> int:
    """Symbolic contract wrapping immutable `risk._compute_capped_stop_ticks` (2.00% hard cap).

    pre: entry_ticks >= 50
    pre: _valid_desired_stop(entry_ticks, is_long, desired_ticks)
    post: _stop_invariants(__return__, entry_ticks, is_long, 200)
    """
    return int(
        _RISK._compute_capped_stop_ticks(entry_ticks, is_long, _MAX_STOP_LOSS_BPS, desired_ticks)
    )


def size_position_by_risk(
    equity_cents: int,
    entry_ticks: int,
    stop_ticks: int,
) -> int:
    """Boundary-value contract on `risk.size_position_by_risk` (ROUND_FLOOR bounds).

    CrossHair cannot search wide symbolic Decimal division, so `pre:` is a finite boundary set;
    `evals/formal_risk_z3.py` binds this function's AST digest and checks concrete boundary calls,
    not an unbounded Z3 proof of the Python body. Exact arithmetic does not cover finite-precision
    28-digit `Decimal` context rounding (tested in `tests/test_w12_real_risk_proofs.py`).

    pre: equity_cents in (100_000, 100_700, 10_000_000)
    pre: entry_ticks in (8_500, 120_000, 1_000_000)
    pre: stop_ticks in (8_330, 100_000, 980_000, 1_000_000)
    post: _size_invariants(__return__, equity_cents, entry_ticks, stop_ticks)
    """
    return _RISK.size_position_by_risk(
        equity=Decimal(equity_cents) / Decimal(100),
        entry_price=Decimal(entry_ticks) / Decimal(10_000),
        stop_price=Decimal(stop_ticks) / Decimal(10_000),
    )


def evaluate_daily_drawdown_fuse(
    start_equity_cents: int,
    r1: int,
    u1: int,
    r2: int,
    u2: int,
) -> tuple[bool, bool]:
    """Boundary-value contract on `risk.DailyDrawdownBreaker` (-1.50% session latch).

    Finite `pre:` sets for the same reason as `size_position_by_risk`; `evals/formal_risk_z3.py`
    binds this class's AST digest, checks concrete latch cases, and proves the latch arithmetic.

    pre: start_equity_cents in (100_000, 10_000_000)
    pre: r1 in (-150_000, -1_500, -1_499, 0)
    pre: u1 in (-50_000, 0)
    pre: r2 in (-1_500, 500_000)
    pre: u2 == 0
    post: _fuse_invariants(__return__, start_equity_cents, r1, u1, r2, u2)
    """
    brk = _RISK.DailyDrawdownBreaker(
        start_equity=Decimal(start_equity_cents) / Decimal(100),
        max_drawdown_pct=_RISK.DAILY_DRAWDOWN_BREAKER_PCT,
    )
    return (
        brk.update(
            realized_pnl=Decimal(r1) / Decimal(100), unrealized_pnl=Decimal(u1) / Decimal(100)
        ),
        brk.update(
            realized_pnl=Decimal(r2) / Decimal(100), unrealized_pnl=Decimal(u2) / Decimal(100)
        ),
    )


def enforce_exit_rate_reserve(
    max_rpm: int,
    used_slots: int,
) -> tuple[bool, bool, int]:
    """Bounded contract on `risk.ProtectiveExitRateBudget` (>= 10% exit reserve).

    pre: 1 <= max_rpm <= 15
    pre: 0 <= used_slots <= max_rpm + 1
    post: _reserve_invariants(__return__, max_rpm, used_slots)
    """
    b_ent = _RISK.ProtectiveExitRateBudget(max_rpm=max_rpm)
    b_exit = _RISK.ProtectiveExitRateBudget(max_rpm=max_rpm)
    for _ in range(used_slots):
        b_ent.try_consume(0.0, is_exit=True)
        b_exit.try_consume(0.0, is_exit=True)
    return (
        b_ent.try_consume(0.0, is_exit=False),
        b_exit.try_consume(0.0, is_exit=True),
        b_exit.exit_reserve_rpm,
    )


def compute_non_noise_min_trail_contract(
    entry_ticks: int,
    is_long: bool,
    natr_bps: int,
    spread_bps: int = 5,
    session_code: int = 0,
    archetype_code: int = 4,
) -> tuple[int, int, int]:
    """Exact integer contract matching `engine.compute_non_noise_min_trail_spec`.

    Returns `(initial_stop_ticks, cap_ppm, non_noise_min_trail_ppm)` where `ppm = 10^-6`.

    pre: 10_000 <= entry_ticks <= 100_000_000
    pre: 0 <= natr_bps <= 5_000
    pre: 0 <= spread_bps <= 500
    pre: 0 <= session_code <= 4
    pre: 0 <= archetype_code <= 6
    post: _trail_invariants(__return__, entry_ticks, is_long, spread_bps, session_code)
    """
    if session_code == 0:
        cap_bps = 150 if natr_bps <= 150 else 200
    elif session_code in (1, 2):
        cap_bps = 125 if natr_bps <= 150 else 150
    else:
        cap_bps = 100

    initial_stop_ticks = int(_RISK._compute_capped_stop_ticks(entry_ticks, is_long, cap_bps, None))
    cap_ppm = cap_bps * 100
    rule612_tick = 100 if entry_ticks >= _SCALE_TICKS else 1
    two_tick_ppm = -(-(2 * rule612_tick * 1_000_000) // entry_ticks)
    session_noise_bps = _SESSION_NOISE_BPS_BY_CODE[session_code]
    fee_and_spread_noise_floor_ppm = (
        _DEFAULT_COST_BPS_X10 * 20 + 200 + spread_bps * 150 + session_noise_bps * 100
    )
    situation_mult_pct = _ARCHETYPE_MULTS_BY_CODE[archetype_code]
    situation_ppm = situation_mult_pct * natr_bps
    raw_trail_ppm = max(fee_and_spread_noise_floor_ppm, situation_ppm, two_tick_ppm)
    non_noise_min_trail_ppm = min(cap_ppm, raw_trail_ppm)
    return (initial_stop_ticks, cap_ppm, non_noise_min_trail_ppm)


def _require_engine_exit_reserve(eng: Any) -> None:
    """Reject venue profiles that copied a drifted reserve fraction when `engine.py` was imported.

    This is the only `risk.py` value `engine.py` reads at import; rebinding `_rk` cannot repair it.
    """
    want = _RISK.MIN_EXIT_RATE_RESERVE_FRACTION
    profile_cls = eng.ExecutionVenueProfile
    held = [("ExecutionVenueProfile", profile_cls)]
    for name, val in list(vars(eng).items()):
        items = val.values() if isinstance(val, Mapping) else val
        group = items if isinstance(val, (Mapping, list, tuple, set, frozenset)) else (val,)
        held += [(name, item) for item in group if isinstance(item, profile_cls)]
    for name, profile in held:
        got = profile.min_exit_reserve_fraction
        _require(got == want, f"engine.py {name} exit reserve: {got}, want {want}")


def verify_runtime_parity_with_risk_and_engine() -> dict[str, Any]:
    """Check invariants and golden outputs of the live `risk.py` kernel, plus `engine.py` parity."""
    digest = hashlib.sha256(RISK_PATH.read_bytes()).hexdigest()
    _require(
        digest == EXPECTED_RISK_SHA256 == _RISK_SHA256,
        f"risk.py SHA-256 mismatch: {digest} on disk, {_RISK_SHA256} loaded",
    )

    checked_cases = 0

    # 1. Rule-612 stops across sub-dollar, $1.00 boundary, and rounding cases
    for entry_ticks, is_long, desired_ticks, stop_golden in (
        (50, True, None, 49),
        (50, False, None, 51),
        (5_000, True, None, 4_900),
        (5_000, False, None, 5_100),
        (10_000, True, None, 9_800),
        (10_000, False, None, 10_200),
        (10_001, True, None, 9_801),
        (1_356_500, True, 1_345_050, 1_345_100),
        (1_356_500, False, 1_365_000, 1_365_000),
    ):
        stop_ticks = quantize_rule_612_stop(entry_ticks, is_long, desired_ticks)
        case = f"stop {(entry_ticks, is_long, desired_ticks)}: {stop_ticks}, want {stop_golden}"
        _require(stop_ticks == stop_golden, case)
        _require(_stop_invariants(stop_ticks, entry_ticks, is_long, _MAX_STOP_LOSS_BPS), case)
        live_stop = _RISK.compute_capped_stop_price(
            Decimal(entry_ticks) / Decimal(_SCALE_TICKS),
            "LONG" if is_long else "SHORT",
            desired_stop=Decimal(desired_ticks) / Decimal(_SCALE_TICKS) if desired_ticks else None,
        )
        _require(live_stop == Decimal(stop_golden) / Decimal(_SCALE_TICKS), f"{case}: {live_stop}")
        checked_cases += 1

    # Kernel only: a desired stop that rounds up to entry steps one tick inward, never refuses.
    # (`compute_capped_stop_price` drops such a desired stop and returns the hard-cap stop.)
    try:
        inward_stop = quantize_rule_612_stop(1_356_500, True, 1_356_450)
    except ValueError as exc:
        raise AssertionError("Feasible LONG stop refused at entry_ticks=1_356_500") from exc
    _require(inward_stop == 1_356_400, f"LONG inward step: {inward_stop}, want 1_356_400")
    checked_cases += 1

    # 2. Position sizing: zero distance, sub-dollar, and fractional-share rounding
    for eq_cents, entry_t, stop_t, shares_golden in (
        (10_000_000, 1_000_000, 980_000, 200),
        (10_000_000, 1_000_000, 1_000_000, 0),
        (100_700, 120_000, 100_000, 2),
        (10_000_000, 1_356_500, 1_336_200, 147),
        (25_000_000, 420_000, 411_600, 1_190),
        (5_000_000, 8_500, 8_330, 11_764),
    ):
        shares = size_position_by_risk(eq_cents, entry_t, stop_t)
        case = f"size {(eq_cents, entry_t, stop_t)}: {shares}, want {shares_golden}"
        _require(shares == shares_golden, case)
        _require(_size_invariants(shares, eq_cents, entry_t, stop_t), case)
        checked_cases += 1

    # 3. Daily drawdown fuse: exact -1.50% breach, one cent inside, combined PnL, recovery latch
    for start_c, r1, u1, r2, u2, fuse_golden in (
        (10_000_000, -150_000, 0, 500_000, 0, (False, False)),
        (10_000_000, -149_999, 0, 100_000, 0, (True, True)),
        (10_000_000, -100_000, -50_000, 200_000, 0, (False, False)),
        (10_000_000, 50_000, 0, -160_000, 0, (True, False)),
    ):
        fuse = evaluate_daily_drawdown_fuse(start_c, r1, u1, r2, u2)
        case = f"fuse {(start_c, r1, u1, r2, u2)}: {fuse}, want {fuse_golden}"
        _require(fuse == fuse_golden, case)
        _require(_fuse_invariants(fuse, start_c, r1, u1, r2, u2), case)
        brk = _RISK.DailyDrawdownBreaker(start_equity=Decimal(start_c) / Decimal(100))
        for real, unreal in ((r1, u1), (r2, u2)):
            brk.update(
                realized_pnl=Decimal(real) / Decimal(100),
                unrealized_pnl=Decimal(unreal) / Decimal(100),
            )
        _require(brk.allow_entry() == fuse_golden[1], f"{case}: allow_entry disagrees")
        checked_cases += 1

    # 4. Exit rate reserve: 15 RPM is the case where ROUND_FLOOR would shrink the reserve
    for max_rpm, used, reserve_golden in (
        (200, 179, (True, True, 20)),
        (200, 180, (False, True, 20)),
        (200, 199, (False, True, 20)),
        (200, 200, (False, False, 20)),
        (1000, 899, (True, True, 100)),
        (1000, 900, (False, True, 100)),
        (3000, 2700, (False, True, 300)),
        (15, 13, (False, True, 2)),
        (7, 5, (True, True, 1)),
        (7, 6, (False, True, 1)),
    ):
        slots = enforce_exit_rate_reserve(max_rpm, used)
        case = f"reserve {(max_rpm, used)}: {slots}, want {reserve_golden}"
        _require(slots == reserve_golden, case)
        _require(_reserve_invariants(slots, max_rpm, used), case)
        checked_cases += 1

    # 5. Non-noise min-trail parity with tier0_sota.engine when importable
    try:
        # `from tier0_sota import engine` would raise a plain `ImportError` without `engine.py`.
        import tier0_sota.engine as _eng
    except ModuleNotFoundError as exc:
        if exc.name not in {"tier0_sota", "tier0_sota.engine"}:
            raise  # `engine.py` exists, but one of its own imports is missing or poisoned
        engine_parity_checked = False
    else:
        arch_names = (
            "PARABOLIC_PEAK_REVERSAL",
            "CRASH_ALIGNMENT",
            "VCP_COIL",
            "PREMARKET_EARLY_IGNITION",
            "EARLY_EP_MOMENTUM_BURST",
            "DARKPOOL_ACCUMULATION",
            "PEAD_DRIFT",
        )
        # `engine.py` reaches `risk.py` only through `_rk`; run it on the verified kernel.
        with _ENGINE_RK_LOCK:
            prev_rk = _eng._rk
            _eng._rk = _RISK  # ty: ignore[invalid-assignment]
            try:
                _require_engine_exit_reserve(_eng)
                for entry_t, is_long, natr_bps, spread_bps, sess_code, arch_code in (
                    (1_356_500, True, 120, 5, 0, 4),
                    (1_356_500, True, 250, 8, 1, 3),
                    (420_000, False, 400, 12, 2, 0),
                    (100_000, True, 180, 10, 3, 1),
                    (10_000, True, 150, 5, 4, 6),
                ):
                    c_stop, c_cap_ppm, c_trail_ppm = compute_non_noise_min_trail_contract(
                        entry_t, is_long, natr_bps, spread_bps, sess_code, arch_code
                    )
                    spec = _eng.compute_non_noise_min_trail_spec(
                        symbol="NVDA",
                        entry_price=Decimal(entry_t) / Decimal(_SCALE_TICKS),
                        side="LONG" if is_long else "SHORT",
                        session=_SESSION_CODES[sess_code],
                        natr_pct=Decimal(natr_bps) / Decimal(_SCALE_TICKS),
                        spread_bps=Decimal(spread_bps),
                        archetype=arch_names[arch_code],
                        cost_bps_per_side=Decimal("4.0"),
                    )
                    stop_price = Decimal(c_stop) / Decimal(_SCALE_TICKS)
                    cap_pct = Decimal(c_cap_ppm) / Decimal(1_000_000)
                    trail_pct = Decimal(c_trail_ppm) / Decimal(1_000_000)
                    _require(
                        stop_price == spec["initial_stop_price"], f"engine.py stop: {stop_price}"
                    )
                    _require(cap_pct == spec["initial_max_loss_pct"], f"engine.py cap: {cap_pct}")
                    _require(
                        trail_pct == spec["non_noise_min_trail_pct"],
                        f"engine.py trail: {trail_pct}",
                    )
                    checked_cases += 1
            finally:
                _eng._rk = prev_rk
        engine_parity_checked = True

    return {
        "ok": True,
        "risk_sha256": digest,
        "risk_sha256_match": digest == EXPECTED_RISK_SHA256,
        "contracts_count": 5,
        "contracts": [
            "quantize_rule_612_stop",
            "size_position_by_risk",
            "evaluate_daily_drawdown_fuse",
            "enforce_exit_rate_reserve",
            "compute_non_noise_min_trail_contract",
        ],
        "runtime_parity_cases_checked": checked_cases,
        "engine_parity_checked": engine_parity_checked,
    }


def main() -> int:
    """CLI entrypoint printing CROSSHAIR_CONTRACT_PARITY_OK=1 on full parity verification."""
    rep = verify_runtime_parity_with_risk_and_engine()
    if not rep["ok"]:
        return 1
    print("CROSSHAIR_CONTRACT_PARITY_OK=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
