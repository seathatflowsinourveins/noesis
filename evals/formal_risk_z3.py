"""Z3 counterexample-refutation proofs bound to the immutable `src/tier0_sota/risk.py`.

Exact `Real`/`Int` SMT proofs verify `risk.py` constants bound by SHA-256 and canonical AST digests,
with no custom interpreter of Python semantics; concrete calls check the live kernel. Exact `Real`
arithmetic does not cover finite-precision 28-digit `Decimal` context rounding. Symbolic execution
of the Python code and its mutants belongs to upstream `pschanely/CrossHair`
(`crosshair-tool==0.0.114`) in `evals/symbolic_risk_crosshair.py`.
"""

from __future__ import annotations

import ast
import hashlib
from contextlib import suppress
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

from z3 import And, Bool, If, Int, Not, Or, Q, Real, Solver, sat, unsat

RISK_PATH = Path(__file__).resolve().parents[1] / "src" / "tier0_sota" / "risk.py"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
EXPECTED_AST_DIGESTS = dict(
    _compute_capped_stop_ticks="dd62ba81fbe286bbe088a128f0ab7ab2fa3ec9cd34d2c6fcc7ffbbfd55c411db",
    size_position_by_risk="429f781e5743781a3138dd262db9ad95672bb4ed35b8d141cde03dca33f001db",
    DailyDrawdownBreaker="57ee1e8d3e58166006d85ed7e18a77d74f72cf29c65bcfadc7dc09d29d41248d",
    ProtectiveExitRateBudget="cc6dcc9e4c272af2be41868e3002dacd1d6a5083c25820f62eed94a52c01972e",
)


def _require(cond: bool, msg: str) -> None:
    if not cond:  # an explicit raise: `python -O` strips bare assertion statements
        raise AssertionError(msg)


def _refute(name: str, constraints: list[Any], negation: Any) -> str:
    """Return "UNSAT" once `negation` has no model under satisfiable `constraints`."""
    solver = Solver()
    solver.add(*constraints)
    _require(solver.check() == sat, f"{name}: constraints are not satisfiable (vacuous proof)")
    solver.add(negation)
    _require((verdict := solver.check()) == unsat, f"{name}: {verdict} (want unsat)")
    return "UNSAT"


def verify_risk_ast_digests(source: str) -> dict[str, str]:
    """Return `{name: digest}` after matching each pinned definition once (3.13 `ast.dump`)."""
    digests: dict[str, str] = {}
    kinds = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
    for node in ast.parse(source).body:
        if isinstance(node, kinds) and node.name in EXPECTED_AST_DIGESTS:
            _require(node.name not in digests, f"Duplicate risk.py definition: {node.name}")
            dump = ast.dump(node, include_attributes=False).encode("utf-8")
            digests[node.name] = hashlib.sha256(dump).hexdigest()
    bad = [name for name, want in EXPECTED_AST_DIGESTS.items() if digests.get(name) != want]
    _require(not bad, f"Missing or drifted risk.py definitions: {bad}")
    return digests


def _load_verified_risk_module() -> tuple[ModuleType, str, dict[str, str]]:
    """Execute the SHA-256- and AST-verified bytes of `risk.py` in a fresh, unregistered module."""
    raw = RISK_PATH.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _require(digest == EXPECTED_RISK_SHA256, f"risk.py SHA-256 mismatch: {digest}")
    digests = verify_risk_ast_digests(raw.decode("utf-8"))
    mod = ModuleType("_tier0_verified_risk_kernel")
    mod.__name__ = __name__  # `@dataclass` resolves annotations via a registered module name
    exec(compile(raw, str(RISK_PATH), "exec"), mod.__dict__)  # noqa: S102
    return mod, digest, digests


def _prove_stop_cap(mod: ModuleType) -> dict[str, str]:
    pct, bps, scale = mod.MAX_STOP_LOSS_PCT, mod.MAX_STOP_LOSS_BPS, 10_000
    _require(pct > 0 and bps >= 1 and Decimal(bps) / scale == pct, f"Bad stop caps: {pct}, {bps}")
    cap, entry, stop = Q(*Fraction(pct).as_integer_ratio()), Real("entry"), Real("stop")
    long = [entry > 0, stop > 0, stop < entry, stop >= entry * (1 - cap)]
    short = [entry > 0, stop > entry, stop <= entry * (1 + cap)]
    entry_t, stop_t, cap_bps = Int("entry_t"), Int("stop_t"), Int("cap_bps")
    long_t = And(stop_t >= 1, stop_t < entry_t, stop_t * scale >= (scale - cap_bps) * entry_t)
    short_t = And(stop_t > entry_t, stop_t * scale <= (scale + cap_bps) * entry_t)
    ticks = [entry_t >= 2, cap_bps >= 1, cap_bps <= bps, Or(long_t, short_t)]
    over_t = If(stop_t < entry_t, entry_t - stop_t, stop_t - entry_t) * scale > cap_bps * entry_t
    return {
        "stop_cap_long": _refute("stop_cap_long", long, (entry - stop) / entry > cap),
        "stop_cap_short": _refute("stop_cap_short", short, (stop - entry) / entry > cap),
        "stop_cap_integer_ticks": _refute("stop_cap_integer_ticks", ticks, over_t),
    }


def _prove_exit_reserve(mod: ModuleType) -> dict[str, str]:
    num, den = Fraction(mod.MIN_EXIT_RATE_RESERVE_FRACTION).as_integer_ratio()
    _require(0 < num <= den, f"Exit reserve fraction outside (0, 1]: {num}/{den}")
    rpm, reserve, used = Int("rpm"), Int("reserve"), Int("used")
    pre = [rpm >= 1, reserve >= 1, den * reserve >= num * rpm, used >= 0, used < rpm - reserve]
    eroded = Or(rpm - used < 2, den * (rpm - used - 1) < num * rpm)  # after one more entry
    return {"exit_reserve_10pct": _refute("exit_reserve_10pct", pre, eroded)}


def _prove_drawdown_fuse(mod: ModuleType) -> dict[str, str]:
    pct = mod.DAILY_DRAWDOWN_BREAKER_PCT
    _require(0 < pct < 1, f"Drawdown breaker outside (0, 1): {pct}")
    cap, start = Q(*Fraction(pct).as_integer_ratio()), Real("start")
    pnl_1, pnl_2, trip_0 = Real("pnl_1"), Real("pnl_2"), Bool("trip_0")
    trip_1 = Or(trip_0, -pnl_1 / start >= cap)
    trip_2 = Or(trip_1, -pnl_2 / start >= cap)  # `pnl_2` is free, so it may fully recover
    reset = And(pnl_1 <= -cap * start, Not(trip_2))
    return {"drawdown_fuse_latch_150bps": _refute("drawdown_fuse_latch_150bps", [start > 0], reset)}


def prove_stop_cap_invariant() -> dict[str, str]:
    """Prove LONG and SHORT stops inside the cap never lose more than `MAX_STOP_LOSS_PCT`."""
    return _prove_stop_cap(_load_verified_risk_module()[0])


def prove_exit_reserve_invariant() -> dict[str, str]:
    """Prove an admitted entry never erodes the `MIN_EXIT_RATE_RESERVE_FRACTION` reserve."""
    return _prove_exit_reserve(_load_verified_risk_module()[0])


def prove_drawdown_fuse_invariant() -> dict[str, str]:
    """Prove a `DAILY_DRAWDOWN_BREAKER_PCT` breach stays latched through any later PnL."""
    return _prove_drawdown_fuse(_load_verified_risk_module()[0])


def _verify_live_runtime(mod: ModuleType) -> None:
    """Check boundary cases by calling the verified kernel directly."""
    kernel = mod._compute_capped_stop_ticks
    gold = {5_000: (4_900, 5_100), 10_000: (9_800, 10_200), 10_001: (9_801, 10_200)}
    for entry, want in (gold | {9_950: (9_751, 10_100), 1_356_500: (1_329_400, 1_383_600)}).items():
        got = kernel(entry, True, 200), kernel(entry, False, 200)
        _require(got == want, f"(long, short) stops at {entry}: {got}, want {want}")
    _require(kernel(1_356_500, True, 200, 1_356_450) == 1_356_400, "Desired stop not inward")
    with suppress(ValueError):
        _require(not kernel(10_000, True, 201), "cap_bps=201 was accepted")
    for *case, want in ((100_000, 100, 98, 200), (100_000, 100, 100, 0), (1_007, 12, 10, 2)):
        equity, entry, stop = map(Decimal, case)
        got = mod.size_position_by_risk(equity=equity, entry_price=entry, stop_price=stop)
        _require(got == want, f"size {case}: {got}, want {want}")
    start, fuse = Decimal(100_000), mod.DailyDrawdownBreaker
    _require(not fuse(start, realized_pnl=Decimal(-1_500)).allow_entry(), "Constructor unlatched")
    fuses = ((-1_500, 0, False), ("-1499.99", 0, True), (-1_000, -500, False), ("NaN", 0, False))
    for *case, want in fuses:
        breaker = fuse(start)
        for real, unreal in (case, (5_000, 0)):  # a later recovery must not clear the latch
            got = breaker.update(realized_pnl=Decimal(real), unrealized_pnl=Decimal(unreal))
            _require(got is want and breaker.allow_entry() is want, f"fuse {case}: {got} at {real}")
    budget = mod.ProtectiveExitRateBudget(max_rpm=15)
    _require(budget.exit_reserve_rpm == 2, f"reserve {budget.exit_reserve_rpm}, want ceiling 2")
    for used in range(16):  # entries fill 13 slots, then only exits may use the last 2
        entry_ok = budget.try_consume(0.0, is_exit=False)
        exit_ok = entry_ok or budget.try_consume(0.0, is_exit=True)
        _require((entry_ok, exit_ok) == (used < 13, used < 15), f"Slot {used}: {entry_ok, exit_ok}")


def prove_all_risk_invariants() -> dict[str, Any]:
    """Verify `risk.py`, check the live kernel, and require every counterexample to be UNSAT."""
    mod, digest, _ = _load_verified_risk_module()
    _verify_live_runtime(mod)
    proofs = _prove_stop_cap(mod) | _prove_exit_reserve(mod) | _prove_drawdown_fuse(mod)
    names = ("MAX_STOP_LOSS_PCT", "MIN_EXIT_RATE_RESERVE_FRACTION", "DAILY_DRAWDOWN_BREAKER_PCT")
    bound = {name.lower(): str(getattr(mod, name)) for name in names}
    passed = {"all_unsat": True, "ast_digests_verified": True, "runtime_checks_ok": True}
    return passed | {
        "proofs_count": len(proofs),
        "proofs": proofs,
        "risk_constants_bound": bound | {"max_stop_loss_bps": mod.MAX_STOP_LOSS_BPS},
        "risk_sha256": digest,
    }


def main() -> int:
    prove_all_risk_invariants()
    print("Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
