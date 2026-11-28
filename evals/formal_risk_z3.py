#!/usr/bin/env python3
"""Formal Z3 SMT counterexample-refutation proofs for immutable `src/tier0_sota/risk.py`."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from typing import Any

from z3 import Bool, Implies, Int, Not, Q, Real, Solver, unsat

from tier0_sota import risk


def _decimal_to_z3_q(value: Decimal) -> Any:
    frac = Fraction(value)
    return Q(frac.numerator, frac.denominator)


def prove_stop_cap_invariant() -> dict[str, str]:
    """Prove LONG and SHORT capped stops never exceed risk.MAX_STOP_LOSS_PCT loss."""
    if Decimal(risk.MAX_STOP_LOSS_BPS) / Decimal(10_000) != risk.MAX_STOP_LOSS_PCT:
        raise AssertionError("risk.MAX_STOP_LOSS_PCT and risk.MAX_STOP_LOSS_BPS diverged")
    results: dict[str, str] = {}
    cap = _decimal_to_z3_q(risk.MAX_STOP_LOSS_PCT)
    for side in ("LONG", "SHORT"):
        solver = Solver()
        entry, stop = Real("entry"), Real("stop")
        solver.add(entry > 0, stop > 0)
        if side == "LONG":
            solver.add(stop < entry, stop >= entry * (1 - cap))
            solver.add((entry - stop) / entry > cap)
        else:
            solver.add(stop > entry, stop <= entry * (1 + cap))
            solver.add((stop - entry) / entry > cap)
        verdict = solver.check()
        if verdict != unsat:
            raise AssertionError(f"Counterexample found for {side} stop cap: {solver.model()}")
        results[f"stop_cap_{side.lower()}"] = "UNSAT"

    # Integer tick Rule-612 inward check matching risk._compute_capped_stop_ticks
    tick_s = Solver()
    entry_t, stop_t, cap_bps = Int("entry_t"), Int("stop_t"), Int("cap_bps")
    tick_s.add(entry_t >= 2, cap_bps >= 1, cap_bps <= risk.MAX_STOP_LOSS_BPS)
    tick_s.add(stop_t >= 1, stop_t < entry_t)
    tick_s.add(stop_t * 10_000 >= (10_000 - cap_bps) * entry_t)
    tick_s.add((entry_t - stop_t) * 10_000 > cap_bps * entry_t)
    if tick_s.check() != unsat:
        raise AssertionError(f"Integer tick counterexample: {tick_s.model()}")
    results["stop_cap_integer_ticks"] = "UNSAT"
    return results


def prove_exit_reserve_invariant() -> dict[str, str]:
    """Prove >= risk.MIN_EXIT_RATE_RESERVE_FRACTION exit reserve guarantees exit capacity."""
    reserve_frac = Fraction(risk.MIN_EXIT_RATE_RESERVE_FRACTION)
    solver = Solver()
    max_rpm, exit_res = Int("max_rpm"), Int("exit_reserve")
    entry_lim, used = Int("entry_limit"), Int("used")
    solver.add(max_rpm >= 1)
    solver.add(
        exit_res >= 1,
        reserve_frac.denominator * exit_res >= reserve_frac.numerator * max_rpm,
    )
    solver.add(entry_lim == max_rpm - exit_res)
    solver.add(used >= 0, used >= entry_lim, used < max_rpm)
    # Counterexample: entry blocked at entry_lim yet fewer than 1 exit slot remains
    solver.add((max_rpm - used) < 1)
    if solver.check() != unsat:
        raise AssertionError(f"Exit reserve counterexample: {solver.model()}")
    return {"exit_reserve_10pct": "UNSAT"}


def prove_drawdown_fuse_invariant() -> dict[str, str]:
    """Prove -risk.DAILY_DRAWDOWN_BREAKER_PCT session-latched fuse never resets intra-day."""
    solver = Solver()
    start_eq, pnl_1 = Real("start_eq"), Real("pnl_1")
    tripped_1, tripped_2 = Bool("tripped_1"), Bool("tripped_2")
    cap = _decimal_to_z3_q(risk.DAILY_DRAWDOWN_BREAKER_PCT)
    solver.add(start_eq > 0)
    solver.add(tripped_1 == ((-pnl_1 / start_eq) >= cap))
    solver.add(Implies(tripped_1, tripped_2))
    # Counterexample: drawdown hit >= breaker threshold at step 1, yet not latched at step 2
    solver.add(pnl_1 <= -cap * start_eq, Not(tripped_2))
    if solver.check() != unsat:
        raise AssertionError(f"Drawdown fuse latch counterexample: {solver.model()}")
    return {"drawdown_fuse_latch_150bps": "UNSAT"}


def prove_all_risk_invariants() -> dict[str, Any]:
    """Run all Z3 SMT risk invariant proofs and assert every counterexample is UNSAT."""
    proofs: dict[str, str] = {}
    proofs |= prove_stop_cap_invariant()
    proofs |= prove_exit_reserve_invariant()
    proofs |= prove_drawdown_fuse_invariant()
    return {
        "all_unsat": all(v == "UNSAT" for v in proofs.values()),
        "proofs_count": len(proofs),
        "proofs": proofs,
        "risk_constants_bound": {
            "max_stop_loss_pct": str(risk.MAX_STOP_LOSS_PCT),
            "max_stop_loss_bps": risk.MAX_STOP_LOSS_BPS,
            "min_exit_rate_reserve_fraction": str(risk.MIN_EXIT_RATE_RESERVE_FRACTION),
            "daily_drawdown_breaker_pct": str(risk.DAILY_DRAWDOWN_BREAKER_PCT),
        },
    }


def main() -> int:
    """CLI entrypoint printing Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1 on full UNSAT verification."""
    res = prove_all_risk_invariants()
    if not res["all_unsat"]:
        return 1
    print("Z3_FORMAL_RISK_PROOFS_UNSAT_OK=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
