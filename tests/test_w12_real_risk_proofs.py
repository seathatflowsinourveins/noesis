"""Mutation tests proving the Z3 and CrossHair harnesses bind the real `risk.py` source.

Every mutant is an in-memory module copy; `src/tier0_sota/risk.py` is never written.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Callable
from hashlib import sha256
from types import ModuleType
from typing import Any

import pytest
from evals import formal_risk_z3 as fz
from evals import symbolic_risk_crosshair as ch

STOP, SIZE = fz.prove_stop_cap_invariant, fz.prove_position_size_invariant
FUSE, RESERVE = fz.prove_drawdown_fuse_invariant, fz.prove_exit_reserve_invariant
FUSE_LATCH = """        if self.drawdown_pct >= self.max_drawdown_pct:
            self.tripped = True
        return not self.tripped
"""
MUTANTS: dict[str, tuple[Callable[..., Any], str, str]] = {
    "stop_rounds_outward": (
        STOP,
        "(is_long and is_stop) or (not is_long and not is_stop)",
        "False",
    ),
    "stop_inward_fallback_deleted": (
        STOP,
        """        if stop >= entry_ticks:
            step = 100 if entry_ticks > _SCALE_TICKS else 1
            stop = _quantize_rule_612_ticks(max(1, entry_ticks - step), is_long=True, is_stop=True)
""",
        "",
    ),
    "size_rounds_up": (SIZE, "rounding=ROUND_FLOOR))\n", "rounding=ROUND_CEILING))\n"),
    "size_takes_looser_cap": (SIZE, "min(shares_by_risk", "max(shares_by_risk"),
    "fuse_unlatches": (
        FUSE,
        FUSE_LATCH,
        "        self.tripped = self.drawdown_pct >= self.max_drawdown_pct\n"
        "        return not self.tripped\n",
    ),
    "fuse_ignores_unrealized": (
        FUSE,
        "self.realized_pnl + self.unrealized_pnl",
        "self.realized_pnl",
    ),
    "reserve_rounds_down": (RESERVE, "rounding=ROUND_CEILING\n", "rounding=ROUND_FLOOR\n"),
    "entries_use_exit_reserve": (
        RESERVE,
        "limit = self.max_rpm if is_exit else (self.max_rpm - self.exit_reserve_rpm)",
        "limit = self.max_rpm",
    ),
}


def _mutate(monkeypatch: pytest.MonkeyPatch, old: str, new: str) -> tuple[ModuleType, str]:
    source = fz.RISK_PATH.read_text(encoding="utf-8")
    mutated = source.replace(old, new)
    assert mutated != source, f"Mutation target not found: {old!r}"
    module = ModuleType("mutated_risk")
    monkeypatch.setitem(
        sys.modules, module.__name__, module
    )  # dataclasses resolve annotations here
    exec(compile(mutated, module.__name__, "exec"), module.__dict__)  # noqa: S102
    return module, mutated


def test_pristine_risk_kernel_is_proved() -> None:
    assert sha256(fz.RISK_PATH.read_bytes()).hexdigest() == fz.EXPECTED_RISK_SHA256
    assert fz.EXPECTED_RISK_SHA256 == ch.EXPECTED_RISK_SHA256
    report = fz.prove_all_risk_invariants()
    assert report["all_unsat"] is True
    assert report["risk_sha256"] == fz.EXPECTED_RISK_SHA256
    domains = "stop_kernel size_position_by_risk daily_drawdown_breaker protective_exit_rate_budget"
    assert report["ast_bound_proofs"] == dict.fromkeys(domains.split(), "UNSAT")


@pytest.mark.parametrize("name", MUTANTS)
def test_mutant_is_refuted_by_every_harness(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    prove, old, new = MUTANTS[name]
    module, source = _mutate(monkeypatch, old, new)
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        fz.prove_all_risk_invariants(risk_source=source)
    for proof in (prove, fz.prove_all_risk_invariants):
        with pytest.raises(AssertionError):
            proof(risk_module=module, risk_source=source, verify_sha256=False)
        # The pristine module passes every live check, so only the solver can refute the source.
        with pytest.raises(AssertionError, match=r": sat \(want unsat\)"):
            proof(risk_source=source, verify_sha256=False)
    monkeypatch.setattr(ch, "_RISK", module)
    with pytest.raises(AssertionError):
        ch.verify_runtime_parity_with_risk_and_engine()


def test_unmodelled_source_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    for old, new in (
        ("ROUND_FLOOR))\n", "ROUND_HALF_UP))\n"),
        ("return max(0, min(", "return sum(("),
    ):
        source = fz.RISK_PATH.read_text(encoding="utf-8").replace(old, new)
        with pytest.raises(AssertionError, match="Unsupported"):
            SIZE(risk_source=source, verify_sha256=False)


def test_crosshair_contracts_call_the_live_kernel() -> None:
    tree = ast.parse(fz.Path(ch.__file__).read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name, target in (
        ("size_position_by_risk", "_RISK.size_position_by_risk"),
        ("evaluate_daily_drawdown_fuse", "_RISK.DailyDrawdownBreaker"),
        ("enforce_exit_rate_reserve", "_RISK.ProtectiveExitRateBudget"),
    ):
        calls = {ast.unparse(n.func) for n in ast.walk(functions[name]) if isinstance(n, ast.Call)}
        assert target in calls, f"{name} does not call {target}"
