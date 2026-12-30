"""Mutation tests proving the Z3 and CrossHair harnesses bind the real `risk.py` source.

Every mutant is an in-memory module copy; `src/tier0_sota/risk.py` is never written.
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from types import ModuleType
from typing import Any

import pytest
from evals import formal_risk_z3 as fz
from evals import symbolic_risk_crosshair as ch

STOP, SIZE = fz.prove_stop_cap_invariant, fz.prove_position_size_invariant
FUSE, RESERVE = fz.prove_drawdown_fuse_invariant, fz.prove_exit_reserve_invariant
FUSE_TRIP = """        if self.drawdown_pct >= self.max_drawdown_pct:
            self.tripped = True
"""
FUSE_LATCH = FUSE_TRIP + "        return not self.tripped\n"
STOP_BODY = "    if is_long:\n        if entry_ticks <= 1:\n"
# name -> (proof, old source, new source[, replacement count])
MUTANTS: dict[str, tuple[Any, ...]] = {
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
    "stop_try_except_hides_invalid": (
        STOP,
        STOP_BODY,
        """    try:
        if cap_bps < 200:
            raise ValueError("hidden")
    except ValueError:
        return entry_ticks
"""
        + STOP_BODY,
    ),
    "fuse_constructor_unlatches": (
        FUSE,
        FUSE_TRIP,
        "        self.tripped = self.drawdown_pct >= self.max_drawdown_pct\n",
        1,  # only `__post_init__`; the second occurrence is in `update`
    ),
    "exit_denied_below_entry_limit": (
        RESERVE,
        "if used >= limit:",
        'if used >= limit or (is_exit and self.exit_reserve_fraction > Decimal("0.10")):',
    ),
    "reserve_truncates_timestamp": (
        RESERVE,
        "self._timestamps.append(now_num)",
        "self._timestamps.append(int(now_num))",
    ),
}
SAT = r": sat \(want unsat\)"
# Outside CrossHair's finite boundary sets, so only the Z3 harness has to refute these.
Z3_ONLY = {
    "fuse_constructor_unlatches": SAT,
    "exit_denied_below_entry_limit": SAT,
    "reserve_truncates_timestamp": r"Unsupported risk\.py statement: self\._timestamps\.append",
}


def _run(*cmd: str) -> subprocess.CompletedProcess[str]:
    root = fz.RISK_PATH.parents[2]
    env = os.environ | {"PYTHONPATH": str(root / "src")}
    return subprocess.run(cmd, capture_output=True, text=True, cwd=root, env=env, check=False)


def _mutate(
    monkeypatch: pytest.MonkeyPatch, old: str, new: str, count: int = -1
) -> tuple[ModuleType, str]:
    source = fz.RISK_PATH.read_text(encoding="utf-8")
    mutated = source.replace(old, new, count)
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
    assert report["mode"] == "verified"
    assert report["all_unsat"] is True
    assert report["risk_sha256"] == fz.EXPECTED_RISK_SHA256
    domains = "stop_kernel size_position_by_risk daily_drawdown_breaker protective_exit_rate_budget"
    assert report["ast_bound_proofs"] == dict.fromkeys(domains.split(), "UNSAT")


@pytest.mark.parametrize("name", MUTANTS)
def test_mutant_is_refuted_by_every_harness(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    prove, *edit = MUTANTS[name]
    module, source = _mutate(monkeypatch, *edit)
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        fz.prove_all_risk_invariants(risk_source=source)
    for proof in (prove, fz.prove_all_risk_invariants):
        with pytest.raises(AssertionError):
            proof(risk_module=module, risk_source=source, verify_sha256=False)
        # The pristine module passes every live check, so only the solver can refute the source.
        with pytest.raises(AssertionError, match=Z3_ONLY.get(name, SAT)):
            proof(risk_source=source, verify_sha256=False)
    if name not in Z3_ONLY:
        monkeypatch.setattr(ch, "_RISK", module)
        with pytest.raises(AssertionError):
            ch.verify_runtime_parity_with_risk_and_engine()


def test_verified_mode_binds_source_and_runtime_module(monkeypatch: pytest.MonkeyPatch) -> None:
    pristine = fz.RISK_PATH.read_text(encoding="utf-8")
    module, _ = _mutate(monkeypatch, *MUTANTS["size_rounds_up"][1:])
    for source in (None, pristine):
        with pytest.raises(AssertionError, match="mutated_risk is not the verified risk.py"):
            fz.prove_all_risk_invariants(risk_module=module, risk_source=source)
    probe = fz.prove_all_risk_invariants(risk_source=pristine, verify_sha256=False)
    assert probe["mode"] == "unverified_solver_probe"


def test_proofs_are_enforced_under_python_optimize() -> None:
    code = """
import sys
from evals import formal_risk_z3 as fz
fz.prove_stop_cap_invariant()
try:
    fz._refute("probe", [], True)
except AssertionError as exc:
    sys.exit(f"optimize={sys.flags.optimize} {exc}")
"""
    run = _run(sys.executable, "-O", "-c", code)
    assert run.returncode == 1, run.stderr
    assert "optimize=1 probe: sat (want unsat)" in run.stderr


def test_size_kernel_rounds_at_decimal_context_precision() -> None:
    """Known caveat of the exact-Real size proof: 28-digit division can round up one share."""
    stop = Decimal("0." + "72" * 14)
    prices = {"entry_price": Decimal(1), "stop_price": stop}
    assert Fraction(3) // (1 - Fraction(stop)) == 10  # exact floor of 600 * 0.0050 / distance
    assert fz.risk.size_position_by_risk(equity=Decimal(600), **prices) == 11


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
    uvx = shutil.which("uvx")
    if uvx and os.environ.get("TIER0_SKIP_UVX_CROSSHAIR", "0") != "1":
        check = ("crosshair", "check", "--per_condition_timeout=10", "--report_all")
        target = "evals/symbolic_risk_crosshair.py"
        run = _run(uvx, "--from", "crosshair-tool==0.0.114", *check, target)
        report = run.stdout + run.stderr
        assert run.returncode == 0, report
        assert "Unable to meet precondition" not in report, report
        assert "error:" not in report, report
