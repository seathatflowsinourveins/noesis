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
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from evals import formal_risk_z3 as fz
from evals import symbolic_risk_crosshair as ch

PRISTINE = fz.RISK_PATH.read_text(encoding="utf-8")


def _span(start: str, end: str) -> str:
    """Return the pristine text from `start` up to `end`, so one edit can change both ends."""
    return PRISTINE[PRISTINE.index(start) : PRISTINE.index(end)]


STOP, SIZE = fz.prove_stop_cap_invariant, fz.prove_position_size_invariant
FUSE, RESERVE = fz.prove_drawdown_fuse_invariant, fz.prove_exit_reserve_invariant
FUSE_TRIP = """        if self.drawdown_pct >= self.max_drawdown_pct:
            self.tripped = True
"""
FUSE_LATCH = FUSE_TRIP + "        return not self.tripped\n"
STOP_BODY = "    if is_long:\n        if entry_ticks <= 1:\n"
# From the constructor's breach check to the first statement of `update`.
FUSE_CTOR = _span(FUSE_TRIP, "        try:\n            real_dec")
FUSE_DEFER = """        if self.drawdown_pct >= self.max_drawdown_pct:
            self.tripped = True
        self.restore_pending = self.tripped
        self.tripped = False
"""
FUSE_RESTORE = "        self.tripped = self.tripped or self.restore_pending\n"
# From the class header to the end of the `try` in `update`.
FUSE_CLASS = _span("@dataclass\nclass DailyDrawdownBreaker", "        self.realized_pnl = real_")
FUSE_RESCUE = """        except ValueError:
            self.tripped = True
            return False
"""
FUSE_CLEAR = """def _clear(brk, eq):
    brk.tripped = False
    raise ValueError(f"cleared at {eq}")


"""
FUSE_CLEAR_CALL = """            result = _clear(self, self.start_equity)
        except ValueError:
            return not self.tripped
"""
ALLOW_DOC = '        """Fail closed once tripped; never auto-resets intra-day."""\n'
CONSUME_DOC = (
    '        """Consume 1 API slot; entries are refused once only the exit reserve remains."""\n'
)
APPEND = "        self._timestamps.append(now_num)\n"
IF_LARGE_RESERVE = '        if self.exit_reserve_fraction > Decimal("0.10"):\n'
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
    "stop_except_binding_hides_invalid": (
        STOP,
        STOP_BODY,
        """    try:
        if cap_bps < 200:
            raise ValueError("hidden")
    except ValueError as desired_ticks:
        cap_bps = 200
"""
        + STOP_BODY,
    ),
    "fuse_helper_in_try_clears_latch": (
        FUSE,
        FUSE_CLASS,
        FUSE_CLEAR + FUSE_CLASS.replace(FUSE_RESCUE, FUSE_CLEAR_CALL),
    ),
    "fuse_bool_is_true_bypass": (
        FUSE,
        ALLOW_DOC,
        ALLOW_DOC
        + "        if self.tripped is True and self.start_equity < Decimal(1000):\n"
        + "            return True\n",
    ),
    "fuse_constructor_defers_latch": (
        FUSE,
        FUSE_CTOR,
        FUSE_DEFER + FUSE_CTOR.removeprefix(FUSE_TRIP) + FUSE_RESTORE,
    ),
    "reserve_replaces_docstring_clears_queue": (
        RESERVE,
        CONSUME_DOC,
        IF_LARGE_RESERVE + "            self._timestamps.clear()\n",
    ),
    "reserve_bumps_max_rpm": (
        RESERVE,
        APPEND,
        APPEND + IF_LARGE_RESERVE + "            self.max_rpm = self.max_rpm + 1\n",
    ),
    "fuse_allow_entry_mutates_cap": (
        FUSE,
        ALLOW_DOC,
        ALLOW_DOC + '        self.max_drawdown_pct = Decimal("1")\n',
    ),
}
SAT = r": sat \(want unsat\)"
# Outside CrossHair's finite boundary sets, so only the Z3 harness has to refute these.
Z3_ONLY = {
    "fuse_constructor_unlatches": SAT,
    "exit_denied_below_entry_limit": SAT,
    "reserve_truncates_timestamp": r"Unsupported risk\.py statement: self\._timestamps\.append",
    "stop_except_binding_hides_invalid": r"Unsupported risk\.py statement: try:",
    "fuse_helper_in_try_clears_latch": r"Unsupported state change in try:",
    "fuse_bool_is_true_bypass": r"Unsupported identity comparison",
    "fuse_constructor_defers_latch": r"Unsupported assignment to self\.restore_pending",
    "reserve_replaces_docstring_clears_queue": r"Unmodelled clock handling: .*docstring",
    "reserve_bumps_max_rpm": SAT,
    "fuse_allow_entry_mutates_cap": SAT,
}


def _run(*cmd: str) -> subprocess.CompletedProcess[str]:
    root = fz.RISK_PATH.parents[2]
    env = os.environ | {"PYTHONPATH": str(root / "src")}
    return subprocess.run(cmd, capture_output=True, text=True, cwd=root, env=env, check=False)


def _mutate(
    monkeypatch: pytest.MonkeyPatch, old: str, new: str, count: int = -1
) -> tuple[ModuleType, str]:
    mutated = PRISTINE.replace(old, new, count)
    assert mutated != PRISTINE, f"Mutation target not found: {old!r}"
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
    kernel = fz.risk._compute_capped_stop_ticks
    assert kernel(10_001, True, 1) == 10_000
    assert kernel(10_001, True, 99) == 9_902
    assert kernel(10_001, False, 99) == 10_100
    # Immutable-kernel caveat: a desired stop that rounds past entry is refused when a full step
    # back exceeds the cap, although 10_000 would fit. The price API drops that desired stop.
    with pytest.raises(ValueError, match="No feasible LONG"):
        kernel(10_002, True, 2, 10_001)
    price = fz.risk.compute_capped_stop_price(
        Decimal("1.0002"), "LONG", desired_stop=Decimal("1.0001"), max_loss_pct=Decimal("0.0002")
    )
    assert price == Decimal("1.00")


@pytest.mark.parametrize("name", MUTANTS)
def test_mutant_is_refuted_by_every_harness(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    prove, *edit = MUTANTS[name]
    module, source = _mutate(monkeypatch, *edit)
    with pytest.raises(AssertionError, match=r"does not match verified risk\.py bytes"):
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


def test_verified_mode_binds_source_and_runtime_module(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module, mutated = _mutate(monkeypatch, *MUTANTS["size_rounds_up"][1:])
    monkeypatch.setattr(module, "__file__", str(fz.RISK_PATH), raising=False)  # forged origin
    for candidate in (module, fz.risk):
        for source in (None, PRISTINE):
            with pytest.raises(AssertionError, match="Injected risk_module"):
                fz.prove_all_risk_invariants(risk_module=candidate, risk_source=source)
    with pytest.raises(AssertionError, match=r"does not match verified risk\.py bytes"):
        fz.prove_all_risk_invariants(risk_source=mutated)
    probe = fz.prove_all_risk_invariants(risk_source=PRISTINE, verify_sha256=False)
    assert probe["mode"] == "unverified_solver_probe"

    def tampered(*_args: object) -> int:
        raise RuntimeError("tampered kernel executed")

    monkeypatch.setattr(fz.risk, "_compute_capped_stop_ticks", tampered)
    monkeypatch.setitem(sys.modules, "tier0_sota.risk", module)
    with pytest.raises(RuntimeError, match="tampered kernel executed"):
        STOP(verify_sha256=False)  # the probe does run the imported module
    assert fz.prove_all_risk_invariants()["mode"] == "verified"
    assert sys.modules["tier0_sota.risk"] is module
    assert "_tier0_verified_risk_kernel" not in sys.modules

    on_disk = tmp_path / "risk.py"
    on_disk.write_text(mutated, encoding="utf-8")
    monkeypatch.setattr(fz, "RISK_PATH", on_disk)
    with pytest.raises(AssertionError, match="SHA-256 mismatch"):
        fz.prove_all_risk_invariants()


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
        source = PRISTINE.replace(old, new)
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
