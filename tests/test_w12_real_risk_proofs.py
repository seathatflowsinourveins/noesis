"""Regression and mutation tests for the Z3 and CrossHair harnesses bound to `risk.py`.

Every mutant is an in-memory string or a `tmp_path` copy; `src/tier0_sota/risk.py` is never written.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from evals import formal_risk_z3 as fz
from evals import symbolic_risk_crosshair as ch

REPO_ROOT = Path(__file__).resolve().parents[1]
RISK_SOURCE = (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_text(encoding="utf-8")
HARNESS_SOURCE = (REPO_ROOT / "evals" / "symbolic_risk_crosshair.py").read_text(encoding="utf-8")
PROOFS: tuple[Callable[[], dict[str, Any]], ...] = (
    fz.prove_all_risk_invariants,
    fz.prove_stop_cap_invariant,
    fz.prove_exit_reserve_invariant,
    fz.prove_drawdown_fuse_invariant,
)

# CrossHair contract function -> the `risk.py` member it must call directly.
CONTRACT_CALLS = {
    "quantize_rule_612_stop": "_RISK._compute_capped_stop_ticks",
    "size_position_by_risk": "_RISK.size_position_by_risk",
    "evaluate_daily_drawdown_fuse": "_RISK.DailyDrawdownBreaker",
    "enforce_exit_rate_reserve": "_RISK.ProtectiveExitRateBudget",
    "compute_non_noise_min_trail_contract": "_RISK._compute_capped_stop_ticks",
}

# id -> (drifted definition, old source, new source); each old source occurs exactly once.
AST_DRIFT = {
    "stop_kernel_node": (
        "_compute_capped_stop_ticks",
        "if entry_ticks <= 1:",
        "if entry_ticks <= 2:",
    ),
    "size_node": (
        "size_position_by_risk",
        'if stop_dist <= Decimal("0"):',
        'if stop_dist < Decimal("0"):',
    ),
    "breaker_node": (
        "DailyDrawdownBreaker",
        "-total_pnl / self.start_equity",
        "total_pnl / self.start_equity",
    ),
    "budget_node": ("ProtectiveExitRateBudget", "if used >= limit:", "if used > limit:"),
    "method_default": (
        "DailyDrawdownBreaker",
        'unrealized_pnl: Decimal = Decimal("0")) -> bool:',
        'unrealized_pnl: Decimal = Decimal("1")) -> bool:',
    ),
    "default_factory_lambda": (
        "ProtectiveExitRateBudget",
        "default_factory=deque,",
        "default_factory=lambda: deque(maxlen=3000),",
    ),
    "docstring": (
        "DailyDrawdownBreaker",
        "Fail closed once tripped; never auto-resets intra-day.",
        "Fail closed once tripped.",
    ),
}

# id -> (contract, old source, new source, occurrences, CrossHair counterexample, live-check error)
MUTANTS = {
    # The kernel's own final cap guard refuses the outward stop, hence `ValueError`, not `false`.
    "stop_rounds_outward": (
        "quantize_rule_612_stop",
        "round_up = (is_long and is_stop) or (not is_long and not is_stop)",
        "round_up = False",
        1,
        "ValueError: No feasible",
        "No feasible LONG",
    ),
    "size_rounds_up": (
        "size_position_by_risk",
        "to_integral_value(rounding=ROUND_FLOOR)",
        "to_integral_value(rounding=ROUND_CEILING)",
        2,
        "false",
        "size .*: 3, want 2",
    ),
    "fuse_unlatches": (
        "evaluate_daily_drawdown_fuse",
        "            self.tripped = True\n        return not self.tripped",
        "            self.tripped = True\n        else:\n            self.tripped = False\n"
        "        return not self.tripped",
        1,
        "false",
        "fuse .*: True at 5000",
    ),
    "entries_use_exit_reserve": (
        "enforce_exit_rate_reserve",
        "self.max_rpm if is_exit else (self.max_rpm - self.exit_reserve_rpm)",
        "self.max_rpm",
        1,
        "false",
        "Slot 13",
    ),
}

# uv's own wording when it cannot reach the index; CrossHair never starts in these cases.
# uv reports a DNS failure as "Failed to fetch"; "dns error" alone also matches Python exceptions.
UV_OFFLINE = ("failed to fetch", "failed to download", "network was disabled")
# Python or CrossHair did start, so this is a real failure whatever else stderr mentions.
NOT_UV = ("could not import your code", "traceback")


def _replace(source: str, old: str, new: str, count: int = 1) -> str:
    assert source.count(old) == count, f"Expected {count} of {old!r}, got {source.count(old)}"
    return source.replace(old, new)


def _mutant_source(name: str) -> str:
    _, old, new, count, _, _ = MUTANTS[name]
    return _replace(RISK_SOURCE, old, new, count)


def _load_mutant(
    source: str, monkeypatch: pytest.MonkeyPatch, name: str = "mutated_risk"
) -> ModuleType:
    module = ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)  # `@dataclass` looks it up here
    exec(compile(source, name, "exec"), module.__dict__)  # noqa: S102
    return module


def _run(*cmd: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    env = os.environ | {"PYTHONPATH": str(cwd / "src")}
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=False)


def _crosshair(*args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    """Run pinned CrossHair, skipping only without `uvx`, on opt-out, or when uv is offline."""
    uvx = shutil.which("uvx")
    if uvx is None or os.environ.get("TIER0_SKIP_UVX_CROSSHAIR", "0") == "1":
        pytest.skip("uvx is absent or TIER0_SKIP_UVX_CROSSHAIR=1")
    check = ("crosshair", "check", "--per_condition_timeout=10")
    run = _run(uvx, "--from", "crosshair-tool==0.0.114", *check, *args, cwd=cwd)
    stderr = run.stderr.lower()
    offline = any(t in stderr for t in UV_OFFLINE) and not any(t in stderr for t in NOT_UV)
    if run.returncode != 0 and not run.stdout.strip() and offline:
        pytest.skip(f"uv could not download crosshair-tool: {run.stderr.strip()[:200]}")
    return run


def _contract_spans() -> dict[str, range]:
    """Map each contract function to its line range in the CrossHair harness."""
    return {
        node.name: range(node.lineno, (node.end_lineno or node.lineno) + 1)
        for node in ast.parse(HARNESS_SOURCE).body
        if isinstance(node, ast.FunctionDef) and node.name in CONTRACT_CALLS
    }


def _contracts_with_verdicts(report: str) -> set[str]:
    """Return the contract owning each verdict line; a stray verdict appears as `line N`."""
    spans = _contract_spans()
    verdict = r"symbolic_risk_crosshair\.py:(\d+): info: (?:Confirmed|Not confirmed)"
    return {
        next((name for name, span in spans.items() if line in span), f"line {line}")
        for line in map(int, re.findall(verdict, report))
    }


def _write_harness(root: Path, risk_source: str) -> None:
    """Copy both files under `root`, changing only the SHA-256 pinned by the CrossHair harness."""
    package = root / "src" / "tier0_sota"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "risk.py").write_bytes(risk_source.encode("utf-8"))
    digest = hashlib.sha256(risk_source.encode("utf-8")).hexdigest()
    (root / "evals").mkdir()
    (root / "evals" / "symbolic_risk_crosshair.py").write_text(
        _replace(HARNESS_SOURCE, ch.EXPECTED_RISK_SHA256, digest), encoding="utf-8"
    )


def test_live_risk_kernel_is_verified() -> None:
    assert ch.EXPECTED_RISK_SHA256 == fz.EXPECTED_RISK_SHA256
    assert fz.verify_risk_ast_digests(RISK_SOURCE) == fz.EXPECTED_AST_DIGESTS
    assert fz.prove_all_risk_invariants() == {
        "all_unsat": True,
        "proofs_count": 5,
        "proofs": {
            "stop_cap_long": "UNSAT",
            "stop_cap_short": "UNSAT",
            "stop_cap_integer_ticks": "UNSAT",
            "exit_reserve_10pct": "UNSAT",
            "drawdown_fuse_latch_150bps": "UNSAT",
        },
        "risk_constants_bound": {
            "max_stop_loss_pct": "0.0200",
            "max_stop_loss_bps": 200,
            "min_exit_rate_reserve_fraction": "0.10",
            "daily_drawdown_breaker_pct": "0.0150",
        },
        "risk_sha256": fz.EXPECTED_RISK_SHA256,
        "ast_digests_verified": True,
        "runtime_checks_ok": True,
    }


@pytest.mark.parametrize("name", AST_DRIFT)
def test_ast_digests_reject_single_node_drift(name: str) -> None:
    definition, old, new = AST_DRIFT[name]
    with pytest.raises(AssertionError, match=rf"drifted .*: \['{definition}'\]$"):
        fz.verify_risk_ast_digests(_replace(RISK_SOURCE, old, new))


@pytest.mark.parametrize("name", fz.EXPECTED_AST_DIGESTS)
def test_ast_digests_reject_duplicate_and_missing_definitions(name: str) -> None:
    for shadow in (f"def {name}(): ...", f"async def {name}(): ...", f"class {name}: ..."):
        with pytest.raises(AssertionError, match=f"Duplicate risk.py definition: {name}"):
            fz.verify_risk_ast_digests(f"{RISK_SOURCE}\n\n{shadow}\n")
    renamed = re.sub(rf"^(def|class) {name}\b", rf"\1 renamed_{name}", RISK_SOURCE, flags=re.M)
    assert renamed != RISK_SOURCE
    with pytest.raises(AssertionError, match=rf"Missing .*: \['{name}'\]$"):
        fz.verify_risk_ast_digests(renamed)


def test_every_proof_rejects_sha256_drift(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    copy = tmp_path / "risk.py"
    monkeypatch.setattr(fz, "RISK_PATH", copy)
    copy.write_bytes(RISK_SOURCE.encode("utf-8"))
    for prove in PROOFS:
        prove()  # control: an identical copy is accepted

    comment_only = RISK_SOURCE + "#"
    assert fz.verify_risk_ast_digests(comment_only) == fz.EXPECTED_AST_DIGESTS
    for source in (comment_only, *map(_mutant_source, MUTANTS)):
        copy.write_bytes(source.encode("utf-8"))
        for prove in PROOFS:
            with pytest.raises(AssertionError, match=r"risk\.py SHA-256 mismatch"):
                prove()


def test_proofs_ignore_poisoned_sys_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    fz.prove_all_risk_invariants()  # finish any lazy imports before taking the snapshot
    poisoned = ModuleType("tier0_sota.risk")
    monkeypatch.setitem(sys.modules, "tier0_sota.risk", poisoned)
    before = dict(sys.modules)
    for prove in PROOFS:
        prove()
    assert dict(sys.modules) == before
    assert sys.modules["tier0_sota.risk"] is poisoned


@pytest.mark.parametrize("name", MUTANTS)
def test_live_runtime_checks_reject_mutants(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The direct calls catch each mutant without relying on the digest or on CrossHair."""
    module = _load_mutant(_mutant_source(name), monkeypatch)
    with pytest.raises((AssertionError, ValueError), match=MUTANTS[name][-1]):
        fz._verify_live_runtime(module)


@pytest.mark.parametrize("value", ["0", "None", "False"])
def test_live_runtime_rejects_falsy_over_cap_stop(
    value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only `ValueError` refuses `cap_bps=201`; a falsy return value is still an acceptance."""
    refusal = 'raise ValueError(f"cap_bps={cap_bps} outside allowed [1, {MAX_STOP_LOSS_BPS}]")'
    module = _load_mutant(_replace(RISK_SOURCE, refusal, f"return {value}"), monkeypatch)
    with pytest.raises(AssertionError, match="^cap_bps=201 was accepted$"):
        fz._verify_live_runtime(module)


@pytest.mark.parametrize(
    ("prove", "constant", "value"),
    [
        (fz._prove_stop_cap, "MAX_STOP_LOSS_PCT", Decimal("0.03")),
        (fz._prove_stop_cap, "MAX_STOP_LOSS_BPS", 0),
        (fz._prove_exit_reserve, "MIN_EXIT_RATE_RESERVE_FRACTION", Decimal(0)),
        (fz._prove_exit_reserve, "MIN_EXIT_RATE_RESERVE_FRACTION", Decimal("1.1")),
        (fz._prove_drawdown_fuse, "DAILY_DRAWDOWN_BREAKER_PCT", Decimal(0)),
        (fz._prove_drawdown_fuse, "DAILY_DRAWDOWN_BREAKER_PCT", Decimal(1)),
    ],
    ids=["pct_diverged", "bps_zero", "reserve_zero", "reserve_over_1", "fuse_zero", "fuse_one"],
)
def test_proofs_reject_out_of_range_constants(
    prove: Callable[[ModuleType], dict[str, str]], constant: str, value: object
) -> None:
    module, _, _ = fz._load_verified_risk_module()
    prove(module)
    setattr(module, constant, value)
    with pytest.raises(AssertionError):
        prove(module)


def test_refute_rejects_counterexamples_and_vacuous_constraints() -> None:
    with pytest.raises(AssertionError, match=r"probe: sat \(want unsat\)"):
        fz._refute("probe", [], True)
    with pytest.raises(AssertionError, match="vacuous"):
        fz._refute("probe", [False], True)
    assert fz._refute("probe", [], False) == "UNSAT"


def test_proofs_are_enforced_under_python_optimize() -> None:
    code = """
import sys
from evals import formal_risk_z3 as fz
fz.prove_all_risk_invariants()
print("proved")
try:
    fz._refute("probe", [], True)
except AssertionError as exc:
    print(f"optimize={sys.flags.optimize} {exc}")
"""
    run = _run(sys.executable, "-O", "-c", code)
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines() == ["proved", "optimize=1 probe: sat (want unsat)"]


def test_size_kernel_rounds_at_decimal_context_precision() -> None:
    """Documented caveat: 28-digit `Decimal` division can round up to one extra share."""
    module, _, _ = fz._load_verified_risk_module()
    stop = Decimal("0." + "72" * 14)
    risk_budget = Fraction(600) * Fraction("0.0050")
    assert risk_budget // (1 - Fraction(stop)) == 10  # the exact floor
    shares = module.size_position_by_risk(
        equity=Decimal(600), entry_price=Decimal(1), stop_price=stop
    )
    assert shares == 11


def test_formal_harness_contract() -> None:
    source = Path(fz.__file__).read_text(encoding="utf-8")
    assert len(source.splitlines()) <= 180
    for banned in ("_RiskAst", "verify_sha256", "sys.modules["):
        assert banned not in source
    assert "sys.modules" not in HARNESS_SOURCE
    nodes = list(ast.walk(ast.parse(source)))
    assert not [node.lineno for node in nodes if isinstance(node, ast.Assert)]
    assert "risk_module" not in {node.arg for node in nodes if isinstance(node, ast.arg)}
    for prove in PROOFS:
        assert not inspect.signature(prove).parameters


def test_crosshair_contracts_call_the_live_kernel() -> None:
    assert ch.verify_runtime_parity_with_risk_and_engine()["ok"] is True
    functions = {
        node.name: node
        for node in ast.parse(HARNESS_SOURCE).body
        if isinstance(node, ast.FunctionDef)
    }
    for name, target in CONTRACT_CALLS.items():
        calls = {ast.unparse(n.func) for n in ast.walk(functions[name]) if isinstance(n, ast.Call)}
        assert target in calls, f"{name} does not call {target}"


def test_crosshair_harness_ignores_poisoned_risk_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    ch.verify_runtime_parity_with_risk_and_engine()  # import `engine` before `risk` is poisoned
    size = "max(0, min(shares_by_risk, shares_by_notional))"
    source = _replace(RISK_SOURCE, size, f"{size} + 1")
    poisoned = _load_mutant(source, monkeypatch, "tier0_sota.risk")
    monkeypatch.setitem(sys.modules, "tier0_sota_risk_kernel", poisoned)
    # `from tier0_sota import risk` reads the package attribute before `sys.modules`.
    monkeypatch.setattr("tier0_sota.risk", poisoned)
    equity, entry, stop = Decimal(1_000), Decimal("0.85"), Decimal("0.833")
    assert poisoned.size_position_by_risk(equity=equity, entry_price=entry, stop_price=stop) == 236

    fresh = ModuleType(ch.__name__)  # a registered name, but this module itself is not registered
    fresh.__file__ = ch.__file__
    exec(compile(HARNESS_SOURCE, str(ch.__file__), "exec"), fresh.__dict__)  # noqa: S102
    assert fresh.verify_runtime_parity_with_risk_and_engine()["ok"] is True
    assert fresh.size_position_by_risk(100_000, 8_500, 8_330) == 235
    for name in ("tier0_sota.risk", "tier0_sota_risk_kernel"):
        assert sys.modules[name] is poisoned


def test_crosshair_harness_rejects_sha256_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = tmp_path / "risk.py"
    monkeypatch.setattr(ch, "RISK_PATH", copy)
    copy.write_bytes(RISK_SOURCE.encode("utf-8"))
    assert ch._load_risk_kernel()[1] == ch.EXPECTED_RISK_SHA256  # control: an identical copy
    copy.write_bytes(RISK_SOURCE.encode("utf-8") + b"#")
    with pytest.raises(RuntimeError, match=r"risk\.py SHA-256 mismatch"):
        ch._load_risk_kernel()


def test_verdict_count_cannot_hide_an_unanalysed_contract() -> None:
    lines = {name: span[-1] for name, span in _contract_spans().items()}

    def report(names: list[str]) -> str:
        path = "evals/symbolic_risk_crosshair.py"
        return "\n".join(f"{path}:{lines[name]}: info: Not confirmed." for name in names)

    names = list(CONTRACT_CALLS)
    assert _contracts_with_verdicts(report(names)) == set(names)
    missing = "compute_non_noise_min_trail_contract"
    doubled = [names[0] if name == missing else name for name in names]
    assert report(doubled).count(": info: ") == len(CONTRACT_CALLS)
    assert _contracts_with_verdicts(report(doubled)) == set(names) - {missing}


@pytest.mark.parametrize(
    ("stderr", "skips"),
    [
        ("Could not import your code: DNS error", False),
        ("Could not import your code: Failed to fetch prices", False),
        ("Traceback (most recent call last):\nOSError: network was disabled", False),
        ("socket.gaierror: DNS error", False),
        ("error: Failed to download crosshair-tool: network was disabled", True),
        ("error: Failed to fetch: `https://pypi.org/simple/crosshair-tool/`", True),
    ],
)
def test_crosshair_skips_only_uv_download_failures(
    stderr: str, skips: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    failed = subprocess.CompletedProcess(["uvx"], returncode=2, stdout="", stderr=stderr)
    monkeypatch.delenv("TIER0_SKIP_UVX_CROSSHAIR", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _: "uvx")
    monkeypatch.setitem(globals(), "_run", lambda *_, **__: failed)
    if skips:
        with pytest.raises(pytest.skip.Exception, match="uv could not download"):
            _crosshair()
        return
    try:
        run = _crosshair()
    except pytest.skip.Exception:
        pytest.fail(f"skipped a real failure: {stderr}")  # an escaped skip would hide this
    assert run is failed


def test_crosshair_live_contracts_have_no_counterexample() -> None:
    run = _crosshair("--report_all", "evals/symbolic_risk_crosshair.py")
    report = run.stdout + run.stderr
    assert run.returncode == 0, report
    assert "error:" not in report, report
    assert "Unable to meet precondition" not in report, report
    # A verdict inside every contract's own line range proves that all five were analysed.
    assert _contracts_with_verdicts(report) == set(CONTRACT_CALLS), report


@pytest.mark.parametrize("name", MUTANTS)
def test_crosshair_refutes_mutated_risk_copy(name: str, tmp_path: Path) -> None:
    contract, _, _, _, counterexample, _ = MUTANTS[name]
    target = f"evals.symbolic_risk_crosshair.{contract}"  # CrossHair rejects `path.py::function`
    pristine, mutant = tmp_path / "pristine", tmp_path / "mutant"
    _write_harness(pristine, RISK_SOURCE)
    _write_harness(mutant, _mutant_source(name))

    control = _crosshair(target, cwd=pristine)
    assert control.returncode == 0, control.stdout + control.stderr

    run = _crosshair(target, cwd=mutant)
    report = run.stdout + run.stderr
    # Exit code 1 means a counterexample; 2 is any other error, such as a bad target name.
    assert run.returncode == 1, report
    assert re.search(rf"error: {counterexample}.* when calling {contract}\(", report), report
