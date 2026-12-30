#!/usr/bin/env python3
"""Formal Z3 SMT counterexample-refutation proofs for immutable `src/tier0_sota/risk.py`.

Proofs execute the parsed AST of `risk.py`; any node outside the modelled subset raises
AssertionError. Decimals are exact Reals here: context rounding and NaN are checked live only.
"""

from __future__ import annotations

import ast
import inspect
import operator
from decimal import Decimal
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import ModuleType
from typing import Any

import z3

from tier0_sota import risk

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
RISK_PATH = Path(__file__).resolve().parents[1] / "src" / "tier0_sota" / "risk.py"
_Module = ModuleType | None
_State = dict[str, Any]
_OPS: dict[str, Any] = {
    **{"Add": operator.add, "Sub": operator.sub, "Mult": operator.mul, "Is": operator.is_},
    **{"Lt": operator.lt, "LtE": operator.le, "Gt": operator.gt, "GtE": operator.ge},
    **{"IsNot": operator.is_not, "Decimal": z3.RealSort().cast, "int": z3.IntSort().cast},
    "len": z3.IntSort().cast,  # the timestamp deque is modelled by its length
    "max": lambda a, b: z3.If(a >= b, a, b),
    "min": lambda a, b: z3.If(a <= b, a, b),
    "abs": z3.Abs,
}


def _merge(cond: Any, then: Any, other: Any) -> Any:
    return other if then is other else z3.If(cond, then, other)


class _RiskAst:
    """Path-forking symbolic executor for exactly the Python subset `risk.py` uses."""

    def __init__(self, source: str) -> None:
        self.defs: dict[str, ast.FunctionDef] = {}
        self.consts: _State = {}
        self.raises: list[Any] = []  # path conditions that end in an exception
        for node in ast.parse(source).body:
            match node:
                case ast.FunctionDef(name=name):
                    self.defs[name] = node
                case ast.ClassDef(name=name, body=body):
                    methods = [f for f in body if isinstance(f, ast.FunctionDef)]
                    self.defs |= {f"{name}.{f.name}": f for f in methods}
                case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value):
                    self.consts[name] = self.expr(value, {}, [])
                case ast.Import() | ast.ImportFrom() | ast.Expr(value=ast.Constant()):
                    pass
                case _:
                    assert ast.unparse(node).startswith("Side = "), f"Unsupported: {ast.dump(node)}"

    def call(self, name: str, env: _State, path: list[Any] | None = None) -> tuple[Any, _State]:
        """Execute `name`; merge all returning paths into one (value, final state)."""
        returns: list[tuple[Any, Any, _State]] = []
        try:
            self.block(self.defs[name].body, env, path or [], returns)
            _, value, out = returns.pop()
            for cond, val, state in returns:
                value = _merge(cond, val, value)
                out = {k: _merge(cond, state[k], out[k]) for k in state.keys() & out.keys()}
        except (LookupError, TypeError, AttributeError, z3.Z3Exception) as exc:
            raise AssertionError(f"Unsupported construct in risk.py {name}: {exc!r}") from exc
        return value, out

    def block(self, body: list[ast.stmt], env: _State, path: list[Any], returns: list[Any]) -> None:
        for i, stmt in enumerate(body, start=1):
            match stmt:
                case ast.Expr(value=ast.Constant()):
                    pass
                case ast.Assign(targets=[ast.Name() | ast.Attribute() as target], value=value):
                    env = env | {ast.unparse(target): self.expr(value, env, path)}
                case ast.Expr(value=ast.Call(func=ast.Attribute(value=queue, attr="append"))):
                    env = env | {ast.unparse(queue): self.expr(queue, env, path) + 1}
                case ast.Return(value=ast.expr() as value):
                    returns.append((z3.And(path), self.expr(value, env, path), env))
                    return
                case ast.Raise():
                    self.raises.append(z3.And(path))
                    return
                case ast.If(test=test, body=then, orelse=other):
                    cond = z3.BoolSort().cast(self.expr(test, env, path))
                    for branch, taken in ((then, cond), (other, z3.Not(cond))):
                        if not z3.is_false(z3.simplify(taken)):
                            self.block([*branch, *body[i:]], env, [*path, taken], returns)
                    return
                case ast.Try(body=inner, orelse=[], finalbody=[]):  # a caught raise still counts
                    return self.block([*inner, *body[i:]], env, path, returns)
                case _:
                    raise AssertionError(f"Unsupported risk.py statement: {ast.unparse(stmt)}")
        returns.append((z3.And(path), None, env))

    def expr(self, node: ast.expr, env: _State, path: list[Any]) -> Any:
        def ev(child: ast.expr) -> Any:
            return self.expr(child, env, path)

        match node:
            case ast.Constant(value=None | bool() | int() | str() as value):
                return value
            case ast.Name(id=name):
                return env[name] if name in env else self.consts[name]
            case ast.Attribute(value=ast.Name(id="self"), attr=attr):
                if f"self.{attr}" in env:
                    return env[f"self.{attr}"]
                state = {k: v for k, v in env.items() if k.startswith("self")}
                value, out = self.call(f"{env['self']}.{attr}", state, path)
                assert {k: out[k] for k in state} == state, f"Property {attr} mutates state"
                return value
            case ast.UnaryOp(op=op, operand=arg) if isinstance(op, ast.USub | ast.Not):
                return -ev(arg) if isinstance(op, ast.USub) else z3.Not(ev(arg))
            case ast.BoolOp(op=op, values=values):
                return (z3.Or if isinstance(op, ast.Or) else z3.And)([ev(v) for v in values])
            case ast.BinOp(left=left, op=ast.Div(), right=right):
                den = z3.RealSort().cast(ev(right))
                self.raises.append(z3.And(*path, den == 0))
                return z3.RealSort().cast(ev(left)) / den
            case ast.BinOp(left=left, op=ast.FloorDiv(), right=right):
                den = z3.simplify(z3.IntSort().cast(ev(right)))
                assert den.as_long() > 0, "Z3 Int division floors only for positive divisors"
                return z3.IntSort().cast(ev(left)) / den
            case ast.BinOp(left=left, op=op, right=right):
                return _OPS[type(op).__name__](ev(left), ev(right))
            case ast.Compare(left=left, ops=ops, comparators=rights):
                vals = [ev(left), *map(ev, rights)]
                return z3.And([_OPS[type(o).__name__](*vals[i : i + 2]) for i, o in enumerate(ops)])
            case ast.IfExp(test=test, body=then, orelse=other):
                cond = z3.simplify(z3.BoolSort().cast(ev(test)))
                if z3.is_true(cond) or z3.is_false(cond):
                    return ev(then if z3.is_true(cond) else other)
                return z3.If(cond, ev(then), ev(other))
            case (
                ast.Call(func=ast.Attribute(value=arg, attr="is_finite"))
                | ast.Call(func=ast.Name(id="isinstance"), args=[arg, ast.Name(id="Decimal")])
            ):
                assert z3.is_real(ev(arg)), f"Not a modelled Decimal: {ast.unparse(arg)}"
                return True
            case ast.Call(
                func=ast.Attribute(value=arg, attr="to_integral_value"),
                keywords=[ast.keyword(arg="rounding", value=ast.Name(id=mode))],
            ):  # Z3 ToInt is the floor z <= x < z + 1; its negation dual is the ceiling
                sign = {"ROUND_FLOOR": 1, "ROUND_CEILING": -1}[mode]
                return sign * z3.ToInt(sign * ev(arg))
            case ast.Call(func=ast.Name(id=name), args=args, keywords=kws) if name in self.defs:
                bound = {
                    p.arg: ev(a) for p, a in zip(self.defs[name].args.args, args, strict=False)
                }
                return self.call(name, bound | {str(k.arg): ev(k.value) for k in kws}, path)[0]
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]):
                return _OPS[name](*map(ev, args))
        raise AssertionError(f"Unsupported risk.py expression: {ast.unparse(node)}")


def _refute(label: str, given: list[Any], *violations: Any) -> None:
    """Require `given` to be SAT and each violation of it UNSAT; `unknown` fails closed."""
    for violation, want in ((True, z3.sat), *((v, z3.unsat) for v in violations)):
        solver = z3.Solver()
        solver.set(timeout=60_000)
        solver.add(*given, violation)
        verdict = solver.check()
        detail = solver.model() if verdict == z3.sat else solver.reason_unknown()
        assert verdict == want, f"{label}: {verdict} (want {want}) for {violation}: {detail}"


def _bind(module: _Module, source: str | None, verify_sha256: bool) -> tuple[Any, str]:
    text = RISK_PATH.read_text(encoding="utf-8") if source is None else source
    if verify_sha256:
        digest = sha256(text.encode("utf-8")).hexdigest()
        assert digest == EXPECTED_RISK_SHA256, f"risk.py SHA-256 mismatch: {digest}"
        assert module or inspect.getsource(risk) == text, f"{risk.__file__} is not {RISK_PATH}"
    return module or risk, text


def _live(want: Any, fn: Any, *args: Any, **kwargs: Any) -> None:
    try:
        got = fn(*args, **kwargs)
    except ValueError:
        got = ValueError
    assert got == want, f"Live risk.py {fn.__qualname__}{args}{kwargs}: {got}, want {want}"


def prove_stop_cap_invariant(
    *, risk_module: _Module = None, risk_source: str | None = None, verify_sha256: bool = True
) -> dict[str, str]:
    """Prove every returned stop is inward, on a Rule-612 tick and within the loss cap."""
    mod, source = _bind(risk_module, risk_source, verify_sha256)
    if Decimal(mod.MAX_STOP_LOSS_BPS) / Decimal(10_000) != mod.MAX_STOP_LOSS_PCT:
        raise AssertionError("risk.MAX_STOP_LOSS_PCT and risk.MAX_STOP_LOSS_BPS diverged")
    entry, cap, desired = z3.Ints("entry_ticks cap_bps desired_ticks")
    for is_long, want in product((True, False), (None, desired)):
        k, label = _RiskAst(source), f"stop is_long={is_long} desired={want}"
        env = {"entry_ticks": entry, "is_long": is_long, "cap_bps": cap, "desired_ticks": want}
        stop, _ = k.call("_compute_capped_stop_ticks", env)
        raised, max_bps = z3.Or(k.raises), k.consts["MAX_STOP_LOSS_BPS"]
        loss = entry - stop if is_long else stop - entry
        given = [entry >= 2, cap >= 1, cap <= max_bps, z3.Not(raised)]
        off_tick = z3.And(stop >= 10_000, stop % 100 != 0)
        _refute(label, given, stop < 1, loss <= 0, off_tick, loss * 10_000 > cap * entry)
        # The kernel's final guard turns rounding bugs into refusals, so refute those as well.
        inward = z3.And(desired > 0, desired < entry) if is_long else desired > entry
        _refute(f"{label} spurious refusal", [entry >= 50, cap == max_bps, inward], raised)
    kernel, ticks = mod._compute_capped_stop_ticks, (2, 50, 9_999, 10_000, 10_001, 1_356_500)
    longs = (ValueError, 49, 9_800, 9_800, 9_801, 1_329_400)
    shorts = (ValueError, 51, 10_100, 10_200, 10_200, 1_383_600)
    for entry_ticks, long_stop, short_stop in zip(ticks, longs, shorts, strict=True):
        _live(long_stop, kernel, entry_ticks, True, 200)
        _live(short_stop, kernel, entry_ticks, False, 200)
    _live(1_356_400, kernel, 1_356_500, True, 200, 1_356_450)
    return dict.fromkeys(("stop_cap_long", "stop_cap_short", "stop_cap_integer_ticks"), "UNSAT")


def prove_position_size_invariant(
    *, risk_module: _Module = None, risk_source: str | None = None, verify_sha256: bool = True
) -> dict[str, str]:
    """Prove the share count never exceeds the risk budget or the notional cap."""
    mod, source = _bind(risk_module, risk_source, verify_sha256)
    k, size = _RiskAst(source), mod.size_position_by_risk
    names = ("equity", "entry_price", "stop_price", "risk_per_trade_pct", "max_notional_pct")
    eq, entry, stop, risk_pct, notional_pct = params = z3.Reals(" ".join(names))
    shares, _ = k.call("size_position_by_risk", dict(zip(names, params, strict=True)))
    dist, risk_cap, notional_cap = z3.Abs(entry - stop), eq * risk_pct, eq * notional_pct
    violations = (
        z3.Or(k.raises),
        shares < 0,
        z3.And(dist == 0, shares != 0),
        z3.And(dist > 0, shares * dist > risk_cap),
        z3.And(dist > 0, shares * entry > notional_cap),
    )
    given = [*(p > 0 for p in params), risk_pct <= 1, notional_pct <= 1]
    _refute("size_position_by_risk", given, *violations)
    assert all(0 < size.__kwdefaults__[name] <= 1 for name in names[3:]), "Unsafe size defaults"
    for equity, entry_price, stop_price, want in ((1007, 12, 10, 2), (1007, 12, 12, 0)):
        prices = {"entry_price": Decimal(entry_price), "stop_price": Decimal(stop_price)}
        _live(want, size, equity=Decimal(equity), **prices)
    return {"size_position_by_risk": "UNSAT"}


def prove_exit_reserve_invariant(
    *, risk_module: _Module = None, risk_source: str | None = None, verify_sha256: bool = True
) -> dict[str, str]:
    """Prove entries stop at the exit reserve while protective exits can use every slot."""
    mod, source = _bind(risk_module, risk_source, verify_sha256)
    k, cls = _RiskAst(source), "ProtectiveExitRateBudget"
    rpm, used, frac = z3.Int("max_rpm"), z3.Int("used"), z3.Real("exit_reserve_fraction")
    env = {"self": cls, "self.max_rpm": rpm, "self.exit_reserve_fraction": frac}
    _, state = k.call(f"{cls}.__post_init__", env | {"self._timestamps": used})
    ok = z3.And(rpm >= 1, frac >= k.consts["MIN_EXIT_RATE_RESERVE_FRACTION"], frac <= 1)
    _refute(f"{cls} validation", [], z3.Or(k.raises) == ok)
    reserve, _ = k.call(f"{cls}.exit_reserve_rpm", state)
    consume = k.defs[f"{cls}.try_consume"]
    clock, consume.body = consume.body[1:4], consume.body[4:]  # `used` counts post-eviction slots
    assert isinstance(clock[0], ast.If) and isinstance(clock[0].body[0], ast.Raise)
    assert ast.unparse(clock[2]) == "self._evict_expired(now_num)", "Unmodelled eviction"
    entry_ok, after = k.call(f"{cls}.try_consume", state | {"is_exit": False})
    exit_ok, _ = k.call(f"{cls}.try_consume", state | {"is_exit": True})
    violations = (
        z3.Or(k.raises),
        reserve < 1,
        reserve < rpm * frac,
        entry_ok != (used < rpm - reserve),
        z3.And(used >= rpm - reserve, used < rpm, z3.Not(z3.And(exit_ok, rpm - used >= 1))),
        z3.And(exit_ok, used >= rpm),
        after["self._timestamps"] != used + z3.If(entry_ok, 1, 0),
    )
    _refute(cls, [ok, used >= 0], *violations)
    _live(ValueError, mod.ProtectiveExitRateBudget, 200, Decimal("0.0999"))
    for max_rpm, want in ((1, 1), (7, 1), (15, 2), (200, 20), (1000, 100), (3000, 300)):
        budget = mod.ProtectiveExitRateBudget(max_rpm)
        entries = sum(budget.try_consume(0.0, is_exit=False) for _ in range(max_rpm))
        exits = sum(budget.try_consume(59.9, is_exit=True) for _ in range(max_rpm))
        slots = (budget.exit_reserve_rpm, entries, exits, budget.try_consume(60.0, is_exit=True))
        assert slots == (want, max_rpm - want, want, max_rpm > want), f"Live {max_rpm} RPM: {slots}"
    return {"exit_reserve_10pct": "UNSAT"}


def prove_drawdown_fuse_invariant(
    *, risk_module: _Module = None, risk_source: str | None = None, verify_sha256: bool = True
) -> dict[str, str]:
    """Prove the fuse trips exactly on breach and stays latched over a two-update trace."""
    mod, source = _bind(risk_module, risk_source, verify_sha256)
    k, cls = _RiskAst(source), "DailyDrawdownBreaker"
    start, cap, *pnl = z3.Reals("start_equity max_drawdown_pct r0 u0 r1 u1 r2 u2")
    env = {"self": cls, "self.start_equity": start, "self.max_drawdown_pct": cap}
    env |= {"self.realized_pnl": pnl[0], "self.unrealized_pnl": pnl[1], "self.tripped": False}
    _, state = k.call(f"{cls}.__post_init__", env)
    ok = z3.And(start > 0, cap > 0, cap <= k.consts["DAILY_DRAWDOWN_BREAKER_PCT"])
    _refute(f"{cls} validation", [], z3.Or(k.raises) == ok)
    update = f"{cls}.update"
    allow_1, state = k.call(update, state | {"realized_pnl": pnl[2], "unrealized_pnl": pnl[3]})
    tripped_1 = state["self.tripped"]
    allow_2, state = k.call(update, state | {"realized_pnl": pnl[4], "unrealized_pnl": pnl[5]})
    tripped_2 = state["self.tripped"]
    breach = [-(pnl[i] + pnl[i + 1]) >= cap * start for i in (0, 2, 4)]
    violations = (
        z3.Or(k.raises),
        z3.And(breach[1], allow_1),
        z3.Not(z3.Implies(tripped_1, tripped_2)),
        allow_2 != z3.Not(tripped_2),
        k.call(f"{cls}.allow_entry", state)[0] != z3.Not(tripped_2),
        tripped_2 != z3.Or(breach),
    )
    _refute(cls, [ok], *violations)
    _live(ValueError, mod.DailyDrawdownBreaker, Decimal(1), Decimal("0.0151"))
    for real, unreal, want in (("-1000", "-500", False), ("-1499", "0", True), ("NaN", "0", False)):
        brk = mod.DailyDrawdownBreaker(Decimal(100_000))
        _live(want, brk.update, realized_pnl=Decimal(real), unrealized_pnl=Decimal(unreal))
        _live(want, brk.update, realized_pnl=Decimal(5000))  # recovery must not reset the latch
        _live(want, brk.allow_entry)
    return {"drawdown_fuse_latch_150bps": "UNSAT"}


def prove_all_risk_invariants(
    *, risk_module: _Module = None, risk_source: str | None = None, verify_sha256: bool = True
) -> dict[str, Any]:
    """Run all Z3 SMT risk invariant proofs and assert every counterexample is UNSAT."""
    mod, src = _bind(risk_module, risk_source, verify_sha256)
    kw: _State = {"risk_module": mod, "risk_source": src, "verify_sha256": verify_sha256}
    stop, reserve = prove_stop_cap_invariant(**kw), prove_exit_reserve_invariant(**kw)
    fuse, size = prove_drawdown_fuse_invariant(**kw), prove_position_size_invariant(**kw)
    proofs = stop | reserve | fuse
    return {
        "all_unsat": all(v == "UNSAT" for v in (proofs | size).values()),
        "proofs_count": len(proofs),
        "proofs": proofs,
        "risk_constants_bound": {
            "max_stop_loss_pct": str(mod.MAX_STOP_LOSS_PCT),
            "max_stop_loss_bps": mod.MAX_STOP_LOSS_BPS,
            "min_exit_rate_reserve_fraction": str(mod.MIN_EXIT_RATE_RESERVE_FRACTION),
            "daily_drawdown_breaker_pct": str(mod.DAILY_DRAWDOWN_BREAKER_PCT),
        },
        "risk_sha256": sha256(src.encode("utf-8")).hexdigest(),
        "ast_bound_proofs": {
            "stop_kernel": stop["stop_cap_integer_ticks"],
            **size,
            "daily_drawdown_breaker": fuse["drawdown_fuse_latch_150bps"],
            "protective_exit_rate_budget": reserve["exit_reserve_10pct"],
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
