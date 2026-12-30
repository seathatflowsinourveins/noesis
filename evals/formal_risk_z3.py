#!/usr/bin/env python3
"""Formal Z3 SMT counterexample-refutation proofs for immutable `src/tier0_sota/risk.py`.

Proofs execute the parsed AST of `risk.py`; any node outside the modelled subset raises
AssertionError, also under `python -O`.

Scope: Z3 models `Decimal` as an exact `Real`. Rounding to the context precision (28 digits by
default in CPython) and NaN are checked at runtime only; the exact-Real proofs do not cover them.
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
_Paths = list[tuple[list[Any], _State]]
_CAUGHT = ("ValueError", "InvalidOperation, ValueError")  # the `except` clauses risk.py uses
# `try_consume` prologue and eviction loop: matched literally, because the model starts after them.
_CLOCK = """
if (
    isinstance(now_s, bool)
    or not isinstance(now_s, (int, float))
    or not math.isfinite(now_s)
    or now_s < 0.0
):
    raise ValueError(f"now_s must be finite and >= 0, got {now_s!r}")
now_num = now_s * 1.0 if isinstance(now_s, int) else now_s
self._evict_expired(now_num)
"""
_EVICT = """
cutoff = now_s - 60.0
while self._timestamps and self._timestamps[0] <= cutoff:
    self._timestamps.popleft()
"""
_OPS: dict[str, Any] = {
    **{"Add": operator.add, "Sub": operator.sub, "Mult": operator.mul, "Is": operator.is_},
    **{"Lt": operator.lt, "LtE": operator.le, "Gt": operator.gt, "GtE": operator.ge},
    **{"IsNot": operator.is_not, "Decimal": z3.RealSort().cast, "int": z3.IntSort().cast},
    "len": z3.IntSort().cast,  # the timestamp deque is modelled by its length
    "max": lambda a, b: z3.If(a >= b, a, b),
    "min": lambda a, b: z3.If(a <= b, a, b),
    "abs": z3.Abs,
}


def _require(cond: bool, msg: str) -> None:
    """Enforce `cond` even under `python -O`, which strips `assert`."""
    if not cond:
        raise AssertionError(msg)


def _same_code(nodes: list[ast.stmt], code: str) -> bool:
    return [ast.dump(n) for n in nodes] == [ast.dump(n) for n in ast.parse(code).body]


def _merge(cond: Any, then: Any, other: Any) -> Any:
    return other if then is other else z3.If(cond, then, other)


class _RiskAst:
    """Path-forking symbolic executor for exactly the Python subset `risk.py` uses."""

    def __init__(self, source: str) -> None:
        self.defs: dict[str, ast.FunctionDef] = {}
        self.consts: _State = {}
        self.raises: list[Any] = []  # path conditions that end in an escaping exception
        self.sinks = [self.raises]  # innermost last: where a `raise ValueError` currently lands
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
                    known = ast.unparse(node).startswith("Side = ")
                    _require(known, f"Unsupported: {ast.dump(node)}")

    def call(self, name: str, env: _State, path: list[Any] | None = None) -> tuple[Any, _State]:
        """Execute `name`; merge all returning paths into one (value, final `self` state)."""
        returns: list[tuple[Any, Any, _State]] = []
        try:
            falls = self.block(self.defs[name].body, env, path or [], returns)
            returns += [(z3.And(conds), None, state) for conds, state in falls]
            _, value, out = returns.pop()
            for cond, val, state in returns:
                value = _merge(cond, val, value)
                out = {k: _merge(cond, state[k], out[k]) for k in state.keys() & out.keys()}
        except (LookupError, TypeError, AttributeError, z3.Z3Exception) as exc:
            raise AssertionError(f"Unsupported construct in risk.py {name}: {exc!r}") from exc
        return value, {k: v for k, v in out.items() if k.startswith("self")}

    def block(
        self, body: list[ast.stmt], env: _State, path: list[Any], returns: list[Any]
    ) -> _Paths:
        """Execute `body`, record its returns and raises, and give back fall-through paths."""
        for i, stmt in enumerate(body, start=1):
            match stmt:
                case ast.Expr(value=ast.Constant()):
                    pass
                case ast.Assign(targets=[ast.Name() | ast.Attribute() as target], value=value):
                    env = env | {ast.unparse(target): self.expr(value, env, path)}
                case ast.Expr() if ast.unparse(stmt) == "self._timestamps.append(now_num)":
                    _require("now_num" not in env, "Unsupported: now_num rebound after _CLOCK")
                    env = env | {"self._timestamps": env["self._timestamps"] + 1}
                case ast.Return(value=ast.expr() as value):
                    returns.append((z3.And(path), self.expr(value, env, path), env))
                    return []
                case ast.Raise(exc=ast.Call(func=ast.Name(id="ValueError"))):
                    self.sinks[-1].append(z3.And(path))
                    return []
                case ast.If(test=test, body=then, orelse=other):
                    cond = z3.BoolSort().cast(self.expr(test, env, path))
                    falls: _Paths = []
                    for branch, taken in ((then, cond), (other, z3.Not(cond))):
                        if not z3.is_false(z3.simplify(taken)):
                            falls += self.block([*branch, *body[i:]], env, [*path, taken], returns)
                    return falls
                case ast.Try(
                    body=inner,
                    handlers=[ast.ExceptHandler(type=ast.expr() as kind, body=rescue)],
                    orelse=[],
                    finalbody=[],
                ) if ast.unparse(kind).strip("()") in _CAUGHT:
                    # The handler starts from the pre-`try` state: `inner` may only bind new names
                    nodes = [n for s in inner for n in ast.walk(s)]
                    names = [n for n in nodes if isinstance(n, ast.Name | ast.Attribute)]
                    stores = {ast.unparse(n) for n in names if isinstance(n.ctx, ast.Store)}
                    calls = [n for n in nodes if isinstance(n, ast.Expr)]
                    pure = stores.isdisjoint(env) and not calls
                    _require(pure, f"Unsupported state change in try: {ast.unparse(stmt)}")
                    caught: list[Any] = []
                    seen = len(returns)
                    self.sinks.append(caught)
                    falls = self.block(inner, env, path, returns)
                    self.sinks.pop()
                    if caught:  # a raise inside a callee does not narrow our path, so do it here
                        hit = z3.Or(caught)
                        missed = z3.Not(hit)
                        returns[seen:] = [(z3.And(c, missed), v, e) for c, v, e in returns[seen:]]
                        falls = [([*p, missed], e) for p, e in falls]
                        falls += self.block(rescue, env, [*path, hit], returns)
                    rest = body[i:]
                    return [f for p, e in falls for f in self.block(rest, e, p, returns)]
                case _:
                    raise AssertionError(f"Unsupported risk.py statement: {ast.unparse(stmt)}")
        return [(path, env)]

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
                _require({k: out[k] for k in state} == state, f"Property {attr} mutates state")
                return value
            case ast.UnaryOp(op=op, operand=arg) if isinstance(op, ast.USub | ast.Not):
                return -ev(arg) if isinstance(op, ast.USub) else z3.Not(ev(arg))
            case ast.BoolOp(op=op, values=values):  # each operand runs only if the last one let it
                is_or = isinstance(op, ast.Or)
                terms: list[Any] = []
                for operand in values:
                    reached = [*path, *(z3.Not(t) if is_or else t for t in terms)]
                    terms.append(z3.BoolSort().cast(self.expr(operand, env, reached)))
                return z3.Or(terms) if is_or else z3.And(terms)
            case ast.BinOp(left=left, op=ast.Div(), right=right):
                den = z3.RealSort().cast(ev(right))
                self.raises.append(z3.And(*path, den == 0))  # not a ValueError: always escapes
                return z3.RealSort().cast(ev(left)) / den
            case ast.BinOp(left=left, op=ast.FloorDiv(), right=right):
                den = z3.simplify(z3.IntSort().cast(ev(right)))
                _require(den.as_long() > 0, "Z3 Int division floors only for positive divisors")
                return z3.IntSort().cast(ev(left)) / den
            case ast.BinOp(left=left, op=op, right=right):
                return _OPS[type(op).__name__](ev(left), ev(right))
            case ast.Compare(left=left, ops=ops, comparators=rights):
                lhs = ev(left)
                links: list[Any] = []
                for link, right in zip(ops, rights, strict=True):
                    rhs = self.expr(right, env, [*path, *links])
                    links.append(z3.BoolSort().cast(_OPS[type(link).__name__](lhs, rhs)))
                    lhs = rhs
                return z3.And(links)
            case ast.IfExp(test=test, body=then, orelse=other):
                cond = z3.simplify(z3.BoolSort().cast(ev(test)))
                if z3.is_true(cond) or z3.is_false(cond):
                    return ev(then if z3.is_true(cond) else other)
                on_true = self.expr(then, env, [*path, cond])
                return z3.If(cond, on_true, self.expr(other, env, [*path, z3.Not(cond)]))
            case (
                ast.Call(func=ast.Attribute(value=arg, attr="is_finite"))
                | ast.Call(func=ast.Name(id="isinstance"), args=[arg, ast.Name(id="Decimal")])
            ):
                _require(z3.is_real(ev(arg)), f"Not a modelled Decimal: {ast.unparse(arg)}")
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
        _require(verdict == want, f"{label}: {verdict} (want {want}) for {violation}: {detail}")


def _bind(module: _Module, source: str | None, verify_sha256: bool) -> tuple[Any, str]:
    """Return the module and source under proof; when verifying, both must be the pinned kernel."""
    text = RISK_PATH.read_text(encoding="utf-8") if source is None else source
    target = module or risk
    if verify_sha256:
        digest = sha256(text.encode("utf-8")).hexdigest()
        _require(digest == EXPECTED_RISK_SHA256, f"risk.py SHA-256 mismatch: {digest}")
        try:
            loaded = inspect.getsource(target)
        except (OSError, TypeError):  # e.g. a module built in memory
            loaded = None
        _require(loaded == text, f"Module {target.__name__} is not the verified risk.py source")
        if module is None:
            origin = Path(inspect.getsourcefile(risk) or "").resolve()
            _require(origin == RISK_PATH.resolve(), f"Imported {origin}, not {RISK_PATH}")
            on_disk = RISK_PATH.read_text(encoding="utf-8")
            _require(on_disk == text, f"{RISK_PATH} is not the verified risk.py source")
    return target, text


def _live(want: Any, fn: Any, *args: Any, **kwargs: Any) -> None:
    try:
        got = fn(*args, **kwargs)
    except ValueError:
        got = ValueError
    _require(got == want, f"Live risk.py {fn.__qualname__}{args}{kwargs}: {got}, want {want}")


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
        # The kernel's final guard turns rounding bugs into refusals, so refute those as well
        # wherever one full tick fits the cap. The linear `cap == max_bps` slice runs first: cheap.
        inward = z3.And(desired > 0, desired < entry) if is_long else desired > entry
        step = z3.If(entry > 10_000 if is_long else entry >= 10_000, 100, 1)
        feasible = cap * entry >= step * 10_000
        given_refusal = [entry >= 2, cap >= 1, cap <= max_bps, feasible, inward]
        at_max = z3.And(cap == max_bps, raised)
        _refute(f"{label} spurious refusal", given_refusal, at_max, raised)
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
    """Prove the share count never exceeds the risk budget or the notional cap.

    This holds for exact `Real` arithmetic only. At the default 28-digit context the live `Decimal`
    quotient can round up to the next integer; that rounding, and NaN, are runtime-checked only.
    """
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
    _require(all(0 < size.__kwdefaults__[name] <= 1 for name in names[3:]), "Unsafe size defaults")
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
    _require(_same_code(clock, _CLOCK), "Unmodelled clock handling in try_consume")
    _require(_same_code(k.defs[f"{cls}._evict_expired"].body, _EVICT), "Unmodelled eviction")
    entry_ok, entry_after = k.call(f"{cls}.try_consume", state | {"is_exit": False})
    exit_ok, exit_after = k.call(f"{cls}.try_consume", state | {"is_exit": True})
    violations = (
        z3.Or(k.raises),
        reserve < 1,
        reserve < rpm * frac,
        entry_ok != (used < rpm - reserve),
        exit_ok != (used < rpm),
        entry_after["self._timestamps"] != used + z3.If(entry_ok, 1, 0),
        exit_after["self._timestamps"] != used + z3.If(exit_ok, 1, 0),
    )
    _refute(cls, [ok, used >= 0], *violations)
    _live(ValueError, mod.ProtectiveExitRateBudget, 200, Decimal("0.0999"))
    for max_rpm, want in ((1, 1), (7, 1), (15, 2), (200, 20), (1000, 100), (3000, 300)):
        budget = mod.ProtectiveExitRateBudget(max_rpm)
        entries = sum(budget.try_consume(0.0, is_exit=False) for _ in range(max_rpm))
        exits = sum(budget.try_consume(59.9, is_exit=True) for _ in range(max_rpm))
        slots = (budget.exit_reserve_rpm, entries, exits, budget.try_consume(60.0, is_exit=True))
        expected = (want, max_rpm - want, want, max_rpm > want)
        _require(slots == expected, f"Live {max_rpm} RPM: {slots}, want {expected}")
    # Fractional clock: a slot used at 0.5 s is held at 60.0 and freed at 60.5 (exact in binary).
    budget = mod.ProtectiveExitRateBudget(2)
    _live(True, budget.try_consume, 0.5, is_exit=True)
    _live(False, budget.try_consume, 60.0, is_exit=False)
    _live(True, budget.try_consume, 60.5, is_exit=False)
    return {"exit_reserve_10pct": "UNSAT"}


def prove_drawdown_fuse_invariant(
    *, risk_module: _Module = None, risk_source: str | None = None, verify_sha256: bool = True
) -> dict[str, str]:
    """Prove the fuse trips exactly on breach and stays latched, also when restored as tripped."""
    mod, source = _bind(risk_module, risk_source, verify_sha256)
    k, cls = _RiskAst(source), "DailyDrawdownBreaker"
    start, cap, *pnl = z3.Reals("start_equity max_drawdown_pct r0 u0 r1 u1 r2 u2")
    init_tripped = z3.Bool("init_tripped")
    env = {"self": cls, "self.start_equity": start, "self.max_drawdown_pct": cap}
    env |= {"self.realized_pnl": pnl[0], "self.unrealized_pnl": pnl[1]}
    env |= {"self.tripped": init_tripped}
    _, state = k.call(f"{cls}.__post_init__", env)
    ok = z3.And(start > 0, cap > 0, cap <= k.consts["DAILY_DRAWDOWN_BREAKER_PCT"])
    _refute(f"{cls} validation", [], z3.Or(k.raises) == ok)
    update = f"{cls}.update"
    allow_1, state = k.call(update, state | {"realized_pnl": pnl[2], "unrealized_pnl": pnl[3]})
    tripped_1 = state["self.tripped"]
    allow_2, state = k.call(update, state | {"realized_pnl": pnl[4], "unrealized_pnl": pnl[5]})
    # Called before `k.raises` is read, state kept: allow_entry must neither raise nor unlatch.
    allow_entry, state = k.call(f"{cls}.allow_entry", state)
    tripped_2 = state["self.tripped"]
    breach = [init_tripped, *(-(pnl[i] + pnl[i + 1]) >= cap * start for i in (0, 2, 4))]
    violations = (
        z3.Or(k.raises),
        z3.And(breach[2], allow_1),
        z3.Not(z3.Implies(init_tripped, tripped_1)),
        z3.Not(z3.Implies(tripped_1, tripped_2)),
        allow_2 != z3.Not(tripped_2),
        allow_entry != z3.Not(tripped_2),
        tripped_2 != z3.Or(breach),
    )
    _refute(cls, [ok], *violations)
    _live(ValueError, mod.DailyDrawdownBreaker, Decimal(1), Decimal("0.0151"))
    restored = mod.DailyDrawdownBreaker(Decimal(100_000), tripped=True)
    _live(False, restored.update, realized_pnl=Decimal(0))
    _live(False, restored.allow_entry)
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
        "mode": "verified" if verify_sha256 else "unverified_solver_probe",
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
