"""The grid, the stages and the receipt (method, sections 4 and 6.1)."""

import hashlib
import importlib.metadata
import json
import math
import os
import platform
from collections.abc import Callable, Iterable
from enum import StrEnum
from itertools import count, starmap
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from gate6_hurdle import METHOD, engine_main, engine_second
from gate6_hurdle.model import FAMILY_LEVEL, Cell, Estimate, max_lag, no_loss_chance

HERE = Path(__file__).parent
GRID_SHARE = 0.95  # of the level, for every point of the grid
DENSE_DAYS = 20  # either side of the worst point, against the whole level
ERROR_CHANCE = 0.01  # shared by all points that are tested together
CUSHION, STEP_CENTS = 0.02, 1
FIND_DRAWS, PROOF_DRAWS = 4_000, 30_000
MAX_ROUNDS = 100


class Code(StrEnum):
    """Every reason for which this command gives a receipt without a hurdle."""

    METHOD_UNREGISTERED = "GATE6_METHOD_UNREGISTERED"
    NO_SOURCED_GAP = "GATE6_NO_SOURCED_GAP_ASSUMPTION"
    ZERO_LOSS = "GATE6_REFUSED_ZERO_LOSS_SAMPLE_RATE"
    ENGINES_DISAGREE = "GATE6_ENGINES_DISAGREE"


class Stage(StrEnum):
    """A stage seeds its draws with (seed, place in this list, round, point)."""

    FIND = "find"
    GRID = "grid"
    DENSE = "dense"
    SECOND = "second"


class Engines(NamedTuple):
    find: Callable[..., float] = engine_main.find
    tail: Callable[..., Estimate] = engine_main.tail
    second: Callable[..., Estimate] = engine_second.tail


class Registration(NamedTuple):
    """The fields of the registration file; every range is [smallest, largest]."""

    unit: str
    n: tuple[int, int]
    R: tuple[float, float]
    z: tuple[float, float]
    rho_day: tuple[float, float]
    largest_loss: float
    K: int
    seed: int
    largest_loss_source: str | None = None
    rho_day_source: str | None = None
    mood_correlation: tuple[float, float] | None = None
    mood_days: tuple[float, float] | None = None
    mood_source: str | None = None


def read_registration(text: str) -> Registration:
    """Read the file; ValueError where it is malformed, which is not a refusal."""

    def not_a_number(name: str) -> float:
        raise ValueError(f"{name} is not a number")

    raw: dict[str, Any] = json.loads(text, parse_constant=not_a_number)
    try:
        fields: dict[str, Any] = {k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()}
        reg = Registration(**fields)
        moods = [m for m in (reg.mood_correlation, reg.mood_days) if m is not None]
        ranges = [(*reg.n, 2, math.inf), (*reg.R, 5e-324, math.inf), (*reg.z, 0, 1)]
        ranges += [(*reg.rho_day, 0, 1), *((*mood, 0, math.inf) for mood in moods)]
        sound = all(least <= low <= high < limit for low, high, least, limit in ranges)
        whole = all(type(v) is int for v in (*reg.n, reg.K, reg.seed))
        sound = sound and whole and reg.K >= 1 and reg.seed >= 0
        sound = sound and 0 < reg.largest_loss < math.inf
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"malformed registration: {error}") from error
    if not sound:
        raise ValueError("malformed registration: a figure or a range is out of bounds")
    return reg


def refusal(reg: Registration) -> tuple[Code, str] | None:
    """Stage 0 and what has to be registered before it."""
    if reg.unit != "trading_day":
        return Code.METHOD_UNREGISTERED, f"unit {reg.unit!r}: only trading_day has a method"
    if reg.rho_day[1] == 0 and not reg.rho_day_source:
        return Code.METHOD_UNREGISTERED, "rho_day of zero has no source"
    if reg.mood_correlation is None or reg.mood_days is None:
        return Code.METHOD_UNREGISTERED, "mood_correlation or mood_days is missing"
    if reg.mood_correlation[1] > 0 or reg.mood_days[1] > 0:
        return Code.METHOD_UNREGISTERED, "moods above zero: no engine can handle them"
    if not reg.mood_source:
        return Code.METHOD_UNREGISTERED, "moods of zero have no source"
    if not reg.largest_loss_source:
        return Code.NO_SOURCED_GAP, "the largest loss has no source"
    chance = no_loss_chance(Cell(reg.n[0], reg.R[1], reg.z[1], reg.rho_day[1]))
    level = FAMILY_LEVEL / reg.K
    if chance >= level:
        return Code.ZERO_LOSS, f"{chance:.6e} is {chance / level:.3f} times the level"
    return None


def days_until_tolerated(k: int, R: float, z: float, h: float) -> float:
    """n_root(k): the days from which a sample with k full losses reaches the hurdle h."""
    q = 1.0 / (1.0 + R)

    def short_by(share: float) -> float:
        return math.sqrt(k) * (q - share) - h * share * math.sqrt(1.0 - share)

    return k / brentq(short_by, 0.0, q, xtol=1e-15) / (1.0 - z)


def n_grid(n_min: int, n_max: int, R: float, z: float, hurdles: Iterable[float]) -> list[int]:
    points = {n_min, n_max}
    points |= {n for n in range(n_min + 1, n_max + 1) if max_lag(n) != max_lag(n - 1)}
    edge = float(n_min)
    for h in hurdles:
        for k in count(1):
            root = days_until_tolerated(k, R, z, h)
            if root > n_max:
                break
            if root >= n_min:
                points |= {max(n_min, round(share * root)) for share in (0.94, 0.97, 1.0)}
        edge = max(edge, min(n_max, days_until_tolerated(25, R, z, h)))
    n = n_min
    while n < edge:  # up to 25 losses no gap is wider than this
        n = min(math.ceil(edge), n + max(1, min(10, n // 20)))
        points.add(n)
    if edge < n_max:
        points |= {round(v) for v in np.geomspace(edge, n_max, 7)[1:-1]}
    return sorted(points)


def _spread(low: float, high: float, parts: int, space=np.linspace) -> list[float]:
    """``parts`` equal steps from low to high, with both ends exact and every value a float."""
    if low == high:
        return [float(low)]
    return [float(low), *(float(v) for v in space(low, high, parts + 1)[1:-1]), float(high)]


def grid(reg: Registration, hurdles: Iterable[float]) -> list[Cell]:
    """Section 4; the persistence always starts at zero, whatever its registered smallest."""
    (r0, r1), (z0, z1), rho = reg.R, reg.z, reg.rho_day[1]
    hurdles = list(hurdles)
    return [
        Cell(n, R, z, day)
        for R in _spread(r0, r1, 4 if r1 / r0 > 1.5 else 1, np.geomspace)
        for z in _spread(z0, z1, 4 if z1 - z0 >= 0.20 else 2)
        for n in n_grid(*reg.n, R, z, hurdles)
        for day in _spread(0.0, rho, 2 if rho <= 0.30 else 4)
    ]


def _cents_up(h: float) -> int:
    return math.ceil(round(h * 100.0, 6))


def certify(
    reg: Registration, engines: Engines | None = None, spread: Callable[..., Any] = starmap
) -> dict[str, Any]:
    """Stages 0, A, B and C; ``spread`` maps a function over the points, in their order."""
    engines = engines or Engines()
    refused = refusal(reg)
    if refused:
        return {"h_gate6": None, "reason": refused[0], "detail": refused[1]}
    level = FAMILY_LEVEL / reg.K
    h_normal = float(norm.isf(level))
    floor = _cents_up(h_normal)

    def seed(stage: Stage, turn: int, point: int = 0) -> list[int]:
        return [reg.seed, list(Stage).index(stage), turn, point]

    def estimate(cells: list[Cell], h: float, stage: Stage, turn: int):
        """Every estimate, its upper bound for all cells together, and the place of the worst."""
        jobs = [(c, h, PROOF_DRAWS, seed(stage, turn, i)) for i, c in enumerate(cells)]
        found = list(spread(engines.tail, jobs))
        width = float(norm.isf(ERROR_CHANCE / len(cells)))
        bounds = [e.p + width * e.se for e in found]
        return found, bounds, int(np.argmax(bounds))

    # Stage A: a candidate. Its draws are never used again.
    cells = grid(reg, [h_normal])
    jobs = [
        (c, GRID_SHARE * level, h_normal, FIND_DRAWS, seed(Stage.FIND, 0, i))
        for i, c in enumerate(cells)
    ]
    finds = list(spread(engines.find, jobs))
    top = int(np.argmax(finds))
    cents = floor if finds[top] <= floor / 100 else _cents_up(finds[top] + CUSHION)
    found = {
        "seed": seed(Stage.FIND, 0)[:3],
        "points": len(cells),
        "draws": FIND_DRAWS,
        "cushion": CUSHION,
        "h_find": finds[top],
        "at": cells[top],
    }

    rounds: list[dict[str, Any]] = []
    for turn in range(MAX_ROUNDS):
        h = (cents + turn * STEP_CENTS) / 100
        # Stage B1: the whole grid with fresh draws, against 0.95 of the level.
        cells = grid(reg, [h_normal, h])
        table, bounds, worst = estimate(cells, h, Stage.GRID, turn)
        star = cells[worst]
        step = {
            "h": h,
            "grid_seed": seed(Stage.GRID, turn)[:3],
            "points": len(cells),
            "worst": star,
            "worst_estimate": table[worst],
            "worst_bound_of_level": bounds[worst] / level,
        }
        rounds.append(step)
        if bounds[worst] > GRID_SHARE * level:
            continue
        # Stage B2: every day count around the worst point, against the whole level.
        days = range(max(reg.n[0], star.n - DENSE_DAYS), min(reg.n[1], star.n + DENSE_DAYS) + 1)
        dense, bounds, worst = estimate([star._replace(n=n) for n in days], h, Stage.DENSE, turn)
        step["dense_seed"] = seed(Stage.DENSE, turn)[:3]
        step["dense_worst_n"] = days[worst]
        step["dense_worst_bound_of_level"] = bounds[worst] / level
        if bounds[worst] > level:
            continue
        # Stage C: the second engine at the worst point, beside the fresh figure of B2 there.
        first = dense[days.index(star.n)]
        other = engines.second(star, h, seed(Stage.SECOND, turn)[:3])
        apart = abs(first.p - other.p) / math.hypot(first.se, other.se)
        step["second_seed"] = seed(Stage.SECOND, turn)[:3]
        step["engines"] = {"main": first, "second": other, "standard_errors_apart": apart}
        if other.p + 2.0 * other.se > level:
            continue
        agree = apart <= 2.5
        return {
            "h_gate6": h if agree else None,
            "reason": None if agree else Code.ENGINES_DISAGREE,
            "detail": None if agree else f"{apart:.2f} standard errors apart at h = {h}",
            "level_per_trial": level,
            "h_normal": h_normal,
            "h_floor": floor / 100,
            "draws": PROOF_DRAWS,
            "stage_a": found,
            "rounds": rounds,
            "grid_columns": [*Cell._fields, *Estimate._fields],
            "grid": [[*c, *e] for c, e in zip(cells, table, strict=True)],
            "dense": [[n, *e] for n, e in zip(days, dense, strict=True)],
        }
    raise RuntimeError(f"no hurdle after {MAX_ROUNDS} rounds")


def receipt(reg: Registration, result: dict[str, Any]) -> bytes:
    """The same registration on the same code gives the same bytes: no time, host or path."""
    lock = HERE.parents[1] / "uv.lock"
    files = [*sorted(HERE.glob("*.py")), lock]
    body = {
        "schema": "noesis.gate6-hurdle.v1",
        "registration": reg._asdict(),
        "method": METHOD,
        "note": "The method isn't registered: this hurdle counts for no study. Moods that last "
        "for weeks are taken as zero on the source that the registration names.",
        **result,
        "sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
        "versions": {"python": platform.python_version()}
        | {p: importlib.metadata.version(p) for p in ("numba", "numpy", "scipy", "statsmodels")},
    }
    return (json.dumps(body, allow_nan=False, indent=1) + "\n").encode()


def write_sealed(path: Path, data: bytes) -> None:
    """Write once, for the owner only: a sealed receipt is never written over."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(data)
