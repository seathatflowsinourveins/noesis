"""The second engine (method, section 5.2): subset simulation on the raw t-value.

It shares the definition of the days and the t-value with the main engine and nothing else.
"""

import math

import numpy as np
from numba import njit

from gate6_hurdle.model import (
    Cell,
    Estimate,
    chance_of_one,
    day_result,
    hac_t,
    loss_share,
    max_lag,
    next_noise,
)

REPLICATES, POPULATION, KEEP, STEPS = 5, 4000, 800, 8


@njit
def _bridge(rng, states, start, stop, share, rho):
    """Redraw states[start:stop] of the two-state chain exactly, given both neighbours."""
    previous = states[start - 1] if start > 0 else -1
    for t in range(start, stop):
        one = chance_of_one(previous, share, rho)
        zero = 1.0 - one
        if stop < states.size:
            stays = rho ** (stop - t)
            onward = chance_of_one(1, share, stays), chance_of_one(0, share, stays)
            if states[stop]:
                one, zero = one * onward[0], zero * onward[1]
            else:
                one, zero = one * (1.0 - onward[0]), zero * (1.0 - onward[1])
        previous = int(rng.random() * (one + zero) < one)
        states[t] = previous


@njit
def _t_value(cell, lag, active, loss, shocks, x):
    noise = shocks[0]
    for t in range(cell.n):
        if t > 0:
            noise = next_noise(noise, shocks[t], cell.rho)
        x[t] = day_result(active[t], loss[t], noise, cell.R)
    return hac_t(x, lag)


@njit
def _advance(rng, cell, lag, active, loss, shocks, t_values, bar, block, beta, steps):
    """Move every chain ``steps`` times inside {t-value >= bar}; return the accepted share."""
    n, taken = cell.n, 0
    x, new_shocks = np.empty(n), np.empty(n)
    for i in range(t_values.size):
        for _ in range(steps):
            new_active, new_loss = active[i].copy(), loss[i].copy()
            start = rng.integers(0, n - block + 1)
            _bridge(rng, new_loss, start, start + block, loss_share(cell), cell.rho)
            if cell.z > 0.0:
                start = rng.integers(0, n - block + 1)
                _bridge(rng, new_active, start, start + block, 1.0 - cell.z, cell.rho)
            for t in range(n):
                fresh = rng.standard_normal()
                new_shocks[t] = math.sqrt(1.0 - beta * beta) * shocks[i, t] + beta * fresh
            value = _t_value(cell, lag, new_active, new_loss, new_shocks, x)
            if value >= bar:
                active[i], loss[i], shocks[i] = new_active, new_loss, new_shocks
                t_values[i] = value
                taken += 1
    return taken / (t_values.size * steps)


def _replicate(cell: Cell, h: float, rng: np.random.Generator) -> float:
    n, lag = cell.n, max_lag(cell.n)
    active, loss = np.ones((2, POPULATION, n), np.int8)
    shocks, t_values = np.zeros((POPULATION, n)), np.zeros(POPULATION)
    # With the whole series as the block and beta = 1 a step is a draw from the definition.
    _advance(rng, cell, lag, active, loss, shocks, t_values, -math.inf, n, 1.0, 1)
    block, beta, chance = max(2, int(0.15 * n)), 0.6, 1.0
    for _ in range(100):
        best = np.argsort(-t_values, kind="stable")[:KEEP]
        bar = float(t_values[best[-1]])
        if bar >= h:
            return chance * float(np.mean(t_values >= h))
        chance *= KEEP / POPULATION
        copies = np.repeat(best, POPULATION // KEEP)
        active, loss, shocks = active[copies], loss[copies], shocks[copies]
        t_values = t_values[copies]
        taken = _advance(rng, cell, lag, active, loss, shocks, t_values, bar, block, beta, STEPS)
        if not 0.25 <= taken <= 0.55:
            change = 0.7 if taken < 0.25 else 1.3
            block, beta = min(n, max(2, round(block * change))), min(1.0, beta * change)
    raise RuntimeError(f"the second engine did not reach {h} for {cell}")


def tail(cell: Cell, h: float, seed: list[int]) -> Estimate:
    """Mean of the replicates, with the standard error taken between them."""
    runs = [_replicate(cell, h, np.random.default_rng([*seed, r])) for r in range(REPLICATES)]
    return Estimate(
        float(np.mean(runs)), float(np.std(runs, ddof=1) / math.sqrt(REPLICATES)), REPLICATES
    )
