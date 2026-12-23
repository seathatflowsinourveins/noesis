"""The made-up days and the t-value (method, sections 1 to 2.3): all that both engines share.

A day is made in ``fill_days`` and ``day_result``, and the main engine takes the same day apart in
``_split_noise``. A further hidden series changes these places and the two draws of the losses; the
stages and the receipt only pass a cell on.
"""

import math
from typing import NamedTuple

import numpy as np
from numba import njit

SIGMA = 0.2
FAMILY_LEVEL = 0.00135


class Cell(NamedTuple):
    """One point of the grid: days, largest loss over average win, flat share, persistence."""

    n: int
    R: float
    z: float
    rho: float


class Estimate(NamedTuple):
    """A chance with its standard error; ``ess`` counts hits for the plain simulation."""

    p: float
    se: float
    ess: float


def max_lag(n: int) -> int:
    """Newey-West lag exactly as src/tier0_sota/research.py computes it."""
    return max(1, int(4 * (n / 100.0) ** (2.0 / 9.0)))


@njit
def loss_share(cell):
    return 1.0 / (1.0 + cell.R)


@njit
def chance_of_one(previous, share, rho):
    """P(state = 1 | previous state) of the two-state chain; previous < 0 is the first day."""
    if previous < 0:
        return share
    return rho * previous + (1.0 - rho) * share


@njit
def next_noise(previous, shock, rho):
    return rho * previous + math.sqrt(1.0 - rho * rho) * shock


@njit
def without_noise(loss, R):
    return -R if loss else 1.0


@njit
def day_result(active, loss, noise, R):
    return without_noise(loss, R) + SIGMA * noise if active else 0.0


@njit
def fill_days(rng, cell, x):
    """Draw one series of daily results from the definition in section 2.1."""
    active = loss = -1
    noise = 0.0
    q = loss_share(cell)
    for t in range(cell.n):
        active = int(rng.random() < chance_of_one(active, 1.0 - cell.z, cell.rho))
        loss = int(rng.random() < chance_of_one(loss, q, cell.rho))
        shock = rng.standard_normal()
        noise = shock if t == 0 else next_noise(noise, shock, cell.rho)
        x[t] = day_result(active, loss, noise, cell.R)


@njit
def hac_t(x, lag):
    """Mean over its Bartlett HAC error; minus infinity when nothing varies."""
    n = x.size
    mean = x.sum() / n
    total = 0.0
    for t in range(n):
        lagged = 0.0
        for back in range(1, min(lag, t) + 1):
            lagged += (1.0 - back / (lag + 1.0)) * (x[t - back] - mean)
        total += (x[t] - mean) * (x[t] - mean + 2.0 * lagged)
    return n * mean / math.sqrt(total) if total > 0.0 else -math.inf


@njit
def _count_hits(rng, cell, lag, h, draws):
    x = np.empty(cell.n)
    hits = 0
    for _ in range(draws):
        fill_days(rng, cell, x)
        hits += hac_t(x, lag) >= h
    return hits


def plain(cell: Cell, h: float, draws: int, seed: list[int]) -> Estimate:
    """Plain simulation: the share of made-up samples whose t-value reaches the hurdle."""
    hits = _count_hits(np.random.default_rng(seed), cell, max_lag(cell.n), h, draws)
    p = hits / draws
    return Estimate(p, math.sqrt(p * (1.0 - p) / draws), float(hits))


def no_loss_chance(cell: Cell) -> float:
    """Exact chance of at least one active day and no full loss on any of them (section 2.3)."""
    z, rho, q = cell.z, cell.rho, loss_share(cell)

    def chain(share: float) -> np.ndarray:
        return rho * np.eye(2) + (1.0 - rho) * np.array([[1.0 - share, share]] * 2)

    without_loss = np.kron(chain(1.0 - z), chain(q))[:3, :3]
    start = np.array([z * (1.0 - q), z * q, (1.0 - z) * (1.0 - q)])
    chance = start @ np.linalg.matrix_power(without_loss, cell.n - 1) @ np.ones(3)
    return float(chance - z * (rho + (1.0 - rho) * z) ** (cell.n - 1))
