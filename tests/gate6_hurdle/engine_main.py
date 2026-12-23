"""The main engine (method, section 5.1): tilted losses, and one normal integrated exactly."""

import math

import numpy as np
from numba import njit
from scipy.stats import norm

from gate6_hurdle.model import (
    SIGMA,
    Cell,
    Estimate,
    chance_of_one,
    loss_share,
    max_lag,
    next_noise,
    without_noise,
)

SHARES = np.array([0.05, 0.30, 0.40, 0.25])  # untilted, then the three tilts
AIMS = (1.15, 0.90, 0.60)


@njit
def _tilted_chance(previous, q, rho, ratio):
    one = chance_of_one(previous, q, rho) * ratio
    return one / (one + 1.0 - chance_of_one(previous, q, rho))


@njit
def _backward(active, q, rho, tilt, ratio, log_z):
    """Fill ratio[t, j] = b_t(loss) / b_t(win) of the backward filter and log Z, for each tilt."""
    factor = np.exp(-tilt)
    after_win, after_loss = chance_of_one(0, q, rho), chance_of_one(1, q, rho)
    scale, ahead = np.ones(tilt.size), np.ones(tilt.size)
    log_z[:] = 0.0
    for t in range(active.size - 1, -1, -1):
        first = q if t == 0 else after_win
        for j in range(tilt.size):
            one = ahead[j] * factor[j] if active[t] else ahead[j]
            win = 1.0 + first * (one - 1.0)
            ahead[j] = (1.0 + after_loss * (one - 1.0)) / win
            scale[j] *= win
            ratio[t, j] = one
        if t % 64 == 0:
            log_z += np.log(scale)
            scale[:] = 1.0


@njit
def _loss_rate(n, q, rho, tilt):
    """-d log Z / (n d tilt) with every day active: the tilted mean share of losses."""
    ratio = np.empty((n, 1))
    _backward(np.ones(n, np.int8), q, rho, np.array([tilt]), ratio, np.empty(1))
    p = _tilted_chance(-1, q, rho, ratio[0, 0])
    total = p
    for t in range(1, n):
        after_win = _tilted_chance(0, q, rho, ratio[t, 0])
        p = after_win + p * (_tilted_chance(1, q, rho, ratio[t, 0]) - after_win)
        total += p
    return total / n


def tilts(cell: Cell, h: float) -> np.ndarray:
    """No tilt, then three whose loss shares lie around the share that reaches the hurdle."""
    q, m = loss_share(cell), max(2.0, cell.n * (1.0 - cell.z))
    a, b, c = 1.0 + h * h / m, 2.0 * m * q + h * h, (m * q) ** 2
    share = (b - math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a) / m
    found = np.zeros(4)
    for j, aim in enumerate(AIMS, 1):
        target = min(max(aim * share, 0.20 / m), q)
        low, high = 0.0, 60.0
        for _ in range(60):
            middle = 0.5 * (low + high)
            if _loss_rate(cell.n, q, cell.rho, middle) > target:
                low = middle
            else:
                high = middle
        found[j] = 0.0 if target >= q else 0.5 * (low + high)
    return found


@njit
def _draw_active(rng, cell, active):
    count, state = 0, -1
    for t in range(cell.n):
        state = int(rng.random() < chance_of_one(state, 1.0 - cell.z, cell.rho))
        active[t] = state
        count += state
    return count


@njit
def _draw_losses(rng, cell, active, tilt, ratio, log_z, loss):
    """Draw the losses from the mixture of tilts; return the weight that makes it exact."""
    pick, u = 0, rng.random()
    while pick < 3 and u >= SHARES[pick]:
        u -= SHARES[pick]
        pick += 1
    state, k, mixture = -1, 0, 0.0
    for t in range(cell.n):
        state = int(
            rng.random() < _tilted_chance(state, loss_share(cell), cell.rho, ratio[t, pick])
        )
        loss[t] = state
        k += state * active[t]
    for j in range(4):
        mixture += SHARES[j] * math.exp(-tilt[j] * k - log_z[j])
    return 1.0 / mixture


@njit
def _split_noise(rng, cell, active, loss, noise, s, a, b):
    """Draw the noise and take one normal W out of it: residual_t = a_t + b_t W for each day.

    Returns c0 and c1 of n * mean = c0 + c1 W. How large a day's results are enters the main
    engine here and only here.
    """
    n, rho = cell.n, cell.rho
    # s_i = sum over active j of rho^|i - j|, by a forward and a backward pass.
    run, e = 0.0, 0.0
    for t in range(n):
        shock = rng.standard_normal()
        e = shock if t == 0 else next_noise(e, shock, rho)
        noise[t] = e
        run = rho * run + active[t]
        s[t] = run
    run = 0.0
    for t in range(n - 2, -1, -1):
        run = rho * (run + active[t + 1])
        s[t] += run
    var = noise_sum = result_sum = 0.0
    for t in range(n):
        if active[t]:
            var += s[t]
            noise_sum += noise[t]
            result_sum += without_noise(loss[t], cell.R)
    root = math.sqrt(var)  # m * sqrt(v) in the text
    w, mean = noise_sum / root, result_sum / n
    for t in range(n):
        a[t], b[t] = -mean, -SIGMA * root / n
        if active[t]:
            g = s[t] / root
            a[t] += without_noise(loss[t], cell.R) + SIGMA * (noise[t] - g * w)
            b[t] += SIGMA * g
    return result_sum, SIGMA * root


@njit
def _bartlett(a, b, n, lag):
    """Q0, Q1, Q2: Bartlett sums as products of moving sums of lag + 1 days, over lag + 1."""
    q0 = q1 = q2 = move_a = move_b = 0.0
    for t in range(n + lag):
        if t < n:
            move_a += a[t]
            move_b += b[t]
        if t > lag:
            move_a -= a[t - lag - 1]
            move_b -= b[t - lag - 1]
        q0 += move_a * move_a
        q1 += move_a * move_b
        q2 += move_b * move_b
    return q0 / (lag + 1), q1 / (lag + 1), q2 / (lag + 1)


@njit
def _paths(rng, cell, lag, tilt, out, first):
    """Per draw: weight, c0, c1, Q0, Q1, Q2. ``first`` receives a and b of the first draw."""
    n = cell.n
    active, loss = np.ones(n, np.int8), np.empty(n, np.int8)
    noise, s, a, b = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    ratio, log_z = np.empty((n, 4)), np.empty(4)
    for i in range(out.shape[0]):
        days = _draw_active(rng, cell, active) if cell.z > 0.0 else n
        if days <= 1:
            continue  # the t-value of a single active day is about 1; the weight stays 0
        if cell.z > 0.0 or i == 0:
            _backward(active, loss_share(cell), cell.rho, tilt, ratio, log_z)
        out[i, 0] = _draw_losses(rng, cell, active, tilt, ratio, log_z, loss)
        out[i, 1], out[i, 2] = _split_noise(rng, cell, active, loss, noise, s, a, b)
        out[i, 3], out[i, 4], out[i, 5] = _bartlett(a, b, n, lag)
        if i == 0:
            first[0], first[1] = a, b


def draw_paths(cell: Cell, h: float, draws: int, seed: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Draw paths aimed at hurdle ``h``; their coefficients serve any hurdle near it."""
    out, first = np.zeros((draws, 6)), np.zeros((2, cell.n))
    _paths(np.random.default_rng(seed), cell, max_lag(cell.n), tilts(cell, h), out, first)
    return out, first


def chance_given_path(paths: np.ndarray, h: float) -> np.ndarray:
    """P(t-value >= h | path) over the one normal W that is left, exactly."""
    _, c0, c1, q0, q1, q2 = paths[paths[:, 0] > 0.0].T
    a, b, c = c1 * c1 - h * h * q2, c0 * c1 - h * h * q1, c0 * c0 - h * h * q0
    square = b * b - a * c
    with np.errstate(divide="ignore", invalid="ignore"):
        # The sum is never positive at W = -c0/c1, where the mean is zero, so for a >= 0 only
        # the upper root counts and for a < 0 the stretch between the roots, if it lies above.
        pivot = -(b + np.copysign(np.sqrt(np.maximum(square, 0.0)), b))
        one, two = pivot / a, c / pivot
        low, high = np.fmin(one, two), np.fmax(one, two)
        between = np.where((square > 0.0) & (low > -c0 / c1), norm.sf(low) - norm.sf(high), 0.0)
    chance = np.zeros(len(paths))
    chance[paths[:, 0] > 0.0] = np.where(a >= 0.0, norm.sf(high), between)
    return chance


def tail(cell: Cell, h: float, draws: int, seed: list[int]) -> Estimate:
    """Chance that the t-value of a made-up sample reaches ``h``."""
    paths, _ = draw_paths(cell, h, draws, seed)
    values = paths[:, 0] * chance_given_path(paths, h)
    squares = float(np.sum(values * values))
    ess = float(np.sum(values)) ** 2 / squares if squares > 0.0 else 0.0
    return Estimate(float(values.mean()), float(values.std(ddof=1) / math.sqrt(draws)), ess)


def find(cell: Cell, level: float, start: float, draws: int, seed: list[int]) -> float:
    """Hurdle at which the chance equals ``level``: aimed at ``start``, then at the first find."""
    h = start
    for step in range(2):
        paths, _ = draw_paths(cell, h, draws, [*seed, step])
        low, high = 0.0, 1000.0
        while high - low > 1e-4:
            h = 0.5 * (low + high)
            if np.mean(paths[:, 0] * chance_given_path(paths, h)) > level:
                low = h
            else:
                high = h
    return h
