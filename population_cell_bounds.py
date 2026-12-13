"""Enclose the continuum activation barrier of the capped neural population.

NumPy proposes cellwise momentum brackets and edge ratios from the archived fit.
All final sign tests, endpoint checks and integrals use exact rational arithmetic.
Run from any directory with the reproducibility archive extracted in full.
"""
import json
from fractions import Fraction
from functools import lru_cache
from math import ceil, floor
from pathlib import Path

import numpy as np

from hybrid_neuron_test import PopulationMLP
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
CAP = 10
WEIGHT_J = Fraction(23, 20)
A_LO, A_HI = Fraction("0.05040715"), Fraction("0.05040716")
S_LO, S_HI = Fraction("0.88069906"), Fraction("0.88069907")
P_MAX = 0.68


@lru_cache(maxsize=None)
def rate_bounds(x):
    """Rational enclosure of 2/(1+exp(4(1-x))) on the interval used here."""
    t = 4 * (1 - x)
    if not 0 <= t < 4:
        raise ValueError("Taylor bound requires 0 <= t < 4")
    term = total = Fraction(1)
    for k in range(1, 35):
        term *= t / k
        total += term
    first_omitted = term * t / 35
    upper_exp = total + first_omitted / (1 - t / 36)
    scale = 10**18
    low = floor(scale * 2 / (1 + upper_exp))
    high = ceil(scale * 2 / (1 + total))
    return Fraction(low, scale), Fraction(high, scale)


@lru_cache(maxsize=None)
def moments(rate):
    weights = [Fraction(1)]
    for n in range(1, CAP + 1):
        weights.append(weights[-1] * rate / n)
    mass = sum(weights)
    return tuple(sum(n**power * w for n, w in enumerate(weights)) / mass
                 for power in (1, 2))


def mean_drift(x):
    # Both moments increase with the exponential-family parameter log(rate).
    f_low, f_high = rate_bounds(x)
    return WEIGHT_J * moments(f_low)[0] - x, WEIGHT_J * moments(f_high)[0] - x


def drift_derivative(left, right):
    rate_low = rate_bounds(left)[0]
    rate_high = rate_bounds(right)[1]
    mean_low, second_low = moments(rate_low)
    mean_high, second_high = moments(rate_high)
    var_low = max(0, second_low - mean_high**2)
    var_high = second_high - mean_low**2
    return (WEIGHT_J * 4 * (1 - rate_high / 2) * var_low - 1,
            WEIGHT_J * 4 * (1 - rate_low / 2) * var_high - 1)


def check_drift(edges):
    rest_crosses = mean_drift(A_LO)[0] > 0 and mean_drift(A_HI)[1] < 0
    saddle_crosses = mean_drift(S_LO)[1] < 0 and mean_drift(S_HI)[0] > 0
    if not (rest_crosses and saddle_crosses):
        raise ArithmeticError("Drift does not change sign in the endpoint brackets")
    if drift_derivative(A_LO, A_HI)[1] >= 0 or drift_derivative(S_LO, S_HI)[0] <= 0:
        raise ArithmeticError("Drift monotonicity not verified in an endpoint bracket")
    for left, right in zip(edges[1:-2], edges[2:-1]):
        if WEIGHT_J * moments(rate_bounds(right)[1])[0] < left:
            continue
        d_low, d_high = drift_derivative(left, right)
        if d_high < 0 and mean_drift(left)[1] < 0:
            continue
        if d_low > 0 and mean_drift(right)[1] < 0:
            continue
        raise ArithmeticError("Interior drift not bounded below zero on cell")


def propose(edges, net):
    """Choose test momenta and positive vectors using ordinary floating point."""
    coord = np.array([float(x) for x in edges])
    rates = 2 / (1 + np.exp(4 * (1 - coord)))
    xl, xr = coord[:-1], coord[1:]
    modes = np.arange(CAP + 1)
    model = PopulationMLP.from_archive(net)
    midpoint = (xl + xr) / 2

    def ratios(momentum):
        return np.exp(model.log_ratios(midpoint, momentum))

    def passes(momentum, lower_test):
        ratio = ratios(momentum)
        alpha_l = rates[:-1, None] * (ratio - 1)
        alpha_r = rates[1:, None] * (ratio - 1)
        pos = xl if lower_test else xr
        row = momentum[:, None] * (float(WEIGHT_J) * modes[None, :] - pos[:, None])
        row[:, :-1] += (np.maximum if lower_test else np.minimum)(alpha_l, alpha_r)
        row[:, 1:] += modes[None, 1:] * (1 / ratio - 1)
        return row.max(axis=1) < -1e-10 if lower_test else row.min(axis=1) > 1e-10

    endpoints = []
    for lower_test in (True, False):
        lo = np.zeros_like(xl)
        hi = np.full_like(xl, P_MAX)
        if not lower_test and not np.all(passes(hi, False)):
            raise ArithmeticError("Upper search bracket too small")
        for _ in range(36):
            mid = (lo + hi) / 2
            ok = passes(mid, lower_test)
            advance = ok if lower_test else ~ok
            lo, hi = np.where(advance, mid, lo), np.where(advance, hi, mid)
        candidate = lo if lower_test else hi
        endpoints.append((candidate, ratios(candidate)))
    return endpoints


def verify_sign(left, right, p, ratios, lower_test):
    """Check one sign throughout a spatial cell on exact binary test data."""
    if lower_test and p == 0:
        return
    a_low, a_high = rate_bounds(left)[0], rate_bounds(right)[1]
    pos = left if lower_test else right
    for i in range(CAP + 1):
        row = p * (WEIGHT_J * i - pos)
        if i < CAP:
            edge = ratios[i] - 1
            row += (max if lower_test else min)(a_low * edge, a_high * edge)
        if i:
            row += i * (1 / ratios[i - 1] - 1)
        if (row >= 0 if lower_test else row <= 0):
            raise ArithmeticError("Proposed test vector failed exact cell sign check")


def decimal_out(value, lower):
    scale = 10**12
    z = (floor if lower else ceil)(scale * value)
    return f"{z // scale}.{z % scale:012d}"


def enclose(intervals, net):
    edges = [A_LO] + [A_HI + (S_LO - A_HI) * k / intervals for k in range(intervals + 1)] + [S_HI]
    check_drift(edges)
    endpoints = propose(edges, net)
    limits = []
    for lower_test, (p_array, ratio_array) in zip((True, False), endpoints):
        integral = Fraction(0)
        for j, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
            # For partially occupied end cells use zero lower cost and the
            # entire width for the upper integral.
            if lower_test and j in (0, len(edges) - 2):
                continue
            p = Fraction.from_float(float(p_array[j]))
            ratios = [Fraction.from_float(float(a)) for a in ratio_array[j]]
            if p < 0 or not all(r > 0 for r in ratios):
                raise ArithmeticError("Invalid test momentum or vector")
            verify_sign(left, right, p, ratios, lower_test)
            integral += p * (right - left)
        limits.append(decimal_out(integral, lower_test))
    if Fraction(limits[0]) >= Fraction(limits[1]):
        raise ArithmeticError("Computed lower and upper limits inconsistent")
    return {"interior_cells": intervals, "barrier_lower": limits[0], "barrier_upper": limits[1]}


def main():
    with np.load(ROOT / "results" / "hybrid_neuron.npz") as net:
        records = [enclose(n, net) for n in (128, 512, 2048, 8192)]
    report = {"cap": CAP, "synaptic_weight": str(WEIGHT_J), "endpoint_bounds": {
        "a": ["0.05040715", "0.05040716"], "s": ["0.88069906", "0.88069907"]},
        "decimal_rounding": "outwards at 12 decimal places", "results": records}
    data = json.dumps(report, indent=2)
    (ROOT / "results" / "population_cell_bounds.json").write_text(data + "\n", encoding="utf8")
    print(data)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
