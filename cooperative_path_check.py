"""Enclose the cooperative occupation action of the stored midpoint samples."""

import json
from fractions import Fraction
from math import isqrt
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from cooperative_model import COUNTS, CooperativeMLP, N, inputs
from morris_lecar_spectrum import coefficients


DATA = Path(__file__).resolve().parent / "results" / "cooperative_fc"
SCALE = 2**90
OPENING = [(N - n) * (1 + Fraction(3 * n, 2 * (N - 1))) for n in range(N)]


def floor_scaled(value):
    return value.numerator * SCALE // value.denominator


def alpha_interval(voltage):
    """Bound exp((v+1.2)/9) on a dyadic grid using the reciprocal series."""
    z = -(voltage + Fraction(6, 5)) / 9
    if not 0 <= z < 6:
        raise ValueError("Voltage outside the interval used for the exponential bound.")
    # Round each positive term outward before adding it to the partial sum.
    lo_term = hi_term = lo = hi = SCALE
    for k in range(1, 51):
        numer = z.numerator
        denom = k * z.denominator
        lo_term = lo_term * numer // denom
        hi_term = -(-hi_term * numer // denom)
        lo += lo_term
        hi += hi_term
    tail = Fraction(hi_term, SCALE) * z / 51 / (1 - z / 52)
    lower = 1 / (Fraction(hi, SCALE) + tail)
    upper = Fraction(SCALE, lo)
    return Fraction(floor_scaled(lower), SCALE), Fraction(-floor_scaled(-upper), SCALE)


def sqrt_lower(value):
    return Fraction(isqrt(value.numerator * SCALE**2 // value.denominator), SCALE)


def local_bounds(voltage, occupation, voltage_momentum, adjacent):
    v, q, p = (Fraction.from_float(float(z)) for z in (voltage, occupation, voltage_momentum))
    alpha_lo, alpha_hi = alpha_interval(v)
    theta = p * (120 - v) / 5
    if not 0 < q < 1:
        raise ValueError("Interior occupation required.")
    ratios = [Fraction.from_float(float(t)) for t in adjacent]
    if any(t <= 0 for t in ratios):
        raise ValueError("Positive trial vector required.")

    rows = [theta * n / N for n in range(N + 1)]
    for n, t in enumerate(ratios):
        opening_term = OPENING[n] * (t - 1)
        rows[n] += max(alpha_lo * opening_term, alpha_hi * opening_term)
        rows[n + 1] += (n + 1) * (1 / t - 1)
    lower = max(Fraction(0), theta * q - max(rows))

    # Find a positive trial occupation close to pi*r^2. Only feasibility,
    # checked exactly below, enters the upper-bound proof.
    weights = [1.]
    alpha_trial = float((alpha_lo + alpha_hi) / 2)
    for n, t in enumerate(adjacent):
        weights.append(weights[-1] * alpha_trial * float(OPENING[n]) * t**2 / (n + 1))
    mu = [Fraction.from_float(float(u)) for u in np.asarray(weights) / sum(weights)]
    mu[1] = N * q - sum(n * mu[n] for n in range(2, N + 1))
    mu[0] = 1 - sum(mu[1:])
    if min(mu) < 0 or sum(mu) != 1 or sum(n * u for n, u in enumerate(mu)) != N * q:
        raise ArithmeticError("Could not construct an admissible occupation.")

    upper = Fraction(0)
    for n in range(N):
        a = OPENING[n] * mu[n]
        b = (n + 1) * mu[n + 1]
        upper += alpha_hi * a + b - 2 * sqrt_lower(alpha_lo * a * b)
    if upper < lower:
        raise ArithmeticError("Inconsistent local bounds.")
    # Keep denominators bounded before accumulating over all time steps.
    return Fraction(floor_scaled(lower), SCALE), Fraction(-floor_scaled(-upper), SCALE)


def outward_decimal(value, upper):
    factor = 10**12
    scaled = value * factor
    if upper:
        n = -(-scaled.numerator // scaled.denominator)
    else:
        n = scaled.numerator // scaled.denominator
    return f"{n // factor}.{n % factor:012d}"


def inverse_step(v, p, adjacent):
    """Improve a positive trial vector; the rational check uses the returned ratios."""
    _, birth, _ = inputs(v, p)
    force = coefficients(v, 0.)[0]
    c = np.zeros((len(v), N+1, N+1))
    c[:, COUNTS, COUNTS] = (p*force)[:, None]*COUNTS/N - birth - COUNTS
    c[:, COUNTS[:-1], COUNTS[1:]] = birth[:, :-1]
    c[:, COUNTS[1:], COUNTS[:-1]] = COUNTS[1:]
    trial = np.column_stack((np.ones(len(v)), np.cumprod(adjacent, axis=1)))
    upper = np.max(np.einsum("nij,nj->ni", c, trial)/trial, axis=1)
    shift = upper + 1.e-8 * np.maximum(1., np.linalg.norm(c, ord=np.inf, axis=(1,2)))
    z = np.linalg.solve(shift[:,None,None]*np.eye(N+1) - c, trial[:,:,None])[...,0]
    if np.any(~np.isfinite(z)) or np.any(z <= 0):
        raise ArithmeticError("Inverse step failed to produce a positive trial vector.")
    return z[:,1:]/z[:,:-1]


def check_arrays(data, prefix, model, *, refine):
    v, q, p, time = (data[f"{prefix}_{key}"] for key in ("v_mid", "q", "pv", "t"))
    duration = Fraction.from_float(float(time[-1])) - Fraction.from_float(float(time[0]))
    dt = duration / len(v)
    if not np.allclose(np.diff(time), float(dt), rtol=0., atol=2e-12):
        raise ValueError("A uniform time mesh is required.")
    adjacent = np.exp(model.log_ratios(v, p))
    if refine:
        adjacent = inverse_step(v, p, adjacent)
    bounds = [local_bounds(*inputs) for inputs in zip(v, q, p, adjacent, strict=True)]
    lower, upper = (dt * sum(pair[i] for pair in bounds) for i in (0, 1))
    return {"segments": len(v), "duration_ms": float(duration),
            "lower": outward_decimal(lower, False), "upper": outward_decimal(upper, True),
            "width": float(upper - lower)}


def main():
    with np.load(DATA / "cooperative_paths.npz") as data:
        model = CooperativeMLP.from_archive(data)
        report = {name: check_arrays(data, name, model, refine=False)
                  for name in ("learned", "direct")}
        report["one_inverse_step"] = {name: check_arrays(data, name, model, refine=True)
                                      for name in ("learned", "direct")}
    result = json.dumps(report, indent=2)
    (DATA / "cooperative_path_check.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
