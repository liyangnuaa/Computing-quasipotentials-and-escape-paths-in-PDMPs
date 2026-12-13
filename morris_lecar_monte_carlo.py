"""Finite-epsilon first spike simulation for the fast-Ca Morris–Lecar benchmark.

For each fixed gate count, simulate jumps by adaptive Poisson thinning. Advance
the deterministic (v,w) flight by an explicit midpoint step at most max_step ms.
The spike criterion is the first upcrossing of 0 mV from the resting equilibrium.
"""

from pathlib import Path

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.optimize import brentq

from morris_lecar_spectrum import N_CHANNELS, coefficients, opening_rate


VOLTAGE_LEVELS = np.array([-35.0, -33.0, -31.0, -29.0, -27.0, -25.0])


@njit
def flow(v, w, count):
    voltage = (35.0 + 4.0 * (120.0 - v) * count / N_CHANNELS
               + 8.0 * w * (-84.0 - v) + 2.0 * (-60.0 - v)) / 20.0
    recovery = 0.0667 * np.cosh((v - 12.0) / 34.8) * (
        0.5 * (1.0 + np.tanh((v - 12.0) / 17.4)) - w)
    return voltage, recovery


@njit
def first_spike(epsilon, max_step, v_rest, w_rest, seed):
    np.random.seed(seed)
    alpha = np.exp((v_rest + 1.2) / 9.0)
    count = np.random.binomial(N_CHANNELS, alpha / (1.0 + alpha))
    v, w, t = v_rest, w_rest, 0.0
    last_crossing_w = np.full(len(VOLTAGE_LEVELS), np.nan)
    crossing_count = np.zeros(len(VOLTAGE_LEVELS), np.int64)
    while t < 2e6:
        # Dropping the outward K current gives an affine scalar comparison ODE
        # for v. Its maximum on the step bounds the gate-opening intensity.
        fraction = count / N_CHANNELS
        decay = (2.0 + 4.0 * fraction) / 20.0
        initial_upper_dv = (35.0 + 4.0 * fraction * (120.0 - v) + 2.0 * (-60.0 - v)) / 20.0
        bound_v = v + max(initial_upper_dv, 0.0) * (-np.expm1(-decay * max_step)) / decay
        bound_rate = count + (N_CHANNELS - count) * np.exp((bound_v + 1.2) / 9.0)
        proposed = -np.log1p(-np.random.random()) * epsilon / bound_rate
        dt = min(max_step, proposed)
        dv0, dw0 = flow(v, w, count)
        dv_mid, dw_mid = flow(v + 0.5 * dt * dv0, w + 0.5 * dt * dw0, count)
        previous_v, previous_w = v, w
        v += dt * dv_mid
        w += dt * dw_mid
        if v >= VOLTAGE_LEVELS[0] and v > previous_v and previous_v < VOLTAGE_LEVELS[-1]:
            for i, level in enumerate(VOLTAGE_LEVELS):
                if previous_v < level <= v:
                    fraction = (level - previous_v) / (v - previous_v)
                    last_crossing_w[i] = previous_w + fraction * (w - previous_w)
                    crossing_count[i] += 1
        if v >= 0.0:
            return t + dt * (-previous_v) / (v - previous_v), last_crossing_w, crossing_count
        t += dt
        if proposed < max_step:
            opening = (N_CHANNELS - count) * np.exp((v + 1.2) / 9.0)
            if (opening + count) > bound_rate * (1.0 + 1e-10):
                raise RuntimeError("Numerical flow violates thinning intensity bound.")
            draw = np.random.random() * bound_rate
            if draw < opening:
                count += 1
            elif draw < opening + count:
                count -= 1
    return np.nan, last_crossing_w, crossing_count


@njit(parallel=True)
def first_spikes(epsilon, max_step, v, w, seeds):
    times = np.empty(len(seeds))
    last_w = np.empty((len(seeds), len(VOLTAGE_LEVELS)))
    counts = np.empty((len(seeds), len(VOLTAGE_LEVELS)), np.int64)
    for i in prange(len(seeds)):
        times[i], last_w[i], counts[i] = first_spike(epsilon, max_step, v, w, seeds[i])
    return times, last_w, counts


def resting_state():
    def drift(v):
        w = 0.5 * (1.0 + np.tanh((v - 12.0) / 17.4))
        a, b, _ = coefficients(v, w)
        alpha = opening_rate(v)
        return b + a * alpha / (1.0 + alpha)

    v = brentq(drift, -40.0, -36.0)
    return v, 0.5 * (1.0 + np.tanh((v - 12.0) / 17.4))


def run(epsilons, n, step, seed):
    v, w = resting_state()
    rng = np.random.default_rng(seed)
    times, last_w, counts = [], [], []
    for epsilon in epsilons:
        seeds = rng.integers(1, 2**31 - 1, size=n)
        t, w_on_exit, upward_counts = first_spikes(epsilon, step, v, w, seeds)
        if not np.isfinite(t).all():
            raise ValueError("Censored first spike times; extend the simulation window.")
        if not np.isfinite(w_on_exit).all() or np.any(upward_counts == 0):
            raise ValueError("A required pre-spike crossing was missed.")
        print(f"eps={epsilon:.3f}  step={step:.3f}  n={n}  "
              f"mean={t.mean():.3f} ms  stderr={t.std(ddof=1)/n**0.5:.3f} ms", flush=True)
        times.append(t)
        last_w.append(w_on_exit)
        counts.append(upward_counts)
    return np.array(times), np.array(last_w), np.array(counts)


def slope_interval(epsilons, times, seed=113):
    # Stratified bootstrap of trajectories, each mean recomputed independently.
    x = 1.0 / np.asarray(epsilons)
    lin_weights = (x - x.mean()) / np.sum((x - x.mean())**2)
    slope = lin_weights @ np.log(times.mean(axis=1))
    rng = np.random.default_rng(seed)
    boot = np.zeros(2000)
    n = times.shape[1]
    for weight, t in zip(lin_weights, times):
        means = t[rng.integers(0, n, size=(len(boot), n))].mean(axis=1)
        boot += weight * np.log(means)
    return slope, np.quantile(boot, [0.025, 0.975])


if __name__ == "__main__":
    set_num_threads(min(4, get_num_threads()))
    eps = np.array([0.08, 0.10, 0.125, 0.16, 0.20])
    main_step, fine_step = 0.5, 0.25
    times, last_w, counts = run(eps, 256, main_step, 472)
    check_eps = np.array([0.10, 0.16])
    check_times, check_last_w, check_counts = run(check_eps, 160, fine_step, 289)
    slope, interval = slope_interval(eps, times)
    print(f"log-MFPT slope {slope:.5f}, bootstrap 95% interval {interval}")
    dest = Path(__file__).resolve().parent / "results" / "morris_lecar_spikes.npz"
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_stem(dest.stem + "_new")
    np.savez_compressed(tmp, eps=eps, times=times, step=main_step, check_eps=check_eps,
                        check_times=check_times, check_step=fine_step, slope=slope, interval=interval,
                        voltage_levels=VOLTAGE_LEVELS, last_w=last_w, counts=counts,
                        check_last_w=check_last_w, check_counts=check_counts)
    tmp.replace(dest)
