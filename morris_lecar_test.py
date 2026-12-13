"""Minimum-action computation for a fast calcium-channel Morris–Lecar PDMP.

The model follows Bressloff and Maclaurin (2018), equations 3.9–3.11, with
Type I parameters, a chosen 35 uA/cm² input and beta_Ca = 1/ms. Voltage is
in mV and time in ms. Run with Python, NumPy, SciPy and threadpoolctl.
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.optimize import brentq, minimize
from threadpoolctl import threadpool_limits

from morris_lecar_spectrum import (N_CHANNELS, PerronSurrogate, coefficients,
                                   opening_rate, spectral_reference)


def w_inf(v):
    return (1 + np.tanh((np.asarray(v) - 12) / 17.4)) / 2


def recovery_rate(v):
    return 0.0667 * np.cosh((np.asarray(v) - 12) / 34.8)


def equilibria():
    def averaged_voltage(v):
        a, b, _ = coefficients(v, w_inf(v))
        alpha = opening_rate(v)
        return b + a * alpha / (1 + alpha)

    v = np.array([brentq(averaged_voltage, lo, hi)
                  for lo, hi in [(-41, -34), (-27, -19), (0, 9)]])
    return np.column_stack((v, w_inf(v)))


def occupation_cost(v, q):
    """Exact contracted occupation cost and its partials with respect to v, q."""
    alpha = opening_rate(v)
    # Extend the objective for infeasible optimizer trial steps only.
    safe = np.clip(q, 1e-8, 1 - 1e-8)
    closed = np.sqrt(alpha * (1 - safe))
    opened = np.sqrt(safe)
    diff = closed - opened
    cost = N_CHANNELS * diff**2
    dv = N_CHANNELS * diff * closed / 9
    dq = -N_CHANNELS * diff * (alpha / closed + 1 / opened)
    outside = q - safe
    penalty = 2e5
    # Mixed derivative for the v derivative of the linear extrapolation.
    mixed = N_CHANNELS * (-(alpha / 9) -
                          np.sqrt(alpha) * (1 - 2 * safe) /
                          (18 * np.sqrt(safe * (1 - safe))))
    return cost + dq * outside + penalty * outside**2, dv + mixed * outside, dq + 2 * penalty * outside


class LearnedActionDensity:
    """Tabulate the spectral network's Legendre transform for repeated queries."""

    def __init__(self, model):
        self.voltage = np.linspace(-42, -18, 65)
        self.factor = np.r_[np.linspace(.55, 1., 31), np.linspace(1., 2.1, 69)[1:]]
        rows = []
        for v in self.voltage:
            rate = opening_rate(v)
            rows.append(model.occupation_cost(v, self.factor * rate / (1 + rate)))
        self.table = RectBivariateSpline(self.voltage, self.factor, rows, s=0)

    def coordinates(self, v, q):
        alpha = opening_rate(v)
        typical = alpha / (1 + alpha)
        factor = q / typical
        inside = ((v >= self.voltage[0]) & (v <= self.voltage[-1]) &
                  (factor >= self.factor[0]) & (factor <= self.factor[-1]))
        return typical, factor, inside

    def __call__(self, v, q):
        typical, factor, inside = self.coordinates(v, q)
        cost, dv, dq = (np.empty_like(q) for _ in range(3))
        if not np.all(inside):
            # Correct out-of-table trial points from the original PDMP.
            cost[~inside], dv[~inside], dq[~inside] = occupation_cost(v[~inside], q[~inside])
        x, y = v[inside], factor[inside]
        cost[inside] = self.table.ev(x, y)
        df = self.table.ev(x, y, dy=1)
        dv[inside] = self.table.ev(x, y, dx=1) - df * y * (1 - typical[inside]) / 9
        dq[inside] = df / typical[inside]
        return cost, dv, dq


class Action:
    """Optimize voltage nodes; integrate the deterministic recovery equation.

    For linear voltage on a segment we freeze its midpoint and integrate the
    recovery ODE exactly at that voltage. This is a second-order discretization.
    Both objective and terminal recovery derivatives use the discrete adjoint.
    """

    def __init__(self, start, end_voltage, n, duration, rate_cost=occupation_cost):
        self.start = start
        self.end_voltage = end_voltage
        self.n = n
        self.dt = duration / n
        self.rate_cost = rate_cost
        self.previous = None

    def evaluate(self, internal):
        if self.previous is not None and np.array_equal(self.previous, internal):
            return
        self.previous = internal.copy()
        self.v = np.r_[self.start[0], internal, self.end_voltage]
        self.mid = (self.v[:-1] + self.v[1:]) / 2
        vm, dt = self.mid, self.dt
        w_eq = w_inf(vm)
        dw_eq = 2 * w_eq * (1 - w_eq) / 17.4
        rate = recovery_rate(vm)
        drate = 0.0667 * np.sinh((vm - 12) / 34.8) / 34.8
        half = np.exp(-rate * dt / 2)
        decay = half**2
        self.w = np.empty(self.n + 1)
        self.w[0] = self.start[1]
        for k in range(self.n):
            self.w[k+1] = w_eq[k] + (self.w[k] - w_eq[k]) * decay[k]
        offset = self.w[:-1] - w_eq
        self.wmid = w_eq + offset * half
        self.w_map_v = (1 - decay) * dw_eq - dt * drate * decay * offset
        wmid_v = (1 - half) * dw_eq - 0.5 * dt * drate * half * offset
        a, b, _ = coefficients(vm, self.wmid)
        dvdt = np.diff(self.v) / dt
        self.q = (dvdt - b) / a
        cost, cost_v, cost_q = self.rate_cost(vm, self.q)
        self.segment_cost = dt * cost
        self.pv = cost_q / a
        b_w = 8 * (-84 - vm) / 20
        b_v = (-8 * self.wmid - 2) / 20
        dx = dt * (cost_v + self.pv * (-b_v + 0.2 * self.q - b_w * wmid_v))
        l_w = -dt * self.pv * b_w * half
        self.decay = decay
        self.l_w = l_w
        self.pw_nodes_zero = np.empty(self.n + 1)
        self.pw_nodes_zero[-1] = 0.0
        end_multiplier = 1.0
        dwend = np.empty(self.n)
        for k in range(self.n - 1, -1, -1):
            # Minus the cost-to-go derivative is the conjugate momentum.
            dx[k] -= self.pw_nodes_zero[k+1] * self.w_map_v[k]
            self.pw_nodes_zero[k] = self.pw_nodes_zero[k+1] * decay[k] - l_w[k]
            dwend[k] = end_multiplier * self.w_map_v[k]
            end_multiplier *= decay[k]
        self.grad = self.pv[:-1] - self.pv[1:] + 0.5 * (dx[:-1] + dx[1:])
        self.terminal_grad = 0.5 * (dwend[:-1] + dwend[1:])

    def objective(self, internal):
        self.evaluate(internal)
        return self.segment_cost.sum(), self.grad

    def terminal_w(self, internal):
        self.evaluate(internal)
        return self.w[-1]

    def terminal_w_jac(self, internal):
        self.evaluate(internal)
        return self.terminal_grad


def initial_voltage(start, target, n, kind):
    s = np.linspace(0, 1, n + 1)
    if kind == "line":
        z = s
    else:
        center, steep = (0.40, 13) if kind == "early" else (0.60, 15)
        z = 1 / (1 + np.exp(-steep * (s - center)))
        z = (z - z[0]) / (z[-1] - z[0])
    v = start + (target - start) * z
    if kind == "detour":
        # An initial hyperpolarizing excursion changes the shape in phase space.
        v -= 3.0 * np.exp(-((s - 0.20) / 0.09)**2)
        v[0], v[-1] = start, target
    return v


def solve_path(start, target_v, target_w, n, duration, guess="early",
               rate_cost=occupation_cost):
    action = Action(start, target_v, n, duration, rate_cost)
    if isinstance(guess, str):
        v = initial_voltage(start[0], target_v, n, guess)
    else:
        v = np.interp(np.linspace(0, 1, n+1), np.linspace(0, 1, len(guess)), guess)
    constraints = []
    if target_w is not None:
        constraints = [dict(type="eq", fun=lambda z: 100 * (action.terminal_w(z)-target_w),
                            jac=lambda z: 100 * action.terminal_w_jac(z))]
    result = minimize(action.objective, v[1:-1], method="SLSQP", jac=True,
                      bounds=[(-70, 45)] * (n - 1), constraints=constraints,
                      options={"ftol": 3e-12, "maxiter": 2500})
    if not result.success:
        raise RuntimeError(f"Path optimization failed: {result.message}")
    action.evaluate(result.x)
    if action.q.min() <= 1e-8 or action.q.max() >= 1 - 1e-8:
        raise ValueError("Optimized trajectory reached the infeasible trial extension.")
    # Recover terminal p_w from the reduced optimality condition dS=p_w(T) dw(T).
    j = action.terminal_grad
    end_pw = 0 if target_w is None else np.dot(j, action.grad) / np.dot(j, j)
    terminal_sensitivity = np.r_[np.cumprod(action.decay[::-1])[::-1], 1.]
    pw_nodes = action.pw_nodes_zero + end_pw * terminal_sensitivity
    return dict(v=action.v, w=action.w, v_mid=action.mid, w_mid=action.wmid,
                pv=action.pv, pw=(pw_nodes[:-1]+pw_nodes[1:])/2,
                q=action.q, potential=np.r_[0, np.cumsum(action.segment_cost)],
                t=np.linspace(0., duration, n+1), iterations=result.nit,
                projected_grad=np.max(np.abs(action.grad-end_pw*j)))


def run(directory=Path(__file__).resolve().parent / "results"):
    rest, saddle, _ = equilibria()
    spectrum_file = directory / "morris_lecar_spectrum.npz"
    model = PerronSurrogate.load(spectrum_file) if spectrum_file.exists() else PerronSurrogate.fit()
    learned_cost = LearnedActionDensity(model)
    results = []
    for name in ("line", "early", "late", "detour"):
        path = solve_path(rest, *saddle, 80, 160., name, learned_cost)
        results.append(path)
        print(name, path["potential"][-1], path["iterations"], flush=True)
    best = min(results, key=lambda p: p["potential"][-1])
    convergence = []
    for n, horizon in [(160, 160.), (200, 200.), (260, 260.), (400, 260.), (520, 260.)]:
        best = solve_path(rest, *saddle, n, horizon, best["v"], learned_cost)
        hv = spectral_reference(best["v_mid"], best["w_mid"], best["pv"], best["pw"])[0]
        convergence.append([n, horizon, best["potential"][-1], max(abs(hv))])
        print(n, horizon, best["potential"][-1], "Hmax", max(abs(hv)), flush=True)
    if not np.all(learned_cost.coordinates(best["v_mid"], best["q"])[2]):
        raise RuntimeError("Returned trajectory is outside the learned action table.")
    horizons = []
    for test_n, test_horizon in [(400, 200.), (520, 260.), (600, 300.)]:
        test = (best if (test_n, test_horizon) == (n, horizon) else
                solve_path(rest, *saddle, test_n, test_horizon, best["v"], learned_cost))
        horizons.append([test_n, test_horizon, test["potential"][-1]])
    print("fixed dt=0.5ms time-window tests", horizons, flush=True)
    independent = solve_path(rest, *saddle, 260, horizon, "detour", occupation_cost)
    reference = solve_path(rest, *saddle, n, horizon, independent["v"], occupation_cost)
    best["original_action"] = horizon/n * occupation_cost(best["v_mid"],best["q"])[0].sum()
    best["exact_optimum"] = reference["potential"][-1]
    best["reference_v"], best["reference_w"] = reference["v"], reference["w"]
    best["refinement"] = np.asarray(convergence)
    best["horizons"] = np.asarray(horizons)
    best["multistart_labels"] = np.array(["line", "early", "late", "detour"])
    best["multistart"] = np.array([p["potential"][-1] for p in results])
    best["rest"], best["saddle"] = rest, saddle
    # A first-reaching voltage event has a free recovery coordinate.
    threshold = solve_path(rest, -30., None, 324, 180., "late", learned_cost)
    if not np.all(learned_cost.coordinates(threshold["v_mid"], threshold["q"])[2]):
        raise RuntimeError("Voltage threshold path left the learned action table.")
    for k in ("v", "w", "t", "potential", "pv", "pw"):
        best["threshold_" + k] = threshold[k]
    print("learned path recomputed with original action", best["original_action"],
          "independently minimized", best["exact_optimum"], flush=True)
    print("free threshold V=-30, w=", threshold["w"][-1],
          "S=", threshold["potential"][-1], flush=True)
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory / "morris_lecar_path.npz", **best)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
