"""Independent near-rest quasipotential check for the finite-calcium Morris–Lecar model.

Solve Hamilton's boundary-value problem to each planar target. Coordinates in the
solver are voltage/10 mV and recovery fraction/0.01, measured from the rest state.
Every finite action returned is a candidate on the smooth branch issuing from rest.
"""

from pathlib import Path

import numpy as np
from scipy.integrate import solve_bvp
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from morris_lecar_test import coefficients, equilibria, opening_rate, recovery_rate, w_inf, N_CHANNELS


V_SCALE = 10.0
W_SCALE = 0.01
GRID_SHEAR = 0.00028
W_RADIUS = 0.00055


REST_V, REST_W = equilibria()[0]


def characteristics(state, *, energy_only=False):
    x, y, px, py = state[:4]
    v = REST_V + V_SCALE * x
    w = REST_W + W_SCALE * y
    a, b, fw = coefficients(v, w)
    alpha = opening_rate(v)
    eta = px * a / (V_SCALE * N_CHANNELS)
    # Closed two-state eigenvalue of a single independent gate is used ONLY
    # as a reference for the nine-state model and its numerical path solver.
    disc = np.hypot(eta + alpha - 1.0, 2.0 * np.sqrt(alpha))
    trace = eta - 1.0 - alpha
    eigen = np.where(trace < 0, 2.0 * alpha * eta / (disc - trace), (disc + trace) / 2.0)
    if energy_only:
        return px * b / V_SCALE + py * fw / W_SCALE + N_CHANNELS * eigen
    d_eta = 0.5 * (1.0 + (eta + alpha - 1.0) / disc)
    d_alpha = 0.5 * ((eta + alpha + 1.0) / disc - 1.0)
    dx = (b + d_eta * a) / V_SCALE
    dy = fw / W_SCALE
    k = recovery_rate(v)
    wk = w_inf(v)
    fw_v = (0.0667 / 34.8 * np.sinh((v - 12.0) / 34.8) * (wk - w)
            + k * 2.0 * wk * (1.0 - wk) / 17.4)
    dpx = -(px * ((-8.0 * w - 2.0) / 20.0 - 0.2 * d_eta)
            + py * fw_v * V_SCALE / W_SCALE
            + N_CHANNELS * d_alpha * alpha * V_SCALE / 9.0)
    dpy = -px * (-8.0 * (84.0 + v) / 20.0) * W_SCALE / V_SCALE + py * k
    return np.array([dx, dy, dpx, dpy, px * dx + py * dy])


def local_manifold():
    # The linearized Hamiltonian at rest gives the local quasipotential Hessian.
    h = 1.0e-5
    identity = np.eye(4)
    derivative = np.column_stack([
        (characteristics(h * col) - characteristics(-h * col)) / (2 * h)
        for col in identity
    ])
    jac, diff = derivative[:2, :2], derivative[:2, 2:]
    covariance = solve_continuous_lyapunov(jac, -diff)
    precision = np.linalg.inv(covariance)
    return precision, jac + diff @ precision


def solve_to(v, w, horizon=100.0, tol=8.0e-7):
    precision, flow = local_manifold()
    target = np.array([(v - REST_V) / V_SCALE, (w - REST_W) / W_SCALE])
    t = np.linspace(0.0, horizon, 66)
    rates, directions = np.linalg.eig(flow)
    initial_x = (directions @ (np.exp(rates[:, None] * (t - horizon))
                               * np.linalg.solve(directions, target)[:, None])).real
    initial_p = precision @ initial_x
    guess = np.vstack((initial_x, initial_p, 0.5 * np.sum(initial_x * initial_p, axis=0)))

    def boundary(left, right):
        return np.r_[left[2:4] - precision @ left[:2], right[:2] - target,
                     left[4] - 0.5 * left[:2] @ precision @ left[:2]]

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        sol = solve_bvp(lambda _, z: characteristics(z), boundary, t, guess,
                        tol=tol, max_nodes=1200)
    if not sol.success:
        return np.nan, np.nan, np.nan
    energy_error = np.max(np.abs(characteristics(sol.y, energy_only=True)))
    return sol.y[4, -1], energy_error, np.linalg.norm(sol.y[:2, 0])


WIDTH = 24
SEEDS = (2875, 2876, 2877)
MAX_EVALUATIONS = 1200


def anchored_tanh(parameters, z, *, derivatives=False):
    """Evaluate N(z)-N(0)-grad(N)(0).z for a one-hidden-layer tanh network."""
    weights = parameters[:2 * WIDTH].reshape(WIDTH, 2)
    bias = parameters[2 * WIDTH:3 * WIDTH]
    output = parameters[3 * WIDTH:]
    projected = z @ weights.T
    activation = np.tanh(projected + bias)
    rest = np.tanh(bias)
    rest_slope = 1.0 - rest**2
    features = activation - rest - projected * rest_slope
    value = features @ output
    if not derivatives:
        return value

    slope_difference = (1.0 - activation**2) - rest_slope
    weighted_slope = slope_difference * output
    grad_z = weighted_slope @ weights
    jac_w = (weighted_slope[:, :, None] * z[:, None, :]).reshape(len(z), -1)
    jac_b = (slope_difference + 2.0 * projected * rest * rest_slope) * output
    jac_parameters = np.column_stack((jac_w, jac_b, features))
    return value, grad_z, jac_parameters


def fit(z, actions, seed):
    rng = np.random.default_rng(seed)
    parameters = np.r_[rng.normal(size=(WIDTH, 2)).ravel(),
                       rng.uniform(-1.0, 1.0, WIDTH),
                       rng.normal(size=WIDTH) / np.sqrt(WIDTH)]
    scale = np.max(np.abs(actions))
    fitted = least_squares(
        lambda x: anchored_tanh(x, z) - actions / scale, parameters,
        jac=lambda x: anchored_tanh(x, z, derivatives=True)[2],
        method="lm", x_scale=1.0, ftol=1.0e-12, xtol=1.0e-12, gtol=1.0e-12,
        max_nfev=MAX_EVALUATIONS,
    )
    physical_parameters = fitted.x.copy()
    physical_parameters[3 * WIDTH:] *= scale
    return physical_parameters, fitted


def fit_local_potential(v, w, labels):
    z = np.column_stack(((v.ravel() - REST_V) / 4.0,
             (w.ravel() - REST_W - GRID_SHEAR * (v.ravel() - REST_V)) / W_RADIUS))
    boundary = np.zeros(v.shape, dtype=bool)
    boundary[[0, -1], :] = boundary[:, [0, -1]] = True
    rng = np.random.default_rng(2874)
    holdout = rng.choice(np.flatnonzero(~boundary.ravel()), size=65, replace=False)
    train = np.ones(len(z), dtype=bool)
    train[holdout] = False
    results = dict(holdout=holdout, training_mask=train, network_seeds=SEEDS,
                   network_width=WIDTH, evaluation_budget=MAX_EVALUATIONS)
    for seed in SEEDS:
        weights, optimizer = fit(z[train], labels.ravel()[train], seed)
        values, slope, _ = anchored_tanh(weights, z, derivatives=True)
        pw = slope[:, 1] / W_RADIUS
        pv = slope[:, 0] / 4.0 - GRID_SHEAR * pw
        residual = characteristics(((v.ravel()-REST_V) / V_SCALE, (w.ravel()-REST_W) / W_SCALE,
                                    pv * V_SCALE, pw * W_SCALE), energy_only=True)
        if seed == SEEDS[0]:
            results.update(prediction=values.reshape(v.shape), hj_residual=residual.reshape(v.shape),
                           field_weights=weights)
        results[f"prediction_{seed}"] = values.reshape(v.shape)
        results[f"hj_residual_{seed}"] = residual.reshape(v.shape)
        results[f"weights_{seed}"] = weights
        results[f"nfev_{seed}"] = optimizer.nfev
    return results


def main(directory=Path(__file__).resolve().parent / "results"):
    # A local patch, including both coordinates off the one-dimensional escape path.
    # A sheared grid resolves the strong local correlation of V and w.
    volts = REST_V + np.linspace(-2.0, 4.0, 19)
    shifts = np.linspace(-W_RADIUS, W_RADIUS, 15)
    grid_v, delta = np.meshgrid(volts, shifts)
    grid_w = REST_W + GRID_SHEAR * (grid_v - REST_V) + delta
    action = np.empty_like(grid_v)
    energy = np.empty_like(action)
    starts = np.empty_like(action)
    for ij in np.ndindex(action.shape):
        action[ij], energy[ij], starts[ij] = solve_to(grid_v[ij], grid_w[ij])
    if not np.all(np.isfinite(action)):
        raise RuntimeError("The requested local patch contains unresolved boundary-value problems.")
    # A longer integration checks the linear treatment of the tail at the rest state.
    checks = [(0, 0), (0, 18), (7, 12), (14, 18), (14, 0)]
    long_action = np.array([solve_to(grid_v[k], grid_w[k], horizon=125)[0] for k in checks])
    delta_horizon = long_action - np.array([action[k] for k in checks])
    fitted = fit_local_potential(grid_v, grid_w, action)
    test = fitted["holdout"]
    err = (fitted["prediction"] - action).ravel()[test]
    hj = fitted["hj_residual"].ravel()[test]
    results = directory
    results.mkdir(exist_ok=True)
    np.savez_compressed(results / "morris_lecar_field.npz",
                        voltage=grid_v, recovery=grid_w, potential=action, energy_error=energy,
                        start_radius=starts, check_indices=checks, horizon_delta=delta_horizon,
                        rest=[REST_V, REST_W], horizons=[100.0, 125.0], **fitted)
    print(f"local planar targets={action.size}, action range={action.min():.6g}..{action.max():.6g}")
    print(f"max energy residual={energy.max():.3g}, max horizon check={np.max(abs(delta_horizon)):.3g}")
    print(f"65 held-out targets: max |V error|={np.max(abs(err)):.3g}, "
          f"RMSE={np.mean(err**2)**0.5:.3g}, max |HJ residual|={np.max(abs(hj)):.3g}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    with threadpool_limits(limits=1):
        main(parser.parse_args().out)
