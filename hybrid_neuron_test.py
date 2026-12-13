"""Bistable single-population stochastic hybrid neural network.

Rates, synaptic weight and sigmoid follow Bressloff & Newby (2014), Phys. Rev.
E 89, 042701 (Fig. 3). We impose a finite activity ceiling K. Time is in
synaptic time constants and the jump generator is Q(x)/epsilon.

Run: python hybrid_neuron_test.py
Dependencies: NumPy, SciPy, Numba. See results/hybrid_neuron.npz and .json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.integrate import cumulative_trapezoid, quad
from scipy.linalg import lstsq
from scipy.optimize import brentq, minimize
from threadpoolctl import threadpool_limits


K = 10
W = 1.15
SEED = 18743


def firing(x):
    return 2.0 / (1.0 + np.exp(-4.0 * (np.asarray(x) - 1.0)))


def poisson_weights(x, cap):
    """Unnormalized stationary weights, normalized in subsequent contractions."""
    rate = firing(x)
    ratios = rate[..., None] / np.arange(1, cap + 1)
    return np.concatenate([np.ones_like(ratios[..., :1]), np.cumprod(ratios, axis=-1)], axis=-1)


def kinetic(x, cap):
    return W * np.arange(cap + 1) - np.asarray(x)[..., None]


def averaged(x, cap):
    weights = poisson_weights(x, cap)
    return np.sum(weights * kinetic(x, cap), axis=-1) / weights.sum(axis=-1)


def equilibria(cap):
    return [brentq(averaged, l, r, args=(cap,)) for l, r in [(0, 0.25), (0.5, 1.2), (1.5, 3.0)]]


def symbol(x, p, cap, symmetric=True):
    """Row symbol or its detailed-balance symmetric similarity transform."""
    x, p = np.broadcast_arrays(x, p)
    n = np.arange(cap + 1)
    births = firing(x)[..., None] * (n < cap)
    mat = np.zeros(x.shape + (cap + 1, cap + 1))
    mat[..., n, n] = p[..., None] * kinetic(x, cap) - births - n
    if symmetric:
        edge = np.sqrt(births[..., :-1] * n[1:])
        mat[..., n[:-1], n[1:]] = edge
        mat[..., n[1:], n[:-1]] = edge
    else:
        mat[..., n[:-1], n[1:]] = births[..., :-1]
        mat[..., n[1:], n[:-1]] = n[1:]
    return mat


def oracle(x, p, cap):
    return np.linalg.eigvalsh(symbol(x, p, cap))[..., -1]


def features(inputs, parameters):
    return np.tanh(inputs @ parameters[:-1] + parameters[-1])


def fit_tanh(inputs, labels, seed=7121, width=32, maxiter=350):
    """Train a one-hidden-layer tanh MLP by variable projection, in float64.

    The inputs have already been mapped to [-1,1]. Every feature weight and
    bias is an optimization variable. For a given hidden layer, the best
    affine output layer is a linear least-squares solution.
    """
    mean = labels.mean(axis=0)
    scale = labels.std(axis=0)
    standardized = (labels - mean) / scale
    rng = np.random.default_rng(seed)
    start = rng.normal(size=(inputs.shape[1] + 1, width))
    augmented = np.column_stack((inputs, np.ones(len(inputs))))

    def evaluate(flat):
        hidden = features(inputs, flat.reshape(start.shape))
        design = np.column_stack((hidden, np.ones(len(inputs))))
        # The constant output feature is the usual bias of the last layer.
        output = lstsq(design, standardized, cond=2e-12, lapack_driver="gelsd")[0]
        residual = design @ output - standardized
        return hidden, output, residual

    def objective(flat):
        hidden, output, residual = evaluate(flat)
        # At the linear optimum the derivative with respect to the output
        # coefficients vanishes, leaving the ordinary hidden-layer gradient.
        factor = 1e6 / residual.size
        objective_value = 0.5 * factor * np.sum(residual**2)
        delta = (residual @ output[:-1].T) * (1 - hidden**2)
        gradient = factor * (augmented.T @ delta)
        return objective_value, gradient.ravel()

    fit = minimize(objective, start.ravel(), method="L-BFGS-B", jac=True,
                   options={"maxiter": maxiter, "maxls": 40, "maxcor": 20,
                            "ftol": 1e-14, "gtol": 1e-10})
    _, output, residual = evaluate(fit.x)
    parameters = fit.x.reshape(start.shape)
    # Fold the output standardization into the reported affine output layer.
    physical_output = output * scale
    physical_output[-1] += mean
    training = dict(seed=seed, width=width, iterations=int(fit.nit),
                    function_evaluations=int(fit.nfev), stopping_message=str(fit.message),
                    training_standardized_rmse=float(np.sqrt(np.mean(residual**2))),
                    hidden_weight_displacement=float(np.linalg.norm(parameters - start)))
    return parameters, physical_output, training


def scaled_inputs(x, p, low, high):
    x, p = np.broadcast_arrays(x, p)
    return np.stack((2*(x-low)/(high-low)-1, 2*(p+0.12)/0.80-1), axis=-1)


def training_data(low, high):
    x = np.linspace(low, high, 38)
    p = np.linspace(-0.12, 0.68, 58)
    xx, pp = np.meshgrid(x, p, indexing="ij")
    _, vectors = np.linalg.eigh(symbol(xx, pp, K))
    right = np.abs(vectors[..., -1]) / np.sqrt(poisson_weights(xx, K))
    labels = np.diff(np.log(right), axis=-1) / pp[..., None]
    return scaled_inputs(xx, pp, low, high).reshape(-1, 2), labels.reshape(-1, K)


class PopulationMLP:
    def __init__(self, low, high, hidden, output):
        self.low, self.high = low, high
        self.hidden, self.output = hidden, output

    def log_ratios(self, x, p):
        x, p = np.broadcast_arrays(x, p)
        inputs = scaled_inputs(x, p, self.low, self.high)
        ratios = features(inputs, self.hidden) @ self.output[:-1] + self.output[-1]
        return p[..., None] * ratios

    def readout(self, x, p):
        x, p = np.broadcast_arrays(x, p)
        increments = self.log_ratios(x, p)
        log_vector = np.concatenate((np.zeros_like(p[..., None]), increments.cumsum(axis=-1)), axis=-1)
        stationary = poisson_weights(x, K)
        weights = stationary * np.exp(2*log_vector)
        weights /= weights.sum(axis=-1, keepdims=True)
        velocity = kinetic(x, K)
        rows = p[..., None]*velocity
        rows[..., :-1] += firing(x)[..., None]*np.expm1(increments)
        rows[..., 1:] += np.arange(1, K+1)*np.expm1(-increments)
        return np.sum(weights*rows, axis=-1), np.sum(weights*velocity, axis=-1), rows.min(axis=-1), rows.max(axis=-1)


    def estimate(self, x, p):
        h, velocity, lower, upper = self.readout(x, p)
        return h, velocity, upper - lower

    @classmethod
    def fit(cls, low, high, seed=7121, width=32, maxiter=350):
        x, labels = training_data(low, high)
        hidden, output, training = fit_tanh(x, labels, seed, width, maxiter)
        network = cls(low, high, hidden, output)
        network.training = training
        return network

    @classmethod
    def from_archive(cls, arrays):
        low, high = arrays["interval"]
        return cls(low, high, arrays["hidden"], arrays["output"])


def activation_momentum(x, hfun):
    """Exclude the trivial root by using the negative drift in the open basin."""
    interior = x[1:-1]
    lo = np.zeros_like(interior)
    hi = np.full_like(interior, 0.68)
    if np.any(hfun(interior, hi) <= 0):
        raise ValueError("Activation root is outside the training bracket.")
    for _ in range(45):
        mid = (lo + hi) / 2.0
        negative = hfun(interior, mid) < 0
        lo, hi = np.where(negative, mid, lo), np.where(negative, hi, mid)
    return np.r_[0.0, (lo + hi) / 2.0, 0.0]


@njit
def first_passages(epsilon, count, seed, start, target, w, cap, cdf):
    """Exact thinning and analytic ODE flow until first threshold crossing."""
    np.random.seed(seed)
    hit_times = np.zeros(count)
    for path in range(count):
        x = start
        n = int(np.searchsorted(cdf, np.random.random()))
        t = 0.0
        while True:
            asymptote = w * n
            # The increase rate is monotone; x cannot exceed the target before exit.
            max_x = x if asymptote <= x else min(target, asymptote)
            birth_bound = 0.0 if n == cap else 2.0 / (1.0 + np.exp(-4.0 * (max_x - 1.0)))
            intensity_bound = birth_bound + n
            dt = -np.log1p(-np.random.random()) * epsilon / intensity_bound
            if asymptote > target:
                cross = np.log1p((target - x) / (asymptote - target))
                if dt >= cross:
                    hit_times[path] = t + cross
                    break
            x += (asymptote - x) * (-np.expm1(-dt))
            t += dt
            mark = np.random.random() * intensity_bound
            if mark < n:
                n -= 1
            elif n < cap and mark < n + 2.0 / (1.0 + np.exp(-4.0 * (x - 1.0))):
                n += 1
    return hit_times


def run(output, count, saved_passages=None):
    a, saddle, upper = equilibria(K)
    rng = np.random.default_rng(SEED + 100)
    model = PopulationMLP.fit(a, saddle)
    tx = rng.uniform(a, saddle, 1536)
    tp = rng.uniform(-0.12, 0.68, tx.size)
    h, hp, width = model.estimate(tx, tp)
    test_h = oracle(tx, tp, K)
    _, ref_vec = np.linalg.eigh(symbol(tx, tp, K))
    test_hp = np.sum(ref_vec[..., -1] ** 2 * kinetic(tx, K), axis=-1)

    # One fine-grid solve supports nested mesh comparisons without retraining.
    x = np.linspace(a, saddle, 1025)
    p = activation_momentum(x, lambda xx, pp: model.estimate(xx, pp)[0])
    direct_p = activation_momentum(x, lambda xx, pp: oracle(xx, pp, K))
    potential = cumulative_trapezoid(p, x, initial=0)
    direct_potential = cumulative_trapezoid(direct_p, x, initial=0)
    _, speed, path_width = model.estimate(x, p)
    _, path_vectors = np.linalg.eigh(symbol(x, direct_p, K))
    direct_speed = np.sum(path_vectors[..., -1]**2 * kinetic(x, K), axis=-1)
    if np.any(speed[1:-1] <= 0):
        raise ValueError("Invalid activation speed.")
    path_t = cumulative_trapezoid(1.0 / speed[1:-1], x[1:-1], initial=0)
    path_t -= path_t[len(path_t) // 2]
    mesh = {str(1024 // step): float(np.trapezoid(p[::step], x[::step])) for step in (8, 4, 2, 1)}
    comparison = {}
    for cap in (6, 8, 12, 16):
        low, threshold, _ = equilibria(cap)
        grid = np.linspace(low, threshold, 513)
        pgrid = activation_momentum(grid, lambda xx, pp: oracle(xx, pp, cap))
        comparison[str(cap)] = float(np.trapezoid(pgrid, grid))
    drift_inf = lambda u: W * firing(u) - u
    a_inf, saddle_inf = brentq(drift_inf, 0, 0.25), brentq(drift_inf, 0.5, 1.2)
    infinite_barrier = quad(lambda u: 1.0 / W - firing(u) / u, a_inf, saddle_inf)[0]

    eps = np.array([0.095, 0.080, 0.067, 0.058, 0.050])
    stationary = poisson_weights(a, K)
    cdf = np.cumsum(stationary / stationary.sum())
    cdf[-1] = 1.0
    if saved_passages is None:
        raw_times = np.array([first_passages(e, count, SEED + i + 1, a, saddle, W, K, cdf)
                              for i, e in enumerate(eps)])
    else:
        with np.load(saved_passages) as saved:
            if not np.array_equal(eps, saved["eps"]):
                raise ValueError("Noise levels do not match archived first-passage times.")
            raw_times = saved["first_passage_times"]
        if raw_times.shape != (len(eps), count) or not np.all(raw_times > 0):
            raise ValueError("Unexpected dimensions or values in archived first-passage times.")
    means = raw_times.mean(axis=1)
    slope = np.polyfit(1 / eps, np.log(means), 1)[0]
    boot = np.empty(1200)
    for i in range(len(boot)):
        indices = rng.integers(0, count, size=raw_times.shape)
        boot[i] = np.polyfit(1 / eps, np.log(np.take_along_axis(raw_times, indices, axis=1).mean(axis=1)), 1)[0]

    report = dict(model="Bressloff-Newby 2014, Fig. 3 parameters, finite activity ceiling",
                  reference="https://doi.org/10.1103/PhysRevE.89.042701", cap=K, w=W,
                  gain=4.0, threshold=1.0, firing_max=2.0, seed=SEED, holdout_seed=SEED+100,
                  equilibria=[a, saddle, upper], train_counts=[38,58], train_points=2204,
                  architecture=[2,32,10], trainable_parameters=426, training=model.training, test_points=tx.size, test_p_bounds=[-0.12,0.68],
                  h_max_abs_error=float(np.max(abs(h-test_h))),
                  h_rmse=float(np.sqrt(np.mean((h-test_h)**2))),
                  hp_max_abs_error=float(np.max(abs(hp-test_hp))),
                  perron_width_max=float(np.max(width)), path_width_max=float(np.max(path_width)),
                  path_speed_max_abs_error=float(np.max(abs(speed-direct_speed))),
                  path_true_H_max=float(np.max(abs(oracle(x, p, K)))),
                  momentum_max_difference=float(np.max(abs(p-direct_p))),
                  potential_max_difference=float(np.max(abs(potential-direct_potential))),
                  potential_barrier=float(potential[-1]), direct_barrier=float(direct_potential[-1]),
                  mesh_barriers=mesh, cap_barriers_512_intervals=comparison,
                  infinite_state_action=float(infinite_barrier), epsilon=eps.tolist(),
                  trials_per_epsilon=count, mfpt_mean=means.tolist(),
                  mfpt_se=(raw_times.std(axis=1,ddof=1)/np.sqrt(count)).tolist(),
                  mfpt_slope=float(slope), slope_bootstrap_ci95=np.quantile(boot,[0.025,0.975]).tolist())
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "hybrid_neuron.npz", x=x, p=p, V=potential, speed=speed,
                        t=path_t, direct_p=direct_p, direct_V=direct_potential, direct_speed=direct_speed,
                        eps=eps, first_passage_times=raw_times, test_x=tx, test_p=tp,
                        test_H=h, test_reference_H=test_h, test_perron_width=width,
                        interval=[a,saddle], hidden=model.hidden, output=model.output)
    (output / "hybrid_neuron.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--trials", type=int, default=512)
    parser.add_argument("--reuse-first-passages", type=Path, help="Optional archive of identical raw observations")
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials must be at least 2")
    with threadpool_limits(limits=1):
        run(args.output, args.trials, args.reuse_first_passages)
