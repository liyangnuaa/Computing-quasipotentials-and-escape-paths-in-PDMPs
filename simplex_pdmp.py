"""Train and check a dense Perron network on the complete-graph simplex PDMP."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
DIMENSIONS = (5, 10, 20, 50, 100)
N_TRAIN, N_TEST, N_TARGETS = 2048, 1024, 32
P_RADIUS = 0.75
MAX_ITERATIONS = 300
ORDER = 24
N_FITS = 3


def center(x):
    """Choose the representative orthogonal to the all-ones vector."""
    return x - x.mean(axis=-1, keepdims=True)


def momenta(rng, size, m):
    v = center(rng.uniform(-1, 1, (size, m)))
    radius = rng.uniform(0, P_RADIUS, (size, 1))
    return radius * v / np.max(np.abs(v), axis=1, keepdims=True)


def interior_targets(rng, a):
    v = rng.uniform(-1, 1, (N_TARGETS, len(a)))
    v -= (v @ a)[:, None]
    v /= np.max(np.abs(v), axis=1, keepdims=True)
    return a * (1 + 0.4 * v)


def exact_spectrum(p, a):
    """Secular solve on the interval above the largest pole, normalized by a.r=1."""
    hi = np.max(p, axis=-1, keepdims=True)
    lo = hi - 1
    for _ in range(55):
        mid = (lo + hi) / 2
        below = np.sum(a / (1 + mid - p), axis=-1, keepdims=True) > 1
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    h = (lo + hi) / 2
    r = 1 / (1 + h - p)
    omega = a * r**2
    return h[..., 0], r, omega / omega.sum(axis=-1, keepdims=True)


def unpack(theta, m):
    k = 2 * m**2
    return theta[:k].reshape(m, 2*m), theta[k:k+2*m], theta[k+2*m:].reshape(2*m, m)


def train(p, a):
    """Fit log scores in the centered gauge, equivalent to all-pair log ratios."""
    m = len(a)
    label = center(np.log(exact_spectrum(p, a)[1]))
    eye = np.eye(m)
    initial = np.concatenate([np.hstack((eye, -eye)).ravel(), np.full(2*m, -0.6),
                              np.vstack((eye, np.zeros_like(eye))).ravel()])

    def loss_gradient(theta):
        w, b, v = unpack(theta, m)
        hidden = np.tanh(p @ w + b)
        anchor = np.tanh(b)
        residual = center((hidden - anchor) @ v) - label
        # The residual is centered, so the projection in the loss is self-adjoint.
        output_bar = residual / len(p)
        hidden_bar = output_bar @ v.T
        preactivation_bar = hidden_bar * (1 - hidden**2)
        bias_bar = preactivation_bar.sum(axis=0) - hidden_bar.sum(axis=0) * (1 - anchor**2)
        grad = np.concatenate([(p.T @ preactivation_bar).ravel(), bias_bar,
                               ((hidden - anchor).T @ output_bar).ravel()])
        return 0.5 * np.sum(residual**2) / len(p), grad

    fit = minimize(loss_gradient, initial, method="L-BFGS-B", jac=True,
                   options=dict(maxiter=MAX_ITERATIONS, ftol=1e-14, gtol=1e-10, maxcor=12))
    if not fit.success and fit.nit < MAX_ITERATIONS:
        raise RuntimeError(fit.message)
    return fit.x, dict(iterations=int(fit.nit), loss=float(fit.fun), parameters=int(fit.x.size))


def learned_spectrum(p, a, theta):
    """Rayleigh value, full derivative and row ratios for Q + diag(p)."""
    w, b, v = unpack(theta, len(a))
    hidden = np.tanh(center(p) @ w + b)
    r = np.exp((hidden - np.tanh(b)) @ v)
    rows = p - 1 + np.sum(a * r, axis=-1, keepdims=True) / r
    omega = a * r**2
    omega /= omega.sum(axis=-1, keepdims=True)
    h = np.sum(omega * rows, axis=-1, keepdims=True)
    score_bar = 2 * omega * (rows - h)
    derivative = omega + center(((score_bar @ v.T) * (1 - hidden**2)) @ w.T)
    return h[..., 0], derivative, rows


@lru_cache
def quadrature(order):
    nodes, weights = leggauss(order)
    return (nodes + 1) / 2, weights / 2


def dual_and_endpoint(p, a, theta, order):
    s, w = quadrature(order)
    h, q, _ = learned_spectrum(p[:, None, :] * s[None, :, None], a, theta)
    return h @ (w / s), np.einsum("s,bsi->bi", w, q)


def shoot(targets, a, theta, order):
    """Find all terminal momenta from zero using only the learned Hamiltonian."""
    def objective(flat):
        p = center(flat.reshape(targets.shape))
        phi, ends = dual_and_endpoint(p, a, theta, order)
        value = np.sum(phi - np.sum(p * targets, axis=1))
        return len(a) * value, len(a) * center(ends - targets).ravel()

    result = minimize(objective, np.zeros(targets.size), method="L-BFGS-B", jac=True,
                      options=dict(ftol=1e-15, gtol=1e-11, maxiter=150, maxls=40))
    p = center(result.x.reshape(targets.shape))
    phi, ends = dual_and_endpoint(p, a, theta, order)
    error = np.linalg.norm(ends - targets, ord=1, axis=1)
    if error.max() > 1e-7 or np.max(np.abs(p)) > P_RADIUS:
        raise RuntimeError((result.message, error.max(), np.max(np.abs(p))))
    return p, np.sum(p * targets, axis=1) - phi, error


def learned_paths(p, a, theta, times):
    # Integrate along each ray in batches to keep the memory cost linear in m.
    curves = []
    for s in times:
        _, x = dual_and_endpoint(s * p, a, theta, ORDER)
        curves.append(x)
    return np.stack(curves, axis=1)


def rescore(p, a, theta, targets):
    """Independent path cost using the exact occupation rate and doubled quadrature."""
    s, w = quadrature(2 * ORDER)
    _, q, _ = learned_spectrum(p[:, None, :] * s[None, :, None], a, theta)
    if q.min() <= 0 or np.max(np.abs(q.sum(axis=-1) - 1)) > 1e-12:
        raise ValueError("Invalid occupation on a learned path.")
    ends = np.einsum("s,bsi->bi", w, q)
    distance = np.linalg.norm(ends - targets, ord=1, axis=1)
    affinity = np.sum(np.sqrt(a * q), axis=-1)
    density = 0.5 * np.sum((np.sqrt(a) - np.sqrt(q))**2, axis=-1) * (1 + affinity)
    return density @ (w / s), distance, q.min()


def dual_errors(a, targets, p, value, ref_value):
    """Decompose the relative cost error at the fitted terminal momenta."""
    h, r, _ = exact_spectrum(p, a)
    phi = h + np.sum(a * np.log(r), axis=1)
    fitted_phi = np.sum(targets * p, axis=1) - value
    ratio = targets / (a * r)
    loss = np.sum(a * (ratio - 1 - np.log(ratio)), axis=1)
    np.testing.assert_allclose(value - ref_value, phi - fitted_phi - loss, rtol=0, atol=1e-13)
    return (phi - fitted_phi) / ref_value, loss / ref_value


def experiment(d, output, trial):
    m = d + 1
    a = 1 + 0.4 * np.cos(2 * np.pi * np.arange(m) / m)
    a /= a.sum()
    rng = np.random.default_rng(71000 + d)
    train_p = momenta(rng, N_TRAIN, m)
    test_p = momenta(rng, N_TEST, m)
    targets = interior_targets(rng, a)
    # Only the training sample changes between trials.
    seed = 71000 + d + 1000 * trial
    if trial:
        train_p = momenta(np.random.default_rng(seed), N_TRAIN, m)
    assert np.linalg.matrix_rank(train_p) == d
    start = perf_counter()
    theta, stats = train(train_p, a)
    stats["training_seconds"] = perf_counter() - start
    h, _, omega = exact_spectrum(test_p, a)
    # Check the fast rank-one reference against a dense symmetric eigensolve.
    sym = np.outer(np.sqrt(a), np.sqrt(a)) - np.eye(m)
    eig = np.linalg.eigvalsh(sym + np.array([np.diag(p) for p in test_p[:16]]))[:, -1]
    np.testing.assert_allclose(eig, h[:16], atol=1e-13, rtol=0)
    predicted, gradient, rows = learned_spectrum(test_p, a, theta)
    if np.any(h < predicted - 1e-13) or np.any(h > rows.max(axis=1) + 1e-13):
        raise ValueError("Spectral bound failed.")
    direction = test_p[16:32]
    plus = learned_spectrum(test_p[:16] + 1e-5 * direction, a, theta)[0]
    minus = learned_spectrum(test_p[:16] - 1e-5 * direction, a, theta)[0]
    np.testing.assert_allclose((plus-minus) / 2e-5, np.sum(gradient[:16] * direction, axis=1),
                               atol=2e-9, rtol=0)
    start = perf_counter()
    p, value, residual = shoot(targets, a, theta, ORDER)
    times = np.linspace(0, 1, 65)
    paths = learned_paths(p, a, theta, times)
    stats["path_seconds"] = perf_counter() - start
    action, endpoint, min_q = rescore(p, a, theta, targets)
    phi2, _ = dual_and_endpoint(p, a, theta, 2 * ORDER)
    refined = np.sum(p * targets, axis=1) - phi2
    # These references enter only after the terminal momenta and paths are computed.
    ref_value = np.sum(a * np.log(a / targets), axis=1)
    ref_p = 1 - a / targets
    ref_paths = a * exact_spectrum(ref_p[:, None, :] * times[None, :, None], a)[1]
    path_error = np.linalg.norm(paths - ref_paths, ord=1, axis=2)
    rel_error = np.abs(value / ref_value - 1)
    spectral, terminal = dual_errors(a, targets, p, value, ref_value)
    if paths.min() <= 0 or np.max(np.abs(paths.sum(axis=-1) - 1)) > 1e-12:
        raise ValueError("Path left the simplex.")
    stats.update(d=d, trial=trial, seed=seed, rms_h=np.sqrt(np.mean((predicted-h)**2)),
                 max_h=np.max(np.abs(predicted-h)), max_bound=np.max(rows.max(axis=1)-predicted),
                 max_velocity_l1=np.max(np.sum(np.abs(omega-gradient), axis=1)),
                 max_rel_v=rel_error.max(), median_rel_v=np.median(rel_error),
                 max_path_l1=path_error.max(), max_endpoint_l1=max(residual.max(),endpoint.max()),
                 max_action_rel_gap=np.max(np.abs(action/ref_value-1)),
                 min_rel_spectral=spectral.min(), max_rel_spectral=spectral.max(),
                 max_rel_terminal_loss=terminal.max(),
                 max_quadrature_change=np.max(np.abs(refined-value)),
                 min_occupation=min_q, max_abs_p=np.max(np.abs(p)),
                 min_v=ref_value.min(), max_v=ref_value.max())
    arrays = dict(weights=theta, predicted=predicted, upper=rows.max(axis=1), p=p,
                  value=value, action=action, endpoint=endpoint, paths=paths)
    if trial == 0:
        arrays.update(a=a, test_p=test_p, h=h, targets=targets, ref_value=ref_value,
                      times=times, ref_paths=ref_paths)
    np.savez_compressed(output / f"d{d}_fit{trial}.npz", **arrays)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, nargs="+", default=DIMENSIONS)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "simplex")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    results = []
    with threadpool_limits(limits=1):
        for d in args.dimensions:
            for trial in range(N_FITS):
                stats = experiment(d, args.output, trial)
                print(f"d={d}, fit={trial}, maximum relative error {stats['max_rel_v']:.3g}",
                      flush=True)
                results.append(stats)
    report = dict(n_train=N_TRAIN, n_test=N_TEST, n_targets=N_TARGETS, quadrature=ORDER,
                  radius=P_RADIUS, results=results)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
