"""Cooperative count generator, positive neural Perron vector and held-out tests."""

from math import comb

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy.optimize import minimize

from morris_lecar_spectrum import N_CHANNELS as N, coefficients, opening_rate


RHO = 1.5
COUNTS = np.arange(N + 1)
COOP = 1.0 + RHO * COUNTS / (N - 1)
SHAPE = np.array([comb(N, n) * np.prod(COOP[:n]) for n in COUNTS])


def inputs(v, p):
    v, p = np.broadcast_arrays(v, p)
    alpha = opening_rate(v)[..., None]
    force, baseline, _ = coefficients(v, 0.0)
    f = baseline[..., None] + force[..., None] * COUNTS / N
    b = alpha * (N - COUNTS) * COOP
    pi = SHAPE * alpha**COUNTS
    return f, b, pi


def reference(v, p):
    f, b, pi = inputs(v, p)
    m = np.zeros(f.shape + (N + 1,))
    m[..., COUNTS, COUNTS] = p[..., None] * f - b - COUNTS
    edge = np.sqrt(b[..., :-1] * COUNTS[1:])
    m[..., COUNTS[:-1], COUNTS[1:]] = m[..., COUNTS[1:], COUNTS[:-1]] = edge
    vals, vecs = np.linalg.eigh(m)
    top = np.abs(vecs[..., -1])
    log_r = np.log(top) - 0.5 * np.log(pi)
    return vals[..., -1], np.sum(top**2 * f, axis=-1), np.diff(log_r, axis=-1)


def readout(v, p, step, dstep=None):
    f, b, pi = inputs(v, p)
    zeros = np.zeros(step.shape[:-1] + (1,))
    log_r = np.concatenate([zeros, np.cumsum(step, axis=-1)], axis=-1)
    weight = pi * np.exp(2 * log_r)
    weight /= weight.sum(axis=-1, keepdims=True)
    rows = p[..., None] * f
    rows[..., :-1] += b[..., :-1] * np.expm1(step)
    rows[..., 1:] += COUNTS[1:] * np.expm1(-step)
    h = np.sum(weight * rows, axis=-1)
    speed = np.sum(weight * f, axis=-1)
    if dstep is not None:
        dlog = np.concatenate([zeros, np.cumsum(dstep, axis=-1)], axis=-1)
        speed += 2 * np.sum(weight * (rows - h[..., None]) * dlog, axis=-1)
    return h, speed, np.ptp(rows, axis=-1)


def optimal_common_ratios(v, p):
    # R(r_n=s^n) is rational in z=s sqrt(alpha). Its derivative numerator
    # is polynomial. Compare every positive stationary point and both limits.
    den = np.zeros(2 * N + 1)
    den[::2] = SHAPE
    f, b, _ = inputs(v, p)
    alpha = opening_rate(v)
    selected = []
    for i in range(len(p)):
        num = np.zeros_like(den)
        num[::2] = SHAPE * (p[i] * f[i] - b[i] - COUNTS)
        num[1::2] = 2 * SHAPE[:-1] * b[i, :-1] / np.sqrt(alpha[i])
        deriv = poly.polysub(poly.polymul(poly.polyder(num), den),
                             poly.polymul(num, poly.polyder(den)))
        # The degree 4N-1 term cancels identically in this derivative.
        roots = poly.polyroots(deriv[:4*N-1])
        z = roots.real[(roots.real > 0) & (np.abs(roots.imag) < 1e-7)]
        if len(z) == 0:
            raise ArithmeticError("No positive stationary ratio found.")
        value = poly.polyval(z, num) / poly.polyval(z, den)
        k = np.argmax(value)
        if value[k] < max(num[0]/den[0], num[-1]/den[-1]):
            raise ArithmeticError("A limiting vector exceeds the interior optimum.")
        selected.append(np.log(z[k] / np.sqrt(alpha[i])))
    step = np.broadcast_to(np.asarray(selected)[:, None], (len(v), N))
    # At the optimized ratio the envelope theorem removes its p derivative.
    return readout(v, p, step)


V_RANGE = (-42., -18.)
P_RANGE = (-.22, .24)


SEEDS = (27183, 27184, 27185)
HOLDOUT_SEED = 12745
WIDTH = 32
MAX_ITERATIONS = 3000


def scaled_inputs(v, p):
    v, p = np.broadcast_arrays(v, p)
    return np.column_stack(((v.ravel() - np.mean(V_RANGE)) * 2 / np.ptp(V_RANGE),
                            (p.ravel() - np.mean(P_RANGE)) * 2 / np.ptp(P_RANGE)))


def unpack(parameters):
    a, b, c = 2 * WIDTH, 3 * WIDTH, (3 + N) * WIDTH
    return (parameters[:a].reshape(2, WIDTH), parameters[a:b],
            parameters[b:c].reshape(WIDTH, N), parameters[c:])


class CooperativeMLP:
    """Jointly train a two-input tanh layer and eight affine output heads."""

    def __init__(self, seed):
        vv, pp = np.meshgrid(np.linspace(*V_RANGE, 38), np.linspace(*P_RANGE, 58),
                             indexing="ij")
        inputs = scaled_inputs(vv, pp)
        ratios = reference(vv, pp)[2]
        targets = (ratios / pp[..., None]).reshape(-1, N)
        self.mean = targets.mean(axis=0)
        self.scale = targets.std(axis=0)
        labels = (targets - self.mean) / self.scale
        rng = np.random.default_rng(seed)
        w = rng.uniform(-np.sqrt(6 / (2 + WIDTH)), np.sqrt(6 / (2 + WIDTH)), (2, WIDTH))
        o = rng.uniform(-np.sqrt(6 / (WIDTH + N)), np.sqrt(6 / (WIDTH + N)), (WIDTH, N))
        initial = np.concatenate([w.ravel(), np.zeros(WIDTH), o.ravel(), np.zeros(N)])

        def value_gradient(parameters):
            w, bias, out, offset = unpack(parameters)
            hidden = np.tanh(inputs @ w + bias)
            residual = hidden @ out + offset - labels
            output_gradient = residual / residual.size
            hidden_gradient = (output_gradient @ out.T) * (1 - hidden**2)
            grad = np.concatenate([(inputs.T @ hidden_gradient).ravel(),
                                   hidden_gradient.sum(axis=0),
                                   (hidden.T @ output_gradient).ravel(),
                                   output_gradient.sum(axis=0)])
            return 0.5 * np.mean(residual**2), grad

        options = dict(maxiter=MAX_ITERATIONS, maxfun=2 * MAX_ITERATIONS,
                       ftol=1e-16, gtol=1e-10, maxcor=30)
        result = minimize(value_gradient, initial, method="L-BFGS-B", jac=True,
                          options=options)
        self.parameters = result.x
        self.stats = dict(architecture=[2, WIDTH, int(N)], trainable=int(initial.size),
                          activation="tanh", dtype="float64", seed=seed,
                          inputs="(v,p) separately mapped to [-1,1]",
                          targets="adjacent log ratios / p, standardized by training column",
                          initialization="Glorot uniform weights, zero biases",
                          train_grid=[38, 58], voltage=V_RANGE, momentum=P_RANGE,
                          optimizer="full-batch L-BFGS-B, analytic backpropagation",
                          loss="half mean squared standardized residual",
                          options=options, iterations=int(result.nit),
                          termination=str(result.message), final_loss=float(result.fun),
                          gradient_inf=float(np.max(np.abs(result.jac))))

    def _increments(self, v, p, derivative):
        v, p = np.broadcast_arrays(v, p)
        w, bias, out, offset = unpack(self.parameters)
        hidden = np.tanh(scaled_inputs(v, p) @ w + bias)
        shape = p.shape + (N,)
        base = ((hidden @ out + offset) * self.scale + self.mean).reshape(shape)
        step = p[..., None] * base
        if not derivative:
            return step
        dhidden = (1 - hidden**2) * (2 / np.ptp(P_RANGE)) * w[1]
        dbase = ((dhidden @ out) * self.scale).reshape(shape)
        return step, base + p[..., None] * dbase


    def log_ratios(self, v, p):
        return self._increments(v, p, False)

    def evaluate(self, v, p):
        """Return H(v,0,p,0), its full momentum derivative, and both row bounds."""
        v, p = np.broadcast_arrays(v, p)
        step, dstep = self._increments(v, p, True)
        f, b, pi = inputs(v, p)
        zeros = np.zeros(v.shape + (1,))
        g = np.concatenate((zeros, np.cumsum(step, axis=-1)), axis=-1)
        dg = np.concatenate((zeros, np.cumsum(dstep, axis=-1)), axis=-1)
        omega = pi * np.exp(2 * g)
        omega /= omega.sum(axis=-1, keepdims=True)
        rows = p[..., None] * f
        rows[..., :-1] += b[..., :-1] * np.expm1(step)
        rows[..., 1:] += COUNTS[1:] * np.expm1(-step)
        h = np.sum(omega * rows, axis=-1)
        speed = np.sum(omega * (f + 2 * (rows - h[..., None]) * dg), axis=-1)
        return h, speed, np.min(rows, axis=-1), np.max(rows, axis=-1)


    @classmethod
    def from_archive(cls, arrays):
        network = cls.__new__(cls)
        network.parameters = arrays["network_parameters"]
        network.mean = arrays["output_mean"]
        network.scale = arrays["output_scale"]
        if network.parameters.shape != (3*WIDTH+(WIDTH+1)*N,) or network.mean.shape != (N,) or network.scale.shape != (N,):
            raise ValueError("Invalid archived network dimensions.")
        return network


def heldout(model):
    rng = np.random.default_rng(HOLDOUT_SEED)
    v = rng.uniform(*V_RANGE, 1024)
    p = rng.uniform(*P_RANGE, len(v))
    true_h, true_speed, ratios = reference(v, p)
    h, speed, lo, hi = model.evaluate(v, p)
    if np.any(lo > true_h + 2e-13) or np.any(hi < true_h - 2e-13):
        raise ArithmeticError("Row interval failed at a held-out point.")
    return dict(seed=HOLDOUT_SEED, n=len(v),
                H_max=float(np.max(np.abs(h - true_h))),
                H_rmse=float(np.mean((h - true_h)**2)**.5),
                speed_max=float(np.max(np.abs(speed - true_speed))),
                width_max=float(np.max(hi-lo)), width_median=float(np.median(hi-lo)),
                log_ratio_max=float(np.max(np.abs(model.log_ratios(v, p) - ratios))))


