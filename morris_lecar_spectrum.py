"""Positive Perron surrogate for the fast Ca-channel Morris–Lecar model.

Training and held-out labels come from complete nine-by-nine symmetric
similarity transforms of the birth–death symbol. Run this file for a fixed-seed
validation. Potential and path computations use morris_lecar_test.py.
"""

from math import comb
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits


N_CHANNELS = 8
COUNTS = np.arange(N_CHANNELS + 1)
LOG_COMBINATIONS = np.log([comb(N_CHANNELS, int(k)) for k in COUNTS])


def opening_rate(v):
    return np.exp((np.asarray(v) + 1.2) / 9.0)


def coefficients(v, w):
    """Return Ca drift range A, closed-channel voltage drift B, and K-gate drift."""
    v, w = np.broadcast_arrays(v, w)
    gate = 0.5 * (1.0 + np.tanh((v - 12.0) / 17.4))
    calcium = 4.0 * (120.0 - v) / 20.0
    baseline = (35.0 + 8.0 * w * (-84.0 - v) + 2.0 * (-60.0 - v)) / 20.0
    recovery = 0.0667 * np.cosh((v - 12.0) / 34.8) * (gate - w)
    return calcium, baseline, recovery


def spectral_reference(v, w, pv, pw):
    """Direct PF eigenvalue, its voltage-momentum derivative and log(r[n+1]/r[n])."""
    v, w, pv, pw = np.broadcast_arrays(v, w, pv, pw)
    alpha = opening_rate(v)[..., None]
    calcium, baseline, recovery = coefficients(v, w)
    force = baseline[..., None] + calcium[..., None] * COUNTS / N_CHANNELS
    up = alpha * (N_CHANNELS - COUNTS)
    diag = pv[..., None] * force + (pw * recovery)[..., None] - up - COUNTS
    offdiag = np.sqrt(up[..., :-1] * COUNTS[1:])
    matrix = np.zeros(v.shape + (N_CHANNELS + 1, N_CHANNELS + 1))
    matrix[..., COUNTS, COUNTS] = diag
    matrix[..., COUNTS[:-1], COUNTS[1:]] = offdiag
    matrix[..., COUNTS[1:], COUNTS[:-1]] = offdiag
    vals, vecs = np.linalg.eigh(matrix)
    eigvec = np.abs(vecs[..., :, -1])
    # Adjacent components of appreciable magnitude give a stable ratio.
    adjacent = np.argmax(eigvec[..., 1:] * eigvec[..., :-1], axis=-1)[..., None]
    log_pi = LOG_COMBINATIONS + np.log(alpha) * COUNTS
    log_r = np.log(np.maximum(eigvec, np.finfo(float).tiny)) - 0.5 * log_pi
    step = np.take_along_axis(np.diff(log_r, axis=-1), adjacent, axis=-1)[..., 0]
    speed = np.sum(eigvec**2 * force, axis=-1)
    return vals[..., -1], speed, step


class PerronSurrogate:
    """Fully connected tanh model for the normalized one-gate log ratio."""

    @classmethod
    def fit(cls, seed=157, v_bounds=(-42., -18.), pv_bounds=(-0.22, 0.24),
            n_train=2400, width=24, network_seed=27181, max_evaluations=800):
        result = cls()
        result.v_bounds, result.pv_bounds = tuple(v_bounds), tuple(pv_bounds)
        rng = np.random.default_rng(seed)
        # Preserve the published sample sequence, including its initial offset.
        rng.normal(size=360)
        rng.uniform(size=180)
        v = rng.uniform(*v_bounds, n_train)
        p = rng.uniform(*pv_bounds, n_train)
        if np.any(p == 0.):
            raise ValueError("Normalized training labels require nonzero sampled momenta.")
        _, _, g = spectral_reference(v, 0., p, 0.)
        normalized = g / p
        mean, scale = np.mean(normalized), np.std(normalized)
        target = (normalized - mean) / scale
        z = result.scaled_inputs(v, p)
        network_rng = np.random.default_rng(network_seed)
        initial = np.r_[network_rng.normal(size=2*width),
                        network_rng.uniform(-1., 1., width),
                        network_rng.normal(size=width)/np.sqrt(width), 0.]

        def parts(a):
            return a[:2*width].reshape(2, width), a[2*width:3*width], a[3*width:4*width], a[-1]

        def prediction(a, jacobian=False):
            weights, bias, output, offset = parts(a)
            hidden = np.tanh(z @ weights + bias)
            if not jacobian:
                return hidden @ output + offset - target
            slope = (1. - hidden**2) * output
            return np.column_stack((z[:, 0, None]*slope, z[:, 1, None]*slope,
                                    slope, hidden, np.ones(len(z))))

        train = least_squares(prediction, initial, jac=lambda a: prediction(a, True),
                              method="lm", x_scale=1., max_nfev=max_evaluations,
                              ftol=1e-12, xtol=1e-12, gtol=1e-12)
        result.hidden, result.bias, output, offset = parts(train.x)
        result.output = output * scale
        result.offset = offset * scale + mean
        result.nfev = train.nfev
        result.optimizer_status = train.status
        result.training_v, result.training_p = v, p
        result.training_g = g
        return result

    def scaled_inputs(self, v, p):
        v, p = np.broadcast_arrays(v, p)
        return np.stack((2*(v-self.v_bounds[0])/np.ptp(self.v_bounds)-1,
                         2*(p-self.pv_bounds[0])/np.ptp(self.pv_bounds)-1), axis=-1)

    def increments(self, v, p):
        z = self.scaled_inputs(v, p)
        hidden = np.tanh(z @ self.hidden + self.bias)
        ratio = hidden @ self.output + self.offset
        derivative = ((1. - hidden**2)*self.hidden[1]) @ self.output * (2/np.ptp(self.pv_bounds))
        return p*ratio, ratio+p*derivative

    def save(self, path, **diagnostics):
        names = ("v_bounds", "pv_bounds", "hidden", "bias", "output", "offset", "nfev",
                 "optimizer_status", "training_v", "training_p", "training_g")
        np.savez_compressed(path, **{k: getattr(self, k) for k in names}, **diagnostics)

    @classmethod
    def load(cls, path):
        result = cls()
        with np.load(path) as stored:
            result.v_bounds = tuple(stored["v_bounds"])
            result.pv_bounds = tuple(stored["pv_bounds"])
            for key in ("hidden", "bias", "output", "offset", "nfev", "optimizer_status",
                        "training_v", "training_p", "training_g"):
                setattr(result, key, stored[key])
        return result

    def evaluate(self, v, w, pv, pw):
        """Return Rayleigh H, its full voltage-momentum derivative and the row width."""
        v, w, pv, pw = np.broadcast_arrays(v, w, pv, pw)
        g, dg = self.increments(v, pv)
        calcium, baseline, recovery = coefficients(v, w)
        alpha = opening_rate(v)
        row0 = pv * baseline + pw * recovery + N_CHANNELS * alpha * np.expm1(g)
        rowN = pv * (baseline + calcium) + pw * recovery + N_CHANNELS * np.expm1(-g)
        odds = alpha * np.exp(2.0 * g)
        prob = odds / (1.0 + odds)
        h = row0 + prob * (rowN - row0)
        drift = baseline + calcium * prob
        speed = drift + 2.0 * dg * (rowN - row0) * prob * (1.0 - prob)
        return h, speed, np.abs(rowN - row0)

    def occupation_cost(self, v, u, return_momentum=False):
        """Fenchel cost for desired Ca occupation u within the fitted momentum range.

        The additive closed-channel voltage drift cancels in this transform.
        Rejecting unbracketed velocities prevents truncation from lowering a cost.
        """
        v, u = np.broadcast_arrays(v, u)
        calcium, baseline, _ = coefficients(v, 0.0)
        target = baseline + calcium * u
        lo = np.full(v.shape, self.pv_bounds[0])
        hi = np.full(v.shape, self.pv_bounds[1])
        if np.any(v < self.v_bounds[0]) or np.any(v > self.v_bounds[1]):
            raise ValueError("Voltage outside the fitted domain.")
        if np.any(target < self.evaluate(v, 0.0, lo, 0.0)[1]) or np.any(
                target > self.evaluate(v, 0.0, hi, 0.0)[1]):
            raise ValueError("Occupation requires momentum outside the fitted domain.")
        for _ in range(36):
            p = (lo + hi) / 2.0
            speed = self.evaluate(v, 0.0, p, 0.0)[1]
            lo = np.where(speed < target, p, lo)
            hi = np.where(speed < target, hi, p)
        p = (lo + hi) / 2.0
        cost = p * target - self.evaluate(v, 0.0, p, 0.0)[0]
        return (cost, p) if return_momentum else cost


def validation_samples(model, seed=911, n_test=2048):
    rng = np.random.default_rng(seed)
    v = rng.uniform(*model.v_bounds, n_test)
    w = rng.uniform(0.001, 0.035, n_test)
    pv = rng.uniform(*model.pv_bounds, n_test)
    pw = rng.uniform(-30.0, 30.0, n_test)
    h, speed, width = model.evaluate(v, w, pv, pw)
    h_ref, speed_ref, _ = spectral_reference(v, w, pv, pw)
    return dict(v=v, w=w, pv=pv, pw=pw, h=h, h_ref=h_ref, speed=speed,
                speed_ref=speed_ref, width=width)


def validation_metrics(samples):
    h_err = samples["h"] - samples["h_ref"]
    speed_err = samples["speed"] - samples["speed_ref"]
    return {
        "heldout_H_max_error": np.max(np.abs(h_err)),
        "heldout_H_rmse": np.mean(h_err**2)**0.5,
        "heldout_speed_max_error": np.max(np.abs(speed_err)),
        "heldout_PF_max_width": np.max(samples["width"]),
    }


def validate(model, seed=911, n_test=2048):
    return validation_metrics(validation_samples(model, seed, n_test))


def validate_path(model, path):
    with np.load(path) as data:
        args = [data[k] for k in ("v_mid", "w_mid", "pv", "pw")]
    h, speed, width = model.evaluate(*args)
    h_ref, speed_ref, _ = spectral_reference(*args)
    return {
        "path_H_max_error": np.max(np.abs(h - h_ref)),
        "path_speed_max_error": np.max(np.abs(speed - speed_ref)),
        "path_PF_max_width": np.max(width),
        "path_zero_energy_max_residual": np.max(np.abs(h)),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", help="Optional morris_lecar_path.npz to verify.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        fitted = PerronSurrogate.fit()
    samples = validation_samples(fitted)
    metrics = validation_metrics(samples)
    if args.path:
        metrics.update(validate_path(fitted, args.path))
    for metric, value in metrics.items():
        print(f"{metric:32s} {value:.8g}")
    dest = args.out / "morris_lecar_spectrum.npz"
    dest.parent.mkdir(exist_ok=True)
    tmp = dest.with_stem(dest.stem + "_new")
    fitted.save(tmp, **{"test_" + key: value for key, value in samples.items()},
                **metrics, train_seed=157, network_seed=27181, holdout_seed=911, n_train=2400)
    restored = PerronSurrogate.load(tmp)
    coordinates = [samples[key] for key in ("v", "w", "pv", "pw")]
    for rebuilt, key in zip(restored.evaluate(*coordinates), ("h", "speed", "width")):
        np.testing.assert_array_equal(rebuilt, samples[key])
    tmp.replace(dest)
