"""Numerical Legendre transforms for the cooperative calcium count chain."""

import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.linalg.lapack import dstemr
from scipy.optimize.elementwise import find_root

from cooperative_model import COOP, COUNTS, N, SHAPE, P_RANGE, V_RANGE, CooperativeMLP, SEEDS
from morris_lecar_spectrum import coefficients, opening_rate


def _occupation_moments(v):
    weights = SHAPE * opening_rate(v)[..., None] ** COUNTS
    weights /= weights.sum(axis=-1, keepdims=True)
    mean = np.sum(weights * COUNTS, axis=-1)
    variance = np.sum(weights * (COUNTS - mean[..., None])**2, axis=-1)
    return mean / N, variance / (9 * N)


def cooperative_mean(v):
    """Mean open fraction under the frozen cooperative channel law."""
    return _occupation_moments(v)[0]


def fit_spectrum(seed=SEEDS[0]):
    return CooperativeMLP(seed)


def _direct_spectrum(v, p, voltage_gradient=False):
    """Principal eigenpair only, via LAPACK's selected tridiagonal eigensolver."""
    v, p = np.broadcast_arrays(v, p)
    shape = v.shape
    v, p = v.ravel(), p.ravel()
    a, base, _ = coefficients(v, 0.)
    birth = opening_rate(v)[:, None] * (N - COUNTS) * COOP
    diag = (a * p)[:, None] * (COUNTS / N) - birth - COUNTS
    # STEMR expects a workspace entry after the last off-diagonal element.
    edge = np.zeros_like(diag)
    edge[:, :-1] = np.sqrt(birth[:, :-1] * COUNTS[1:])
    h = np.empty_like(v, dtype=float)
    speed = np.empty_like(h)
    derivative = np.empty_like(h) if voltage_gradient else None
    for i in range(len(v)):
        # range=2 and il=iu=N+1 select the single largest eigenvalue.
        count, values, vectors, info = dstemr(diag[i], edge[i].copy(), 2,
                                               0., 0., N + 1, N + 1)
        if info != 0 or count != 1:
            raise ArithmeticError(f"Tridiagonal principal eigenpair failed (info={info}).")
        u = vectors[:, 0]
        squared = u * u
        h[i] = values[0] + p[i] * base[i]
        speed[i] = base[i] + (a[i] / N) * np.dot(squared, COUNTS)
        if voltage_gradient:
            # -u' (dQ_sym/dv) u at fixed occupation tilt k=A(v)p.
            derivative[i] = (np.dot(squared, birth[i])
                             - np.dot(u[:-1] * u[1:], edge[i, :-1])) / 9
    if voltage_gradient:
        return h.reshape(shape), speed.reshape(shape), derivative.reshape(shape)
    return h.reshape(shape), speed.reshape(shape)


def _numerical_dual(v, q, evaluator):
    """Invert velocity by a bracketed scalar root solve at each requested point."""
    v, q = np.broadcast_arrays(v, q)
    a, base, _ = coefficients(v, 0.)
    target = base + a * q
    lo = np.full(v.shape, P_RANGE[0])
    hi = np.full(v.shape, P_RANGE[1])

    def residual(p, voltage, velocity):
        return evaluator(voltage, p)[1] - velocity

    root = find_root(residual, (lo, hi), args=(v, target),
                     tolerances=dict(xatol=2e-14, xrtol=1e-13, fatol=2e-14))
    if not np.all(root.success):
        raise ValueError("Numerical Legendre inversion failed on the prescribed momentum interval.")
    p = root.x
    value = p * target - evaluator(v, p)[0]
    return value, p


def direct_density(v, q):
    """Compute (occupation cost, voltage momentum) independently of either spline."""
    return _numerical_dual(v, q, _direct_spectrum)


def direct_density_grad(v, q):
    """Cost and its v- and q-derivatives at fixed q and fixed v respectively."""
    cost, p = direct_density(v, q)
    dv = _direct_spectrum(v, p, voltage_gradient=True)[2]
    return cost, dv, p * coefficients(v, 0.)[0]


class CooperativeActionTable:
    def __init__(self, voltage, factor, values, momenta):
        self.voltage = voltage
        self.factor = factor
        self.values = values
        self.momenta = momenta
        self.table = RectBivariateSpline(voltage, factor, values, s=0)

    def coordinates(self, v, q):
        typical = cooperative_mean(v)
        factor = q / typical
        inside = ((v >= self.voltage[0]) & (v <= self.voltage[-1]) &
                  (factor >= self.factor[0]) & (factor <= self.factor[-1]))
        return typical, factor, inside

    def __call__(self, v, q):
        v, q = np.broadcast_arrays(v, q)
        typical, dtypical = _occupation_moments(v)
        y = q / typical
        x0 = np.clip(v, self.voltage[0], self.voltage[-1])
        y0 = np.clip(y, self.factor[0], self.factor[-1])
        cost = self.table.ev(x0, y0)
        gx = self.table.ev(x0, y0, dx=1)
        gy = self.table.ev(x0, y0, dy=1)
        # C1 extension for line-search trials only. The mixed term matches the
        # extended gradients at corners. Accepted paths are checked separately.
        ex, ey = v - x0, y - y0
        if np.any(ex) or np.any(ey):
            gxy = self.table.ev(x0, y0, dx=1, dy=1)
            cost = cost + gx * ex + gy * ey + gxy * ex * ey + .1 * ex**2 + 2 * ey**2
            gx = gx + gxy * ey + .2 * ex
            gy = gy + gxy * ex + 4 * ey
        return cost, gx - gy * y * dtypical / typical, gy / typical


def build_table(method, n_voltage=65, n_factor=99):
    """Build one action table, using only the requested spectral evaluator."""
    voltage = np.linspace(*V_RANGE, n_voltage)
    left = max(3, n_factor // 3)
    factor = np.r_[np.linspace(.6, 1., left),
                   np.linspace(1., 1.75, n_factor - left + 1)[1:]]
    evaluator = _direct_spectrum if method == "direct" else method.evaluate
    vv = np.broadcast_to(voltage[:, None], (n_voltage, n_factor))
    q = cooperative_mean(vv) * factor
    # Diagnostic for derivative-based maximization of the learned transform.
    # For the direct symbol strict convexity follows from distinct mode drifts.
    if method != "direct":
        testp = np.linspace(*P_RANGE, 257)
        velocities = evaluator(voltage[:, None], testp[None, :])[1]
        min_slope = float(np.min(np.diff(velocities, axis=1) / np.diff(testp)))
        if min_slope <= 0:
            raise ArithmeticError("The fitted velocity failed its monotonicity check.")
    values, momenta = _numerical_dual(vv, q, evaluator)
    ans = CooperativeActionTable(voltage, factor, values, momenta)
    if method != "direct":
        ans.min_sampled_curvature = min_slope
    return ans
