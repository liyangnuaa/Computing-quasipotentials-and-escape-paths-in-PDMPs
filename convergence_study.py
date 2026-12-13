"""Population spectral, fitting and quadrature refinement experiments for the article."""

import json
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre
from threadpoolctl import threadpool_limits

import hybrid_neuron_test as population


def perturbed_readout(x, p, strength):
    """Perturb the right Perron vector by exp(strength * p * mode)."""
    cap = population.K
    _, vectors = np.linalg.eigh(population.symbol(x, p, cap))
    top = np.abs(vectors[..., -1])
    tilted = top * np.exp(strength * p[:, None] * np.arange(cap + 1))
    right = tilted / np.sqrt(population.poisson_weights(x, cap))
    increments = np.diff(np.log(right), axis=1)
    rows = p[:, None] * population.kinetic(x, cap)
    rows[:, :-1] += population.firing(x)[:, None] * np.expm1(increments)
    rows[:, 1:] += np.arange(1, cap + 1) * np.expm1(-increments)
    weights = tilted**2
    rayleigh = np.sum(weights * rows, axis=1) / weights.sum(axis=1)
    return rayleigh, rows.min(axis=1), rows.max(axis=1)


def direct_value(x, p):
    return population.oracle(x, p, population.K)


def gauss_barrier(start, saddle, count):
    z, weights = roots_legendre(count)
    x = start + (saddle - start) * (z + 1) / 2
    branch = population.activation_momentum(np.r_[start, x, saddle], direct_value)
    return float((saddle - start) * (weights @ branch[1:-1]) / 2)


def max_error(prediction, reference):
    return float(np.max(np.abs(prediction - reference)))


def main():
    start, saddle, _ = population.equilibria(population.K)
    count = 1536
    rng = np.random.default_rng(population.SEED + 100)
    x = rng.uniform(start, saddle, count)
    p = rng.uniform(-0.12, 0.68, count)
    reference = direct_value(x, p)
    _, vectors = np.linalg.eigh(population.symbol(x, p, population.K))
    ref_velocity = np.sum(vectors[..., -1]**2 * population.kinetic(x, population.K), axis=1)

    grid = np.linspace(start, saddle, 1025)
    direct_branch = population.activation_momentum(grid, direct_value)
    grid_barrier = np.trapezoid(direct_branch, grid)
    def check_fit(width, seed):
        net = population.PopulationMLP.fit(start, saddle, width=width, seed=seed, maxiter=350)
        value, velocity, row_width = net.estimate(x, p)
        branch = population.activation_momentum(grid, lambda u, z: net.estimate(u, z)[0])
        return dict(hidden_width=width, parameters=13*width+10, train_seed=seed,
                    iterations=net.training["iterations"], training_points=2204,
                    h_error=max_error(value, reference), velocity_error=max_error(velocity, ref_velocity),
                    width=float(np.max(row_width)),
                    same_grid_barrier_error=abs(float(np.trapezoid(branch, grid) - grid_barrier)))

    fits = [check_fit(width, 7121) for width in (8, 16, 24, 32)]
    initialized_fits = [fits[-1]] + [check_fit(32, seed) for seed in (7122, 7123)]

    perturbed = []
    for strength in 2.0**(-np.arange(3, 8)):
        value, lower, upper = perturbed_readout(x, p, strength)
        if np.any(value > reference + 1e-13) or np.any(lower > reference + 1e-13) or np.any(upper < reference - 1e-13):
            raise ArithmeticError("Spectral predictions failed the enclosure check.")
        branch = population.activation_momentum(grid, lambda u, z: perturbed_readout(u, z, strength)[0])
        perturbed.append(dict(strength=float(strength), h_error=max_error(value, reference),
                              width=float(np.max(upper - lower)),
                              same_grid_barrier_error=abs(float(np.trapezoid(branch, grid) - grid_barrier))))
    slopes = {}
    for name in ("width", "h_error", "same_grid_barrier_error"):
        slopes[name] = float(np.polyfit(np.log([row["strength"] for row in perturbed]),
                                        np.log([row[name] for row in perturbed]), 1)[0])

    gauss = {n: gauss_barrier(start, saddle, n) for n in [48, 96, 192]}
    trapezoids = []
    for stride in [8, 4, 2, 1]:
        barrier = np.trapezoid(direct_branch[::stride], grid[::stride])
        trapezoids.append(dict(intervals=(len(grid) - 1) // stride, barrier=float(barrier),
                               absolute_error=abs(float(barrier - gauss[192]))))
    quadrature_order = float(np.polyfit(-np.log([r["intervals"] for r in trapezoids]),
                                        np.log([r["absolute_error"] for r in trapezoids]), 1)[0])
    return dict(cap=population.K, holdout_seed=population.SEED + 100, holdout_queries=count,
                barrier_intervals=len(grid) - 1, direct_grid_barrier=float(grid_barrier),
                trained_fits=fits, width_32_seed_comparison=initialized_fits,
                controlled_perturbations=perturbed, perturbation_slopes=slopes,
                gauss_legendre_barriers=gauss, direct_trapezoids=trapezoids,
                trapezoidal_order=quadrature_order)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        results = main()
    path = Path(__file__).resolve().parent / "results" / "convergence_study.json"
    path.parent.mkdir(exist_ok=True)
    output = json.dumps(results, indent=2, allow_nan=False)
    path.write_text(output + "\n", encoding="utf-8")
    print(output)
