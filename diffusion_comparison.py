"""Compare the full fast-switching action with its covariance-matched quadratic expansion.

Run hybrid_neuron_test.py and morris_lecar_test.py to generate the reference
datasets before running this script. Both approximations use the same averaged
drift, reference endpoints and discretizations as the corresponding PDMP.
"""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from hybrid_neuron_test import K, kinetic, poisson_weights, symbol
from morris_lecar_test import N_CHANNELS, occupation_cost, opening_rate, solve_path


def population_quadratic_momentum(x):
    pi = poisson_weights(x, K)
    pi /= pi.sum(axis=1, keepdims=True)
    generator = symbol(x, np.zeros_like(x), K, symmetric=False)
    f = kinetic(x, K)
    drift = (pi * f).sum(axis=1)
    centered = f - drift[:, None]
    # -Q chi = f - drift, with pi.T chi = 0.
    chi = np.linalg.solve(-generator + pi[:, None, :], centered[..., None])[..., 0]
    diffusivity = (pi * centered * chi).sum(axis=1)
    return -drift / diffusivity


def calcium_quadratic_density(v, q):
    alpha = opening_rate(v)
    typical = alpha / (1 + alpha)
    typical_derivative = alpha / (9 * (1 + alpha)**2)
    factor = N_CHANNELS * (1 + alpha)**3 / (4 * alpha)
    difference = q - typical
    cost = factor * difference**2
    dq = 2 * factor * difference
    dv = cost * (3 * typical - 1) / 9 - dq * typical_derivative
    return cost, dv, dq


def compare_population(archive):
    with np.load(archive) as data:
        x = data["x"]
        exact = float(data["V"][-1])
        p = population_quadratic_momentum(x)
        quadratic = float(np.trapezoid(p, x))
        return dict(segments=x.size - 1, perron_action=exact, quadratic_action=quadratic,
                    relative_difference=quadratic / exact - 1)


def compare_calcium(archive):
    with np.load(archive) as data:
        start, saddle = data["rest"], data["saddle"]
        exact = float(data["potential"][-1])
        dt = data["t"][1] - data["t"][0]
        quadratic_on_perron = float(dt * np.sum(calcium_quadratic_density(data["v_mid"], data["q"])[0]))
    refinement = []
    guess = "detour"
    for segments, duration in ((80, 160.0), (260, 260.0), (520, 260.0), (600, 300.0)):
        path = solve_path(start, *saddle, segments, duration, guess, calcium_quadratic_density)
        guess = path["v"]
        value = float(path["potential"][-1])
        refinement.append(dict(segments=segments, duration_ms=duration, quadratic_action=value))
        if segments == 520:
            quadratic = value
            true_on_quadratic = float(duration / segments * np.sum(occupation_cost(path["v_mid"], path["q"])[0]))
    return dict(segments=520, duration_ms=260.0, perron_action=exact,
                quadratic_action=quadratic, relative_difference=quadratic / exact - 1,
                perron_action_on_quadratic_path=true_on_quadratic,
                quadratic_action_on_perron_path=quadratic_on_perron, refinement=refinement)


def compare(directory, population_archive=None):
    return dict(population=compare_population(population_archive or directory / "hybrid_neuron.npz"),
                morris_lecar=compare_calcium(directory / "morris_lecar_path.npz"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--population", type=Path, help="Optional separate population archive")
    args = parser.parse_args()
    destination = args.out
    with threadpool_limits(limits=1):
        results = compare(destination, args.population)
    report = json.dumps(results, indent=2) + "\n"
    (destination / "diffusion_comparison.json").write_text(report, encoding="utf-8")
    print(report)
