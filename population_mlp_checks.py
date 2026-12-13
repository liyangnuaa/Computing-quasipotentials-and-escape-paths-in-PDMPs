"""Nodal barrier enclosure and evaluation timings for the population MLP."""
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from threadpoolctl import threadpool_limits

import hybrid_neuron_test as model


def normalized_ratio_training_check(network):
    """Training residual and global Lipschitz bound for g_i/p in scaled inputs."""
    x, target = model.training_data(network.low, network.high)
    predicted = model.features(x, network.hidden) @ network.output[:-1] + network.output[-1]
    norm_input = float(np.abs(network.hidden[:-1]).sum(axis=0).max())
    norm_output = float(np.abs(network.output[:-1]).sum(axis=0).max())
    return {"max_abs_training_residual": float(np.abs(predicted - target).max()),
            "input_layer_infinity_norm": norm_input, "output_layer_infinity_norm": norm_output,
            "lipschitz_product_bound": norm_input * norm_output,
            "training_fill_distance_infinity": max(1/37, 1/57)}


def root_bracket(network, grid):
    x = grid[1:-1]
    bounds = []
    for lower in (True, False):
        lo, hi = np.zeros_like(x), np.full_like(x, 0.68)
        if not lower and np.any(network.readout(x, hi)[0] <= 1e-12):
            raise RuntimeError("The upper endpoint does not bracket the activation root.")
        for _ in range(40):
            p = (lo + hi) / 2
            value, _, _, upper_row = network.readout(x, p)
            advance = upper_row < -1e-12 if lower else value <= 1e-12
            lo, hi = np.where(advance, p, lo), np.where(advance, hi, p)
        bounds.append(np.r_[0.0, lo if lower else hi, 0.0])
    return bounds


def direct(x, p):
    values, vectors = np.linalg.eigh(model.symbol(x, p, model.K))
    speed = np.sum(vectors[..., -1]**2 * model.kinetic(x, model.K), axis=-1)
    return values[..., -1], speed


def batch_time(evaluator, x, p):
    evaluator(x, p)
    groups = []
    for _ in range(7):
        start = perf_counter()
        for _ in range(8):
            evaluator(x, p)
        groups.append((perf_counter() - start) / 8)
    return float(np.median(groups))


def main():
    out = Path(__file__).resolve().parent / "results"
    with np.load(out / "hybrid_neuron.npz") as data:
        x, p, grid, reference_root = (data[k] for k in ("test_x", "test_p", "x", "direct_p"))
        low, high = data["interval"]
        archived = model.PopulationMLP.from_archive(data)
    start = perf_counter()
    network = model.PopulationMLP.fit(low, high)
    network_fit = perf_counter() - start
    replay_difference = float(np.max(np.abs(network.estimate(x, p)[0] - archived.estimate(x, p)[0])))
    lower, upper = root_bracket(archived, grid)
    if np.any(reference_root < lower - 1e-12) or np.any(reference_root > upper + 1e-12):
        raise RuntimeError("The direct spectral root lies outside a nodal bracket.")

    times = {}
    for key, evaluator in [("direct", direct), ("mlp", archived.estimate)]:
        times[key] = {n: batch_time(evaluator, x[:n], p[:n]) for n in (1, 64, 1024)}
    return {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "blas_threads": 1,
                        "processor": os.environ.get("PROCESSOR_IDENTIFIER", platform.machine())},
        "discrete_barrier_interval": [float(np.trapezoid(q, grid)) for q in (lower, upper)],
        "max_nodal_momentum_width": float(np.max(upper - lower)),
        "normalized_ratio_training_check": normalized_ratio_training_check(archived),
        "max_abs_retrained_h_difference": replay_difference,
        "fit_seconds": {"mlp": network_fit}, "batch_seconds": times,
    }


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        report = main()
    output = Path(__file__).resolve().parent / "results" / "population_mlp_checks.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
