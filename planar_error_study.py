"""Check action bounds on two saved Morris--Lecar paths and local field stability."""

import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from morris_lecar_field import SEEDS
from morris_lecar_spectrum import spectral_reference, validate_path
from morris_lecar_spectrum import N_CHANNELS, PerronSurrogate, coefficients, opening_rate
from morris_lecar_test import LearnedActionDensity, occupation_cost, recovery_rate, w_inf


DATA = Path(__file__).resolve().parent / "results"


def path_diagnostics(saved, prefix, model, table):
    voltage = saved[prefix + "v"]
    recovery = saved[prefix + "w"]
    time = saved[prefix + "t"]
    momentum = saved[prefix + "pv"]
    accumulated = saved[prefix + "potential"]
    dt = float((time[-1] - time[0]) / (len(time) - 1))
    np.testing.assert_allclose(np.diff(time), dt, atol=5e-14, rtol=1e-12)

    # Reconstruct the same exponential midpoint update used by the path solver.
    v = (voltage[:-1] + voltage[1:]) / 2
    equilibrium = w_inf(v)
    half_decay = np.exp(-recovery_rate(v) * dt / 2)
    w = equilibrium + (recovery[:-1] - equilibrium) * half_decay
    np.testing.assert_allclose(recovery[1:], equilibrium +
                               (recovery[:-1] - equilibrium) * half_decay**2,
                               atol=2e-15, rtol=2e-14)
    calcium, base, _ = coefficients(v, w)
    speed = np.diff(voltage) / dt
    q = (speed - base) / calcium
    if not np.all(table.coordinates(v, q)[2]):
        raise ValueError("A reported segment is outside the fitted action table.")

    # For the independent channels, the analytic feasible occupation attains
    # the contraction, so its cost is also the exact discrete segment cost.
    exact = occupation_cost(v, q)[0]
    spline = table(v, q)[0]
    archived = np.diff(accumulated) / dt
    np.testing.assert_allclose(spline, archived, atol=1e-12, rtol=2e-9)

    # At p_w=0 row ratios are affine in the number of open channels. The
    # larger of the two endpoint rows is an upper bound on the Hamiltonian.
    log_ratio = model.increments(v, momentum)[0]
    row_closed = momentum * base + N_CHANNELS * opening_rate(v) * np.expm1(log_ratio)
    row_open = momentum * (base + calcium) + N_CHANNELS * np.expm1(-log_ratio)
    lower = momentum * speed - np.maximum(row_closed, row_open)
    if np.any(lower > exact + 5e-13):
        raise ArithmeticError("A computed Fenchel lower bound exceeds the reference cost.")

    density_error = spline - exact
    return {
        "segments": len(q),
        "duration_ms": float(time[-1] - time[0]),
        "spline_action": float(dt * np.sum(spline)),
        "exact_discrete_action_lower": float(dt * np.sum(lower)),
        "exact_discrete_action_upper": float(dt * np.sum(exact)),
        "max_abs_density_error": float(np.max(np.abs(density_error))),
        "time_integrated_abs_density_error": float(dt * np.sum(np.abs(density_error))),
        "abs_signed_action_difference": float(abs(dt * np.sum(density_error))),
        "max_spline_vs_archived_density_difference": float(np.max(abs(spline - archived))),
    }


def field_diagnostics(saved):
    test = saved["holdout"]
    labels = saved["potential"].ravel()[test]
    runs = []
    for seed in SEEDS:
        error = saved[f"prediction_{seed}"].ravel()[test] - labels
        residual = saved[f"hj_residual_{seed}"].ravel()[test]
        runs.append(dict(seed=seed, nfev=int(saved[f"nfev_{seed}"]),
                         heldout_value_rmse=float(np.sqrt(np.mean(error**2))),
                         heldout_value_error_max=float(np.max(abs(error))),
                         heldout_hj_residual_max=float(np.max(abs(residual)))))
    return dict(training_nodes=int(saved["training_mask"].sum()), heldout_nodes=len(test),
                width=int(saved["network_width"]), effective_parameters=96,
                max_label_window_change=float(np.max(abs(saved["horizon_delta"]))),
                maximum_label=float(np.max(saved["potential"])), runs=runs)


def main(directory, observation_path):
    model = PerronSurrogate.load(directory / "morris_lecar_spectrum.npz")
    table = LearnedActionDensity(model)
    v, p = np.meshgrid(np.linspace(*model.v_bounds, 65), np.linspace(*model.pv_bounds, 257),
                       indexing="ij")
    slope = model.evaluate(v, 0., p, 0.)[1]
    min_secant = float(np.min(np.diff(slope, axis=1)/np.diff(p, axis=1)))
    if min_secant <= 0:
        raise ValueError("The sampled momentum derivative is not increasing.")
    with np.load(directory / "morris_lecar_path.npz") as saved:
        saddle = path_diagnostics(saved, "", model, table)
        threshold = path_diagnostics(saved, "threshold_", model, table)
        reference = validate_path(model, directory / "morris_lecar_path.npz")
        reference["direct_spectrum_zero_energy_max_residual"] = float(np.max(abs(
            spectral_reference(saved["v_mid"], saved["w_mid"], saved["pv"], saved["pw"])[0])))
        reference["exact_independent_optimum"] = float(saved["exact_optimum"])
        reference["coarse_start_spread"] = float(np.ptp(saved["multistart"]))
        reference["free_terminal_recovery"] = float(saved["threshold_w"][-1])
        threshold_v = saved["threshold_v"]
        if np.any(threshold_v[:-1] >= -30):
            raise ArithmeticError("Reported threshold path previously crossed target.")
        with np.load(observation_path) as obs:
            levels = obs["voltage_levels"]
            lo, median, hi = np.quantile(obs["last_w"][np.argmin(obs["eps"])], [.1, .5, .9], axis=0)
            voltage, recovery = saved["v"], saved["w"]
            predicted = []
            for target in levels:
                j = np.flatnonzero((voltage[:-1] < target) & (voltage[1:] >= target))[-1]
                fraction = (target-voltage[j]) / (voltage[j+1]-voltage[j])
                predicted.append(float(recovery[j]+fraction*(recovery[j+1]-recovery[j])))
        crossings = dict(levels=levels.tolist(), decile=lo.tolist(), median=median.tolist(),
                         ninth_decile=hi.tolist(), mlp=predicted)
    with np.load(directory / "morris_lecar_field.npz") as saved:
        field = field_diagnostics(saved)
    diagnostics = dict(saddle_path=saddle, threshold_path=threshold, local_field=field,
                       saddle_reference=reference, minimum_sampled_secant=min_secant, crossings=crossings)
    output = directory / "planar_error_study.json"
    output.write_text(json.dumps(diagnostics, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DATA)
    parser.add_argument("--observations", type=Path, default=DATA / "morris_lecar_spikes.npz")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.out, args.observations)
