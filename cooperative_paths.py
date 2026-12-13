"""Rest-to-saddle actions and timings for the cooperative calcium-channel PDMP."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from cooperative_action import (build_table, cooperative_mean, direct_density_grad,
                                fit_spectrum)
from cooperative_model import N, RHO, SEEDS, heldout
from morris_lecar_spectrum import coefficients
from morris_lecar_test import Action, solve_path, w_inf


DURATION = 240.0
MESHES = (80, 160, 320)
VOLTAGE_SECTIONS = np.array([-36., -34., -32., -30., -28., -26.])


def averaged_field(point):
    v, w = point
    a, b, g = coefficients(v, w)
    return np.array([b + a * cooperative_mean(v), g])


def cooperative_equilibria():
    roots = []
    eigenvalues = []
    for bounds in ((-42., -34.), (-28., -23.)):
        v = brentq(lambda x: averaged_field((x, w_inf(x)))[0], *bounds, xtol=1e-13)
        point = np.array([v, w_inf(v)])
        jac = np.column_stack([(averaged_field(point+h) - averaged_field(point-h))
                               / (2 * h.sum()) for h in np.diag([1e-4, 1e-7])])
        eigenvalues.append(np.sort(np.linalg.eigvals(jac).real))
        roots.append(point)
    if eigenvalues[0][-1] >= 0 or np.prod(eigenvalues[1]) >= 0:
        raise RuntimeError("Endpoint classification failed.")
    return roots[0], roots[1], np.array(eigenvalues)


def recovery_at_crossings(path):
    w = []
    v_nodes = path["v"]
    w_nodes = path["w"]
    for v in VOLTAGE_SECTIONS:
        crossings = np.flatnonzero((v_nodes[:-1] < v) & (v_nodes[1:] >= v))
        if not len(crossings):
            raise RuntimeError(f"Path does not cross {v:g} mV upwards.")
        j = crossings[-1]
        fraction = (v - v_nodes[j]) / (v_nodes[j+1] - v_nodes[j])
        w.append(w_nodes[j] + fraction * (w_nodes[j+1] - w_nodes[j]))
    return np.array(w)


def solve_checked(rest, saddle, density, segments, duration, guess):
    result = solve_path(rest, *saddle, segments, duration, guess, density)
    _, factor, inside = density.coordinates(result["v_mid"], result["q"])
    if not np.all(inside):
        raise RuntimeError(f"Returned trajectory left the table: {factor.min()}, {factor.max()}")
    if abs(result["w"][-1] - saddle[1]) > 1e-9:
        raise RuntimeError("Unresolved terminal recovery constraint.")
    result["factor_range"] = np.array([factor.min(), factor.max()])
    return result


def run_workflow(method, rest, saddle, seed=SEEDS[0]):
    start = perf_counter()
    model = fit_spectrum(seed) if method == "learned" else "direct"
    after_fit = perf_counter()
    density = build_table(model)
    after_table = perf_counter()
    # Neither workflow sees any path or table from the other one.
    coarse = [solve_checked(rest, saddle, density, MESHES[0], DURATION, guess)
              for guess in ("early", "detour")]
    path = min(coarse, key=lambda p: p["potential"][-1])
    grid_actions = [path["potential"][-1]]
    iterations = [p["iterations"] for p in coarse]
    for n in MESHES[1:]:
        path = solve_checked(rest, saddle, density, n, DURATION, path["v"])
        grid_actions.append(path["potential"][-1])
        iterations.append(path["iterations"])
    done = perf_counter()
    timing = dict(fit=after_fit-start if method == "learned" else 0.,
                  table=after_table-after_fit, path=done-after_table, total=done-start)
    return model, density, path, dict(grid_actions=grid_actions, solve_iterations=iterations,
                                    coarse_starts=[p["potential"][-1] for p in coarse]), timing


def direct_crosscheck(path, rest, saddle):
    """Differentiate the un-interpolated tridiagonal dual on the submitted path."""
    v = path["v"]
    n = len(v)-1
    action = Action(rest, saddle[0], n, path["t"][-1], direct_density_grad)
    action.evaluate(v[1:-1])
    j = action.terminal_grad
    multiplier = np.dot(action.grad, j) / np.dot(j, j)
    reduced_residual = np.max(np.abs(action.grad - multiplier*j))
    return dict(direct_action=float(action.segment_cost.sum()),
                table_action=float(path["potential"][-1]),
                density_abs_error_integral=float(np.abs(action.segment_cost-np.diff(path["potential"])).sum()),
                exact_discrete_projected_gradient=float(reduced_residual),
                table_discrete_projected_gradient=float(path["projected_grad"]),
                terminal_recovery_error=float(abs(path["w"][-1] - saddle[1])),
                q_range=[float(min(path["q"])), float(max(path["q"]))],
                factor_range=path["factor_range"].tolist())


def spectral_check(model, path):
    _, base, _ = coefficients(path["v_mid"], 0.)
    _, b, g = coefficients(path["v_mid"], path["w_mid"])
    h, speed, lo, hi = model.evaluate(path["v_mid"], path["pv"])
    shift = path["pv"]*(b-base) + path["pw"]*g
    return dict(max_row_width=float(np.max(hi-lo)),
                max_estimated_abs_H=float(np.max(np.abs(h+shift))))


def run(out, repetitions):
    if repetitions < 1:
        raise ValueError("Need at least one timing repetition.")
    rest, saddle, jac_eigs = cooperative_equilibria()
    print(f"Rest {rest}; saddle {saddle}", flush=True)
    timings = {"learned": [], "direct": []}
    data = {}
    details = {}
    for i in range(repetitions):
        order = ("learned", "direct") if i%2 == 0 else ("direct", "learned")
        for name in order:
            outputs = run_workflow(name, rest, saddle)
            model, density, path, study, elapsed = outputs
            timings[name].append(elapsed)
            if name in data:
                np.testing.assert_allclose(path["potential"][-1], data[name][2]["potential"][-1],
                                           atol=3e-10, rtol=0)
            data[name] = model, density, path
            details[name] = study
            print(f"{name} repetition {i+1} actions {study['grid_actions']} seconds {elapsed}", flush=True)

    report = dict(model=dict(n_channels=int(N), rho=RHO, rest=rest.tolist(), saddle=saddle.tolist(),
                             averaged_jacobian_eigenvalues=jac_eigs.tolist()),
                  mesh=dict(duration_ms=DURATION, segments=list(MESHES)),
                  timing=dict(seconds=timings, repetitions=repetitions, blas_threads=1,
                              starts=["early","detour"], order="alternating", python=platform.python_version(),
                              numpy=np.__version__, scipy=scipy.__version__, processor=platform.processor()),
                  sections_mV=VOLTAGE_SECTIONS.tolist(), methods=details)
    arrays = dict(rest=rest, saddle=saddle, sections_mV=VOLTAGE_SECTIONS)
    crossings = {}
    for name, (model, density, path) in data.items():
        details[name].update(direct_crosscheck(path, rest, saddle))
        if name == "learned":
            details[name].update(spectral_check(model, path))
            details[name].update(training=model.stats, heldout=heldout(model),
                                 min_sampled_curvature=density.min_sampled_curvature)
            arrays.update(network_parameters=model.parameters, output_mean=model.mean,
                          output_scale=model.scale)
        crossings[name] = recovery_at_crossings(path)
        details[name]["w_at_sections"] = crossings[name].tolist()
        report["timing"].setdefault("medians", {})[name] = {
            k: float(np.median([t[k] for t in timings[name]])) for k in timings[name][0]}
        # Fixed step, longer time window. This sensitivity check is timed separately.
        t0 = perf_counter()
        long_path = solve_checked(rest, saddle, density, 400, 300., path["v"])
        details[name]["window_check"] = dict(duration_ms=300., segments=400,
                                           action=float(long_path["potential"][-1]),
                                           solve_seconds=perf_counter()-t0)
        for k, v in path.items():
            arrays[f"{name}_{k}"] = np.asarray(v)
    report["max_section_difference"] = float(np.max(abs(crossings["learned"]-crossings["direct"])))
    report["directly_rescored_action_difference"] = (
        details["learned"]["direct_action"]-details["direct"]["direct_action"])
    # Repeat the complete fitted workflow with two additional initializations.
    # The training sites, path starts, budgets and test queries stay fixed.
    report["additional_initializations"] = []
    for seed in SEEDS[1:]:
        model, table, path, study, _ = run_workflow("learned", rest, saddle, seed)
        cross = recovery_at_crossings(path)
        check = direct_crosscheck(path, rest, saddle)
        study.update(training=model.stats, heldout=heldout(model), path_check=check,
                     min_sampled_curvature=table.min_sampled_curvature,
                     w_at_sections=cross.tolist(),
                     max_section_difference=float(max(abs(cross-crossings["direct"]))),
                     directly_rescored_action_difference=check["direct_action"]-details["direct"]["direct_action"])
        report["additional_initializations"].append(study)
        prefix = f"seed_{seed}_"
        arrays[prefix+"network_parameters"] = model.parameters
        arrays[prefix+"output_mean"] = model.mean
        arrays[prefix+"output_scale"] = model.scale
        arrays.update({prefix+k: np.asarray(v) for k,v in path.items()})
        print(f"Seed {seed}: {study['grid_actions']}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"cooperative_paths.npz", **arrays)
    (out/"cooperative_paths.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent/"results"/"cooperative_fc")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output, args.repetitions)
