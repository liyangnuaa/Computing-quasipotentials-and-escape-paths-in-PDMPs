# Computing quasipotentials and escape paths in piecewise deterministic Markov processes via learned Perron eigenvectors

Numerical code for the manuscript by Yang Li, Chengwei Pan, Feng Zhao, Yong Huang and Xianbin Liu.

The solvers fit log ratios of Perron eigenvector components and use the reconstructed vector to evaluate the large-deviation Hamiltonian of a switching process. The examples compute activation paths and quasipotentials for a bistable neural population, Morris–Lecar neurons with independent or cooperative calcium gates, and a simplex process with up to 100 continuous degrees of freedom.

## Install and run a first example

Use Python 3.12. From the repository root, install the versions used for the calculations and run the five-dimensional simplex example.

```sh
python -m pip install -r requirements.txt
python simplex_pdmp.py --dimensions 5 --output results/simplex_check
```

This example starts from the model equations and tests three network fits against exact paths to 32 interior targets. It writes the fits and trajectories to `results/simplex_check/d5_fit*.npz` and the error measurements to `results/simplex_check/summary.json`. For comparison with Table 5, the largest relative quasipotential error across the three archived fits at this dimension was about 0.00156.

## Reproduce the paper

Run the commands within each block in the order shown. The solvers generate their own training labels and numerical data. They write results under `results/`. The numerical supplement accompanying the manuscript also provides the precomputed arrays, network weights and first-passage observations. To work from those data, copy its `results/` directory into the repository root.

### Bistable population

```sh
python hybrid_neuron_test.py
python convergence_study.py
python population_mlp_checks.py
python population_cell_bounds.py
```

The first script fits the network, computes the activation branch and simulates first passage. The remaining scripts measure convergence, compare evaluation costs and bound the continuum escape barrier. With the supplement's observations in place, use `python hybrid_neuron_test.py --reuse-first-passages results/hybrid_neuron.npz` to repeat the fit and path calculation while reusing the recorded escape times.

### Morris–Lecar neuron with independent gates

```sh
python morris_lecar_test.py
python morris_lecar_spectrum.py --path results/morris_lecar_path.npz
python morris_lecar_field.py
python morris_lecar_monte_carlo.py
python planar_error_study.py
python diffusion_comparison.py
```

These commands produce the rest-to-saddle and voltage-threshold paths, evaluate the local quasipotential near rest, and compare the switching model with first-passage simulations and a covariance-matched diffusion. The diffusion comparison also reads the population results, so run the population block first. If using the archived spike records, you can skip the Monte Carlo command.

### Morris–Lecar neuron with cooperative gates

```sh
python cooperative_test.py
python cooperative_paths.py --repetitions 6
python cooperative_path_check.py
```

The path calculation uses the learned Hamiltonian and a direct tridiagonal eigensolver in independent optimizations. The final command bounds the action on the stored midpoint samples.

### High-dimensional simplex

```sh
python simplex_pdmp.py
```

The default run uses dimensions 5, 10, 20, 50 and 100 and writes Table 5 diagnostics and trajectories under `results/simplex/`.

### Recreate the seven figures

The plotting scripts require `pdflatex` on the system path and the LaTeX packages `pgf` and `newtx`. After generating the numerical data above, or copying the supplement's results, run

```sh
python paper_figures.py
python cooperative_path_figure.py
python simplex_figure.py
```

The resulting vector PDFs are written to `manuscript/figures/`. The simulation and training seeds are specified in the scripts. Wall times depend on the processor and numerical libraries.
