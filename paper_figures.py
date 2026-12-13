"""Recreate the article's vector figures with pdfLaTeX typography."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "manuscript" / "figures"
DATA = ROOT / "results"
C, R, G = "#006a72", "#a73e1d", "#596572"
plt.rcParams.update({
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{newtxtext,newtxmath}",
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "lines.linewidth": 1.6,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def mark(ax, letter, title):
    ax.set_title(rf"({letter})\enspace {title}", loc="left", fontweight="bold", pad=7)
    ax.grid(axis="y", color="#e4e8eb", lw=.55)
    ax.set_axisbelow(True)


def timing(ax, eps, times):
    x = 1 / eps
    y = times.mean(axis=1)
    se = times.std(axis=1, ddof=1) / np.sqrt(times.shape[1])
    intercept = np.polyfit(x, np.log(y), 1)
    xx = np.linspace(x.min(), x.max(), 50)
    ax.plot(xx, np.polyval(intercept, xx), color=R, label=rf"Slope ${intercept[0]:.3f}$")
    ax.errorbar(x, np.log(y), yerr=se/y, marker="o", color=C, ms=4.2,
                capsize=2.5, linestyle="none", label=r"Mean $\pm$ 1 SE (log scale)")
    ax.set_xlabel(r"Inverse noise $1/\varepsilon$")
    ax.legend(loc="upper left")


def two_state_figure():
    """Analytic example with drifts -1,+1 and unscaled switching rates 1,3."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.8, 2.6), layout="constrained")
    mark(left, "a", "Frozen Hamiltonian")
    p = np.linspace(-0.8, 3.3, 500)
    left.axhline(0, color=G, lw=0.7)
    left.plot(p, -2 + np.sqrt((p-1)**2 + 3), color=C, label="Switching process")
    left.plot(p, -p/2 + 3*p**2/16, "--", color=R, label="Quadratic expansion")
    left.scatter([2, 8/3], [0, 0], c=[C, R], s=22, zorder=4)
    left.set(xlabel=r"Momentum $p$", ylabel=r"Hamiltonian $H(p)$", xlim=(p[0], p[-1]))
    left.legend(loc="upper left")
    mark(right, "b", "Cost of a prescribed velocity")
    u = np.linspace(-1, 1, 501)
    q = (u + 1)/2
    right.plot(u, (np.sqrt(1-q)-np.sqrt(3*q))**2, color=C)
    uu = np.linspace(-1.28, 1.18, 501)
    right.plot(uu, 4*(uu+0.5)**2/3, "--", color=R)
    for l, r in [(uu[0], -1), (1, uu[-1])]:
        right.axvspan(l, r, color="#dde2e6", alpha=.7, lw=0)
    right.scatter([-1, -.5, 1], [1, 0, 3], s=16, color=C, zorder=3)
    right.set(xlabel=r"Velocity $u$", ylabel=r"Action per unit time $L(u)$", xlim=(uu[0], uu[-1]))
    fig.savefig(OUT / "two_state.pdf")
    plt.close(fig)


def convergence_figure():
    """Plot the measured readout and quadrature errors from convergence_study.py."""
    data = json.loads((DATA / "convergence_study.json").read_text(encoding="utf-8"))
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.9, 2.75), layout="constrained")
    mark(left, "a", "Perturbed Perron vectors")
    trials = sorted(data["controlled_perturbations"], key=lambda row: row["strength"])
    strength = np.array([row["strength"] for row in trials])
    for key, label, color, marker in [
            ("width", r"$W$", C, "o"),
            ("h_error", r"$E_H$", R, "s"),
            ("same_grid_barrier_error", r"$E_S$", G, "^")]:
        errors = [row[key] for row in trials]
        left.plot(strength, errors, color=color, marker=marker, ms=4)
        left.annotate(label, (strength[-1], errors[-1]), xytext=(4, 0),
                      textcoords="offset points", va="center", color=color)
    for power, span, start_y in [(1, (0.008, 0.023), 0.0035),
                                 (2, (0.041, 0.095), 0.011)]:
        guide_x = np.array(span)
        guide_y = start_y * (guide_x / guide_x[0])**power
        left.plot(guide_x, guide_y, color="0.35", ls="--", lw=1.0)
        left.annotate(rf"$t^{power}$" if power == 2 else r"$t$",
                      (guide_x[-1], guide_y[-1]), xytext=(3, 1),
                      textcoords="offset points", color="0.3", fontsize=8)
    left.set(xscale="log", yscale="log", xlim=(0.0067, 0.185), ylim=(3e-6, 1.15),
             xlabel=r"Perturbation strength $t$", ylabel="Width or absolute error")
    left.set_xticks(strength, [rf"$2^{{{int(np.log2(t))}}}$" for t in strength])
    left.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())

    mark(right, "b", "Spatial quadrature")
    mesh = data["direct_trapezoids"]
    intervals = np.array([row["intervals"] for row in mesh])
    error = np.array([row["absolute_error"] for row in mesh])
    right.plot(intervals, error, color=C, marker="o", ms=4, label="Trapezoidal rule")
    guide = 0.40 * error[0] * (intervals[0] / intervals)**2
    right.plot(intervals, guide, color="0.35", ls="--", lw=1.0, label=r"$M^{-2}$ guide")
    right.set(xscale="log", yscale="log", xlim=(110, 1190), ylim=(2e-7, 1.2e-4),
              xlabel=r"Spatial intervals $M$", ylabel="Absolute barrier error")
    right.set_xticks(intervals, [str(count) for count in intervals])
    right.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    right.legend(loc="upper right")
    fig.savefig(OUT / "convergence.pdf")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    two_state_figure()
    convergence_figure()
    n, m, p, f, s = [np.load(DATA / (k + ".npz")) for k in
        ("hybrid_neuron","morris_lecar_spectrum","morris_lecar_path","morris_lecar_field","morris_lecar_spikes")]
    fig, axs = plt.subplots(1, 2, figsize=(6.65, 2.5), layout="constrained")
    for ax, ref, pred, width, letter, title in zip(axs, [n["test_reference_H"],m["test_h_ref"]],
            [n["test_H"],m["test_h"]], [n["test_perron_width"],m["test_width"]], "ab",
            ["Neural population","Morris--Lecar"]):
        mark(ax,letter,title)
        for val, label, color, style in [(abs(pred-ref),r"$|\widehat{H}-H_{\mathrm{ref}}|$",C,"-"),
                                         (width,"Row-ratio width",R,"--")]:
            v=np.sort(np.maximum(val,1e-16))
            ax.plot(v,np.arange(1,len(v)+1)/len(v),style,color=color,label=label)
        ax.set_xscale("log"); ax.set_xlabel("Absolute spectral diagnostic")
        ax.set_ylim(-.02,1.05); ax.legend(loc="lower center", bbox_to_anchor=(.57,.06))
    axs[0].set_ylabel("Empirical cumulative fraction")
    fig.savefig(OUT/"spectra.pdf"); plt.close(fig)

    fig, axs = plt.subplots(1,3,figsize=(7.03,2.64),layout="constrained")
    ax=axs[0];mark(ax,"a","Quasipotential")
    ax.plot(n["x"],n["V"],color=C,label="Neural network")
    sl=slice(None,None,128)
    ax.plot(n["x"][sl],n["direct_V"][sl],"o",mfc="none",mec=R,ms=4,label="Direct spectrum")
    ax.set(xlabel=r"Synaptic current $x$",ylabel=r"$V_a(x)$");ax.legend(loc="upper left")
    ax=axs[1];mark(ax,"b","Activation speed")
    ax.plot(n["x"],n["speed"],color=C)
    ax.plot(n["x"][sl],n["direct_speed"][sl],"o",mfc="none",mec=R,ms=4)
    ax.set(xlabel=r"Synaptic current $x$",ylabel="Current / synaptic time")
    ax=axs[2];mark(ax,"c","First passage");timing(ax,n["eps"],n["first_passage_times"])
    ax.set_ylabel(r"$\log\langle\tau\rangle$")
    fig.savefig(OUT/"neural.pdf"); plt.close(fig)

    fig, axs = plt.subplots(2,2,figsize=(6.7,4.95),layout="constrained")
    ax=axs[0,0];mark(ax,"a","Escape geometry")
    lev=s["voltage_levels"]; lo,med,hi=np.quantile(s["last_w"][np.argmin(s["eps"])],[.1,.5,.9],axis=0)
    ax.fill_between(lev,100*lo,100*hi,color="#efb98e",alpha=.65,label=r"10--90\% last upcrossings")
    ax.plot(lev,100*med,".",color=R,ms=5,label="Simulation median")
    ax.plot(p["v"],100*p["w"],color=C,label="Minimum-action curve")
    ax.scatter([p["rest"][0],p["saddle"][0]],100*np.array([p["rest"][1],p["saddle"][1]]),
               s=15,color=[C,R],zorder=3)
    ax.set(xlabel=r"Voltage $v$ (mV)",ylabel=r"Open K gates (\%)");ax.legend(loc="upper left",fontsize=7.5)
    ax=axs[0,1];mark(ax,"b","Local quasipotential")
    patch=ax.contourf(f["voltage"],100*f["recovery"],f["prediction"],
        levels=[-1e-6,.01,.04,.08,.14,.21,.32,.48,.63,.76],cmap="YlGnBu")
    cbar=fig.colorbar(patch,ax=ax,pad=.02,fraction=.05,ticks=[0,.14,.32,.48,.76])
    cbar.ax.tick_params(labelsize=7)
    ij=(p["v"]>=f["voltage"].min())&(p["v"]<=f["voltage"].max())
    ax.plot(p["v"][ij],100*p["w"][ij],color=R,lw=1.5)
    ax.set(xlabel=r"Voltage $v$ (mV)",ylabel=r"Open K gates (\%)")
    ax=axs[1,0];mark(ax,"c","Accumulated action")
    ax.plot(p["v"],p["potential"],color=C,label="To the saddle")
    ax.plot(p["threshold_v"],p["threshold_potential"],"--",color=R,label=r"To $-30\,\mathrm{mV}$")
    ax.scatter([-30],[p["threshold_potential"][-1]],marker="s",s=18,color=R)
    ax.set(xlabel=r"Voltage $v$ (mV)",ylabel="Action from rest");ax.legend(loc="upper left")
    ax=axs[1,1];mark(ax,"d",r"First $0\,\mathrm{mV}$ upcrossing")
    timing(ax,s["eps"],s["times"]);ax.set_ylabel(r"$\log(\langle\tau\rangle/\mathrm{ms})$")
    fig.savefig(OUT/"morris.pdf");plt.close(fig)


if __name__ == "__main__":
    main()
