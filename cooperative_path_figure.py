"""Plot independently optimized cooperative-channel paths with LaTeX labels."""

import argparse
from pathlib import Path
import numpy as np

from paper_figures import C, DATA, G, OUT, R, mark, plt


def last_crossings(voltage, samples, levels):
    """Interpolate a nodal observable at the last upcrossing of each level."""
    values = []
    for level in levels:
        segments = np.flatnonzero((voltage[:-1] < level) & (voltage[1:] >= level))
        if not segments.size:
            raise ValueError(f"Reference path did not cross {level:g} mV.")
        j = segments[-1]
        fraction = (level - voltage[j]) / (voltage[j + 1] - voltage[j])
        values.append(samples[j] + fraction * (samples[j + 1] - samples[j]))
    return np.asarray(values)


def main(independent_file):
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 2.8), layout="constrained", sharex=True)
    mark(axes[0], "a", "Activation path")
    mark(axes[1], "b", "Accumulated action")
    with (np.load(DATA / "cooperative_fc" / "cooperative_paths.npz") as cooperative,
          np.load(independent_file) as independent):
        levels = cooperative["sections_mV"]
        for ax, key, scale in zip(axes, ("w", "potential"), (100, 1), strict=True):
            v = cooperative["learned_v"]
            y = scale * cooperative[f"learned_{key}"]
            ref = last_crossings(cooperative["direct_v"], scale * cooperative[f"direct_{key}"], levels)
            a = independent["v"]
            b = scale * independent[key]
            ax.plot(v, y, color=C, label="Cooperative, neural network")
            ax.plot(levels, ref, "o", color=R, ms=4.4, markerfacecolor="none",
                    markeredgewidth=1., label="Cooperative, direct", zorder=4)
            ax.plot(a, b, "--", color=G, lw=1.2, label="Independent gates")
            for x_values, y_values, color in ((v, y, C), (a, b, G)):
                ax.plot(x_values[0], y_values[0], ".", ms=4.8, color=color)
                ax.plot(x_values[-1], y_values[-1], "D", ms=3.5, color=color)
            ax.set_xlabel(r"Voltage $v$ (mV)")
            ax.set_xticks([-36, -32, -28, -24])
            ax.margins(x=.06, y=.07)
    axes[0].set_ylabel(r"Open K gates (\%)")
    axes[1].set_ylabel(r"Action from rest")
    axes[0].legend(loc="upper left", borderaxespad=.15)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "cooperative_path.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--independent", type=Path, default=DATA / "morris_lecar_path.npz")
    main(parser.parse_args().independent)
