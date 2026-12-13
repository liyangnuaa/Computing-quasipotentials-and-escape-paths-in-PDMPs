"""Plot the 100-dimensional simplex characteristic and full-state error."""

import numpy as np

from paper_figures import C, DATA, G, OUT, R, mark, plt
from simplex_pdmp import N_FITS


def main():
    folder = DATA / "simplex"
    with np.load(folder / "d100_fit0.npz") as archive:
        a = archive["a"]
        ratios = archive["targets"][0] / a
        exact = archive["ref_paths"]
        s = archive["times"]
        learned = archive["paths"][0]
    errors = []
    for trial in range(N_FITS):
        with np.load(folder / f"d100_fit{trial}.npz") as archive:
            errors.append(np.linalg.norm(archive["paths"] - exact, ord=1, axis=-1))
    errors = np.concatenate(errors)
    median = np.median(errors, axis=0)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.95, 2.67), layout="constrained")
    mark(ax, "a", r"Two coordinates of a $100$-dimensional path")
    up, down = np.argmax(ratios), np.argmin(ratios)
    x, y = exact[0, :, up] / a[up], exact[0, :, down] / a[down]
    ax.plot(x, y, color=C, label="Exact")
    ax.plot(learned[::8, up] / a[up], learned[::8, down] / a[down],
            "o", ms=4, mec=R, mfc="none", label="Network", zorder=4)
    ax.plot(x[[0, -1]], y[[0, -1]], "--", lw=1, color=G, label="Chord")
    ax.set_xlabel(r"$x_{i_+}/a_{i_+}$")
    ax.set_ylabel(r"$x_{i_-}/a_{i_-}$")
    ax.legend(loc="upper right", borderaxespad=.25)
    ax.margins(x=.06, y=.07)

    mark(bx, "b", r"Error in all coordinates")
    bx.fill_between(s, 1e4 * errors.min(axis=0), 1e4 * errors.max(axis=0),
                    color=C, alpha=.16, linewidth=0, label="Range")
    bx.plot(s, 1e4 * median, color=C, label="Median")
    bx.set_xlabel(r"Path parameter $s=e^t$")
    bx.set_ylabel(r"$10^4\,\|\widehat{x}(s)-x^*(s)\|_1$")
    bx.set_xlim(0, 1)
    bx.set_ylim(bottom=0)
    bx.legend(loc="upper right", borderaxespad=.2)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "simplex.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
