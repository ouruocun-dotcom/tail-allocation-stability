"""Reproduce the stability probabilities and unstable-mode counts near g_N^*."""

import argparse
import json
from math import exp, factorial
from pathlib import Path

import numpy as np
from scipy.linalg import eigvals, eigvalsh

from reproduce import G, MU, SCALE, extreme_scale, realization


SIZES = {128: 192, 512: 192, 1024: 128, 2048: 64}
SEED_OFFSET = 100_000_000
DELTA = 0.0


def sample():
    """Compute full spectra at the gain for which the extreme scale is one."""
    for size, draws in SIZES.items():
        gain = G / extreme_scale(size, DELTA)
        for draw in range(draws):
            matrix, (_, _, magnitudes, reinforcing, _, seed) = realization(
                size, SEED_OFFSET + draw, DELTA
            )
            gain_ratio = gain / G
            matrix *= gain_ratio
            positive = magnitudes[reinforcing] * gain_ratio
            eigenvalues = eigvals(matrix, check_finite=False)
            symmetric_edge = eigvalsh(
                (matrix + matrix.T) / 2,
                subset_by_index=(size - 1, size - 1),
                check_finite=False,
            )[0]
            rightmost = max(eigenvalues.real)
            pair_max = positive.max(initial=0.0)
            assert max(rightmost, pair_max) <= symmetric_edge + 1e-9
            growing = eigenvalues[eigenvalues.real > 1]
            yield {
                "size": size,
                "draw": draw,
                "seed": seed,
                "gain": gain,
                "pair_max": float(pair_max),
                "rightmost": float(rightmost),
                "symmetric_edge": float(symmetric_edge),
                "pair_count": int(np.count_nonzero(positive > 1)),
                "mode_count": int(growing.size),
                "complex_modes": int(np.count_nonzero(abs(growing.imag) > 1e-9)),
            }
        print(f"N={size}: completed {draws} full spectra", flush=True)


def summarize(rows):
    for size, total in SIZES.items():
        subset = [row for row in rows if row["size"] == size]
        mode_counts = np.array([row["mode_count"] for row in subset])
        pair_counts = np.array([row["pair_count"] for row in subset])
        summary = {
            "size": size,
            "draws": total,
            "gain": subset[0]["gain"],
            "pair_zero": int(np.count_nonzero(pair_counts == 0)),
            "mode_zero": int(np.count_nonzero(mode_counts == 0)),
            "symmetric_pass": sum(row["symmetric_edge"] < 1 for row in subset),
            "count_agree": int(np.count_nonzero(mode_counts == pair_counts)),
            "complex_present": sum(row["complex_modes"] > 0 for row in subset),
            "mode_histogram": np.bincount(mode_counts, minlength=5).tolist(),
            "pair_histogram": np.bincount(pair_counts, minlength=5).tolist(),
        }
        print(json.dumps(summary), flush=True)


def plot(rows, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    largest = max(SIZES)
    subset = [row for row in rows if row["size"] == largest]
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.1, 2.72), layout="constrained")
    gains = np.linspace(.45, 1.5, 350)
    left.plot(gains, np.exp(-gains**MU), color="#282a2c", ls="--", lw=1.3,
              label="Limit")
    # At gain multipliers tau, all eigenvalues scale by tau.
    for field, description, color, style in [
        ("pair_max", r"$a_N$ below decay threshold", "#6c7680", ":"),
        ("rightmost", "Origin linearly stable", "#145a8d", "-"),
        ("symmetric_edge", "Symmetric-part test passes", "#a54832", "-"),
    ]:
        values = np.array([row[field] for row in subset])
        trials = np.mean(gains[:, None] * values < 1, axis=1)
        left.step(gains, trials, where="mid", color=color, ls=style, lw=1.25,
                  label=description)
    left.set(xlabel=r"Gain multiplier $\tau$", ylabel="Fraction of networks",
             xlim=(.45, 1.5), ylim=(0, 1.02))
    left.legend(loc="upper right", frameon=False, fontsize=8)
    counts = np.array([row["mode_count"] for row in subset])
    categories = np.arange(5)
    observed = np.bincount(np.minimum(counts, 4), minlength=5) / counts.size
    poisson = np.array([exp(-1) / factorial(k) for k in range(4)])
    limit = np.append(poisson, 1 - poisson.sum())
    right.bar(categories - .17, observed, .34, color="#145a8d", label="Full spectrum")
    right.bar(categories + .17, limit, .34, color="#d1d7de", edgecolor="#282a2c",
              linewidth=.55, label="Poisson limit")
    right.set(xlabel=r"Number of unstable modes at $\tau=1$",
              ylabel="Fraction of networks", ylim=(0, .55),
              xticks=categories, xticklabels=["0", "1", "2", "3", r"$\geq 4$"])
    right.legend(loc="upper right", frameon=False, fontsize=7)
    for label, axis in zip(("(a)", "(b)"), (left, right)):
        axis.text(.02, 1.018, label, transform=axis.transAxes, ha="left", va="bottom")
    fixed_date = {"CreationDate": None, "ModDate": None}
    fig.savefig(output, metadata=fixed_date)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/stability_window.json"))
    parser.add_argument("--figure", type=Path, default=Path("figures/stability_window.pdf"))
    parser.add_argument("--figures-only", action="store_true", help="Redraw Figure 4 from results/stability_window.json without new sampling.")
    args = parser.parse_args()
    if args.figures_only:
        rows = json.loads(args.data.read_text())
    else:
        rows = list(sample())
        args.data.parent.mkdir(parents=True, exist_ok=True)
        args.data.write_text(json.dumps(rows, indent=2) + "\n")
    summarize(rows)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    plot(rows, args.figure)


if __name__ == "__main__":
    main()

