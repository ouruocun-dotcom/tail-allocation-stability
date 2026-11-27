"""Sample bounded ratios of directional magnitudes and the critical tail exponent four."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvals, eigvalsh

from reproduce import HIGH, MU, SCALE, probability


SIZES = {128: 128, 512: 128, 1024: 96, 2048: 48}
RATIOS = (2.25, 9.0)
MULTIPLIER = 0.8
CUTOFF_EXPONENT = 0.7
CRITICAL_GAIN = 0.68
SEED = 2411200000


def largest_symmetric(matrix):
    n = matrix.shape[0]
    return float(eigvalsh((matrix + matrix.T) / 2, subset_by_index=(n - 1, n - 1),
                          check_finite=False)[0])


def forest_scales(n, left, right, log_ratios):
    """Return the positive diagonal scales that balance every selected edge."""
    neighbours = {}
    for i, j, ratio in zip(left, right, log_ratios):
        neighbours.setdefault(i, []).append((j, ratio))
        neighbours.setdefault(j, []).append((i, -ratio))

    scale = np.zeros(n)
    seen = set()
    for root in neighbours:
        if root in seen:
            continue
        seen.add(root)
        component = [root]
        stack = [(root, -1)]
        while stack:
            i, previous = stack.pop()
            for j, shift in neighbours[i]:
                if j == previous:
                    continue
                if j in seen:
                    return None
                seen.add(j)
                component.append(j)
                scale[j] = scale[i] + shift
                stack.append((j, i))
        levels = scale[component]
        scale[component] -= (levels.max() + levels.min()) / 2
    return np.exp(scale)


def asymmetric_scan(ratio):
    rows = []
    for n, draws in SIZES.items():
        i, j = np.triu_indices(n, k=1)
        beta = (len(i) / 2) ** (1 / MU)
        for draw in range(draws):
            seed = SEED + n * 1000 + draw
            rng = np.random.default_rng(seed)
            r = 1 + rng.pareto(MU, len(i))
            orientation = rng.choice([-1, 1], len(i))
            u = rng.choice([-1, 1], len(i))
            q = rng.choice([-1, 1], len(i))
            multiplier = np.sqrt(ratio) ** orientation
            w = np.zeros((n, n))
            w[i, j] = u * (MULTIPLIER * r / beta) * multiplier
            w[j, i] = q * u * (MULTIPLIER * r / beta) / multiplier
            large = r * np.sqrt(ratio) > n ** CUTOFF_EXPONENT
            scale = forest_scales(n, i[large], j[large], np.log(multiplier[large]))
            values = eigvals(w, check_finite=False)
            raw = largest_symmetric(w)
            weighted = None
            if scale is not None:
                balanced = w * (scale[:, None] / scale)
                forward = balanced[i[large], j[large]]
                backward = balanced[j[large], i[large]]
                assert np.allclose(forward, q[large] * backward, rtol=1e-12, atol=1e-14)
                weighted = largest_symmetric(balanced)
                assert weighted >= np.max(values.real) - 1e-9
            rows.append({
                "n": n, "ratio": ratio, "seed": seed, "rightmost": float(np.max(values.real)),
                "positive_pairs": int(np.sum((q > 0) & (MULTIPLIER * r > beta))),
                "unstable_modes": int(np.sum(values.real > 1)),
                "raw_edge": raw, "weighted_edge": weighted,
            })
        print(f"Completed {draws} matrices of size {n} with ratio {ratio}", flush=True)
    return rows


def boundary_scan():
    rows = []
    delta = 4 - MU
    for n in (256, 1024, 2048):
        draws = 128 if n < 2048 else 64
        i, j = np.triu_indices(n, k=1)
        for draw in range(draws):
            seed = SEED + 10_000_000 + n * 1000 + draw
            rng = np.random.default_rng(seed)
            r = 1 + rng.pareto(MU, len(i))
            u = rng.choice([-1, 1], len(i))
            reinforcing = rng.random(len(i)) < probability(r, delta)
            symmetric = np.zeros((n, n))
            symmetric[i, j] = symmetric[j, i] = (
                CRITICAL_GAIN * SCALE / np.sqrt(n) * u * r * reinforcing
            )
            edge = eigvalsh(symmetric, subset_by_index=(n - 1, n - 1),
                            check_finite=False)[0]
            rows.append({"n": n, "seed": seed, "edge": float(edge)})
        print(f"Completed {draws} borderline matrices of size {n}", flush=True)
    return rows


def summarize(result):
    for ratio in RATIOS:
        for n in SIZES:
            rows = [r for r in result["imbalance"] if r["ratio"] == ratio and r["n"] == n]
            print(ratio, n, len(rows), sum(r["weighted_edge"] is not None for r in rows),
                  sum(r["positive_pairs"] == r["unstable_modes"] for r in rows),
                  sum(r["raw_edge"] < 1 for r in rows),
                  sum(r["weighted_edge"] is not None and r["weighted_edge"] < 1
                      for r in rows),
                  sum(r["rightmost"] < 1 for r in rows))
    for n in (256, 1024, 2048):
        rows = [r for r in result["boundary"] if r["n"] == n]
        print(n, len(rows), sum(r["edge"] < 1 for r in rows))
    c = MU * HIGH ** (4 - MU) / 8
    x = np.sqrt(2) / CRITICAL_GAIN
    y = (x + np.sqrt(x**2 - 4)) / 2
    print(f"Limiting critical pass probability: {np.exp(-2 * SCALE**4 * c / y**4):.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/reciprocal_extension.json"))
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        result = json.loads(args.output.read_text())
    else:
        result = {"imbalance": [row for ratio in RATIOS for row in asymmetric_scan(ratio)],
                  "boundary": boundary_scan()}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    summarize(result)


if __name__ == "__main__":
    main()

