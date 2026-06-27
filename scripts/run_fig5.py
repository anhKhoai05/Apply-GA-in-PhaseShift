"""Reproduce Fig. 5: achievable rate vs AP-user horizontal distance (N = 40)."""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from irs.channel import generate_channels
from irs.optimize import evaluate_schemes


SCHEMES = [
    ("upper", "1) Upper Bound: Ideal IRS", "r--", None),
    ("prop1", "2) Practical IRS (AO with Proposition 1)", "g-", "o"),
    ("1d", "3) Practical IRS (AO with 1D Search)", "k--", None),
    ("ideal_asm", "4) Practical IRS with Ideal IRS Assumption", "y:", None),
    ("lower", "5) Lower Bound: No IRS", "k-", "s"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--realizations", type=int, default=300)
    parser.add_argument("--N", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--out", default="figures/fig5_rate_vs_distance.png")
    args = parser.parse_args()

    d_values = np.arange(480, 501, 1)  # 480 ... 500 m
    rng = np.random.default_rng(args.seed)

    results = {key: np.zeros(len(d_values)) for key, *_ in SCHEMES}
    for i, d in enumerate(d_values):
        acc = {key: 0.0 for key, *_ in SCHEMES}
        for _ in range(args.realizations):
            h_d, h_r, G = generate_channels(2, args.N, float(d), rng)
            r = evaluate_schemes(h_d, h_r, G, rng=rng)
            for key in acc:
                acc[key] += r[key]
        for key in acc:
            results[key][i] = acc[key] / args.realizations
        print(f"d = {d:3d} m  " + "  ".join(f"{k}={results[k][i]:.3f}" for k, *_ in SCHEMES))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.figure(figsize=(7, 5))
    for key, label, style, marker in SCHEMES:
        plt.plot(d_values, results[key], style, marker=marker, markevery=3, label=label)
    plt.xlabel("AP-user horizontal distance: d (m)")
    plt.ylabel("Achievable rate (bits/s/Hz)")
    plt.title(f"Fig. 5: Achievable rate vs distance (N = {args.N})")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
