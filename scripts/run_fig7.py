"""Reproduce Fig. 7: discrete phase shifts, achievable rate vs distance (N = 40)."""

import argparse
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from irs.channel import generate_channels
from irs.phase_model import PAPER_MODEL
from irs.optimize import (
    build_phi,
    alternating_optimization,
    achievable_rate,
    rate_no_irs,
)


def evaluate(h_d, h_r, G, rng):
    """Rates for the discrete-phase schemes of Fig. 7."""
    Phi = build_phi(h_r, G)
    out = {}

    # Practical AO, continuous phases (b -> inf), via 1-D search.
    v, _ = alternating_optimization(Phi, h_d, PAPER_MODEL, method="1d", rng=rng)
    out["b_inf"] = achievable_rate(v, Phi, h_d)

    # Practical AO with discrete phases.
    for b in (3, 2, 1):
        v, _ = alternating_optimization(Phi, h_d, PAPER_MODEL, method="discrete", rng=rng, b=b)
        out[f"b{b}"] = achievable_rate(v, Phi, h_d)

    # Ideal-assumption (b -> inf): optimize ideal, evaluate with practical amplitude.
    v_ideal, theta_ideal = alternating_optimization(Phi, h_d, PAPER_MODEL, method="ideal", rng=rng)
    v_asm = PAPER_MODEL.amplitude(theta_ideal) * np.exp(1j * theta_ideal)
    out["ideal_asm"] = achievable_rate(v_asm, Phi, h_d)

    out["lower"] = rate_no_irs(h_d)
    return out


SCHEMES = [
    ("b_inf", "Practical IRS (AO with b -> inf)", "g-", None),
    ("b3", "Practical IRS (AO with b = 3)", "r--", None),
    ("b2", "Practical IRS (AO with b = 2)", "k-.", None),
    ("b1", "Practical IRS (AO with b = 1)", "c-", "o"),
    ("ideal_asm", "Practical IRS with Ideal IRS Assumption (b -> inf)", "y:", None),
    ("lower", "Lower Bound: No IRS", "k-", "s"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--realizations", type=int, default=300)
    parser.add_argument("--N", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument("--out", default="figures/fig7_discrete.png")
    args = parser.parse_args()

    d_values = np.arange(485, 501, 1)
    rng = np.random.default_rng(args.seed)

    results = {key: np.zeros(len(d_values)) for key, *_ in SCHEMES}
    for i, d in enumerate(d_values):
        acc = {key: 0.0 for key, *_ in SCHEMES}
        for _ in range(args.realizations):
            h_d, h_r, G = generate_channels(2, args.N, float(d), rng)
            r = evaluate(h_d, h_r, G, rng)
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
    plt.title(f"Fig. 7: Discrete phase shifts (N = {args.N})")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
