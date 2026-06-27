"""Practical IRS phase-shift model (Section III-B, Eq. (5))."""

import numpy as np


class PhaseShiftModel:
    """Phase-dependent reflection amplitude beta(theta).

    beta(theta) = (1 - beta_min) * ((sin(theta - phi) + 1) / 2)**k + beta_min

    Parameters follow the paper's simulation setup:
        beta_min = 0.2, k = 1.6, phi = 0.43*pi.
    Setting k = 0 recovers the ideal model beta(theta) = 1 for all theta.
    """

    def __init__(self, beta_min: float = 0.2, k: float = 1.6, phi: float = 0.43 * np.pi):
        self.beta_min = beta_min
        self.k = k
        self.phi = phi

    def amplitude(self, theta):
        theta = np.asarray(theta, dtype=float)
        return (1.0 - self.beta_min) * ((np.sin(theta - self.phi) + 1.0) / 2.0) ** self.k + self.beta_min


# Convenience singleton matching the paper's parameters.
PAPER_MODEL = PhaseShiftModel(beta_min=0.2, k=1.6, phi=0.43 * np.pi)
# Ideal model: unit amplitude regardless of phase shift.
IDEAL_MODEL = PhaseShiftModel(beta_min=1.0, k=0.0, phi=0.0)
