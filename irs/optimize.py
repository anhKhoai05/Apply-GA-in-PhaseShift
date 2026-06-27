"""Beamforming optimization (Section IV) and achievable-rate evaluation.

Given the channels the AP beamformer w is fixed to the optimal MRT solution
(Section IV-A), so only the IRS reflection v has to be optimized.  After
substituting the MRT beamformer, the achievable rate becomes

    R = log2(1 + PT * || v^H Phi + h_d^H ||^2 / sigma^2),

where Phi = diag(h_r^H) G.  The alternating-optimization (AO) algorithm of
Algorithm 1 maximizes the squared-norm objective (P1) one element at a time.
"""

import numpy as np

from .channel import PT, NOISE_POWER
from .phase_model import PhaseShiftModel, PAPER_MODEL, IDEAL_MODEL


def build_phi(h_r, G):
    """Phi = diag(h_r^H) G  (shape (N, M))."""
    return h_r.conj()[:, None] * G


# ----------------------------------------------------------------------------
# Rate / objective helpers
# ----------------------------------------------------------------------------
def reflected_channel(v, Phi, h_d):
    """Effective combined channel  c = v^H Phi + h_d^H   (row vector, shape (M,))."""
    return v.conj() @ Phi + h_d.conj()


def achievable_rate(v, Phi, h_d):
    """Rate with optimal MRT beamformer (Eq. (2))."""
    c = reflected_channel(v, Phi, h_d)
    return np.log2(1.0 + PT * np.vdot(c, c).real / NOISE_POWER)


def rate_no_irs(h_d):
    """Lower bound: no IRS, MRT towards the direct channel only."""
    return np.log2(1.0 + PT * np.vdot(h_d, h_d).real / NOISE_POWER)


# ----------------------------------------------------------------------------
# Per-element quantities of (P2)
# ----------------------------------------------------------------------------
def build_quadratic_terms(Phi, h_d):
    """Return Psi = Phi Phi^H  and  hhat = Phi h_d  used by (P2)."""
    Psi = Phi @ Phi.conj().T              # (N, N), Hermitian, Psi_nn real >= 0
    hhat = Phi @ h_d                      # (N,)
    return Psi, hhat


def _f(theta, beta_nn, Psi_nn, phi_n_abs, phi_n_arg):
    """Objective of (P2): f(theta) = beta^2 Psi_nn + beta |phi| cos(arg(phi) - theta)."""
    return beta_nn ** 2 * Psi_nn + beta_nn * phi_n_abs * np.cos(phi_n_arg - theta)


# ----------------------------------------------------------------------------
# Element sub-problem (P2) solvers
# ----------------------------------------------------------------------------
def solve_p2_prop1(model: PhaseShiftModel, Psi_nn, phi_n):
    """Closed-form approximate solution of (P2) via Proposition 1."""
    phi_arg = np.angle(phi_n)
    phi_abs = np.abs(phi_n)

    lam = 0 if phi_arg >= 0 else 1
    endpoint = ((-1) ** lam) * np.pi
    theta_A = phi_arg
    theta_B = (phi_arg + endpoint) / 2.0
    theta_C = endpoint

    def f_at(theta):
        return _f(theta, model.amplitude(theta), Psi_nn, phi_abs, phi_arg)

    f1, f2, f3 = f_at(theta_A), f_at(theta_B), f_at(theta_C)
    denom = 4.0 * (f1 - 2.0 * f2 + f3)

    candidates = [theta_A, theta_B, theta_C]
    if abs(denom) > 1e-12:
        theta_hat = (endpoint * (3 * f1 - 4 * f2 + f3) + phi_arg * (f1 - 4 * f2 + 3 * f3)) / denom
        lo, hi = sorted((phi_arg, endpoint))
        if lo <= theta_hat <= hi:
            candidates.append(theta_hat)

    # Robustness: pick the best among the parabola vertex and the sample points.
    return max(candidates, key=f_at)


def solve_p2_1d_search(model: PhaseShiftModel, Psi_nn, phi_n, n_grid: int = 361):
    """High-accuracy 1-D search of (P2) over the trust region."""
    phi_arg = np.angle(phi_n)
    phi_abs = np.abs(phi_n)
    lam = 0 if phi_arg >= 0 else 1
    endpoint = ((-1) ** lam) * np.pi

    grid = np.linspace(phi_arg, endpoint, n_grid)
    beta = model.amplitude(grid)
    f = beta ** 2 * Psi_nn + beta * phi_abs * np.cos(phi_arg - grid)
    return grid[int(np.argmax(f))]


def solve_p2_discrete(model: PhaseShiftModel, Psi_nn, phi_n, b: int):
    """Discrete phase shifts (Section V, Fig. 7): theta in {0, dtheta, ...}."""
    K = 2 ** b
    grid = np.arange(K) * (2.0 * np.pi / K)
    beta = model.amplitude(grid)
    phi_arg = np.angle(phi_n)
    phi_abs = np.abs(phi_n)
    f = beta ** 2 * Psi_nn + beta * phi_abs * np.cos(phi_arg - grid)
    return grid[int(np.argmax(f))]


def solve_p2_ideal(Psi_nn, phi_n):
    """Ideal model element update: beta = 1, theta = arg(phi_n)."""
    return np.angle(phi_n)


# ----------------------------------------------------------------------------
# Alternating optimization (Algorithm 1)
# ----------------------------------------------------------------------------
def _init_theta(N, rng):
    """Initialize phases randomly from {pi, -pi} (max reflection amplitude)."""
    return rng.choice(np.array([np.pi, -np.pi]), size=N)


def alternating_optimization(
    Phi,
    h_d,
    model: PhaseShiftModel = PAPER_MODEL,
    method: str = "prop1",
    rng: np.random.Generator = None,
    max_iter: int = 50,
    tol: float = 1e-5,
    b: int = None,
):
    """Solve (P1) by AO.

    method: 'prop1' (closed form), '1d' (1-D search), 'discrete' (needs b),
            or 'ideal' (ideal phase model, used for the upper bound).
    Returns (v, theta).
    """
    if rng is None:
        rng = np.random.default_rng()

    N = Phi.shape[0]
    Psi, hhat = build_quadratic_terms(Phi, h_d)
    Psi_diag = np.real(np.diag(Psi))

    theta = _init_theta(N, rng)
    if method == "ideal":
        beta = np.ones(N)
    else:
        beta = model.amplitude(theta)
    v = beta * np.exp(1j * theta)

    prev_obj = -np.inf
    for _ in range(max_iter):
        for n in range(N):
            # Element-n terms of ||v^H Phi + h_d^H||^2 are
            #   beta_n^2 Psi_nn + 2 Re{ conj(v_n) (S_n + hhat_n) },  S_n = sum_{m!=n} Psi_nm v_m,
            # so the (P2) phasor is phi_n = 2 (S_n + hhat_n).  (The paper's printed
            # phi_n = S_n + 2 hhat_n drops the factor 2 on the off-diagonal sum S_n;
            # brute-force search confirms 2 (S_n + hhat_n) is the exact maximizer.)
            phi_n = 2.0 * (Psi[n] @ v - Psi[n, n] * v[n] + hhat[n])

            if method == "prop1":
                theta[n] = solve_p2_prop1(model, Psi_diag[n], phi_n)
                beta[n] = model.amplitude(theta[n])
            elif method == "1d":
                theta[n] = solve_p2_1d_search(model, Psi_diag[n], phi_n)
                beta[n] = model.amplitude(theta[n])
            elif method == "discrete":
                theta[n] = solve_p2_discrete(model, Psi_diag[n], phi_n, b)
                beta[n] = model.amplitude(theta[n])
            elif method == "ideal":
                theta[n] = solve_p2_ideal(Psi_diag[n], phi_n)
                beta[n] = 1.0
            else:
                raise ValueError(f"unknown method {method!r}")

            v[n] = beta[n] * np.exp(1j * theta[n])

        obj = np.vdot(reflected_channel(v, Phi, h_d), reflected_channel(v, Phi, h_d)).real
        if obj - prev_obj <= tol * max(prev_obj, 1e-30):
            break
        prev_obj = obj

    return v, theta


# ----------------------------------------------------------------------------
# High-level scheme evaluation (the five curves of Figs. 5 and 6)
# ----------------------------------------------------------------------------
def evaluate_schemes(h_d, h_r, G, model: PhaseShiftModel = PAPER_MODEL, rng=None):
    """Return a dict of achievable rates for one channel realization.

    Keys:
        'upper'    : 1) ideal IRS upper bound
        'prop1'    : 2) practical AO solved with Proposition 1
        '1d'       : 3) practical AO solved with 1-D search
        'ideal_asm': 4) optimized under the ideal model, rate under practical amplitude
        'lower'    : 5) no IRS
    """
    if rng is None:
        rng = np.random.default_rng()
    Phi = build_phi(h_r, G)

    # 1) Ideal upper bound: AO with ideal model, rate with unit amplitude.
    v_ideal, theta_ideal = alternating_optimization(Phi, h_d, model, method="ideal", rng=rng)
    upper = achievable_rate(v_ideal, Phi, h_d)

    # 2) Practical AO via Proposition 1.
    v_p1, _ = alternating_optimization(Phi, h_d, model, method="prop1", rng=rng)
    prop1 = achievable_rate(v_p1, Phi, h_d)

    # 3) Practical AO via 1-D search.
    v_1d, _ = alternating_optimization(Phi, h_d, model, method="1d", rng=rng)
    one_d = achievable_rate(v_1d, Phi, h_d)

    # 4) Optimized under ideal assumption, but actual (phase-dependent) amplitude.
    v_asm = model.amplitude(theta_ideal) * np.exp(1j * theta_ideal)
    ideal_asm = achievable_rate(v_asm, Phi, h_d)

    # 5) No IRS.
    lower = rate_no_irs(h_d)

    return {"upper": upper, "prop1": prop1, "1d": one_d, "ideal_asm": ideal_asm, "lower": lower}
