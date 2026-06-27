"""System geometry, path loss and Rayleigh channel generation (Section V)."""

import numpy as np


# ----------------------------------------------------------------------------
# Simulation constants from Section V of the paper.
# ----------------------------------------------------------------------------
REF_LOSS_DB = 40.0          # signal attenuation at reference distance of 1 m
ALPHA_AP_IRS = 2.2          # path-loss exponent AP -> IRS
ALPHA_IRS_USER = 2.8        # path-loss exponent IRS -> user
ALPHA_AP_USER = 3.8         # path-loss exponent AP -> user (direct link)

AP_IRS_DISTANCE = 500.0     # horizontal AP-IRS separation [m]
VERTICAL_DISTANCE = 2.0     # vertical offset of the user line [m]

PT_DBM = 36.0               # total transmit power at the AP [dBm]
NOISE_DBM = -94.0           # receiver noise power [dBm]


def db_to_linear(value_db: float) -> float:
    return 10.0 ** (value_db / 10.0)


# Powers expressed in linear scale (mW); their ratio is what enters the rate.
PT = db_to_linear(PT_DBM)
NOISE_POWER = db_to_linear(NOISE_DBM)


def path_loss_amplitude(distance: float, alpha: float) -> float:
    """Large-scale channel amplitude gain = sqrt(linear path-loss power).

    Path loss in dB: PL(d) = REF_LOSS_DB + 10 * alpha * log10(d).
    Returned value multiplies the unit-variance Rayleigh small-scale fading.
    """
    pl_db = REF_LOSS_DB + 10.0 * alpha * np.log10(distance)
    return np.sqrt(db_to_linear(-pl_db))


def _rayleigh(shape, rng) -> np.ndarray:
    """i.i.d. CN(0, 1) entries (Rayleigh fading)."""
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)


def distances(d: float):
    """Return (AP-user, IRS-user) distances for AP-user horizontal distance d.

    AP at x = 0, IRS at x = AP_IRS_DISTANCE, both on one line; the user lies on a
    parallel line offset vertically by VERTICAL_DISTANCE.
    """
    ap_user = np.sqrt(d ** 2 + VERTICAL_DISTANCE ** 2)
    irs_user = np.sqrt((AP_IRS_DISTANCE - d) ** 2 + VERTICAL_DISTANCE ** 2)
    return ap_user, irs_user


def generate_channels(M: int, N: int, d: float, rng: np.random.Generator):
    """Generate one realization of the channels (h_d, h_r, G).

    h_d : (M,)   AP -> user direct channel
    h_r : (N,)   IRS -> user channel
    G   : (N, M) AP -> IRS channel
    """
    ap_user, irs_user = distances(d)

    h_d = path_loss_amplitude(ap_user, ALPHA_AP_USER) * _rayleigh(M, rng)
    h_r = path_loss_amplitude(irs_user, ALPHA_IRS_USER) * _rayleigh(N, rng)
    G = path_loss_amplitude(AP_IRS_DISTANCE, ALPHA_AP_IRS) * _rayleigh((N, M), rng)
    return h_d, h_r, G
