# IRS Practical Phase-Shift Model — Reproduction

Python reproduction of:

> S. Abeywickrama, R. Zhang, C. Yuen, *"Intelligent Reflecting Surface: Practical
> Phase Shift Model and Beamforming Optimization"*, arXiv:1907.06002 (2020).

It reproduces the practical phase-shift model (Eq. 5), the alternating-optimization
(AO) beamforming algorithm with the closed-form Proposition 1 update, and the
simulation results in Figs. 5, 6 and 7.

## Layout

```
irs/
  phase_model.py   # Eq. (5): beta(theta) = (1-beta_min)((sin(theta-phi)+1)/2)^k + beta_min
  channel.py       # geometry, path loss, Rayleigh channel generation (Section V)
  optimize.py      # MRT, AO (Algorithm 1), Prop. 1 / 1-D / discrete / ideal solvers, rate
scripts/
  run_fig5.py      # rate vs AP-user distance d (N = 40)
  run_fig6.py      # rate vs number of elements N (d = 498 m)
  run_fig7.py      # discrete phase shifts (b = 1, 2, 3, inf)
figures/           # generated PNGs + logs
```

## Install & run

```bash
pip install -r requirements.txt

python scripts/run_fig5.py --realizations 1000
python scripts/run_fig6.py --realizations 1000
python scripts/run_fig7.py --realizations 1000
```

`--realizations` controls the number of Monte-Carlo channel realizations (the paper
averages over 1000; the default 300 is faster and already reproduces the curves).
Other flags: `--N`, `--d`, `--seed`, `--out`.

## Model summary

| Quantity | Value |
|----------|-------|
| AP antennas M | 2 |
| AP–IRS distance | 500 m |
| User vertical offset | 2 m |
| Path-loss exponents (AP-IRS / IRS-user / AP-user) | 2.2 / 2.8 / 3.8 |
| Reference loss @ 1 m | 40 dB |
| Transmit power P_T | 36 dBm |
| Noise power | -94 dBm |
| Phase model | beta_min = 0.2, k = 1.6, phi = 0.43*pi |

## Schemes (Figs. 5 & 6)

1. **Upper bound** — ideal IRS model (unit amplitude).
2. **Practical IRS, AO + Proposition 1** (closed form).
3. **Practical IRS, AO + 1-D search** (overlaps with 2).
4. **Practical IRS with ideal assumption** — phases optimized under the ideal
   model, rate evaluated with the phase-dependent amplitude.
5. **Lower bound** — no IRS.

The reproduced ordering matches the paper: scheme 1 > 2 ≈ 3 > 4 > 5, with the
gap between practical optimization and the ideal-assumption design widening as the
user approaches the IRS or as N grows.
