#!/usr/bin/env python3
"""Generate publication figures and deterministic verification summary for Track AU."""

from __future__ import annotations

import json
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harmonic_frame_envelopes import (  # noqa: E402
    construct_principal_angle_signal,
    derivative_nikolskii_constants,
    fejer_exact_lipschitz_worst,
    fejer_lipschitz_ceiling,
    frame_coherence_metrics,
    gibbs_partial_sum_and_enclosure,
    solve_noisy_l1_lp,
    spherical_angle_concentration_bounds,
    trapezoidal_analytic_aliasing,
)

FIG_DIR = ROOT / "figures"
RES_DIR = ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# ---------------------------------------------------------------------------
# Figure 1: (a) Spherical-Angle vs Donoho-Stark; (b) Derivative-Nikolskii & Aliasing
# ---------------------------------------------------------------------------
delta_grid = np.linspace(0.01, 0.70, 120)
eps_fixed = 0.01
our_area = np.array([spherical_angle_concentration_bounds(eps_fixed, float(d))["our_area_ratio_lb"] for d in delta_grid])
ds_area = np.array([spherical_angle_concentration_bounds(eps_fixed, float(d))["ds_area_ratio_lb"] for d in delta_grid])
b_bench = spherical_angle_concentration_bounds(0.01, 0.25)

N_grid = np.arange(2, 19)
trap_err = np.array([trapezoidal_analytic_aliasing(int(n), a=0.25)["exact_err"] for n in N_grid])
trap_ceil = np.array([trapezoidal_analytic_aliasing(int(n), a=0.25)["ceiling"] for n in N_grid])
nik_bench = derivative_nikolskii_constants(100, r=1)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
ax1.plot(delta_grid, our_area, "-", color="#1f4e79", lw=2.1,
         label=r"Thm. 2.1(b) spherical angle $\cos^2(\alpha+\beta)$")
ax1.plot(delta_grid, ds_area, "--", color="#b71c1c", lw=1.8,
         label=r"Classical Donoho–Stark $(1-\varepsilon-\delta)^2$")
ax1.fill_between(delta_grid, ds_area, our_area, color="#1f4e79", alpha=0.12,
                 label=rf"Strict gain ($+{(b_bench['area_gain_factor']-1)*100:.1f}\%$ at $\delta=0.25$)")
ax1.set_title(r"(a) Two-Domain Support Floor $|S||\Omega|/N$ ($\varepsilon=0.01$)")
ax1.set_xlabel(r"Spectral tail leakage $\delta$")
ax1.set_ylabel(r"Minimum support ratio $|S||\Omega|/N$")
ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

ax2.semilogy(N_grid, trap_ceil, "-", color="#1f4e79", lw=2.0,
             label=r"Thm. 3.1(b) analytic-strip ceiling $2 M_a/(e^{2\pi a N}-1)$")
ax2.semilogy(N_grid, trap_err, "o--", ms=4.0, color="#2e7d32", lw=1.7,
             label=r"Exact trapezoidal error $|I_N(f)-\int_0^1 f|$")
ax2.set_title(r"(b) Analytic-Strip Trapezoidal Aliasing ($a=0.25$)")
ax2.set_xlabel("Quadrature nodes $N$")
ax2.set_ylabel("Absolute quadrature error")
ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig1_uncertainty_aliasing.pdf")
fig.savefig(FIG_DIR / "fig1_uncertainty_aliasing.png", dpi=180)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: (a) Babel-Function l^1 Recovery vs Noise; (b) Fejer & Gibbs Enclosures
# ---------------------------------------------------------------------------
rng = np.random.default_rng(20261271)
d = 64
I_d = np.eye(d)
H = np.array([[1.0]])
for _ in range(6):
    H = np.block([[H, H], [H, -H]])
H = H / math.sqrt(d)
h0 = 0.99 * H[:, 0] + 0.14 * I_d[:, 0]
H[:, 0] = h0 / np.linalg.norm(h0)
Phi = np.hstack([I_d, H])  # 64 x 128
s = 3
met = frame_coherence_metrics(Phi, s=s)
gamma_s = met["mu1_s"] / (1.0 - met["mu1_sm1"])

x_star = np.zeros(Phi.shape[1])
x_star[[3, 19, 70]] = [1.4, -0.9, 0.7]
x_star[7] = 0.02
base_noise = rng.standard_normal(d)
base_noise = base_noise / np.linalg.norm(base_noise)
etas = np.geomspace(1e-4, 0.05, 16)
emp_l1_errs, thm41_bounds = [], []
for eta in etas:
    noise_vec = (eta / math.sqrt(d)) * base_noise
    y = Phi @ x_star + noise_vec
    x_hat = solve_noisy_l1_lp(Phi, y, eta=float(eta))
    emp_l1_errs.append(float(np.linalg.norm(x_hat - x_star, 1)))
    bnd = (2.0 * (1.0 + gamma_s) / (1.0 - gamma_s)) * 0.02 + (
        4.0 * math.sqrt(s * (1.0 + met["mu1_sm1"])) / ((1.0 - gamma_s) * (1.0 - met["mu1_sm1"]))
    ) * float(eta)
    thm41_bounds.append(bnd)

N_gibbs = np.array([2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
g_vals = np.array([gibbs_partial_sum_and_enclosure(int(n))["S_val"] for n in N_gibbs])
g_lo = np.array([gibbs_partial_sum_and_enclosure(int(n))["lo"] for n in N_gibbs])
g_hi = np.array([gibbs_partial_sum_and_enclosure(int(n))["hi"] for n in N_gibbs])
g_lim = gibbs_partial_sum_and_enclosure(10)["gibbs_lim"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85))
ax1.loglog(etas, thm41_bounds, "-", color="#1f4e79", lw=2.0,
           label=rf"Thm. 4.1(b) Babel ceiling ($\mu_1(3)+\mu_1(2)={met['babel_sum']:.3f}<1$)")
ax1.loglog(etas, emp_l1_errs, "o--", ms=4.0, color="#2e7d32", lw=1.7,
           label=r"Empirical LP error $\|\widehat{x}-x^*\|_1$")
ax1.set_title(rf"(a) Stable $\ell^1$ Recovery Beyond Classical Coherence ($(2s-1)\mu={met['classical_mu_sum']:.2f}>1$)")
ax1.set_xlabel(r"Noise budget $\eta$")
ax1.set_ylabel(r"$\ell^1$ recovery error $\|\widehat{x}-x^*\|_1$")
ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

ax2.semilogx(N_gibbs, g_hi, "--", color="#b71c1c", lw=1.6, label=r"Thm. 5.1(b) $\frac{2}{\pi}\mathrm{Si}(\pi) \pm \frac{\pi^2}{36 N^2}$")
ax2.semilogx(N_gibbs, g_lo, "--", color="#b71c1c", lw=1.6)
ax2.fill_between(N_gibbs, g_lo, g_hi, color="#b71c1c", alpha=0.10)
ax2.semilogx(N_gibbs, g_vals, "o-", ms=4.0, color="#1f4e79", lw=1.8, label=r"Exact $S_{2N-1}(\pi/(2N))$")
ax2.axhline(g_lim, color="#2e7d32", ls=":", lw=1.6, label=rf"Gibbs limit $\frac{{2}}{{\pi}}\mathrm{{Si}}(\pi) = {g_lim:.5f}$")
ax2.set_title(r"(b) Non-Asymptotic Wilbraham–Gibbs $O(N^{-2})$ Enclosure")
ax2.set_xlabel(r"Harmonic order $N$")
ax2.set_ylabel(r"Peak partial sum $S_{2N-1}(\pi/(2N))$")
ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig2_babel_gibbs.pdf")
fig.savefig(FIG_DIR / "fig2_babel_gibbs.png", dpi=180)
plt.close(fig)

# Principal-angle attainment check
pa = construct_principal_angle_signal(64, np.arange(0, 6), np.arange(0, 8), eps=0.01)
g10 = gibbs_partial_sum_and_enclosure(10)
fej100 = {"exact": fejer_exact_lipschitz_worst(100), "ceil": fejer_lipschitz_ceiling(100)}
trap12 = trapezoidal_analytic_aliasing(12, a=0.25)

summary = {
    "thm21": {
        "asym_eps": 0.01,
        "asym_delta": 0.25,
        "our_area_lb": b_bench["our_area_ratio_lb"],
        "ds_area_lb": b_bench["ds_area_ratio_lb"],
        "area_gain_factor": b_bench["area_gain_factor"],
        "pa_cos_theta": pa["cos_theta"],
        "pa_our_lb": pa["our_sigma_lb"],
        "pa_ds_lb": pa["ds_sigma_lb"],
    },
    "thm31": {
        "M": 100,
        "nik_exact": nik_bench["exact_const"],
        "nik_naive": nik_bench["naive_const"],
        "nik_ratio": nik_bench["improvement_ratio"],
        "trap_N12_err": trap12["exact_err"],
        "trap_N12_ceil": trap12["ceiling"],
    },
    "thm41": {
        "d": d,
        "M": Phi.shape[1],
        "mu": met["mu"],
        "welch_classical": met["welch_classical"],
        "welch_sharpened": met["welch_sharpened"],
        "delta_tf": met["delta_tf"],
        "babel_sum": met["babel_sum"],
        "classical_mu_sum": met["classical_mu_sum"],
        "gamma_s": gamma_s,
        "err_at_eta001": emp_l1_errs[8],
        "bnd_at_eta001": thm41_bounds[8],
        "eta_idx8": float(etas[8]),
    },
    "thm51": {
        "fejer_N100_worst": fej100["exact"],
        "fejer_N100_ceil": fej100["ceil"],
        "gibbs_lim": g10["gibbs_lim"],
        "gibbs_N10_S": g10["S_val"],
        "gibbs_N10_err": g10["abs_err"],
        "gibbs_N10_radius": g10["radius"],
    },
}
(RES_DIR / "verification_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
print("TRACK_AU_FIGURES_AND_SUMMARY_OK")
print(json.dumps(summary, indent=2))
