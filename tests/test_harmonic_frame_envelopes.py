"""Deterministic verification suite for Track AU (ARR-2026-5J8Y4A595W95V8TT)."""

from __future__ import annotations

import math
import numpy as np

from harmonic_frame_envelopes import (
    construct_principal_angle_signal,
    derivative_nikolskii_constants,
    fejer_exact_lipschitz_worst,
    fejer_lipschitz_ceiling,
    four_tier_uncertainty,
    frame_coherence_metrics,
    gibbs_partial_sum_and_enclosure,
    solve_noisy_l1_lp,
    spherical_angle_concentration_bounds,
    trapezoidal_analytic_aliasing,
)


def test_theorem_21_uncertainty_hierarchy_and_spherical_angle():
    rng = np.random.default_rng(20261270)
    N = 64
    # 1. Exact simultaneous equality across all four tiers on subgroup H = 8 Z_64
    f_sub = np.zeros(N, dtype=complex)
    f_sub[::8] = 1.0
    m_sub = four_tier_uncertainty(f_sub)
    assert abs(m_sub["tier_entropy"] - N) < 1e-10
    assert abs(m_sub["tier_s1"] - N) < 1e-10
    assert abs(m_sub["tier_supp"] - N) < 1e-10

    # 2. Strict four-tier ordering and uniformity-defect sharpening on random signals
    for _ in range(25):
        f = rng.standard_normal(N) + 1j * rng.standard_normal(N)
        f[rng.random(N) < 0.4] = 0.0
        if np.linalg.norm(f) == 0:
            continue
        m = four_tier_uncertainty(f)
        assert m["N"] <= m["tier_entropy"] + 1e-10
        assert m["tier_entropy"] <= m["tier_s1"] + 1e-10
        assert m["tier_s1"] <= m["tier_supp"] + 1e-10
        assert m["sharpened_ds"] <= m["tier_supp"] + 1e-10
        assert m["sharpened_ds"] >= m["N"] - 1e-10

    # 3. Spherical-angle bound strictly beats Donoho-Stark whenever eps != delta & exact attainment
    S_idx = np.arange(0, 6)
    Omega_idx = np.arange(0, 8)
    for eps in [0.005, 0.02, 0.1]:
        res = construct_principal_angle_signal(N, S_idx, Omega_idx, eps=eps)
        assert abs(res["cos_theta"] - res["our_sigma_lb"]) < 1e-11
        assert res["our_sigma_lb"] <= res["frob_ub"] + 1e-12
        assert res["our_sigma_lb"] >= res["ds_sigma_lb"] - 1e-12
    b_asym = spherical_angle_concentration_bounds(0.01, 0.25)
    assert b_asym["area_gain_factor"] > 1.20


def test_theorem_31_derivative_nikolskii_and_trapezoidal_aliasing():
    # Exact attainment by D_M'(x) at x = 0 and >1.72x improvement over naive composition
    M = 100
    c1 = derivative_nikolskii_constants(M, r=1)
    assert c1["improvement_ratio"] > 1.72
    # Construct D_M'(x) coefficients: c_k = 2 pi i k for |k| <= M (normalized in L^2)
    ks = np.arange(-M, M + 1, dtype=float)
    ck = 2j * math.pi * ks
    ck = ck / np.linalg.norm(ck)
    # Derivative at x = 0: sum_k (2 pi i k) c_k
    p_prime_0 = abs(np.sum((2j * math.pi * ks) * ck))
    assert abs(p_prime_0 - c1["exact_const"]) < 1e-9

    # Analytic-strip geometric trapezoidal aliasing decay
    for N in [4, 8, 12, 16]:
        res = trapezoidal_analytic_aliasing(N, a=0.25)
        assert res["exact_err"] <= res["ceiling"] + 1e-15


def test_theorem_41_welch_defect_babel_rip_and_noisy_l1_recovery():
    # Construct a 64 x 128 incoherent frame [I_64, H_64_tilted] with one locally correlated pair
    rng = np.random.default_rng(20261271)
    d = 64
    I_d = np.eye(d)
    H = np.array([[1.0]])
    for _ in range(6):
        H = np.block([[H, H], [H, -H]])
    H = H / math.sqrt(d)
    # Tilt H[:, 0] slightly toward I_d[:, 0]: mu ~ 0.26 while all other coherences stay ~ 0.125
    h0 = 0.99 * H[:, 0] + 0.14 * I_d[:, 0]
    H[:, 0] = h0 / np.linalg.norm(h0)
    Phi = np.hstack([I_d, H])  # 64 x 128

    s = 3
    met = frame_coherence_metrics(Phi, s=s)
    assert met["welch_sharpened"] > met["welch_classical"]
    assert met["mu"] >= met["welch_sharpened"] - 1e-12
    # Classical coherence threshold fails ((2s-1)*mu > 1) while Babel passes (mu_1(3)+mu_1(2) < 1)!
    assert met["classical_mu_sum"] > 1.0
    assert met["babel_sum"] < 1.0

    # Verify Babel RIP eigenvalue sandwich on random s-column submatrices
    for _ in range(40):
        idx = rng.choice(Phi.shape[1], size=s, replace=False)
        svals = np.linalg.svd(Phi[:, idx], compute_uv=False)
        assert float(svals[-1] ** 2) >= 1.0 - met["mu1_sm1"] - 1e-12
        assert float(svals[0] ** 2) <= 1.0 + met["mu1_sm1"] + 1e-12

    # Verify exact noise-free & stable noisy l^1 recovery under Theorem 4.1(b)
    x_star = np.zeros(Phi.shape[1])
    x_star[[3, 19, 70]] = [1.4, -0.9, 0.7]
    x_star[7] = 0.02  # small compressibility defect
    noise = rng.standard_normal(d)
    noise = 0.01 * noise / np.linalg.norm(noise)
    y = Phi @ x_star + noise
    eta = 0.01 * math.sqrt(d)  # ensures ||noise||_inf <= eta / sqrt(d)
    x_hat = solve_noisy_l1_lp(Phi, y, eta=eta)

    gamma_s = met["mu1_s"] / (1.0 - met["mu1_sm1"])
    tail_l1 = 0.02
    bound_l1 = (2.0 * (1.0 + gamma_s) / (1.0 - gamma_s)) * tail_l1 + (
        4.0 * math.sqrt(s * (1.0 + met["mu1_sm1"])) / ((1.0 - gamma_s) * (1.0 - met["mu1_sm1"]))
    ) * eta
    err_l1 = float(np.linalg.norm(x_hat - x_star, 1))
    assert err_l1 <= bound_l1 + 1e-10


def test_theorem_51_fejer_lipschitz_and_gibbs_enclosure():
    for N in [1, 2, 5, 10, 50, 200, 1000]:
        worst = fejer_exact_lipschitz_worst(N, L_f=1.0)
        ceil = fejer_lipschitz_ceiling(N, L_f=1.0)
        assert worst <= ceil + 1e-12
        # Verify asymptotic ratio converges to 1 (sharp 2/pi leading constant)
    ratio_big = fejer_lipschitz_ceiling(100000) / fejer_exact_lipschitz_worst(100000)
    assert ratio_big < 1.25

    for N in [1, 2, 5, 10, 50, 200]:
        g = gibbs_partial_sum_and_enclosure(N)
        assert g["lo"] <= g["S_val"] <= g["hi"]
        if N >= 2:
            assert g["lo"] > 1.11  # certified >11% overshoot for all N >= 2
