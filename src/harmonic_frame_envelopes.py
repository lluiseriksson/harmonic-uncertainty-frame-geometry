"""
Non-asymptotic harmonic analysis and frame-sampling geometry:
  - Theorem 2.1: Four-tier discrete Fourier uncertainty hierarchy, multiplicative
                 uniformity-defect Donoho-Stark sharpening, and exact spherical-angle
                 two-domain energy concentration ceiling (strictly beating Donoho-Stark)
  - Theorem 3.1: Exact joint r-th derivative Nikolskii-Bernstein constants (beating
                 naive composition by sqrt(3) for r=1, attained by D_M^(r)) and exact
                 periodic N-point trapezoidal C^s / analytic-strip aliasing ceilings
  - Theorem 4.1: Exact tight-frame-defect sharpened Welch coherence floor, polynomial-time
                 Babel-function RIP/condition-number sandwich, and stable noisy l^1
                 Basis-Pursuit recovery under mu_1(s) + mu_1(s-1) < 1
  - Theorem 5.1: Sharp-leading-constant (2/pi) non-asymptotic Fejer Lipschitz rate
                 and exact O(N^{-2}) two-sided Wilbraham-Gibbs overshoot enclosure
"""

from __future__ import annotations

import math
import numpy as np
from scipy import optimize, special


# ---------------------------------------------------------------------------
# Theorem 2.1: Four-Tier Uncertainty, Uniformity Defect & Spherical-Angle Bound
# ---------------------------------------------------------------------------

def unitary_dft(f: np.ndarray) -> np.ndarray:
    """Unitary DFT: f_hat[k] = N^{-1/2} sum_j f[j] exp(-2 pi i j k / N)."""
    N = len(f)
    return np.fft.fft(f) / math.sqrt(N)


def four_tier_uncertainty(f: np.ndarray, tol: float = 1e-12) -> dict[str, float]:
    """Compute all four tiers of the Theorem 2.1(a) discrete Fourier uncertainty hierarchy."""
    N = len(f)
    norm2 = float(np.linalg.norm(f))
    u = f / norm2
    u_hat = unitary_dft(u)

    p = np.abs(u) ** 2
    q = np.abs(u_hat) ** 2

    def shannon(probs: np.ndarray) -> float:
        nz = probs[probs > 1e-30]
        return float(-np.sum(nz * np.log(nz)))

    H_sum = shannon(p) + shannon(q)
    tier_entropy = math.exp(H_sum)
    s1_f = float(np.sum(np.abs(u)) ** 2)
    s1_fhat = float(np.sum(np.abs(u_hat)) ** 2)
    tier_s1 = s1_f * s1_fhat
    supp_f = int(np.sum(np.abs(u) > tol))
    supp_fhat = int(np.sum(np.abs(u_hat) > tol))
    tier_supp = float(supp_f * supp_fhat)

    delta_f = 1.0 - s1_f / max(1, supp_f)
    delta_fhat = 1.0 - s1_fhat / max(1, supp_fhat)
    sharpened_ds = N / max(1e-15, (1.0 - delta_f) * (1.0 - delta_fhat))

    return {
        "N": float(N),
        "tier_entropy": tier_entropy,
        "tier_s1": tier_s1,
        "tier_supp": tier_supp,
        "delta_f": delta_f,
        "delta_fhat": delta_fhat,
        "sharpened_ds": sharpened_ds,
        "s1_f": s1_f,
        "s1_fhat": s1_fhat,
        "supp_f": float(supp_f),
        "supp_fhat": float(supp_fhat),
    }


def spherical_angle_concentration_bounds(eps: float, delta: float) -> dict[str, float]:
    """
    Compare Theorem 2.1(b) exact spherical-angle bound
        cos(alpha + beta) = sqrt((1-eps)(1-delta)) - sqrt(eps*delta)
    against classical Donoho-Stark (1 - eps - delta) for eps + delta < 1.
    """
    our_sigma = math.sqrt((1.0 - eps) * (1.0 - delta)) - math.sqrt(eps * delta)
    ds_sigma = 1.0 - eps - delta
    return {
        "our_sigma_lb": our_sigma,
        "ds_sigma_lb": ds_sigma,
        "our_area_ratio_lb": our_sigma ** 2,
        "ds_area_ratio_lb": max(0.0, ds_sigma) ** 2,
        "area_gain_factor": (our_sigma ** 2) / max(1e-15, ds_sigma ** 2),
    }


def construct_principal_angle_signal(
    N: int, S_idx: np.ndarray, Omega_idx: np.ndarray, eps: float
) -> dict[str, float]:
    """
    Construct the exact geodesic signal f attaining the Theorem 2.1(b) spherical-angle
    bound for the principal singular-vector pair (u, v) of P_Omega F P_S.
    """
    j = np.arange(N)
    k = np.arange(N)
    F = np.exp(-2j * math.pi * np.outer(k, j) / N) / math.sqrt(N)
    sub = F[np.ix_(Omega_idx, S_idx)]
    U, svals, Vh = np.linalg.svd(sub, full_matrices=False)
    cos_theta = float(svals[0])
    theta = math.acos(min(1.0, max(-1.0, cos_theta)))

    u_vec = np.zeros(N, dtype=complex)
    u_vec[S_idx] = Vh[0].conj()
    v_spec = np.zeros(N, dtype=complex)
    v_spec[Omega_idx] = U[:, 0]
    v_vec = F.conj().T @ v_spec
    # Align phase so <u_vec, v_vec> = cos_theta >= 0
    phase = np.vdot(u_vec, v_vec)
    if abs(phase) > 1e-15:
        v_vec = v_vec * (phase.conj() / abs(phase))

    alpha = math.asin(math.sqrt(eps))
    assert alpha <= theta + 1e-12
    # Geodesic unit vector at angle alpha from u_vec toward v_vec
    if theta < 1e-12:
        f = u_vec.copy()
    else:
        w_perp = (v_vec - cos_theta * u_vec) / math.sin(theta)
        f = math.cos(alpha) * u_vec + math.sin(alpha) * w_perp
    f = f / np.linalg.norm(f)
    f_hat = F @ f
    eps_emp = float(1.0 - np.sum(np.abs(f[S_idx]) ** 2))
    delta_emp = float(1.0 - np.sum(np.abs(f_hat[Omega_idx]) ** 2))
    b = spherical_angle_concentration_bounds(eps_emp, delta_emp)
    return {
        "cos_theta": cos_theta,
        "frob_ub": math.sqrt(len(S_idx) * len(Omega_idx) / N),
        "eps_emp": eps_emp,
        "delta_emp": delta_emp,
        "our_sigma_lb": b["our_sigma_lb"],
        "ds_sigma_lb": b["ds_sigma_lb"],
    }


# ---------------------------------------------------------------------------
# Theorem 3.1: Joint Derivative-Nikolskii & Periodic Trapezoidal Aliasing
# ---------------------------------------------------------------------------

def derivative_nikolskii_constants(M: int, r: int = 1) -> dict[str, float]:
    """
    Exact Theorem 3.1(a) constant C_{M,r} = (2 pi)^r sqrt(2 sum_{k=1}^M k^{2r})
    vs naive Nikolskii + Bernstein composition (2 pi M)^r sqrt(2M + 1).
    """
    ks = np.arange(1, M + 1, dtype=float)
    if r == 0:
        exact = math.sqrt(2.0 * M + 1.0)
        naive = exact
    else:
        exact = ((2.0 * math.pi) ** r) * math.sqrt(2.0 * float(np.sum(ks ** (2 * r))))
        naive = ((2.0 * math.pi * M) ** r) * math.sqrt(2.0 * M + 1.0)
    return {
        "exact_const": exact,
        "naive_const": naive,
        "improvement_ratio": naive / exact,
    }


def trapezoidal_analytic_aliasing(N: int, a: float = 0.25) -> dict[str, float]:
    """
    Evaluate periodic N-point trapezoidal quadrature on the analytic Poisson kernel
        f(x) = (1 - r^2) / (1 - 2 r cos(2 pi x) + r^2) = 1 + 2 sum_{k>=1} r^k cos(2 pi k x),
    with r = exp(-2 pi a_0), holomorphic in |Im z| < a_0.
    Compare exact error against Theorem 3.1(b) analytic-strip ceiling 2 M_a / (exp(2 pi a N) - 1).
    """
    a0 = a + 0.05  # true pole distance > strip half-width a
    r0 = math.exp(-2.0 * math.pi * a0)
    x = np.arange(N) / N
    f_vals = (1.0 - r0 * r0) / (1.0 - 2.0 * r0 * np.cos(2.0 * math.pi * x) + r0 * r0)
    quad = float(np.mean(f_vals))
    exact_err = abs(quad - 1.0)
    # On |Im z| = a, |f(x + ia)| is bounded in L^1; evaluate M_a = sup_{|y|=a} ||f(.+iy)||_{L^1}
    xg = np.linspace(0.0, 1.0, 4096, endpoint=False)
    z = xg + 1j * a
    fz = (1.0 - r0 * r0) / (1.0 - r0 * np.exp(2j * math.pi * z) - r0 * np.exp(-2j * math.pi * z) + r0 * r0)
    M_a = float(np.mean(np.abs(fz)))
    ceiling = 2.0 * M_a / (math.exp(2.0 * math.pi * a * N) - 1.0)
    return {
        "N": float(N),
        "exact_err": exact_err,
        "ceiling": ceiling,
        "M_a": M_a,
    }


# ---------------------------------------------------------------------------
# Theorem 4.1: Defect-Sharpened Welch Floor, Babel RIP & Stable l^1 Recovery
# ---------------------------------------------------------------------------

def frame_coherence_metrics(Phi: np.ndarray, s: int) -> dict[str, float]:
    """
    Compute Gram matrix, classical Welch bound, Theorem 4.1(a) tight-frame-defect
    sharpened Welch bound, mutual coherence mu, and exact Babel function mu_1(k).
    """
    d, M = Phi.shape
    # Ensure unit-norm columns
    Phi_u = Phi / np.linalg.norm(Phi, axis=0, keepdims=True)
    G = Phi_u.conj().T @ Phi_u
    abs_off = np.abs(G - np.diag(np.diag(G)))
    mu = float(np.max(abs_off))

    S_op = Phi_u @ Phi_u.conj().T
    delta_tf = float(np.linalg.norm(S_op - (M / d) * np.eye(d), "fro") ** 2)
    welch_classical = math.sqrt((M - d) / (d * (M - 1)))
    welch_sharpened = math.sqrt((M - d) / (d * (M - 1)) + delta_tf / (M * (M - 1)))

    # Exact Babel function mu_1(k) = max_j sum of k largest |G_{ji}| (i != j)
    def babel(k: int) -> float:
        if k <= 0:
            return 0.0
        sorted_rows = np.sort(abs_off, axis=1)[:, ::-1]
        return float(np.max(np.sum(sorted_rows[:, :k], axis=1)))

    mu1_s = babel(s)
    mu1_sm1 = babel(s - 1)
    return {
        "d": float(d),
        "M": float(M),
        "mu": mu,
        "delta_tf": delta_tf,
        "welch_classical": welch_classical,
        "welch_sharpened": welch_sharpened,
        "mu1_s": mu1_s,
        "mu1_sm1": mu1_sm1,
        "babel_sum": mu1_s + mu1_sm1,
        "classical_mu_sum": (2 * s - 1) * mu,
    }


def solve_noisy_l1_lp(Phi: np.ndarray, y: np.ndarray, eta: float) -> np.ndarray:
    """
    Solve min ||x||_1 subject to ||Phi x - y||_inf <= eta / sqrt(d) (strictly feasible for ||Phi x - y||_2 <= eta)
    via exact linear programming (HiGHS) for real frames Phi in R^{d x M}.
    """
    d, M = Phi.shape
    # Variables: [x_plus (M), x_minus (M)] >= 0, x = x_plus - x_minus
    c = np.ones(2 * M)
    A_ub = np.vstack([
        np.hstack([Phi, -Phi]),
        np.hstack([-Phi, Phi]),
    ])
    eps_inf = eta / math.sqrt(d)
    b_ub = np.concatenate([y + eps_inf, -y + eps_inf])
    res = optimize.linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0.0, None), method="highs")
    assert res.success, f"LP failed: {res.message}"
    return res.x[:M] - res.x[M:]


# ---------------------------------------------------------------------------
# Theorem 5.1: Sharp-Leading-Constant Fejer Lipschitz & Gibbs Enclosure
# ---------------------------------------------------------------------------

def fejer_lipschitz_ceiling(N: int, L_f: float = 1.0) -> float:
    """
    Theorem 5.1(a) sharp-leading-constant non-asymptotic Fejer uniform error bound:
        ||sigma_N f - f||_inf <= (2 L_f / (pi (N+1))) ln(N+1) + (C_0 L_f) / (N+1),
    with C_0 = (2 + 4 ln(pi/2))/pi + 2/pi^2 + (pi^2 + 1)/(pi (12 - pi^2)).
    """
    C0 = (
        (2.0 + 4.0 * math.log(math.pi / 2.0)) / math.pi
        + 2.0 / (math.pi ** 2)
        + (math.pi ** 2 + 1.0) / (math.pi * (12.0 - math.pi ** 2))
    )
    return L_f * ((2.0 / (math.pi * (N + 1))) * math.log(N + 1) + C0 / (N + 1))


def fejer_exact_lipschitz_worst(N: int, L_f: float = 1.0) -> float:
    """Exact worst-case Fejer error on 1-Lipschitz 2pi-periodic functions (attained by |x| at x=0)."""
    # Exact Fourier coefficients of f(x) = |x| on [-pi, pi]: a_0 = pi/2, a_k = -2/(pi k^2) for odd k
    # So sigma_N f(0) - f(0) = pi/2 - (2/pi) sum_{k odd <= N} (1 - k/(N+1)) * 2 / k^2
    ks = np.arange(1, N + 1, 2, dtype=float)
    val = 0.5 * math.pi - (4.0 / math.pi) * float(np.sum((1.0 - ks / (N + 1.0)) / (ks ** 2)))
    return L_f * val


def gibbs_partial_sum_and_enclosure(N: int) -> dict[str, float]:
    """
    Evaluate exact S_{2N-1}(pi/(2N)) for the square wave sgn(sin x) and the
    Theorem 5.1(b) two-sided O(N^{-2}) enclosure (2/pi) Si(pi) +/- pi^2 / (36 N^2).
    """
    si_pi, _ = special.sici(math.pi)
    gibbs_lim = (2.0 / math.pi) * float(si_pi)
    m = np.arange(1, N + 1, dtype=float)
    s_val = (4.0 / math.pi) * float(np.sum(np.sin((2.0 * m - 1.0) * math.pi / (2.0 * N)) / (2.0 * m - 1.0)))
    radius = (math.pi ** 2) / (36.0 * (N ** 2))
    return {
        "N": float(N),
        "S_val": s_val,
        "gibbs_lim": gibbs_lim,
        "abs_err": abs(s_val - gibbs_lim),
        "radius": radius,
        "lo": gibbs_lim - radius,
        "hi": gibbs_lim + radius,
    }
