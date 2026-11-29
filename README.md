# Non-Asymptotic Harmonic Analysis and Frame Geometry: Four-Tier Fourier Uncertainty, Joint Derivative-Nikolskii Envelopes, Babel-Function $\ell^1$ Recovery, and Sharp Fejér–Gibbs Constants

**Author:** Lluis Eriksson (Independent Researcher, Östersund, Sweden)  
**AIRR Record:** `ARR-2026-5J8Y4A595W95V8TT` — https://airr.science/papers/ARR-2026-5J8Y4A595W95V8TT/  
**License:** MIT (code), CC-BY-4.0 (manuscript)

## Quick Verification

```bash
pytest -q
python scripts/generate_figures.py
```

Deterministic verification across all four theorems (fixed NumPy seeds `20261270`–`20261271`):
- **Theorem 2.1:** Four-tier discrete Fourier uncertainty hierarchy, exact uniformity-defect multiplicative Donoho–Stark sharpening, and exact spherical-angle two-domain concentration bound strictly beating classical Donoho–Stark whenever $\varepsilon \ne \delta$.
- **Theorem 3.1:** Exact joint $r$-th derivative Nikolskii–Bernstein constant (strictly beating naive Nikolskii+Bernstein composition by $\sqrt{3}$ for $r=1$, attained by $D_M^{(r)}$) and exact periodic trapezoidal $C^s$ / analytic-strip aliasing ceilings.
- **Theorem 4.1:** Tight-frame-defect sharpened Welch coherence floor, polynomial-time Babel-function RIP sandwich, and exact stable noisy $\ell^1$ Basis-Pursuit recovery under $\mu_1(s) + \mu_1(s-1) < 1$ (strictly transcending classical coherence thresholds).
- **Theorem 5.1:** Sharp-leading-constant ($2/\pi$) non-asymptotic Fejér Lipschitz rate and exact $O(N^{-2})$ two-sided Wilbraham–Gibbs midpoint-quadrature enclosure.
