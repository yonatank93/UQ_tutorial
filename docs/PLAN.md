# Uncertainty Quantification Lab & Tutorial — Living Specification

**Visible title:** *Uncertainty Quantification Lab*
**Companion geometry app:** *Model Manifold Lab* (`yonatank93.github.io/model-manifold-lab`)

This repository provides a dual-track scientific UQ educational resource:
1. A clean, installable Python package (`src/uq_tutorial/`) paired with 8 executable Jupyter notebooks (`notebooks/00..07`), and
2. A pure client-side TypeScript/React interactive web application (`webapp/`) styled after *Model Manifold Lab* and deployed to GitHub Pages.

---

## Canonical Mathematical Conventions

Shared identically across Python (`src/uq_tutorial/models/catalog.py`), TypeScript (`webapp/src/models/catalog.ts`), and *Model Manifold Lab*:

| Model | Equation $y(t; \theta_1, \theta_2)$ | Default Domain | Notes |
| :--- | :--- | :--- | :--- |
| **Linear** | $\theta_1 t + \theta_2$ | $[-2, 2]^2$ | Flat manifold; exact quadratic cost; FIM = Profile = exact |
| **Rational** | $\dfrac{1}{\theta_1 t^2 + \theta_2 t + 1}$ | $[0, 4]^2$ | Pole-free for $\theta_i \ge 0, t \ge 0$; curved banana valleys; Raw & Log |
| **Sum of Two Exponentials** | $e^{-\theta_1 t} + e^{-\theta_2 t}$ | $[0, 4]^2$ | Exchange symmetry fold $\theta_1 = \theta_2$ where $\operatorname{rank}(J)=1$; Raw & Log |

- **Standardized residual:** $r_m(\theta) = \dfrac{y(t_m; \theta) - d_m}{\sigma_m}$
- **Least-squares cost:** $C(\theta) = \dfrac{1}{2}\|r(\theta)\|_2^2$
- **Fisher Information Matrix:** $\mathcal{I}(\theta) = J_r(\theta)^T J_r(\theta)$
- **Tempered Posterior (Model Inadequacy):** $P_T(\theta \mid y) \propto \mathcal{L}(\theta \mid y)^{1/T}\pi(\theta)$ with $T^* = \max\!\big(1, \frac{2C(\hat\theta)}{\max(M-N, 1)}\big)$

---

## Completed Milestones

- [x] **Repo Reorganization & Python Core**: `pyproject.toml`, `src/uq_tutorial/{models,core,methods,diagnostics,plotting}`, fixed bugs from legacy notebooks (`0_introduction.ipynb` 3-D z-axis bug, `1_fisher_information.ipynb` eigenpair ordering & quiver scaling, `2_mcmc.ipynb` LaTeX/walker count/Brooks–Gelman $\hat{R}^p$ & MSER tail cap).
- [x] **Expanded UQ Library**: FIM + Delta Method + Laplace Approximation, Parameter & Prediction Profile Likelihood, Parametric/Residual/Pairs Bootstrap, MH + Affine-Invariant Ensemble + HMC + Parallel Tempering + Model-Inadequacy Tempering, Exact Gaussian Process Regression, Feature-Space Distance UQ ($k$-NN, Mahalanobis, RBF) with NLL calibration, Split & Adaptive Conformal Prediction, and Calibration Diagnostics (coverage, sharpness, reliability curve, miscalibration area, NLL, CRPS).
- [x] **8 Executed Jupyter Notebooks (`notebooks/00..07`)**: Verified error-free with embedded plots and numerical tables.
- [x] **Uncertainty Quantification Lab Webapp (`webapp/`)**: 7 interactive modules (22 discrete 16:9 subpages), Home Hub with DOI literature references, light/dark themes, KaTeX math, Three.js 3-D manifold, hash deep-linking + iframe sync, `? Guide` modal, Vitest numerical & SSR test suite.
- [x] **CI & Deployment**: GitHub Actions workflows for Python (`ruff` + `pytest`) and GitHub Pages webapp deployment.
