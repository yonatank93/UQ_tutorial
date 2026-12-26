# Uncertainty Quantification Lab & Tutorial — Living Specification

**Visible title:** *Uncertainty Quantification Lab*
**Target site URL:** `https://yonatank93.github.io/teaching/uq-lab/` (deployed from this repo via GitHub Pages at `yonatank93.github.io/UQ_tutorial/`)
**Companion geometry app:** *Model Manifold Lab* (`yonatank93.github.io/model-manifold-lab`)

This repository provides a dual-track scientific UQ educational resource:
1. A clean, installable Python package (`src/uq_tutorial/`) paired with method-indexed executable Jupyter notebooks (`notebooks/M1_S1..M2_P4D`, with legacy drafts in `notebooks/archive/`), and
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
- [x] **Method-Indexed Jupyter Notebooks (`notebooks/M1_S1..M2_P4D`)**: Dedicated notebooks paired with published webapp sections (legacy monolithic notebooks archived under `notebooks/archive/`).
- [x] **Uncertainty Quantification Lab Webapp (`webapp/`)**: Currently publishes 2 interactive modules — **Module 1** (*Foundations & Propagation*, 4 sections / 5 subpages) and **Module 2** (*Parametric UQ*, 5 Parts / 12 sections / 13 subpages) — with Home Hub + DOI literature references, light/dark themes with live `localStorage` iframe sync, KaTeX math, lazy-loaded Three.js 3-D manifold with WebGL fallback, hash deep-linking + iframe sync, `? Guide` modal, and Vitest numerical & SSR test suite. *(Future modules 3+ covering GP, Distance UQ, Conformal Prediction, and Calibration remain in progress.)*
- [x] **CI & Deployment**: GitHub Actions workflows for Python (`ruff` + `pytest`) and portable GitHub Pages webapp deployment (`actions/configure-pages` dynamic `base_path` + relative `./` local build default).
