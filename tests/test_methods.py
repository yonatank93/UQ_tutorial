"""Numerical verification tests for all UQ methods."""

import numpy as np

from uq_tutorial.core import fit_model
from uq_tutorial.diagnostics import evaluate_uq_predictions
from uq_tutorial.methods import (
    FeatureDistanceUQ,
    GaussianProcessRegressor,
    adaptive_conformal,
    compute_fim,
    conformal_coverage_experiment,
    delta_method_predictions,
    ensemble_mcmc,
    estimate_inadequacy_temperature,
    fim_ellipse_points,
    hamiltonian_monte_carlo,
    laplace_approximation,
    metropolis_hastings,
    pairs_bootstrap,
    parallel_tempering_mcmc,
    parametric_bootstrap,
    postprocess_mcmc,
    profile_likelihood_parameter,
    profile_likelihood_prediction,
    residual_bootstrap,
    split_conformal,
    wilks_threshold,
)
from uq_tutorial.models import (
    build_rational_model_from_dataset,
    make_linear_model,
    make_regression_dataset,
    make_two_exponential_model,
)


def test_fim_delta_and_laplace_exact_linear_identities():
    lin = make_linear_model()
    fit = fit_model(lin)
    fim = compute_fim(lin, fit.theta)
    # Design t = [-1, 0, 1], sigma = [1, 1, 1] -> J^T J = diag(2, 3)
    np.testing.assert_allclose(fim.fim, np.diag([2.0, 3.0]), atol=1e-12)
    np.testing.assert_allclose(fim.eigenvalues, [3.0, 2.0], atol=1e-12)
    np.testing.assert_allclose(fim.marginal_std, [1 / np.sqrt(2.0), 1 / np.sqrt(3.0)], atol=1e-12)
    assert fim.status == "well-conditioned"

    ellipse = fim_ellipse_points(fit.theta, fim.fim, delta_c=0.5, n_points=100)
    assert ellipse.shape == (100, 2)
    d = ellipse - fit.theta
    quad_vals = 0.5 * np.einsum("ij,jk,ik->i", d, fim.fim, d)
    np.testing.assert_allclose(quad_vals, 0.5, atol=1e-10)

    # Delta method at t=0 has J=[0, 1], so epistemic variance = (I^{-1})_11 = 1/3
    delta = delta_method_predictions(lin, fit.theta, fim.covariance, t_eval=[0.0, 1.0], sigma_obs=1.0)
    np.testing.assert_allclose(delta.epistemic_std[0], 1 / np.sqrt(3.0), atol=1e-10)
    np.testing.assert_allclose(delta.total_std[0], np.sqrt(1.0 + 1.0 / 3.0), atol=1e-10)

    # Laplace with N(0, I) prior: posterior precision = diag(2, 3) + I = diag(3, 4)
    lap = laplace_approximation(lin, prior_mean=[0.0, 0.0], prior_cov=np.eye(2))
    np.testing.assert_allclose(lap.posterior_precision, np.diag([3.0, 4.0]), atol=1e-8)
    expected_map = np.linalg.solve(np.diag([3.0, 4.0]), np.diag([2.0, 3.0]) @ fit.theta)
    np.testing.assert_allclose(lap.theta_map, expected_map, atol=1e-6)


def test_fim_singular_on_two_exponential_fold():
    exp_m = make_two_exponential_model()
    fim_fold = compute_fim(exp_m, np.array([1.2, 1.2]))
    assert fim_fold.status == "singular"
    assert np.isinf(fim_fold.condition_number)
    assert fim_ellipse_points(np.array([1.2, 1.2]), fim_fold.fim).shape == (0, 2)


def test_profile_likelihood_linear_exact_and_rational_nonlinear():
    # On linear model, profile likelihood equals the quadratic FIM parabola identically
    lin = make_linear_model()
    prof_lin = profile_likelihood_parameter(lin, param_index=0, n_grid=31, confidence=0.6827)
    np.testing.assert_allclose(prof_lin.delta_cost, prof_lin.quadratic_delta_cost, atol=1e-8)
    assert prof_lin.identifiability == "identifiable"
    assert prof_lin.ci_lower is not None and prof_lin.ci_upper is not None
    expected_hw = np.sqrt(2.0 * wilks_threshold(0.6827) / 2.0)
    np.testing.assert_allclose(0.5 * (prof_lin.ci_upper - prof_lin.ci_lower), expected_hw, atol=1e-2)

    # Rational model with tighter sigma -> well-identified nonlinear profile + prediction profile
    ds = make_regression_dataset("well_specified", n_train=20, base_sigma=0.05, seed=7)
    rat = build_rational_model_from_dataset(ds)
    prof_rat = profile_likelihood_parameter(rat, param_index=0, n_grid=35, confidence=0.95)
    assert prof_rat.identifiability == "identifiable"
    assert prof_rat.ci_lower is not None and prof_rat.ci_upper is not None
    assert prof_rat.ci_lower < prof_rat.theta_hat[0] < prof_rat.ci_upper

    ppl = profile_likelihood_prediction(rat, t_star=1.2, n_grid=25, confidence=0.95)
    assert ppl.ci_lower is not None and ppl.ci_upper is not None
    assert ppl.ci_lower < ppl.q_hat < ppl.ci_upper


def test_bootstrap_variants_recover_linear_uncertainty():
    ds = make_regression_dataset("well_specified", n_train=25, base_sigma=0.04, seed=11)
    rat = build_rational_model_from_dataset(ds)
    t_eval = np.linspace(0.2, 2.8, 12)

    for fn in (parametric_bootstrap, residual_bootstrap, pairs_bootstrap):
        res = fn(rat, n_boot=60, seed=123, t_eval=t_eval)
        assert res.theta_samples.shape[0] >= 55
        assert res.pred_std is not None and np.all(res.pred_std > 0)
        assert np.all(res.param_ci_lower < res.param_ci_upper)


def test_mcmc_samplers_hmc_tempering_and_diagnostics():
    # Test MH, Ensemble Stretch, and HMC against an exact 2-D correlated Gaussian target
    mu = np.array([1.2, -0.5])
    cov = np.array([[0.25, 0.18], [0.18, 0.36]])
    prec = np.linalg.inv(cov)

    def log_prob(x: np.ndarray) -> float:
        d = x - mu
        return float(-0.5 * d @ prec @ d)

    def grad_log_prob(x: np.ndarray) -> np.ndarray:
        return -prec @ (x - mu)

    rng = np.random.default_rng(17)
    p0 = mu + rng.normal(0.0, 0.3, size=(12, 2))

    res_mh = metropolis_hastings(log_prob, p0, n_steps=600, proposal_scale=0.35, seed=1)
    res_ens = ensemble_mcmc(log_prob, p0, n_steps=600, a=2.0, seed=2, use_emcee=False)
    res_hmc = hamiltonian_monte_carlo(log_prob, grad_log_prob, p0, n_steps=300, step_size=0.12, n_leapfrog=8, seed=3)

    for res in (res_mh, res_ens, res_hmc):
        pp = postprocess_mcmc(res.chains, burnin=80, thin=2)
        np.testing.assert_allclose(pp.mean, mu, atol=0.15)
        np.testing.assert_allclose(pp.std, np.sqrt(np.diag(cov)), atol=0.15)
        assert pp.rhat_multivariate < 1.15
        assert np.all(pp.rhat_split < 1.15)
        assert np.all(pp.ess > 20)

    # Parallel tempering + inadequacy temperature
    ds_mis = make_regression_dataset("misspecified", n_train=24, base_sigma=0.03, seed=5)
    rat_mis = build_rational_model_from_dataset(ds_mis)
    t_inad = estimate_inadequacy_temperature(rat_mis, method="chi2_dof")
    assert t_inad > 1.5  # Misspecified model has reduced chi^2 > 1

    betas = 1.0 / np.array([1.0, t_inad, 4.0 * t_inad])
    pt_p0 = np.tile(np.array([0.85, 1.10]), (len(betas), 8, 1)) + rng.normal(0, 0.1, size=(len(betas), 8, 2))

    def log_prior(th: np.ndarray) -> float:
        if np.any(th < 0.0) or np.any(th > 4.0):
            return -np.inf
        return -0.5 * float(np.sum((th - 1.0) ** 2)) / 4.0

    pt_res = parallel_tempering_mcmc(rat_mis.log_likelihood, log_prior, betas, pt_p0, n_steps=200, seed=9)
    assert pt_res.chains.shape == (3, 8, 200, 2)
    # Higher temperature chains should have larger posterior spread
    cold_std = np.std(pt_res.chains[0, :, 80:, :].reshape(-1, 2), axis=0).mean()
    hot_std = np.std(pt_res.chains[-1, :, 80:, :].reshape(-1, 2), axis=0).mean()
    assert hot_std > cold_std


def test_gp_distance_uq_conformal_and_calibration():
    ds = make_regression_dataset("gap_extrapolation", n_train=30, n_test=120, base_sigma=0.05, seed=21)

    # Gaussian Process: epistemic std is larger inside gap/extrapolation than near training points
    gp = GaussianProcessRegressor(kernel="matern52", optimize_hyperparams=True)
    gp.fit(ds.t_train, ds.y_train)
    gp_near = gp.predict([0.45])
    gp_gap = gp.predict([1.35])
    gp_extrap = gp.predict([3.50])
    assert gp_gap.epistemic_std[0] > gp_near.epistemic_std[0]
    assert gp_extrap.epistemic_std[0] > gp_near.epistemic_std[0]

    gp_test = gp.predict(ds.t_test)
    summary = evaluate_uq_predictions(ds.y_test, gp_test.mean, gp_test.total_std)
    assert 0.65 <= summary.empirical_coverage <= 1.0
    assert summary.crps > 0 and np.isfinite(summary.nll)

    # Feature-space Distance UQ
    for metric in ("knn", "mahalanobis", "rbf_kernel"):
        duq = FeatureDistanceUQ(metric=metric, k=3).fit(ds.t_train)
        d_near = duq.raw_distance([0.45])[0]
        d_extrap = duq.raw_distance([3.50])[0]
        assert d_extrap > d_near

    # Split & Adaptive Conformal Prediction achieve >= (1 - alpha) nominal marginal coverage
    ds_well = make_regression_dataset("heavy_tailed", n_train=40, n_test=400, base_sigma=0.06, seed=99)
    rat = build_rational_model_from_dataset(ds_well)
    fit = fit_model(rat)
    y_pred_pool = rat.predict(fit.theta, ds_well.t_test)
    duq = FeatureDistanceUQ(metric="knn", k=4).fit(ds_well.t_train)
    sigma_pool = 0.05 + 0.03 * duq.raw_distance(ds_well.t_test)

    cov_split = conformal_coverage_experiment(ds_well.y_test, y_pred_pool, alpha=0.10, n_trials=80, seed=4)
    cov_adapt = conformal_coverage_experiment(
        ds_well.y_test, y_pred_pool, sigma_pool=sigma_pool, alpha=0.10, n_trials=80, seed=4
    )
    assert np.mean(cov_split) >= 0.87
    assert np.mean(cov_adapt) >= 0.87

    # Single split & adaptive checks
    sc = split_conformal(ds_well.y_test[:100], y_pred_pool[:100], y_pred_pool[100:], alpha=0.10)
    ac = adaptive_conformal(
        ds_well.y_test[:100], y_pred_pool[:100], sigma_pool[:100],
        y_pred_pool[100:], sigma_pool[100:], alpha=0.10,
    )
    assert sc.q_hat > 0 and ac.q_hat > 0
    assert np.all(sc.lower < sc.upper) and np.all(ac.lower < ac.upper)
