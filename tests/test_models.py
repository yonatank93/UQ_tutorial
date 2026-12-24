"""Tests for canonical models (aligned with Model Manifold Lab) and fitting."""

import numpy as np
import pytest

from uq_tutorial.core import evaluate_cost_grid, fit_model
from uq_tutorial.models import (
    FractionalModel,
    LinearModel,
    ModelError,
    RationalModel,
    make_linear_model,
    make_rational_model,
    make_regression_dataset,
    make_two_exponential_model,
)


def test_analytic_jacobians_match_finite_differences_raw_and_log():
    models = [
        (make_linear_model(), np.array([0.7, -0.4])),
        (make_rational_model(parameterization="raw"), np.array([0.85, 1.15])),
        (make_rational_model(parameterization="log"), np.array([-0.2, 0.3])),
        (make_two_exponential_model(parameterization="raw"), np.array([0.4, 2.1])),
        (make_two_exponential_model(parameterization="log"), np.array([-0.8, 0.7])),
    ]
    for model, theta in models:
        J_analytic = model.jacobian(theta)
        J_fd = model.finite_difference_jacobian(theta)
        np.testing.assert_allclose(J_analytic, J_fd, rtol=1e-6, atol=1e-6)


def test_model_manifold_lab_exact_optima():
    # Linear default: y = theta_1 * t + theta_2 on t=[-1, 0, 1], d=[-0.85, 0.55, 1.35]
    lin = make_linear_model()
    res_lin = fit_model(lin)
    np.testing.assert_allclose(res_lin.theta, [1.10, 0.35], atol=1e-6)
    np.testing.assert_allclose(res_lin.cost, 0.03, atol=1e-6)

    # Rational default: unique interior optimum near (0.88, 1.07)
    rat = make_rational_model()
    res_rat = fit_model(rat)
    assert res_rat.success
    assert res_rat.gradient_norm < 1e-7
    assert np.allclose(res_rat.theta, [0.88, 1.07], atol=0.05)

    # Two-exponential default: exact interior optimum near (0.3180, 2.1831) with symmetric twin
    exp_m = make_two_exponential_model()
    res_exp = fit_model(exp_m)
    assert res_exp.success
    assert res_exp.gradient_norm < 1e-7
    assert len(res_exp.equivalent_optima) == 2
    sorted_th = np.sort(res_exp.theta)
    np.testing.assert_allclose(sorted_th, [0.3180, 2.1831], atol=1e-3)


def test_log_reparameterization_invariance_of_predictions_and_cost():
    raw = make_rational_model(parameterization="raw")
    log_m = raw.reparameterize("log")
    theta_raw = np.array([0.9, 1.4])
    phi_log = np.log(theta_raw)
    np.testing.assert_allclose(raw.predict(theta_raw), log_m.predict(phi_log), atol=1e-12)
    np.testing.assert_allclose(raw.cost(theta_raw), log_m.cost(phi_log), atol=1e-12)


def test_with_data_does_not_mutate_original_model():
    m = make_rational_model()
    orig_data = m.data.copy()
    m2 = m.with_data(orig_data + 0.25)
    np.testing.assert_array_equal(m.data, orig_data)
    np.testing.assert_allclose(m2.data, orig_data + 0.25)


def test_validation_errors_and_aliases():
    assert issubclass(FractionalModel, RationalModel)
    with pytest.raises(ModelError):
        LinearModel(N=2, t=[-1.0, 0.0, 1.0], parameterization="log")
    with pytest.raises(ModelError):
        RationalModel(N=2, t=[0.1, 1.0], data=[1.0, 0.5], data_error=[0.1, -0.2])

    m = make_rational_model()
    P0, P1, COST = evaluate_cost_grid(m, resolution=12)
    assert P0.shape == (12, 12) and P1.shape == (12, 12) and COST.shape == (12, 12)


def test_benchmark_scenarios_reproducible():
    for scen in (
        "well_specified",
        "misspecified",
        "heteroscedastic",
        "heavy_tailed",
        "gap_extrapolation",
        "covariate_shift",
    ):
        ds1 = make_regression_dataset(scen, n_train=24, n_test=50, seed=42)
        ds2 = make_regression_dataset(scen, n_train=24, n_test=50, seed=42)
        np.testing.assert_array_equal(ds1.y_train, ds2.y_train)
        assert len(ds1.t_train) == 24 and len(ds1.t_test) == 50
