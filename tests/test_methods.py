"""Regression machinery, model identities, objectives, parameter uncertainty and wealth simulation."""
import math

import numpy as np
import pandas as pd
import pytest

import factorgrowth as fg
from factorgrowth import simulation as fs
from factorgrowth.model import deep_merge, scenario_config
from factorgrowth.optimize import entry_gaps, factor_parity, local_grid, marginal_contributions, risk_shares, simplex_grid
from factorgrowth.regress import bootstrap_coefs, fisher_ci, newey_west_cov, ols, rolling_coefs
from factorgrowth.uncertainty import Draws, growth_matrix, resampled_weights, robust_optimum


def _synthetic(T=600, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("1970-01", periods=T, freq="M")
    X = pd.DataFrame(rng.normal(0, 0.04, (T, 3)), index=idx, columns=["a", "b", "c"])
    y = 0.001 + X @ np.array([1.0, 0.5, -0.3]) + rng.normal(0, 0.01, T)
    return y, X


# --- regressions -------------------------------------------------------------------------------------

def test_ols_recovers_coefficients_and_classical_errors():
    y, X = _synthetic()
    fit = ols(y, X)
    assert np.allclose(fit.coef, [0.001, 1.0, 0.5, -0.3], atol=0.03)
    Xv = np.column_stack([np.ones(len(X)), X.to_numpy()])
    s2 = fit.resid.to_numpy() @ fit.resid.to_numpy() / (len(X) - 4)
    assert np.allclose(fit.cov_ols, s2 * np.linalg.inv(Xv.T @ Xv))
    assert 0.9 < fit.r2 < 1.0 and fit.nobs == len(X)


def test_newey_west_with_zero_lags_is_white():
    y, X = _synthetic(200)
    fit = ols(y, X, hac_lags=0)
    Xv = np.column_stack([np.ones(len(X)), X.to_numpy()])
    u = fit.resid.to_numpy()
    bread = np.linalg.inv(Xv.T @ Xv)
    white = bread @ (Xv.T * u ** 2) @ Xv @ bread * len(u) / (len(u) - 4)
    assert np.allclose(fit.cov_hac, white)
    assert np.allclose(newey_west_cov(Xv, u, 3), newey_west_cov(Xv, u, 3).T)


def test_ols_needs_enough_observations():
    y, X = _synthetic(4)
    with pytest.raises(ValueError):
        ols(y, X)


def test_bootstrap_and_rolling_shapes():
    y, X = _synthetic(120)
    boot = bootstrap_coefs(y, X, n_boot=50, seed=3)
    assert boot.shape == (50, 4) and abs(boot["a"].mean() - 1.0) < 0.1
    assert bootstrap_coefs(y, X, n_boot=50, seed=3).equals(boot)
    assert rolling_coefs(y, X, window=60).shape == (61, 4)


def test_fisher_interval_contains_estimate_and_narrows():
    lo, hi = fisher_ci(-0.3, 84)
    lo2, hi2 = fisher_ci(-0.3, 400)
    assert lo < -0.3 < hi and (hi2 - lo2) < (hi - lo)


# --- model -------------------------------------------------------------------------------------------

def test_model_identities(model):
    assert len(model.funds) == 29
    assert np.allclose(model.mu, model.B @ model.lam - model.cost + model.s_mean)
    assert np.allclose(model.Sigma, model.Sigma.T) and np.linalg.eigvalsh(model.Sigma).min() > 0
    assert np.linalg.eigvalsh(model.SF).min() > 0 and np.linalg.eigvalsh(model.D).min() > -1e-12
    for b in ("WORLD", "IS3N"):
        i = model.funds.index(b)
        assert model.s_mean[i] == 0.0 and model.s_sd[i] == 0.0


def test_emerging_funds_load_on_emerging_factors_only(model):
    i = model.funds.index("AVEM")
    dm = [model.factors.index(f) for f in model.config["spec"]["factors"]]
    assert np.all(model.B[i, dm] == 0) and model.B[i, model.factors.index("EM_MKT")] > 0.9


def test_shrinkage_formula(model, cfg):
    tau = cfg["alpha"]["tau"]
    for f in model.fits.values():
        if f.series == "benchmark":
            continue
        expected = f.alpha_evidence * tau ** 2 / (tau ** 2 + f.alpha_evidence_se ** 2)
        assert abs(f.alpha_post_mean - expected) < 1e-12
        assert abs(f.alpha_post_mean) <= abs(f.alpha_evidence) and f.alpha_post_sd < tau


def test_costs_only_when_prior_is_degenerate(data, base_cfg):
    m = fg.build_model(data, deep_merge(base_cfg, {"alpha": {"tau": 0.0}}))
    assert np.allclose(m.alpha, -m.cost)


def test_weights_and_universes(model):
    with pytest.raises(KeyError):
        model.weights({"NOPE": 1.0})
    with pytest.raises(ValueError):
        model.weights({"AVWS": 0.5})
    assert model.weights({"AVWS": 0.6, "IWMO": 0.4}).sum() == pytest.approx(1.0)
    assert model.universe("base").sum() == 6 and model.universe("all").all()
    assert model.universe(["AVWS", "IWMO"]).sum() == 2
    with pytest.raises(KeyError):
        model.universe("nope")


def test_scenarios_change_only_what_they_name(cfg):
    c = scenario_config(cfg, "No size premium")
    assert c["premia"]["SMB"] == 0.0 and c["premia"]["WML"] == cfg["premia"]["WML"] and "scenarios" not in c
    assert cfg["premia"]["SMB"] != 0.0


def test_value_factor_can_be_switched(data, cfg):
    m = fg.build_model(data, scenario_config(cfg, "Fama-French HML instead of HML Devil"))
    assert "HML" in m.factors and "HMLD" not in m.factors
    assert np.linalg.eigvalsh(m.Sigma).min() > 0


def test_configuration_errors_are_reported_together(base_cfg, data):
    bad = deep_merge(base_cfg, {"portfolios": {"Typo": {"AVSW": 1.0}}, "spec": {"benchmark": "ACWI"},
                                "report": {"ridge": ["AVWS", "XXXX"]}})
    with pytest.raises(ValueError) as err:
        fg.validate_config(bad, data)
    assert all(s in str(err.value) for s in ("AVSW", "ACWI", "XXXX"))


def test_reduced_fund_list(data, base_cfg):
    c = {**base_cfg, "funds": {k: v for k, v in base_cfg["funds"].items() if k in ("AVWS", "IWMO", "WORLD")},
         "universe": {"default": "all"}, "portfolios": {}, "report": {}}
    m = fg.build_model(data, c)
    assert m.funds == ["WORLD", "IWMO", "AVWS"]
    assert fg.solve(m, "growth").weights.sum() == pytest.approx(1.0)


# --- objectives --------------------------------------------------------------------------------------

def test_two_asset_growth_optimum_matches_closed_form():
    mu = np.array([0.07, 0.05])
    S = np.array([[0.04, 0.012], [0.012, 0.0225]])
    w = fg.max_growth(mu, S)
    exact = (mu[0] - mu[1] + S[1, 1] - S[0, 1]) / (S[0, 0] + S[1, 1] - 2 * S[0, 1])
    assert abs(w[0] - exact) < 1e-5 and abs(w.sum() - 1) < 1e-12


def test_max_sharpe_matches_tangency():
    mu = np.array([0.06, 0.04, 0.05])
    S = np.array([[0.04, 0.01, 0.012], [0.01, 0.0225, 0.008], [0.012, 0.008, 0.03]])
    t = np.linalg.solve(S, mu)
    t /= t.sum()
    assert (t > 0).all()
    assert np.allclose(fg.max_sharpe(mu, S), t, atol=1e-5)


def test_min_variance_matches_closed_form():
    S = np.array([[0.04, 0.01], [0.01, 0.0225]])
    w = fg.min_variance(S)
    exact = (S[1, 1] - S[0, 1]) / (S[0, 0] + S[1, 1] - 2 * S[0, 1])
    assert abs(w[0] - exact) < 1e-6


def test_growth_optimum_first_order_conditions(model):
    allowed = model.universe("investable")
    w = fg.max_growth(model.mu, model.Sigma, allowed)
    mc = marginal_contributions(w, model.mu, model.Sigma)
    held = w > 1e-4
    assert np.ptp(mc[held]) < 1e-5
    assert (mc[allowed & ~held] <= mc[held].max() + 1e-7).all()
    gaps = entry_gaps(model.mu, model.Sigma, w, allowed)
    assert np.nanmin(gaps) >= 0 and np.isnan(gaps[~allowed]).all()


def test_base_case_holds_value_and_momentum(model):
    sol = fg.solve(model, "growth", "investable")
    held = set(sol.held(0.01).index)
    assert held == {"AVWS", "IWMO"} and 0.55 < sol.weights["AVWS"] < 0.8


def test_caps_cash_and_volatility(model):
    sol = fg.solve(model, "growth", "investable", max_weight=0.4)
    assert sol.weights.max() <= 0.4 + 1e-9 and sol.weights.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        fg.solve(model, "growth", ["AVWS", "IWMO"], max_weight=0.4)
    vw = model.vol[model.funds.index("WORLD")]
    sol = fg.solve(model, "growth", "investable", cash=True, vol_cap=0.8 * vw)
    assert sol.stats["volatility"] <= 0.8 * vw + 1e-6 and sol.stats["cash"] > 0.1


def test_factor_parity_reaches_equal_risk_shares(model):
    sol = fg.solve(model, "factor-parity", "investable")
    assert sol.info["feasible"] and np.allclose(sol.info["achieved"], 1 / 3, atol=1e-3)
    k = [model.factors.index(f) for f in ("HMLD", "RMW", "WML")]
    assert np.allclose(risk_shares(sol.weights.to_numpy(), model.B, model.SF, k), 1 / 3, atol=1e-3)
    assert (sol.info["exposures"] >= 0.05 - 1e-6).all()


def test_factor_parity_budgets():
    B = np.array([[0.5, 0.0], [0.0, 0.5], [0.2, 0.2]])
    SF = np.diag([0.01, 0.02])
    mu, S = np.array([0.05, 0.05, 0.05]), B @ SF @ B.T + np.eye(3) * 0.01
    w, info = factor_parity(mu, S, B, SF, [0, 1], budgets=[0.7, 0.3], min_exposure=0.0)
    assert info["feasible"] and np.allclose(info["achieved"], [0.7, 0.3], atol=1e-3)


def test_unknown_objective(model):
    with pytest.raises(ValueError):
        fg.solve(model, "max-return")


def test_grids():
    W = simplex_grid(4, 0.25)
    assert len(W) == math.comb(4 + 4 - 1, 4 - 1) and np.allclose(W.sum(1), 1.0) and (W >= 0).all()
    L = local_grid(np.array([0.5, 0.5, 0.0]), 0.1, 0.05)
    assert np.allclose(L.sum(1), 1.0) and (L >= -1e-12).all() and len(L) > 1


# --- parameter uncertainty ---------------------------------------------------------------------------

def test_growth_matrix_equals_plug_in_without_dispersion(model):
    K = 3
    d = Draws(np.repeat(model.B[None], K, 0), np.repeat(model.lam[None], K, 0), np.repeat(model.alpha[None], K, 0))
    W = np.zeros((3, len(model.funds)))
    W[0, 0], W[1, 1], W[2, [2, 3]] = 1, 1, 0.5
    assert np.allclose(growth_matrix(W, model, d)[0], [fg.growth(w, model.mu, model.Sigma) for w in W], atol=1e-6)


def test_draws_are_reproducible_and_centred(model):
    a, b = fg.draw_parameters(model, 2000, seed=7), fg.draw_parameters(model, 2000, seed=7)
    assert np.array_equal(a.lam, b.lam) and np.array_equal(a.B, b.B)
    assert np.allclose(a.lam.mean(0), model.lam, atol=4 * np.sqrt(np.diag(model.lam_cov) / 2000).max())


def test_horizon_outcomes_are_coherent(model):
    d = fg.draw_parameters(model, 1000, seed=1)
    w = fg.solve(model, "growth", "investable").weights.to_numpy()
    bench = model.weights({"WORLD": 1.0})
    h5, h30 = fg.horizon_outcomes(w, model, d, 5, bench), fg.horizon_outcomes(w, model, d, 30, bench)
    assert h5["p10"] < h5["p50"] < h5["p90"]
    assert (h30["p90"] - h30["p10"]) < (h5["p90"] - h5["p10"])
    assert h30["p10"] < h30["p10_known_parameters"]
    assert 0 < h30["prob_trail"] < h5["prob_trail"] < 0.5
    assert h30["prob_trail"] > h30["prob_trail_known_parameters"]


def test_resampling_and_robust_grid(model):
    d = fg.draw_parameters(model, 100, seed=2)
    allowed = model.universe(["AVWS", "IWMO", "WORLD", "JPGL"])
    W = resampled_weights(model, d, allowed, max_draws=50)
    assert np.allclose(W.sum(1), 1) and (W.loc[:, ~allowed] == 0).all().all()
    w = robust_optimum(model, d, allowed, 0.1)
    assert w.sum() == pytest.approx(1) and (w[~allowed] == 0).all()
    with pytest.raises(ValueError):
        robust_optimum(model, d, model.universe("investable"))


# --- wealth simulation -------------------------------------------------------------------------------

def test_stationary_bootstrap_blocks():
    idx = fs.stationary_bootstrap(100, 500, 240, 24, np.random.default_rng(0))
    assert idx.min() >= 0 and idx.max() < 100
    assert abs((np.diff(idx, axis=1) % 100 == 1).mean() - (1 - 1 / 24)) < 0.01


def test_bootstrap_matches_model_moments(data, model):
    from factorgrowth.model import factor_history

    w = model.weights({"WORLD": 1.0})
    lw = fs.bootstrap_log_wealth(model, factor_history(data, model.config), {"W": w}, years=30, n_paths=4000,
                                 mean_block=1, seed=3)["W"]
    g, s = fg.growth(w, model.mu, model.Sigma), np.sqrt(w @ model.Sigma @ w)
    assert abs(lw[:, -1].mean() / 30 - g) < 0.004
    assert abs(lw[:, -1].std() / np.sqrt(30) - s) < 0.01


def test_bootstrap_handles_emerging_funds(data, model):
    from factorgrowth.model import factor_history

    w = model.weights({"AVEM": 0.5, "AVWS": 0.5})
    lw = fs.bootstrap_log_wealth(model, factor_history(data, model.config), {"P": w}, years=5, n_paths=500, seed=1)["P"]
    assert lw.shape == (500, 60) and np.isfinite(lw).all()


def test_monte_carlo_without_uncertainty_is_lognormal(model):
    w, b = model.weights({"AVWS": 0.7, "IWMO": 0.3}), model.weights({"WORLD": 1.0})
    L = fs.monte_carlo_log_wealth(model, {"P": w, "B": b}, [20], n_per=200000, seed=1)
    g, s = fg.growth(w, model.mu, model.Sigma), np.sqrt(w @ model.Sigma @ w)
    assert abs(L["P"][0].mean() - 20 * g) < 0.01 and abs(L["P"][0].std() - s * np.sqrt(20)) < 0.01
    d = w - b
    assert abs((L["P"][0] - L["B"][0]).std() - np.sqrt(d @ model.Sigma @ d * 20)) < 0.01


def test_simulate_both_methods(data, model):
    w = fg.solve(model, "growth", "investable").weights.to_numpy()
    sim = fg.simulate(model, data, w, horizons=(10, 30), n_draws=200, n_paths=1000)
    t = sim.table
    assert len(t) == 4 and t["prob_ahead"].between(0.5, 1).all()
    assert (t["relative_p5"] < t["relative_p50"]).all() and (t["relative_p50"] < t["relative_p95"]).all()
    assert set(sim.fans) == {"Monte Carlo", "Bootstrap"} and sim.fans["Bootstrap"].iloc[0].eq(1).all()
