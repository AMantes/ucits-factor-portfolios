"""Diagnostics: what the available samples can and cannot identify."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Dataset
from .model import Model, _window, factor_history, model_factors, regressors
from .regress import bootstrap_coefs, fisher_ci, ols, rolling_coefs, split_sample_test, variance_inflation


def _xy(data: Dataset, cfg: dict, fund: str, start=None, end=None):
    """Excess return of a fund and its regressors over the fund's sample (or the window given)."""
    spec = cfg["funds"][fund]
    X = data.factors[regressors(cfg, spec["block"])]
    s, e = start or spec.get("start"), end or spec.get("end")
    return _window(data.excess(fund), s, e), _window(X, s, e)


def loading_table(model: Model) -> pd.DataFrame:
    """Loadings with Newey-West standard errors, R-squared, residual volatility and sample, one row per fund."""
    rows = {}
    for n in model.funds:
        f = model.fits[n]
        r = {}
        for name, b, se in zip(f.fit.names[1:], f.fit.coef[1:], f.fit.se("hac")[1:]):
            r[name], r[name + "_se"] = b, se
        r.update({"alpha_reg": f.fit.alpha_annual, "alpha_reg_se": f.fit.alpha_se_annual(), "r2": f.fit.r2,
                  "resid_vol": f.resid_vol, "nobs": f.fit.nobs, "start": str(f.fit.resid.index[0]), "end": str(f.fit.resid.index[-1])})
        rows[n] = r
    return pd.DataFrame(rows).T


def se_comparison(data: Dataset, cfg: dict, fund: str, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Classical, Newey-West and stationary-bootstrap standard errors with a 95% bootstrap interval."""
    y, X = _xy(data, cfg, fund)
    fit = ols(y, X)
    boot = bootstrap_coefs(y, X, n_boot=n_boot, seed=seed)
    out = pd.DataFrame({"coef": fit.coef, "se_ols": fit.se("ols"), "se_hac": fit.se("hac"), "se_boot": boot.std().to_numpy(),
                        "lo95": boot.quantile(0.025).to_numpy(), "hi95": boot.quantile(0.975).to_numpy()}, index=fit.names)
    out.loc["alpha"] *= 12.0
    return out


def split_stability(data: Dataset, cfg: dict, funds: list) -> pd.DataFrame:
    """Loadings in the first and second half of each fund's sample and the p-value of a test of equality."""
    rows = []
    for n in funds:
        y, X = _xy(data, cfg, n)
        t = split_sample_test(y, X)
        for half, fit in (("first half", t["first"]), ("second half", t["second"])):
            rows.append({"fund": n, "sample": half, "nobs": fit.nobs, **fit.loadings.to_dict(), "wald_p": t["pvalue"]})
    return pd.DataFrame(rows).set_index(["fund", "sample"])


def rolling_stability(data: Dataset, cfg: dict, fund: str, window: int = 84) -> pd.DataFrame:
    """How much loadings move across rolling windows of ``window`` months, against their estimated standard error.

    A ratio of rolling dispersion to standard error near one means the standard error of a single
    short window describes the true uncertainty; a ratio well above one means the loading itself drifts.
    """
    y, X = _xy(data, cfg, fund)
    full = ols(y, X)
    roll = rolling_coefs(y, X, window=window).drop(columns="alpha")
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    ses = []
    for end in range(window, len(d) + 1, 12):
        ses.append(ols(d["y"].iloc[end - window:end], d[X.columns].iloc[end - window:end]).se("hac")[1:])
    se = np.mean(ses, axis=0)
    out = pd.DataFrame({"full_sample": full.loadings, "rolling_min": roll.min(), "rolling_max": roll.max(), "rolling_sd": roll.std(),
                        "window_se": se})
    out["sd_over_se"] = out["rolling_sd"] / out["window_se"]
    return out


def backtest_vs_live(data: Dataset, cfg: dict) -> pd.DataFrame:
    """Annual alpha of index series before and after the index or fund went live.

    ``alpha`` is the intercept of the excess-return regression, ``active_alpha`` the intercept for the
    return difference to the block's benchmark, which removes what the two indices share.
    """
    rows = []
    for n, spec in cfg["funds"].items():
        if spec["series"] != "net_index" or "live_start" not in spec:
            continue
        y, X = _xy(data, cfg, n)
        live0 = pd.Period(spec["live_start"], "M")
        if live0 <= y.index[0] + 35:
            continue                                   # too little backtest to compare
        bench = cfg["spec"]["alpha_benchmarks"]["em" if spec["block"] == "em" else "dm"]
        active = (data.excess(n) - data.excess(bench)).dropna()
        periods = {"backtest": (str(y.index[0]), str(live0 - 1)), "live": (str(live0), str(y.index[-1])),
                   "full": (str(y.index[0]), str(y.index[-1]))}
        for label, (a, b) in periods.items():
            f = ols(_window(y, a, b), _window(X, a, b))
            fa = ols(_window(active, a, b), _window(X, a, b))
            rows.append({"fund": n, "period": label, "start": a, "end": b, "nobs": f.nobs, "alpha": f.alpha_annual,
                         "alpha_se": f.alpha_se_annual(), "active_alpha": fa.alpha_annual, "active_alpha_se": fa.alpha_se_annual()})
    return pd.DataFrame(rows).set_index(["fund", "period"])


def factor_moments(data: Dataset, cfg: dict) -> pd.DataFrame:
    """Sample mean, its standard error, volatility and half-sample means of each factor, next to the assumed premium."""
    F = factor_history(data, cfg)
    h = len(F) // 2
    years = len(F) / 12.0
    out = pd.DataFrame({"mean": F.mean() * 12, "se_mean": F.std() * np.sqrt(12) / np.sqrt(years), "vol": F.std() * np.sqrt(12),
                        "mean_first_half": F.iloc[:h].mean() * 12, "mean_second_half": F.iloc[h:].mean() * 12})
    out["t_mean"] = out["mean"] / out["se_mean"]
    out["assumed_premium"] = [cfg["premia"][f] * cfg["haircut"][f] for f in F.columns]
    out.attrs["sample"] = (str(F.index[0]), str(F.index[-1]))
    return out


def correlation_stability(data: Dataset, cfg: dict, factors: list | None = None) -> pd.DataFrame:
    """Factor correlations in the full sample, in each half and in the short fund window, with a 95% interval
    for a correlation estimated on a sample as short as the fund window."""
    factors = factors or list(cfg["spec"]["factors"])
    F = factor_history(data, cfg)[factors]
    h = len(F) // 2
    S = _window(F, cfg.get("report", {}).get("short_window_start", "2019-10"))
    full, a, b, s = F.corr(), F.iloc[:h].corr(), F.iloc[h:].corr(), S.corr()
    rows = []
    for i, f in enumerate(factors):
        for g in factors[i + 1:]:
            lo, hi = fisher_ci(s.loc[f, g], len(S))
            rows.append({"pair": "%s-%s" % (f, g), "full": full.loc[f, g], "first_half": a.loc[f, g], "second_half": b.loc[f, g],
                         "short_window": s.loc[f, g], "short_lo95": lo, "short_hi95": hi,
                         "sign_flip": bool(np.sign(a.loc[f, g]) != np.sign(b.loc[f, g]))})
    return pd.DataFrame(rows).set_index("pair")


def alpha_power(model: Model) -> pd.DataFrame:
    """Why short samples cannot identify alpha: its standard error after T years is residual volatility / sqrt(T)."""
    rows = {}
    for n in model.funds:
        f = model.fits[n]
        years = f.live_fit.nobs / 12.0
        rv = float(f.live_fit.sigma * np.sqrt(12))
        rows[n] = {"resid_vol_live": rv, "live_years": years, "alpha_se_iid": rv / np.sqrt(years), "alpha_se_hac": f.alpha_evidence_se,
                   "years_to_detect_1pct": (2.0 * rv / 0.01) ** 2}
    return pd.DataFrame(rows).T


def growth_approximation(data: Dataset, funds: list | None = None) -> pd.DataFrame:
    """Check of growth = mean - variance/2 against the realised log growth of each series (annual, over cash)."""
    rows = {}
    for n in funds or list(data.funds.columns):
        r = data.funds[n].dropna()
        rf = data.factors["RF"].reindex(r.index)
        ok = rf.notna()
        r, rf = r[ok], rf[ok]
        x = r - rf
        realised = 12 * (np.log1p(r) - np.log1p(rf)).mean()
        approx = 12 * x.mean() - 0.5 * 12 * x.var()
        rows[n] = {"nobs": len(r), "mean_excess": 12 * x.mean(), "vol": x.std() * np.sqrt(12), "realised_log_growth": realised,
                   "formula": approx, "error": approx - realised}
    return pd.DataFrame(rows).T


def collinearity(data: Dataset, cfg: dict) -> pd.Series:
    """Variance inflation factors of the developed-market regressors in the long sample."""
    return variance_inflation(factor_history(data, cfg)[list(cfg["spec"]["factors"])])


def value_factor_comparison(data: Dataset, cfg: dict, alternatives: tuple = ("HML", "HMLD")) -> pd.DataFrame:
    """Loadings of each developed-market fund under two definitions of the value factor, on identical samples,
    with the expected return the loadings imply (loadings times premia after haircut)."""
    base = list(cfg["spec"]["factors"])
    current = next(f for f in base if f in alternatives)
    rows = []
    for n, spec in cfg["funds"].items():
        if spec["block"] != "dm":
            continue
        y, _ = _xy(data, cfg, n)
        for alt in alternatives:
            cols = [alt if f == current else f for f in base]
            X = data.factors[cols].reindex(y.index)
            ok = data.factors[list(alternatives)].reindex(y.index).dropna().index      # identical months for both
            fit = ols(y.reindex(ok), X.reindex(ok))
            lam = np.array([cfg["premia"][f] * cfg["haircut"][f] for f in cols])
            r = {"fund": n, "value_factor": alt, "nobs": fit.nobs, "r2": fit.r2, "factor_part": float(fit.loadings.to_numpy() @ lam)}
            r.update({("VALUE" if f == alt else f): b for f, b in fit.loadings.items()})
            r.update({("VALUE" if f == alt else f) + "_se": se for f, se in zip(cols, fit.se("hac")[1:])})
            rows.append(r)
    return pd.DataFrame(rows).set_index(["fund", "value_factor"])


def leave_out_loadings(data: Dataset, cfg: dict, fund: str, months: list) -> pd.Series:
    """Loadings after dropping the listed months, to see whether a single episode drives the estimates."""
    from .regress import leave_out

    y, X = _xy(data, cfg, fund)
    return leave_out(y, X, months).loadings
