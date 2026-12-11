"""From return data and assumptions to expected returns and a covariance matrix.

Expected excess return of fund i:   mu_i = b_i' lambda - c_i + s_i
Covariance of fund returns:         Sigma = B Sigma_F B' + D

b_i       factor loadings from a time-series regression of the fund's excess return
lambda    factor premia (assumptions, after haircut)
c_i       all-in annual cost
s_i       structural alpha, the return that loadings and costs do not explain. It has a prior centred on
          zero and is updated with the intercept measured on live returns only.
Sigma_F   factor covariance, developed and emerging factors estimated jointly over the long sample
D         covariance of regression residuals, correlated across funds
"""
from __future__ import annotations

import copy
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Dataset
from .regress import OLSResult, ols

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

DEFAULT_CONFIG = Path(__file__).resolve().parent / "assumptions.toml"
BLOCKS = ("dm", "em", "dmem")
SERIES = ("nav", "net_index", "benchmark")


# ------------------------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------------------------

def load_config(path: str | Path | None = None) -> dict:
    """Read a TOML assumptions file (the packaged default when no path is given)."""
    with open(path or DEFAULT_CONFIG, "rb") as fh:
        return tomllib.load(fh)


def deep_merge(base: dict, override: dict) -> dict:
    """Copy of ``base`` in which the entries of ``override`` replace those of ``base`` (recursively)."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def scenario_config(cfg: dict, name: str) -> dict:
    """The base assumptions with the overrides of scenario ``name`` applied."""
    out = deep_merge(base_config(cfg), cfg["scenarios"][name])
    out["title"] = name
    return out


def base_config(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if k != "scenarios"}


def model_factors(cfg: dict) -> list:
    return list(cfg["spec"]["factors"]) + list(cfg["spec"]["em_factors"])


def regressors(cfg: dict, block: str) -> list:
    dm, em = list(cfg["spec"]["factors"]), list(cfg["spec"]["em_factors"])
    return {"dm": dm, "em": em, "dmem": dm + [em[0]]}[block]


def validate_config(cfg: dict, data: Dataset | None = None) -> None:
    """Raise one ValueError that lists every inconsistency in a configuration."""
    problems = []
    funds = cfg.get("funds", {})
    spec = cfg.get("spec", {})
    for f in list(spec.get("factors", [])) + list(spec.get("em_factors", [])):
        for section in ("premia", "haircut"):
            if f not in cfg.get(section, {}):
                problems.append("[%s] has no entry for factor %s" % (section, f))
        if data is not None and f not in data.factors:
            problems.append("factor %s is not in the data" % f)
    for key in ("benchmark",):
        if spec.get(key) not in funds:
            problems.append("[spec] %s %r is not one of the funds" % (key, spec.get(key)))
    used = {"em" if fs.get("block") == "em" else "dm" for fs in funds.values() if fs.get("series") == "net_index"}
    for block in sorted(used):
        b = spec.get("alpha_benchmarks", {}).get(block)
        if b not in funds:
            problems.append("[spec.alpha_benchmarks] %s = %r is not one of the funds" % (block, b))
    for name, fs in funds.items():
        for key in ("block", "series", "cost"):
            if key not in fs:
                problems.append("[funds.%s] is missing %s" % (name, key))
        if fs.get("block") not in BLOCKS:
            problems.append("[funds.%s] block must be one of %s" % (name, ", ".join(BLOCKS)))
        if fs.get("series") not in SERIES:
            problems.append("[funds.%s] series must be one of %s" % (name, ", ".join(SERIES)))
        if data is not None and name not in data.funds:
            problems.append("[funds.%s] has no return series in funds.csv" % name)
    for uname, members in cfg.get("universe", {}).items():
        if isinstance(members, list):
            unknown = sorted(set(members) - set(funds))
            if unknown:
                problems.append("[universe] %s refers to unknown funds %s" % (uname, unknown))
    for pname, weights in cfg.get("portfolios", {}).items():
        unknown = sorted(set(weights) - set(funds))
        if unknown:
            problems.append("[portfolios.%r] refers to unknown funds %s" % (pname, unknown))
        elif abs(sum(weights.values()) - 1.0) > 1e-3:
            problems.append("[portfolios.%r] weights sum to %.4f, not 1" % (pname, sum(weights.values())))
    rep = cfg.get("report", {})
    for key in ("bootstrap_funds", "rolling_funds", "ridge"):
        unknown = sorted(set(rep.get(key, [])) - set(funds))
        if unknown:
            problems.append("[report] %s refers to unknown funds %s" % (key, unknown))
    if rep.get("reference") and rep["reference"] not in cfg.get("portfolios", {}):
        problems.append("[report] reference %r is not one of the portfolios" % rep["reference"])
    if problems:
        raise ValueError("Configuration problems:\n  - " + "\n  - ".join(problems))


# ------------------------------------------------------------------------------------------------
# Model
# ------------------------------------------------------------------------------------------------

@dataclass
class FundFit:
    name: str
    label: str
    block: str
    series: str
    cost: float
    fit: OLSResult               # regression that gives the loadings
    live_fit: OLSResult          # regression that gives the evidence on alpha
    alpha_evidence: float        # estimate of the structural alpha (annual)
    alpha_evidence_se: float
    alpha_post_mean: float       # posterior mean of the structural alpha (annual)
    alpha_post_sd: float
    resid_vol: float             # annualised residual volatility


@dataclass
class Model:
    funds: list
    factors: list
    B: np.ndarray                # funds x factors
    B_cov: list                  # per fund, covariance of its loading estimates (factors x factors)
    lam: np.ndarray              # factor premia after haircut
    lam_cov: np.ndarray          # sampling covariance of the premia
    SF: np.ndarray               # factor covariance (annual)
    cost: np.ndarray
    s_mean: np.ndarray           # posterior mean of the structural alpha
    s_sd: np.ndarray
    D: np.ndarray                # residual covariance (annual)
    fits: dict = field(repr=False, default_factory=dict)
    config: dict = field(repr=False, default_factory=dict)
    factor_window: tuple = ("", "")

    @property
    def alpha(self) -> np.ndarray:
        return self.s_mean - self.cost

    @property
    def mu(self) -> np.ndarray:
        return self.B @ self.lam + self.alpha

    @property
    def Sigma(self) -> np.ndarray:
        return self.B @ self.SF @ self.B.T + self.D

    @property
    def vol(self) -> np.ndarray:
        return np.sqrt(np.diag(self.Sigma))

    def beta(self, benchmark: str | None = None) -> np.ndarray:
        """Beta of every fund against the benchmark fund."""
        i = self.funds.index(benchmark or self.config["spec"]["benchmark"])
        S = self.Sigma
        return S[:, i] / S[i, i]

    def weights(self, mapping: dict, normalise: bool = False) -> np.ndarray:
        """Turn {'AVWS': 0.6, 'IWMO': 0.4} into a weight vector in model order."""
        unknown = set(mapping) - set(self.funds)
        if unknown:
            raise KeyError("unknown funds: %s" % ", ".join(sorted(unknown)))
        w = np.array([float(mapping.get(f, 0.0)) for f in self.funds])
        if normalise:
            return w / w.sum()
        if abs(w.sum() - 1.0) > 1e-3:
            raise ValueError("weights sum to %.4f, not 1" % w.sum())
        return w

    def universe(self, spec=None) -> np.ndarray:
        """Boolean mask of the funds an optimisation may use.

        ``spec`` is a universe name from [universe] ("base", "investable"), "all", or a list of fund codes.
        """
        if spec is None:
            spec = self.config.get("universe", {}).get("default", "all")
        if isinstance(spec, str):
            if spec == "all":
                return np.ones(len(self.funds), bool)
            lists = {k: v for k, v in self.config.get("universe", {}).items() if isinstance(v, list)}
            if spec not in lists:
                raise KeyError("unknown universe %r; choose from all, %s or give fund codes" % (spec, ", ".join(lists)))
            spec = lists[spec]
        unknown = set(spec) - set(self.funds)
        if unknown:
            raise KeyError("unknown funds: %s" % ", ".join(sorted(unknown)))
        return np.array([f in set(spec) for f in self.funds])

    def summary(self) -> pd.DataFrame:
        vol = self.vol
        beta = self.beta()
        return pd.DataFrame({"label": [self.fits[f].label for f in self.funds], "factor_part": self.B @ self.lam,
                             "cost": self.cost, "structural_alpha": self.s_mean, "expected_excess_return": self.mu,
                             "volatility": vol, "growth": self.mu - 0.5 * vol ** 2, "sharpe": self.mu / vol,
                             "beta": beta}, index=self.funds)


def _window(obj, start=None, end=None):
    return obj.loc[start:end]


def fit_fund(data: Dataset, cfg: dict, name: str) -> FundFit:
    """Loading regression and alpha-evidence regression for one fund, and the shrunk alpha."""
    spec = cfg["funds"][name]
    X = data.factors[regressors(cfg, spec["block"])]
    y = data.excess(name)
    start, end = spec.get("start"), spec.get("end")
    fit = ols(_window(y, start, end), _window(X, start, end))
    series = spec["series"]
    tau = float(cfg["alpha"]["tau"])
    if series == "benchmark":
        live, ev, ev_se = fit, 0.0, 0.0
    else:
        if series == "nav":
            target = y
        else:
            bench = cfg["spec"]["alpha_benchmarks"]["em" if spec["block"] == "em" else "dm"]
            target = (y - data.excess(bench)).dropna()
        live = ols(_window(target, spec.get("live_start", start), end), _window(X, spec.get("live_start", start), end))
        ev, ev_se = live.alpha_annual + (spec["cost"] if series == "nav" else 0.0), live.alpha_se_annual()
    prior_mean, prior_sd = float(spec.get("prior_alpha_mean", 0.0)), float(spec.get("prior_alpha_sd", tau))
    if series == "benchmark":
        pm, ps = 0.0, 0.0
    elif prior_sd <= 0:
        pm, ps = prior_mean, 0.0
    else:
        prec = 1 / ev_se ** 2 + 1 / prior_sd ** 2
        pm, ps = (ev / ev_se ** 2 + prior_mean / prior_sd ** 2) / prec, float(np.sqrt(1 / prec))
    return FundFit(name, spec.get("label", name), spec["block"], series, float(spec["cost"]), fit, live,
                   float(ev), float(ev_se), float(pm), float(ps), float(fit.sigma * np.sqrt(12)))


def nearest_psd_corr(R: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Clip negative eigenvalues of a correlation matrix and rescale to a unit diagonal."""
    v, Q = np.linalg.eigh((R + R.T) / 2)
    C = Q @ np.diag(np.maximum(v, floor)) @ Q.T
    d = np.sqrt(np.diag(C))
    return C / np.outer(d, d)


def factor_history(data: Dataset, cfg: dict) -> pd.DataFrame:
    """Monthly returns of the model factors over the covariance window (complete months only)."""
    return _window(data.factors[model_factors(cfg)], cfg["spec"].get("factor_cov_start")).dropna()


def residual_correlation(fits: dict, cfg: dict) -> pd.DataFrame:
    """Correlation of regression residuals, pairwise over the months two funds have in common."""
    names = list(fits)
    if cfg["spec"].get("residual_correlation", "estimated") == "none":
        return pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    res = pd.DataFrame({n: fits[n].fit.resid for n in names})
    R = res.corr(min_periods=int(cfg["spec"].get("min_overlap", 36))).fillna(0.0).to_numpy().copy()
    np.fill_diagonal(R, 1.0)
    return pd.DataFrame(nearest_psd_corr(R), index=names, columns=names)


def build_model(data: Dataset, cfg: dict | None = None) -> Model:
    """Estimate loadings, alphas and covariances and assemble the model."""
    cfg = base_config(cfg or load_config())
    validate_config(cfg, data)
    names = list(cfg["funds"])
    factors = model_factors(cfg)
    F = factor_history(data, cfg)
    SF = F.cov().to_numpy() * 12
    fits = {n: fit_fund(data, cfg, n) for n in names}
    k = len(factors)
    B = np.zeros((len(names), k))
    B_cov = []
    for i, n in enumerate(names):
        cols = regressors(cfg, cfg["funds"][n]["block"])
        idx = [factors.index(c) for c in cols]
        B[i, idx] = fits[n].fit.loadings[cols].to_numpy()
        V = np.zeros((k, k))
        V[np.ix_(idx, idx)] = fits[n].fit.loading_cov() * float(cfg["funds"][n].get("se_multiplier", 1.0)) ** 2
        B_cov.append(V)
    lam = np.array([cfg["premia"][f] * cfg["haircut"][f] for f in factors])
    unc = cfg.get("uncertainty", {})
    lam_cov = SF / float(unc.get("premium_years", 35.9)) * float(unc.get("premium_sd_scale", 1.0)) ** 2
    R = residual_correlation(fits, cfg).to_numpy()
    rv = np.array([fits[n].resid_vol for n in names])
    D = np.outer(rv, rv) * R
    return Model(names, factors, B, B_cov, lam, lam_cov, SF, np.array([fits[n].cost for n in names]),
                 np.array([fits[n].alpha_post_mean for n in names]), np.array([fits[n].alpha_post_sd for n in names]),
                 D, fits=fits, config=cfg, factor_window=(str(F.index[0]), str(F.index[-1])))
