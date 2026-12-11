"""Time-series factor regressions with the diagnostics needed to judge short samples.

Everything is plain numpy so the package has no dependency on statsmodels.
All returns are monthly and in decimals (0.01 = 1%).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class OLSResult:
    """Result of one time-series regression of a fund's excess return on factors."""

    names: list            # regressor names, intercept first ("alpha")
    coef: np.ndarray       # coefficients, same order as names
    cov_ols: np.ndarray    # classical covariance matrix of the coefficients
    cov_hac: np.ndarray    # Newey-West covariance matrix
    resid: pd.Series       # residuals
    r2: float
    nobs: int
    hac_lags: int
    X: pd.DataFrame = field(repr=False, default=None)
    y: pd.Series = field(repr=False, default=None)

    def se(self, kind: str = "hac") -> np.ndarray:
        cov = self.cov_hac if kind == "hac" else self.cov_ols
        return np.sqrt(np.diag(cov))

    def tstat(self, kind: str = "hac") -> np.ndarray:
        return self.coef / self.se(kind)

    @property
    def sigma(self) -> float:
        """Residual standard deviation (monthly), degrees-of-freedom adjusted."""
        return float(np.sqrt(self.resid.var(ddof=0) * self.nobs / (self.nobs - len(self.coef))))

    @property
    def loadings(self) -> pd.Series:
        return pd.Series(self.coef[1:], index=self.names[1:])

    def loading_cov(self, kind: str = "hac") -> np.ndarray:
        cov = self.cov_hac if kind == "hac" else self.cov_ols
        return cov[1:, 1:]

    @property
    def alpha_annual(self) -> float:
        return float(12 * self.coef[0])

    def alpha_se_annual(self, kind: str = "hac") -> float:
        return float(12 * self.se(kind)[0])

    def table(self) -> pd.DataFrame:
        return pd.DataFrame({"coef": self.coef, "se_ols": self.se("ols"), "se_hac": self.se("hac"),
                             "t_ols": self.tstat("ols"), "t_hac": self.tstat("hac")}, index=self.names)


def default_hac_lags(nobs: int) -> int:
    """Newey-West (1994) rule of thumb: floor(4 * (T/100)^(2/9))."""
    return int(np.floor(4 * (nobs / 100.0) ** (2.0 / 9.0)))


def newey_west_cov(X: np.ndarray, u: np.ndarray, lags: int) -> np.ndarray:
    """HAC covariance of OLS coefficients (Bartlett kernel, small-sample factor T/(T-k))."""
    T, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        G = Xu[lag:].T @ Xu[:-lag]
        S += w * (G + G.T)
    return XtX_inv @ S @ XtX_inv * T / (T - k)


def ols(y: pd.Series, X: pd.DataFrame, hac_lags: int | None = None) -> OLSResult:
    """OLS of y on a constant and X over the months where both are complete."""
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    yv = d["y"].to_numpy(float)
    Xv = np.column_stack([np.ones(len(d)), d[X.columns].to_numpy(float)])
    T, k = Xv.shape
    if T <= k + 1:
        raise ValueError("not enough observations: %d rows for %d coefficients" % (T, k))
    coef, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    u = yv - Xv @ coef
    s2 = u @ u / (T - k)
    cov_ols = s2 * np.linalg.inv(Xv.T @ Xv)
    lags = default_hac_lags(T) if hac_lags is None else hac_lags
    cov_hac = newey_west_cov(Xv, u, lags)
    r2 = 1.0 - (u @ u) / ((yv - yv.mean()) @ (yv - yv.mean()))
    return OLSResult(["alpha"] + list(X.columns), coef, cov_ols, cov_hac, pd.Series(u, index=d.index), float(r2), T, lags,
                     X=d[X.columns], y=d["y"])


# ---------------------------------------------------------------------------
# Resampling and stability tools
# ---------------------------------------------------------------------------

def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One draw of row indices from the Politis-Romano stationary bootstrap."""
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    restart = rng.random(n) < p
    jumps = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = jumps[t] if restart[t] else (idx[t - 1] + 1) % n
    return idx


def bootstrap_coefs(y: pd.Series, X: pd.DataFrame, n_boot: int = 2000, mean_block: float = 4.0, seed: int = 0) -> pd.DataFrame:
    """Bootstrap distribution of the regression coefficients (rows are resampled jointly)."""
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    yv = d["y"].to_numpy(float)
    Xv = np.column_stack([np.ones(len(d)), d[X.columns].to_numpy(float)])
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, Xv.shape[1]))
    for b in range(n_boot):
        i = stationary_bootstrap_indices(len(d), mean_block, rng)
        out[b] = np.linalg.lstsq(Xv[i], yv[i], rcond=None)[0]
    return pd.DataFrame(out, columns=["alpha"] + list(X.columns))


def rolling_coefs(y: pd.Series, X: pd.DataFrame, window: int = 84) -> pd.DataFrame:
    """Coefficients from every rolling window of the given length (indexed by window end)."""
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    yv = d["y"].to_numpy(float)
    Xv = np.column_stack([np.ones(len(d)), d[X.columns].to_numpy(float)])
    rows = []
    for end in range(window, len(d) + 1):
        rows.append(np.linalg.lstsq(Xv[end - window:end], yv[end - window:end], rcond=None)[0])
    return pd.DataFrame(rows, index=d.index[window - 1:], columns=["alpha"] + list(X.columns))


def expanding_coefs(y: pd.Series, X: pd.DataFrame, min_obs: int = 36) -> pd.DataFrame:
    """Coefficients from an expanding window that starts at the first observation."""
    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    yv = d["y"].to_numpy(float)
    Xv = np.column_stack([np.ones(len(d)), d[X.columns].to_numpy(float)])
    rows = [np.linalg.lstsq(Xv[:end], yv[:end], rcond=None)[0] for end in range(min_obs, len(d) + 1)]
    return pd.DataFrame(rows, index=d.index[min_obs - 1:], columns=["alpha"] + list(X.columns))


def split_sample_test(y: pd.Series, X: pd.DataFrame) -> dict:
    """Fit the two halves of the sample separately and test whether the loadings are equal.

    The Wald statistic uses HAC covariances and treats the halves as independent;
    under the null it is chi-squared with one degree of freedom per loading.
    """
    from scipy import stats

    d = pd.concat([y.rename("y"), X], axis=1).dropna()
    h = len(d) // 2
    a, b = ols(d["y"].iloc[:h], d[X.columns].iloc[:h]), ols(d["y"].iloc[h:], d[X.columns].iloc[h:])
    diff = a.coef[1:] - b.coef[1:]
    V = a.loading_cov() + b.loading_cov()
    wald = float(diff @ np.linalg.solve(V, diff))
    return {"first": a, "second": b, "wald": wald, "df": len(diff), "pvalue": float(stats.chi2.sf(wald, len(diff))),
            "z": pd.Series(diff / np.sqrt(np.diag(V)), index=X.columns)}


def leave_out(y: pd.Series, X: pd.DataFrame, months: list) -> OLSResult:
    """Refit after dropping the listed months (e.g. the March 2020 crash)."""
    drop = [pd.Period(m, "M") for m in months]
    return ols(y[~y.index.isin(drop)], X[~X.index.isin(drop)])


def variance_inflation(X: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each regressor (1 = orthogonal to the others)."""
    d = X.dropna()
    out = {}
    for c in d.columns:
        others = d.drop(columns=c)
        r = ols(d[c], others)
        out[c] = 1.0 / (1.0 - r.r2)
    return pd.Series(out)


def fisher_ci(rho: float, n: int, level: float = 0.95) -> tuple:
    """Confidence interval for a correlation coefficient via the Fisher z transform."""
    from scipy import stats

    z = np.arctanh(rho)
    h = stats.norm.ppf(0.5 + level / 2) / np.sqrt(n - 3)
    return float(np.tanh(z - h)), float(np.tanh(z + h))
