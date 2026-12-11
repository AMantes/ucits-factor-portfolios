"""Portfolio objectives. All weights are long-only.

growth          maximise  g(w) = w'mu - w'Sigma w / 2, the expected log growth rate over cash (Kelly)
sharpe          maximise  w'mu / sqrt(w'Sigma w)
min-variance    minimise  w'Sigma w
factor-parity   equal (or budgeted) risk shares across chosen style factors; among the portfolios that
                reach them, the one with the highest expected growth

Every objective accepts a universe (boolean mask of allowed funds) and a cap per fund. The growth
objective also accepts cash, a volatility cap and a beta cap.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

OBJECTIVES = ("growth", "sharpe", "min-variance", "factor-parity")
_OPTS = {"ftol": 1e-12, "maxiter": 1000}


def growth(w, mu, Sigma) -> float:
    """Expected log growth over cash (annual, decimal)."""
    w = np.asarray(w, float)
    return float(w @ mu - 0.5 * w @ Sigma @ w)


def marginal_contributions(w, mu, Sigma) -> np.ndarray:
    """Gradient of the growth rate, mu_i - cov(i, portfolio). Equal across held funds at the optimum."""
    return mu - Sigma @ np.asarray(w, float)


def _setup(n, allowed, max_weight, cash=False):
    allowed = np.ones(n, bool) if allowed is None else np.asarray(allowed, bool)
    idx = np.flatnonzero(allowed)
    if len(idx) == 0:
        raise ValueError("the universe is empty")
    cap = 1.0 if max_weight is None else float(max_weight)
    if not cash and cap * len(idx) < 1 - 1e-9:
        raise ValueError("a cap of %.0f%% on %d funds cannot add up to 100%%" % (100 * cap, len(idx)))
    return idx, [(0.0, cap)] * len(idx)


def _expand(n, idx, x):
    w = np.zeros(n)
    w[idx] = np.where(x < 1e-6, 0.0, x)
    return w


def _starts(k, x0=None, best=None):
    s = [np.full(k, 1.0 / k)]
    if x0 is not None:
        s.append(np.clip(np.asarray(x0, float), 0, None) + 1e-4)
    if best is not None:
        s.append(np.eye(k)[best] * 0.98 + 0.02 / k)
    return s


def max_growth(mu, S, allowed=None, cash=False, vol_cap=None, beta=None, beta_cap=None, max_weight=None, x0=None):
    """Maximise w'mu - w'Sw/2 over long-only weights.

    cash=True lets the weights sum to less than one (the rest earns the bill rate, zero excess return).
    vol_cap and beta_cap add ceilings on volatility and on beta (beta: vector of fund betas).
    Returns the weights over all funds (zero where not allowed).
    """
    n = len(mu)
    idx, bounds = _setup(n, allowed, max_weight, cash)
    m, Q = np.asarray(mu)[idx], np.asarray(S)[np.ix_(idx, idx)]
    cons = [{"type": "ineq" if cash else "eq", "fun": lambda w: 1 - w.sum(), "jac": lambda w: -np.ones_like(w)}]
    if vol_cap is not None:
        cons.append({"type": "ineq", "fun": lambda w: vol_cap ** 2 - w @ Q @ w, "jac": lambda w: -2 * Q @ w})
    if beta_cap is not None:
        b = np.asarray(beta)[idx]
        cons.append({"type": "ineq", "fun": lambda w: beta_cap - b @ w, "jac": lambda w: -b})
    x0i = None if x0 is None else np.asarray(x0)[idx]
    best = None
    for s0 in _starts(len(idx), x0i, int(np.argmax(m - 0.5 * np.diag(Q)))):
        s0 = np.minimum(s0, bounds[0][1])
        r = minimize(lambda w: -(w @ m - 0.5 * w @ Q @ w), s0, jac=lambda w: -(m - Q @ w), bounds=bounds,
                     constraints=cons, method="SLSQP", options=_OPTS)
        if r.success and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        raise RuntimeError("no feasible portfolio: the constraints may be too tight")
    return _expand(n, idx, best.x)


def min_variance(S, allowed=None, max_weight=None):
    n = len(S)
    idx, bounds = _setup(n, allowed, max_weight)
    Q = np.asarray(S)[np.ix_(idx, idx)]
    s0 = np.minimum(np.full(len(idx), 1.0 / len(idx)), bounds[0][1])
    r = minimize(lambda w: w @ Q @ w, s0, jac=lambda w: 2 * Q @ w, bounds=bounds, method="SLSQP", options=_OPTS,
                 constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones_like(w)}])
    if not r.success:
        raise RuntimeError("minimum-variance optimisation failed: %s" % r.message)
    return _expand(n, idx, r.x)


def max_sharpe(mu, S, allowed=None, max_weight=None):
    """Maximum Sharpe ratio, long-only and fully invested.

    Solved as the convex problem  min y'Sy  subject to mu'y = 1, y >= 0 (and y_i <= cap * sum(y)),
    then w = y / sum(y). Falls back to minimum variance if no fund has a positive expected excess return.
    """
    n = len(mu)
    idx, bounds = _setup(n, allowed, max_weight)
    m, Q = np.asarray(mu)[idx], np.asarray(S)[np.ix_(idx, idx)]
    if m.max() <= 0:
        return min_variance(S, allowed, max_weight)
    cap = bounds[0][1]
    cons = [{"type": "eq", "fun": lambda y: m @ y - 1, "jac": lambda y: m}]
    if cap < 1:
        cons.append({"type": "ineq", "fun": lambda y: cap * y.sum() - y, "jac": lambda y: cap * np.ones((len(y), len(y))) - np.eye(len(y))})
    y0 = np.where(m > 0, 1.0, 0.0) / max(m[m > 0].sum(), 1e-12)
    r = minimize(lambda y: y @ Q @ y, y0, jac=lambda y: 2 * Q @ y, bounds=[(0, None)] * len(idx), constraints=cons,
                 method="SLSQP", options=_OPTS)
    if not r.success:
        raise RuntimeError("maximum-Sharpe optimisation failed: %s" % r.message)
    y = np.clip(r.x, 0, None)
    return _expand(n, idx, y / y.sum())


def risk_shares(w, B, SF, k_idx) -> np.ndarray:
    """Share of each chosen factor in the risk the portfolio takes through those factors.

    With exposures e = B_S'w and the covariance C of the chosen factors, factor k contributes
    e_k (C e)_k; the shares divide by the sum over the chosen factors.
    """
    e = B[:, k_idx].T @ w
    rc = e * (SF[np.ix_(k_idx, k_idx)] @ e)
    tot = rc.sum()
    return rc / (tot if abs(tot) > 1e-16 else 1e-16)


def factor_parity(mu, S, B, SF, k_idx, allowed=None, budgets=None, min_exposure=0.05, max_weight=None, seed=0, tol=0.01):
    """Weights whose risk through the chosen factors is split equally (or by ``budgets``) among them.

    Each chosen factor needs a loading of at least ``min_exposure``. Many portfolios reach the target
    shares; the one with the highest expected growth is returned. ``info["feasible"]`` is False when the
    target cannot be reached in the universe, and the closest portfolio is returned instead.
    """
    n = len(mu)
    idx, bounds = _setup(n, allowed, max_weight)
    m_, Q = np.asarray(mu)[idx], np.asarray(S)[np.ix_(idx, idx)]
    Bi = np.asarray(B)[idx]
    k_idx = list(k_idx)
    t = np.full(len(k_idx), 1.0 / len(k_idx)) if budgets is None else np.asarray(budgets, float) / np.sum(budgets)

    def shares(x):
        return risk_shares(x, Bi, SF, k_idx)

    base = [{"type": "eq", "fun": lambda x: x.sum() - 1},
            {"type": "ineq", "fun": lambda x: Bi[:, k_idx].T @ x - min_exposure}]
    rng = np.random.default_rng(seed)
    starts = [np.full(len(idx), 1.0 / len(idx))] + [rng.dirichlet(np.ones(len(idx))) for _ in range(20)]
    best = None
    for s0 in starts:
        s0 = np.minimum(s0, bounds[0][1])
        r = minimize(lambda x: np.sum((shares(x) - t) ** 2) * 1e4 - 1e-3 * (x @ m_ - 0.5 * x @ Q @ x), s0, bounds=bounds,
                     constraints=base, method="SLSQP", options={"ftol": 1e-10, "maxiter": 500})
        # SLSQP often stops on its line search close to the answer; keep any point that meets the constraints
        ok = abs(r.x.sum() - 1) < 1e-6 and np.all(Bi[:, k_idx].T @ r.x >= min_exposure - 1e-6) and r.x.min() >= -1e-9
        if ok and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        raise RuntimeError("no portfolio has a loading of at least %.2f on every parity factor" % min_exposure)
    x = best.x
    stage = "closest"
    if np.abs(shares(x) - t).max() <= tol:
        eq = base + [{"type": "eq", "fun": (lambda x, j=j: shares(x)[j] - t[j])} for j in range(len(k_idx) - 1)]
        r2 = minimize(lambda x: -(x @ m_ - 0.5 * x @ Q @ x), x, jac=lambda x: -(m_ - Q @ x), bounds=bounds, constraints=eq,
                      method="SLSQP", options=_OPTS)
        if r2.success and np.abs(shares(r2.x) - t).max() < 1e-5:
            x, stage = r2.x, "exact"
    w = _expand(n, idx, x)
    dev = float(np.abs(risk_shares(w, np.asarray(B), SF, k_idx) - t).max())
    info = {"feasible": dev <= tol, "stage": stage, "max_share_error": dev,
            "achieved": risk_shares(w, np.asarray(B), SF, k_idx), "target": t, "exposures": np.asarray(B)[:, k_idx].T @ w}
    return w, info


def entry_gaps(mu, S, w, allowed=None, max_weight=None, cash=False):
    """Extra expected annual return a fund needs before it enters the growth-optimal mix.

    At the optimum every fund held strictly inside its bounds has the same marginal growth
    nu = mu_i - (S w)_i (zero when part of the money sits in cash). A fund outside the mix enters once its
    marginal growth reaches nu. Zero for funds already held, NaN outside the universe. Volatility and beta
    caps change the condition, so the gaps are only indicative when one of them binds.
    """
    w = np.asarray(w, float)
    g = mu - S @ w
    held = w > 1e-4
    cap = 1.0 if max_weight is None else float(max_weight)
    interior = held & (w < cap - 1e-4)
    if cash and w.sum() < 1 - 1e-4:
        nu = 0.0
    else:
        nu = g[interior].mean() if interior.any() else g[held].min()
    gap = np.where(held, 0.0, np.maximum(nu - g, 0.0))
    return gap if allowed is None else np.where(np.asarray(allowed, bool), gap, np.nan)


@dataclass
class Solution:
    objective: str
    weights: pd.Series
    stats: dict
    info: dict = field(default_factory=dict)

    def held(self, threshold: float = 0.001) -> pd.Series:
        return self.weights[self.weights > threshold].sort_values(ascending=False)

    def describe(self) -> str:
        mix = ", ".join("%s %.1f%%" % (k, 100 * v) for k, v in self.held().items())
        return "%s: %s" % (self.objective, mix)


def portfolio_stats(model, w, benchmark: str | None = None) -> dict:
    mu, S = model.mu, model.Sigma
    var = float(w @ S @ w)
    b = model.weights({benchmark or model.config["spec"]["benchmark"]: 1.0})
    d = w - b
    return {"expected_excess_return": float(w @ mu), "volatility": var ** 0.5, "growth": float(w @ mu - var / 2),
            "sharpe": float(w @ mu) / var ** 0.5 if var > 0 else float("nan"), "beta": float(w @ model.beta(benchmark)),
            "tracking_error": float(np.sqrt(max(d @ S @ d, 0.0))), "cash": float(1 - w.sum())}


def solve(model, objective: str | None = None, universe=None, max_weight=None, cash=False, vol_cap=None, beta_cap=None,
          parity_factors=None, budgets=None, min_exposure=None) -> Solution:
    """Optimal weights for one of OBJECTIVES on a universe of the model's funds."""
    cfg = model.config.get("objectives", {})
    objective = (objective or cfg.get("default", "growth")).replace("_", "-")
    allowed = model.universe(universe)
    mu, S = model.mu, model.Sigma
    info = {}
    if objective == "growth":
        w = max_growth(mu, S, allowed, cash=cash, vol_cap=vol_cap, beta=model.beta(), beta_cap=beta_cap, max_weight=max_weight)
        if vol_cap is None and beta_cap is None:      # with a binding risk cap the simple entry condition no longer holds
            info["entry_gaps"] = pd.Series(entry_gaps(mu, S, w, allowed, max_weight, cash), index=model.funds)
    elif objective == "sharpe":
        w = max_sharpe(mu, S, allowed, max_weight)
    elif objective == "min-variance":
        w = min_variance(S, allowed, max_weight)
    elif objective == "factor-parity":
        pf = list(parity_factors or cfg.get("parity_factors", ["HMLD", "RMW", "WML"]))
        missing = [f for f in pf if f not in model.factors]
        if missing:
            raise ValueError("parity factors %s are not in the model (%s)" % (missing, ", ".join(model.factors)))
        me = float(cfg.get("parity_min_exposure", 0.05) if min_exposure is None else min_exposure)
        w, info = factor_parity(mu, S, model.B, model.SF, [model.factors.index(f) for f in pf], allowed, budgets, me, max_weight)
        info = {**info, "factors": pf}
    else:
        raise ValueError("unknown objective %r; choose from %s" % (objective, ", ".join(OBJECTIVES)))
    return Solution(objective, pd.Series(w, index=model.funds), portfolio_stats(model, w), info)


# ------------------------------------------------------------------------------------------------
# Grids, for criteria that are not smooth (quantiles across parameter draws)
# ------------------------------------------------------------------------------------------------

def simplex_grid(n: int, step: float) -> np.ndarray:
    """All long-only weight vectors of length n whose entries are multiples of ``step`` and sum to one."""
    m = int(round(1.0 / step))
    if abs(m * step - 1.0) > 1e-9:
        raise ValueError("step must divide 1")
    rows = []
    for c in itertools.combinations(range(m + n - 1), n - 1):
        prev, parts = -1, []
        for x in c:
            parts.append(x - prev - 1)
            prev = x
        parts.append(m + n - 2 - prev)
        rows.append(parts)
    return np.asarray(rows, float) * step


def local_grid(centre, radius: float, step: float) -> np.ndarray:
    """Weight vectors within ``radius`` of ``centre`` (per fund) on a finer grid, still summing to one."""
    centre = np.asarray(centre, float)
    k = int(round(radius / step))
    axes = [np.unique(np.clip(np.round((c + step * np.arange(-k, k + 1)) / step) * step, 0, 1)) for c in centre[:-1]]
    rows = []
    for combo in itertools.product(*axes):
        last = 1.0 - sum(combo)
        if last < -1e-9 or abs(last - centre[-1]) > radius + 1e-9:
            continue
        rows.append(list(combo) + [max(last, 0.0)])
    return np.asarray(rows, float)
