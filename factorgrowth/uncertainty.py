"""Parameter uncertainty: what the short samples do to the allocation.

Three sets of parameters are uncertain and are redrawn jointly.
  factor premia       normal around the assumed premia with the sampling error of a long-sample mean
  factor loadings     normal around the estimates with their HAC covariance (widened for short histories)
  structural alphas   normal with their posterior mean and standard deviation
For each draw the expected growth rate of any portfolio can be computed. Portfolios are then judged by
the mean and by a low quantile of that distribution.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, stats

from .model import Model
from .optimize import local_grid, max_growth, simplex_grid


@dataclass
class Draws:
    B: np.ndarray       # (K, n, k)
    lam: np.ndarray     # (K, k)
    alpha: np.ndarray   # (K, n)   = structural alpha draw - cost

    def __len__(self) -> int:
        return len(self.lam)


def draw_parameters(model: Model, n_draws: int | None = None, seed: int | None = None) -> Draws:
    unc = model.config.get("uncertainty", {})
    K = int(n_draws or unc.get("n_draws", 2000))
    rng = np.random.default_rng(int(seed if seed is not None else unc.get("seed", 0)))
    n, k = model.B.shape
    lam = rng.multivariate_normal(model.lam, model.lam_cov, size=K, method="svd")
    B = np.empty((K, n, k))
    for i in range(n):
        B[:, i, :] = rng.multivariate_normal(model.B[i], model.B_cov[i], size=K, method="svd")
    alpha = model.s_mean + model.s_sd * rng.standard_normal((K, n)) - model.cost
    return Draws(B, lam, alpha)


def growth_matrix(W: np.ndarray, model: Model, draws: Draws) -> np.ndarray:
    """Expected growth of each portfolio (columns) under each parameter draw (rows)."""
    W = np.atleast_2d(np.asarray(W, float))
    wDw = np.einsum("mi,ij,mj->m", W, model.D, W)
    G = np.empty((len(draws), len(W)), dtype=np.float32)
    for j in range(len(draws)):
        e = W @ draws.B[j]
        G[j] = e @ draws.lam[j] + W @ draws.alpha[j] - 0.5 * (np.einsum("mk,kl,ml->m", e, model.SF, e) + wDw)
    return G


def summarise(G: np.ndarray, q: float = 0.10) -> pd.DataFrame:
    """Mean, standard deviation and quantiles of expected growth across draws, one row per portfolio."""
    qs = np.quantile(G, [0.05, q, 0.25, 0.5, 0.75, 0.9], axis=0)
    return pd.DataFrame({"mean": G.mean(0), "sd": G.std(0), "q05": qs[0], "q_robust": qs[1], "q25": qs[2], "median": qs[3],
                         "q75": qs[4], "q90": qs[5]})


def _score(W: np.ndarray, model: Model, draws: Draws, q: float, key: str, relative_to: np.ndarray | None) -> np.ndarray:
    G = growth_matrix(W, model, draws)
    if relative_to is not None:
        G = G - growth_matrix(relative_to, model, draws)
    return G.mean(0) if key == "mean" else np.quantile(G, q, axis=0)


MAX_GRID_FUNDS = 6


def _search(model: Model, draws: Draws, q: float, key: str, allowed, relative_to: np.ndarray | None = None) -> np.ndarray:
    """Coarse-to-fine grid search over the allowed funds (a grid is needed because quantiles are not smooth)."""
    idx = np.flatnonzero(np.asarray(allowed, bool))
    if len(idx) > MAX_GRID_FUNDS:
        raise ValueError("grid search over %d funds is too large; pass at most %d funds" % (len(idx), MAX_GRID_FUNDS))
    r = model.config.get("robust", {})
    coarse, fine, radius = float(r.get("coarse_step", 0.10)), float(r.get("fine_step", 0.025)), float(r.get("fine_radius", 0.10))

    def full(Wsub):
        W = np.zeros((len(Wsub), len(model.funds)))
        W[:, idx] = Wsub
        return W

    Wc = simplex_grid(len(idx), coarse)
    best = Wc[int(np.argmax(_score(full(Wc), model, draws, q, key, relative_to)))]
    Wf = local_grid(best, radius, fine)
    return full(Wf)[int(np.argmax(_score(full(Wf), model, draws, q, key, relative_to)))]


def robust_optimum(model: Model, draws: Draws, allowed, q: float = 0.10, relative_to: np.ndarray | None = None) -> np.ndarray:
    """Weights that maximise the q-quantile of expected growth across parameter draws (at most six funds).

    With ``relative_to`` (a weight vector, e.g. the benchmark) the quantile is taken of the growth
    advantage over that portfolio, which removes the uncertainty all equity portfolios share.
    """
    return _search(model, draws, float(q), "quantile", allowed, relative_to)


def mean_optimum(model: Model, draws: Draws, allowed) -> np.ndarray:
    """Weights that maximise mean expected growth across draws (the grid counterpart of max_growth)."""
    return _search(model, draws, 0.5, "mean", allowed)


def resampled_weights(model: Model, draws: Draws, allowed=None, max_draws: int = 1000, x0=None) -> pd.DataFrame:
    """Growth-optimal weights under each parameter draw (resampling in the spirit of Michaud). One row per draw."""
    K = min(len(draws), max_draws)
    out = np.empty((K, len(model.funds)))
    for j in range(K):
        mu = draws.B[j] @ draws.lam[j] + draws.alpha[j]
        S = draws.B[j] @ model.SF @ draws.B[j].T + model.D
        out[j] = max_growth(mu, S, allowed, x0=x0)
    return pd.DataFrame(out, columns=model.funds)


def _mixture_quantile(p: float, loc: np.ndarray, scale: np.ndarray) -> float:
    """Quantile of an equally weighted mixture of normal distributions."""
    lo, hi = float((loc - 8 * scale).min()), float((loc + 8 * scale).max())
    return float(optimize.brentq(lambda x: stats.norm.cdf((x - loc) / scale).mean() - p, lo, hi, xtol=1e-9))


def horizon_outcomes(w: np.ndarray, model: Model, draws: Draws, years: float, benchmark: np.ndarray | None = None) -> dict:
    """Distribution of the realised growth rate over a horizon, combining parameter and return uncertainty.

    Under each parameter draw the realised growth over T years is approximately normal around that draw's
    expected growth with standard deviation volatility / sqrt(T); the result is the mixture over draws.
    With a benchmark, also returns the probability of trailing it over the horizon.
    """
    w = np.asarray(w, float)
    g = growth_matrix(w, model, draws)[:, 0].astype(float)
    e = draws.B.transpose(0, 2, 1) @ w                      # (K, k) portfolio loadings per draw
    var = np.einsum("jk,kl,jl->j", e, model.SF, e) + w @ model.D @ w
    sd = np.sqrt(var / years)
    sd0 = float(np.sqrt(var.mean() / years))
    out = {"expected": float(g.mean()), "volatility": float(np.sqrt(var.mean())), "param_sd": float(g.std()),
           "total_sd": float(np.sqrt(g.var() + (sd ** 2).mean())),
           "p10": _mixture_quantile(0.10, g, sd), "p50": _mixture_quantile(0.50, g, sd), "p90": _mixture_quantile(0.90, g, sd),
           "p10_known_parameters": float(g.mean() + sd0 * stats.norm.ppf(0.10)),
           "p90_known_parameters": float(g.mean() + sd0 * stats.norm.ppf(0.90))}
    if benchmark is not None:
        b = np.asarray(benchmark, float)
        gb = growth_matrix(b, model, draws)[:, 0].astype(float)
        d = w - b
        ed = draws.B.transpose(0, 2, 1) @ d
        te = np.sqrt(np.einsum("jk,kl,jl->j", ed, model.SF, ed) + d @ model.D @ d)
        edge = g - gb
        if te.mean() < 1e-12:
            out.update({"edge_mean": 0.0, "edge_sd": 0.0, "tracking_error": 0.0, "prob_edge_negative": float("nan"),
                        "prob_trail": float("nan"), "prob_trail_known_parameters": float("nan")})
        else:
            out.update({"edge_mean": float(edge.mean()), "edge_sd": float(edge.std()), "tracking_error": float(te.mean()),
                        "prob_edge_negative": float((edge < 0).mean()),
                        "prob_trail": float(stats.norm.cdf(-edge * np.sqrt(years) / te).mean()),
                        "prob_trail_known_parameters": float(stats.norm.cdf(-edge.mean() * np.sqrt(years) / te.mean()))})
    return out
