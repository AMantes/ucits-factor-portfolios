"""Distribution of final wealth: lognormal Monte Carlo and a stationary block bootstrap of factor history.

All wealth is measured over cash: a value of 1.5 means 50% more than the same money left in bills.

Monte Carlo. Given the inputs, log wealth after T years is normal,
    ln W_T ~ N(g T, s^2 T),   g = w'mu - w'Sigma w / 2,   s^2 = w'Sigma w,
and the log of wealth relative to a benchmark is N((g_P - g_B) T, TE^2 T). With input uncertainty every
draw of premia, loadings and alphas gives its own (mu, Sigma) and final wealth is a mixture of normals.

Bootstrap. Months of factor history are resampled in blocks with the stationary bootstrap of Politis and
Romano, re-centred on the assumed premia, turned into fund returns with the model's loadings, alphas and
normal residuals, and compounded with monthly rebalancing. Fat tails, volatility clustering and the joint
crashes of the factors are kept; the premia are the model's, not history's.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model import Model, factor_history

QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def draw_moments(model: Model, draws, idx=None):
    """mu and Sigma under every parameter draw, optionally for the funds in ``idx`` only."""
    idx = np.arange(len(model.funds)) if idx is None else np.asarray(idx)
    mu = (np.einsum("jnk,jk->jn", draws.B, draws.lam) + draws.alpha)[:, idx]
    S = np.stack([draws.B[j][idx] @ model.SF @ draws.B[j][idx].T + model.D[np.ix_(idx, idx)] for j in range(len(draws))])
    return mu, S


def stationary_bootstrap(n_hist: int, n_paths: int, n_months: int, mean_block: float, rng) -> np.ndarray:
    """Indices into a history of n_hist months. Each month a new block starts at a random month with
    probability 1/mean_block, otherwise the next month follows (wrapping round at the end)."""
    idx = np.empty((n_paths, n_months), int)
    idx[:, 0] = rng.integers(0, n_hist, n_paths)
    for t in range(1, n_months):
        new = rng.random(n_paths) < 1 / mean_block
        idx[:, t] = np.where(new, rng.integers(0, n_hist, n_paths), (idx[:, t - 1] + 1) % n_hist)
    return idx


def _mc_parts(model: Model, W: np.ndarray, draws=None, n_per: int = 250, seed: int = 11):
    """Expected growth per draw and portfolio (J, P) and one year of joint shocks (J, n_per, P)."""
    if draws is None:
        mu, S = model.mu[None], model.Sigma[None]
        n_per = max(n_per, 20000)
    else:
        mu, S = draw_moments(model, draws)
    g = mu @ W.T - 0.5 * np.einsum("pi,jik,pk->jp", W, S, W)
    C = np.einsum("pi,jik,qk->jpq", W, S, W)
    L = np.linalg.cholesky(C + 1e-12 * np.eye(len(W)))
    z = np.random.default_rng(seed).standard_normal((len(g), n_per, len(W)))
    return g, np.einsum("jpq,jnq->jnp", L, z)


def monte_carlo_log_wealth(model: Model, portfolios: dict, years, draws=None, n_per: int = 250, seed: int = 11) -> dict:
    """Samples of log wealth for each portfolio at each horizon, drawn jointly so that relative wealth is right.

    The same normal draws are used at every horizon. Returns {name: array (len(years), samples)}.
    """
    names = list(portfolios)
    g, shocks = _mc_parts(model, np.array([portfolios[k] for k in names]), draws, n_per, seed)
    return {name: np.stack([(g[:, None, p] * T + shocks[:, :, p] * np.sqrt(T)).ravel() for T in years])
            for p, name in enumerate(names)}


def bootstrap_log_wealth(model: Model, factor_hist: pd.DataFrame, portfolios: dict, years: int = 30, n_paths: int = 10000,
                         mean_block: float = 24, draws=None, recentre: bool = True, seed: int = 1, chunk: int = 2000) -> dict:
    """Cumulative log wealth, paths x months, for each portfolio ({name: weights over the model's funds}).

    ``factor_hist`` holds monthly returns of the model's factors (columns in model order). With ``draws``
    every path keeps one parameter draw for its whole length. Paths are built in chunks to limit memory.
    """
    rng = np.random.default_rng(seed)
    F = factor_hist[model.factors].to_numpy()
    fbar = F.mean(0)
    names = list(portfolios)
    W = np.array([portfolios[k] for k in names])
    sel = np.flatnonzero(np.abs(W).sum(0) > 0)
    Wsel = W[:, sel]
    L = np.linalg.cholesky(model.D[np.ix_(sel, sel)] / 12 + 1e-14 * np.eye(len(sel)))
    T = 12 * int(years)
    out = {k: np.empty((n_paths, T)) for k in names}
    for start in range(0, n_paths, chunk):
        n = min(chunk, n_paths - start)
        f = F[stationary_bootstrap(len(F), n, T, mean_block, rng)]            # (n, T, k)
        if draws is None:
            lam = np.broadcast_to(model.lam, (n, len(model.factors)))
            B = np.broadcast_to(model.B[sel], (n, len(sel), len(model.factors)))
            a = np.broadcast_to(model.alpha[sel], (n, len(sel)))
        else:
            j = rng.integers(0, len(draws), n)
            lam, B, a = draws.lam[j], draws.B[j][:, sel], draws.alpha[j][:, sel]
        if recentre:
            f = f - fbar + lam[:, None, :] / 12
        r = np.einsum("ntk,nik->nti", f, B) + a[:, None, :] / 12 + rng.standard_normal((n, T, len(sel))) @ L.T
        for p, name in enumerate(names):
            out[name][start:start + n] = np.cumsum(np.log1p(r @ Wsel[p]), axis=1)
    return out


@dataclass
class Simulation:
    table: pd.DataFrame          # one row per method and horizon
    fans: dict                   # method -> DataFrame of yearly quantiles of relative wealth
    portfolio: str
    benchmark: str


def _row(method, T, lp, lb):
    q = lambda x: np.exp(np.quantile(x, [0.05, 0.5, 0.95]))
    rel = lp - lb
    return {"method": method, "years": T, **dict(zip(["wealth_p5", "wealth_p50", "wealth_p95"], q(lp))),
            **dict(zip(["bench_p5", "bench_p50", "bench_p95"], q(lb))),
            **dict(zip(["relative_p5", "relative_p50", "relative_p95"], q(rel))),
            "prob_ahead": float((rel > 0).mean()), "growth_realised_p50": float(np.median(lp) / T)}


def simulate(model: Model, data, w, benchmark: str | None = None, horizons=(10, 20, 30), method: str = "both",
             uncertainty: bool = True, n_draws: int = 2000, n_paths: int | None = None, mean_block: float | None = None,
             seed: int | None = None, name: str = "portfolio") -> Simulation:
    """Final wealth of ``w`` and of the benchmark under the Monte Carlo, the bootstrap, or both."""
    from .uncertainty import draw_parameters

    sim = model.config.get("simulation", {})
    n_paths = int(n_paths or sim.get("n_paths", 10000))
    mean_block = float(mean_block or sim.get("mean_block", 24))
    seed = int(sim.get("seed", 1) if seed is None else seed)
    bname = benchmark or model.config["spec"]["benchmark"]
    wb = model.weights({bname: 1.0})
    horizons = sorted(int(h) for h in horizons)
    years = np.arange(0, horizons[-1] + 1)
    draws = draw_parameters(model, n_draws=n_draws, seed=seed + 6) if uncertainty else None
    rows, fans = [], {}
    tag = " with input uncertainty" if uncertainty else ""
    if method in ("mc", "both"):
        g, sh = _mc_parts(model, np.array([np.asarray(w, float), wb]), draws, int(sim.get("normals_per_draw", 250)), seed + 10)
        logw = lambda T, p: (g[:, None, p] * T + sh[:, :, p] * np.sqrt(T)).ravel()
        for T in horizons:
            rows.append(_row("Monte Carlo" + tag, T, logw(T, 0), logw(T, 1)))
        fan = [np.exp(np.quantile(logw(T, 0) - logw(T, 1), QUANTILES)) for T in years]
        fans["Monte Carlo"] = pd.DataFrame(fan, index=years, columns=["p%d" % round(100 * q) for q in QUANTILES])
    if method in ("bootstrap", "both"):
        hist = factor_history(data, model.config)
        lw = bootstrap_log_wealth(model, hist, {"P": np.asarray(w, float), "B": wb}, years=horizons[-1], n_paths=n_paths,
                                  mean_block=mean_block, draws=draws, seed=seed)
        for T in horizons:
            rows.append(_row("Bootstrap, %d-month blocks%s" % (mean_block, tag), T, lw["P"][:, 12 * T - 1], lw["B"][:, 12 * T - 1]))
        rel = lw["P"][:, 11::12] - lw["B"][:, 11::12]
        q = np.vstack([np.ones(len(QUANTILES)), np.exp(np.quantile(rel, QUANTILES, axis=0)).T])
        fans["Bootstrap"] = pd.DataFrame(q, index=years, columns=["p%d" % round(100 * q) for q in QUANTILES])
    if not rows:
        raise ValueError("method must be mc, bootstrap or both")
    return Simulation(pd.DataFrame(rows), fans, name, bname)
