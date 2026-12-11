"""Tables that answer the practical questions: which mix, how sure, and how sensitive to the assumptions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Dataset
from .model import Model, _window, base_config, build_model, scenario_config
from .optimize import OBJECTIVES, entry_gaps, growth, max_growth, solve
from .regress import ols
from .uncertainty import Draws, growth_matrix, horizon_outcomes, resampled_weights, robust_optimum


def fund_table(model: Model, w_opt: np.ndarray, allowed=None) -> pd.DataFrame:
    """Expected-return building blocks, risk, stand-alone growth and the gap to the growth optimum, per fund."""
    out = model.summary()
    out["alpha"] = model.alpha
    out["entry_gap"] = entry_gaps(model.mu, model.Sigma, w_opt, allowed)
    out["months"] = [model.fits[f].fit.nobs for f in model.funds]
    out["r2"] = [model.fits[f].fit.r2 for f in model.funds]
    return out


def loadings_table(model: Model) -> pd.DataFrame:
    return pd.DataFrame(model.B, index=model.funds, columns=model.factors)


def alpha_table(model: Model) -> pd.DataFrame:
    """Evidence on structural alpha, its posterior after shrinkage, and the alpha used in the model."""
    rows = {}
    for n in model.funds:
        f = model.fits[n]
        rows[n] = {"series": f.series, "live_start": str(f.live_fit.resid.index[0]), "live_months": f.live_fit.nobs, "cost": f.cost,
                   "evidence": f.alpha_evidence, "evidence_se": f.alpha_evidence_se, "posterior_mean": f.alpha_post_mean,
                   "posterior_sd": f.alpha_post_sd, "alpha_used": f.alpha_post_mean - f.cost}
    return pd.DataFrame(rows).T


def objectives_table(model: Model, universe=None, **kw) -> tuple:
    """The optimum of every objective on one universe: weights (rows: objectives) and portfolio statistics."""
    W, S, notes = {}, {}, {}
    for obj in OBJECTIVES:
        try:
            sol = solve(model, obj, universe, **kw)
        except (RuntimeError, ValueError) as err:
            notes[obj] = str(err)
            continue
        W[obj], S[obj] = sol.weights, sol.stats
        if obj == "factor-parity" and not sol.info.get("feasible", True):
            notes[obj] = "target risk shares not reached in this universe; closest portfolio shown"
    weights = pd.DataFrame(W).T
    weights = weights.loc[:, (weights > 0.001).any()]
    return weights, pd.DataFrame(S).T, notes


def portfolio_table(model: Model, draws: Draws, portfolios: dict, benchmark: np.ndarray, years: list) -> pd.DataFrame:
    """Expected return, volatility, growth, parameter-uncertainty band and the comparison with the benchmark."""
    rows = {}
    for name, w in portfolios.items():
        g = growth_matrix(w, model, draws)[:, 0].astype(float)
        r = {"expected_excess_return": float(w @ model.mu), "volatility": float(np.sqrt(w @ model.Sigma @ w)),
             "growth": growth(w, model.mu, model.Sigma), "growth_q10": float(np.quantile(g, 0.10)),
             "growth_q90": float(np.quantile(g, 0.90)), "growth_param_sd": float(g.std())}
        for y in years:
            h = horizon_outcomes(w, model, draws, y, benchmark=benchmark)
            r.update({"edge": h["edge_mean"], "edge_sd": h["edge_sd"], "tracking_error": h["tracking_error"],
                      "prob_edge_negative": h["prob_edge_negative"], "prob_trail_%dy" % y: h["prob_trail"]})
        rows[name] = r
    return pd.DataFrame(rows).T


def trail_curve(model: Model, draws: Draws, w: np.ndarray, benchmark: np.ndarray, years) -> pd.DataFrame:
    """Probability of trailing the benchmark as a function of the horizon."""
    rows = []
    for y in years:
        h = horizon_outcomes(w, model, draws, float(y), benchmark=benchmark)
        rows.append({"years": float(y), "prob_trail": h["prob_trail"], "prob_trail_known": h["prob_trail_known_parameters"]})
    return pd.DataFrame(rows).set_index("years")


def ridge(model: Model, draws: Draws, fund_a: str, fund_b: str, benchmark: np.ndarray, steps: int = 41) -> pd.DataFrame:
    """Growth of every mix of two funds: plug-in value, parameter-uncertainty band and advantage over the benchmark."""
    ia, ib = model.funds.index(fund_a), model.funds.index(fund_b)
    share = np.linspace(0.0, 1.0, steps)
    W = np.zeros((steps, len(model.funds)))
    W[:, ia], W[:, ib] = share, 1.0 - share
    G = growth_matrix(W, model, draws).astype(float)
    E = G - growth_matrix(benchmark, model, draws).astype(float)
    return pd.DataFrame({"share_" + fund_a: share, "growth": [growth(w, model.mu, model.Sigma) for w in W],
                         "growth_q10": np.quantile(G, 0.10, axis=0), "growth_q90": np.quantile(G, 0.90, axis=0),
                         "edge": E.mean(0), "edge_q10": np.quantile(E, 0.10, axis=0), "edge_q90": np.quantile(E, 0.90, axis=0),
                         "prob_edge_negative": (E < 0).mean(0)})


def flat_range(ridge_table: pd.DataFrame, tolerance: float) -> tuple:
    """Range of the first fund's share whose growth is within ``tolerance`` of the best mix on the ridge."""
    ok = ridge_table[ridge_table["growth"] >= ridge_table["growth"].max() - tolerance].iloc[:, 0]
    return float(ok.min()), float(ok.max())


def criteria_table(model: Model, draws: Draws, benchmark: np.ndarray, allowed, max_resample: int = 1000, q: float = 0.10) -> pd.DataFrame:
    """Optimal weights under different ways of handling parameter uncertainty.

    The quantile criteria use a grid, so they search over a core of at most six funds: those held in the
    plug-in optimum or in at least 10% of the resampled optima, plus the benchmark.
    """
    w0 = max_growth(model.mu, model.Sigma, allowed)
    rs = resampled_weights(model, draws, allowed, max_draws=max_resample, x0=w0)
    freq = (rs > 0.01).mean()
    core = set(np.array(model.funds)[w0 > 0.001]) | set(freq[freq >= 0.10].index) | {model.config["spec"]["benchmark"]}
    core = sorted(core, key=lambda f: -freq[f])[:6]
    cm = np.array([f in core for f in model.funds])
    rows = {"Expected growth (plug-in)": w0,
            "%dth percentile of growth" % round(100 * q): robust_optimum(model, draws, cm, q),
            "%dth percentile of advantage over benchmark" % round(100 * q): robust_optimum(model, draws, cm, q, relative_to=benchmark),
            "Average of optima across draws": rs.mean().to_numpy(),
            "Share of draws in which the fund is held": freq.to_numpy()}
    out = pd.DataFrame(rows, index=model.funds).T
    return out.loc[:, (out > 0.001).any()]


def scenario_table(data: Dataset, cfg: dict, universe=None, reference: dict | None = None) -> pd.DataFrame:
    """Growth-optimal weights and growth under each scenario of the configuration (base case first).

    ``reference`` is a weight mapping whose growth is reported under every scenario next to the optimum,
    which shows what holding a fixed mix costs when the assumptions change.
    """
    rows = {}
    for name in ["Base case"] + list(cfg.get("scenarios", {})):
        m = build_model(data, base_config(cfg) if name == "Base case" else scenario_config(cfg, name))
        w = max_growth(m.mu, m.Sigma, m.universe(universe))
        r = dict(zip(m.funds, w))
        r["growth_optimum"] = growth(w, m.mu, m.Sigma)
        if reference:
            r["growth_reference"] = growth(m.weights(reference), m.mu, m.Sigma)
            r["reference_loss"] = r["growth_optimum"] - r["growth_reference"]
        r["growth_benchmark"] = growth(m.weights({m.config["spec"]["benchmark"]: 1.0}), m.mu, m.Sigma)
        rows[name] = r
    out = pd.DataFrame(rows).T
    funds = [c for c in out.columns if c in cfg["funds"]]
    keep = [c for c in funds if (out[c] > 0.001).any()]
    return out[keep + [c for c in out.columns if c not in funds]]


def spanning(data: Dataset, target: str, basis: list, start: str | None = None) -> dict:
    """Regress one fund's excess return on other funds' excess returns (how far it is a mix of them)."""
    y = _window(data.excess(target), start)
    X = pd.concat([_window(data.excess(b), start) for b in basis], axis=1)
    fit = ols(y, X)
    return {"weights": fit.loadings, "se": pd.Series(fit.se("hac")[1:], index=basis), "alpha": fit.alpha_annual,
            "alpha_se": fit.alpha_se_annual(), "r2": fit.r2, "tracking_error": float(fit.sigma * np.sqrt(12)), "nobs": fit.nobs,
            "start": str(fit.resid.index[0]), "end": str(fit.resid.index[-1])}


def breakeven_premium(data: Dataset, cfg: dict, factor: str, fund: str, universe=None, lo: float = 0.0, hi: float = 0.20,
                      tol: float = 1e-4) -> float:
    """Smallest premium of ``factor`` (after haircut) at which ``fund`` enters the growth-optimal portfolio."""
    base = base_config(cfg)

    def held(p: float) -> bool:
        m = build_model(data, {**base, "premia": {**base["premia"], factor: p}, "haircut": {**base["haircut"], factor: 1.0}})
        return max_growth(m.mu, m.Sigma, m.universe(universe))[m.funds.index(fund)] > 1e-4

    if held(lo):
        return lo
    if not held(hi):
        return float("nan")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if held(mid) else (mid, hi)
    return hi


def loss_table(model: Model, draws: Draws, portfolios: dict, w_opt: np.ndarray) -> pd.DataFrame:
    """Growth each portfolio gives up against the plug-in optimum: point value, spread across parameter draws,
    and the share of draws in which the portfolio is in fact ahead of the optimum."""
    g_opt = growth_matrix(w_opt, model, draws)[:, 0].astype(float)
    rows = {}
    for name, w in portfolios.items():
        if np.allclose(w, w_opt):
            continue
        d = g_opt - growth_matrix(w, model, draws)[:, 0].astype(float)
        rows[name] = {"loss": growth(w_opt, model.mu, model.Sigma) - growth(w, model.mu, model.Sigma), "loss_sd": float(d.std()),
                      "prob_ahead_of_optimum": float((d < 0).mean()),
                      "tracking_error_to_optimum": float(np.sqrt((w - w_opt) @ model.Sigma @ (w - w_opt)))}
    return pd.DataFrame(rows).T
