"""The full run: every table as CSV, four figures and a plain-text summary."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, diagnostics
from .data import load_data
from .model import build_model, load_config, residual_correlation
from .optimize import OBJECTIVES, solve
from .simulation import simulate
from .uncertainty import draw_parameters

BLUE, ORANGE, GREY = "#1f4e9c", "#d9822b", "#8c8c8c"


def mix(weights: pd.Series, digits: int = 0) -> str:
    w = weights[weights > 0.001].sort_values(ascending=False)
    return ", ".join("%s %.*f%%" % (k, digits, 100 * v) for k, v in w.items())


def run_diagnostics(data, cfg, model, out: Path | None = None) -> dict:
    """Tables on what the samples identify. Written to ``out`` as CSV when given."""
    rep = cfg.get("report", {})
    T = {"loadings_se": diagnostics.loading_table(model), "factor_moments": diagnostics.factor_moments(data, cfg),
         "correlation_stability": diagnostics.correlation_stability(data, cfg), "backtest_vs_live": diagnostics.backtest_vs_live(data, cfg),
         "alpha_power": diagnostics.alpha_power(model), "growth_formula_check": diagnostics.growth_approximation(data, model.funds),
         "residual_correlation": residual_correlation(model.fits, cfg), "vif": diagnostics.collinearity(data, cfg).to_frame("vif")}
    if any(f in cfg["spec"]["factors"] for f in ("HML", "HMLD")):
        T["value_factor"] = diagnostics.value_factor_comparison(data, cfg)
    seed = int(cfg.get("uncertainty", {}).get("seed", 0))
    for f in rep.get("bootstrap_funds", []):
        T["se_" + f] = diagnostics.se_comparison(data, cfg, f, n_boot=int(rep.get("n_boot", 2000)), seed=seed)
    if rep.get("bootstrap_funds"):
        T["split_sample"] = diagnostics.split_stability(data, cfg, list(rep["bootstrap_funds"]))
        if rep.get("leave_out"):
            T["leave_out"] = pd.DataFrame({f: diagnostics.leave_out_loadings(data, cfg, f, list(rep["leave_out"]))
                                           for f in rep["bootstrap_funds"]}).T
    for f in rep.get("rolling_funds", []):
        T["rolling_" + f] = diagnostics.rolling_stability(data, cfg, f, window=int(rep.get("rolling_window", 84)))
    for target, basis in rep.get("spanning", {}).items():
        s = analysis.spanning(data, target, list(basis), rep.get("short_window_start"))
        T["spanning_" + target] = pd.DataFrame({"weight": s["weights"], "se": s["se"]}).assign(
            r2=s["r2"], tracking_error=s["tracking_error"], alpha=s["alpha"], months=s["nobs"])
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, tab in T.items():
            tab.to_csv(out / ("%s.csv" % name), float_format="%.6g")
    return T


def run(config=None, out="outputs", universe=None, fast: bool = False, figures: bool = True, verbose: bool = True) -> dict:
    t0 = time.time()
    say = (lambda msg: print("[%5.1fs] %s" % (time.time() - t0, msg), flush=True)) if verbose else (lambda msg: None)
    cfg = config if isinstance(config, dict) else load_config(config)
    out = Path(out)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    data = load_data(cfg.get("data", {}).get("dir") or None)
    model = build_model(data, cfg)
    universe = universe or cfg.get("universe", {}).get("default", "all")
    allowed = model.universe(universe)
    n_draws = 400 if fast else int(cfg.get("uncertainty", {}).get("n_draws", 2000))
    draws = draw_parameters(model, n_draws=n_draws)
    bname = cfg["spec"]["benchmark"]
    bench = model.weights({bname: 1.0})
    sim_cfg = cfg.get("simulation", {})
    horizons = list(sim_cfg.get("horizons", [5, 10, 20, 30]))
    say("model estimated: %d funds, factor covariance %s to %s" % (len(model.funds), *model.factor_window))
    R, X = {}, {}

    # optima under every objective
    weights, stats, notes = analysis.objectives_table(model, universe)
    R["objectives_weights"], R["objectives_stats"] = weights, stats
    X["objective_notes"] = notes
    growth_sol = solve(model, "growth", universe)
    w_opt = growth_sol.weights.to_numpy()
    R["funds"] = analysis.fund_table(model, w_opt, allowed)
    R["loadings"] = analysis.loadings_table(model)
    R["alpha"] = analysis.alpha_table(model)
    say("optima: " + "; ".join("%s %s" % (o, mix(weights.loc[o])) for o in weights.index))

    # portfolios and parameter uncertainty
    ports = {"Optimum (%s)" % o: weights.loc[o].reindex(model.funds).fillna(0).to_numpy() for o in weights.index}
    ports.update({k: model.weights(v, normalise=True) for k, v in cfg.get("portfolios", {}).items()})
    R["portfolios"] = analysis.portfolio_table(model, draws, ports, bench, horizons)
    R["loss_vs_growth_optimum"] = analysis.loss_table(model, draws, ports, w_opt)
    R["criteria"] = analysis.criteria_table(model, draws, bench, allowed, max_resample=100 if fast else 1000)
    R["trailing_by_horizon"] = analysis.trail_curve(model, draws, w_opt, bench, np.arange(1, 41))
    rep = cfg.get("report", {})
    if rep.get("ridge") and all(allowed[model.funds.index(f)] for f in rep["ridge"]):
        R["ridge"] = analysis.ridge(model, draws, *rep["ridge"], bench)
        X["flat_005"], X["flat_010"] = analysis.flat_range(R["ridge"], 0.0005), analysis.flat_range(R["ridge"], 0.0010)
    say("parameter uncertainty done (%d draws)" % len(draws))

    # scenarios and break-even premia
    reference = cfg.get("portfolios", {}).get(rep.get("reference", ""))
    R["scenarios"] = analysis.scenario_table(data, cfg, universe, reference)
    R["breakeven_premia"] = pd.DataFrame([{"factor": f, "fund": fund, "assumed": cfg["premia"][f] * cfg["haircut"][f],
                                           "breakeven": analysis.breakeven_premium(data, cfg, f, fund, universe)}
                                          for f, fund in rep.get("breakevens", []) if f in model.factors])
    say("scenarios done")

    # final wealth
    sim = simulate(model, data, w_opt, bname, horizons, "both", True, n_draws=n_draws,
                   n_paths=2000 if fast else None, name="growth optimum")
    R["wealth"] = sim.table
    for k, fan in sim.fans.items():
        R["relative_wealth_fan_" + k.lower().replace(" ", "_")] = fan
    say("Monte Carlo and bootstrap done")

    for name, tab in R.items():
        tab.to_csv(out / "tables" / ("%s.csv" % name), float_format="%.6g", index=not isinstance(tab.index, pd.RangeIndex))
    run_diagnostics(data, cfg, model, out / "diagnostics")
    say("diagnostics done")
    if figures:
        _figures(model, R, X, growth_sol, out / "figures", bname)
    text = summary_text(model, R, X, growth_sol, universe, bname)
    (out / "summary.txt").write_text(text)
    say("written to %s" % out.resolve())
    return {"model": model, "tables": R, "extras": X, "summary": text, "seconds": time.time() - t0}


def summary_text(model, R, X, growth_sol, universe, bname) -> str:
    st = R["objectives_stats"]
    lines = ["Universe: %s (%d funds). Factor covariance %s to %s." % (universe, int(model.universe(universe).sum()), *model.factor_window), "",
             "Optimal weights by objective"]
    for o in R["objectives_weights"].index:
        s = st.loc[o]
        lines.append("  %-14s %s  (expected growth over cash %.2f%%, volatility %.1f%%, Sharpe %.2f)" % (
            o, mix(R["objectives_weights"].loc[o]), 100 * s["growth"], 100 * s["volatility"], s["sharpe"]))
    for o, note in X.get("objective_notes", {}).items():
        lines.append("  note on %s: %s" % (o, note))
    gaps = growth_sol.info["entry_gaps"].dropna()
    gaps = gaps[gaps > 0].sort_values().head(6)
    lines += ["", "Extra expected return a fund needs to enter the growth optimum (points a year):",
              "  " + ", ".join("%s %.2f" % (k, 100 * v) for k, v in gaps.items())]
    if "flat_005" in X:
        a = model.config["report"]["ridge"][0]
        lines.append("Mixes of %s and %s within 0.05 points of the best mix: %.0f%% to %.0f%% %s." % (
            *model.config["report"]["ridge"], 100 * X["flat_005"][0], 100 * X["flat_005"][1], a))
    p = R["portfolios"].loc["Optimum (growth)"]
    yrs = [c for c in p.index if c.startswith("prob_trail_")]
    lines += ["", "Growth optimum against %s: advantage %.2f points a year (s.d. across parameter draws %.2f), tracking error %.1f%%" % (
        bname, 100 * p["edge"], 100 * p["edge_sd"], 100 * p["tracking_error"]),
        "Probability of trailing %s: %s" % (bname, ", ".join("%.0f%% over %s years" % (100 * p[c], c.split("_")[-1][:-1]) for c in yrs)), "",
        "Final wealth relative to %s (5th, 50th, 95th percentile; probability of being ahead)" % bname]
    for _, r in R["wealth"].iterrows():
        lines.append("  %-50s %2d years: %.2f, %.2f, %.2f; %.0f%%" % (r["method"], r["years"], r["relative_p5"], r["relative_p50"],
                                                                      r["relative_p95"], 100 * r["prob_ahead"]))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------------

def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlelocation": "left", "legend.frameon": False})
    return plt


def _figures(model, R, X, growth_sol, out: Path, bname: str) -> None:
    plt = _plt()
    out.mkdir(parents=True, exist_ok=True)

    # 1. entry gaps
    g = growth_sol.info["entry_gaps"].dropna().sort_values()
    fig, ax = plt.subplots(figsize=(7.2, 0.28 * len(g) + 1.2))
    y = np.arange(len(g))[::-1]
    em = {f for f in model.funds if model.fits[f].block == "em"}
    ax.barh(y, 100 * g.values, color=[ORANGE if v < 1e-6 else BLUE for v in g.values], height=0.7)
    for yi, (name, v) in zip(y, g.items()):
        if v < 1e-6:
            ax.text(0.03, yi, "held, %.0f%%" % (100 * growth_sol.weights[name]), va="center", fontsize=8.5)
    ax.set_yticks(y)
    ax.set_yticklabels([n + " (EM)" if n in em else n for n in g.index])
    ax.set_xlabel("Extra expected return needed to enter the growth-optimal mix (points a year)")
    ax.set_title("Growth optimum: " + mix(growth_sol.weights))
    fig.savefig(out / "entry_gaps.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. flat optimum
    if "ridge" in R:
        r = R["ridge"]
        a, b = model.config["report"]["ridge"]
        s = 100 * r.iloc[:, 0]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        axes[0].plot(s, 100 * r["growth"], color=BLUE, lw=2)
        lo, hi = X["flat_005"]
        axes[0].axvspan(100 * lo, 100 * hi, color=BLUE, alpha=0.12, lw=0, label="within 0.05 points of the best")
        axes[0].set_xlabel("Share of %s (rest %s), %%" % (a, b))
        axes[0].set_ylabel("Expected growth over cash, % a year")
        axes[0].set_title("Expected growth of %s/%s mixes" % (a, b))
        axes[0].legend(loc="lower center")
        axes[1].fill_between(s, 100 * r["edge_q10"], 100 * r["edge_q90"], color=BLUE, alpha=0.15, lw=0, label="10th to 90th percentile")
        axes[1].plot(s, 100 * r["edge"], color=BLUE, lw=2, label="mean")
        axes[1].axhline(0, color="black", lw=0.8)
        axes[1].set_xlabel("Share of %s (rest %s), %%" % (a, b))
        axes[1].set_ylabel("Points a year")
        axes[1].set_title("Growth advantage over %s across parameter draws" % bname)
        axes[1].legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(out / "flat_optimum.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # 3. relative wealth: Monte Carlo against bootstrap
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for key, col in (("monte_carlo", BLUE), ("bootstrap", ORANGE)):
        fan = R.get("relative_wealth_fan_" + key)
        if fan is None:
            continue
        label = "Monte Carlo (lognormal)" if key == "monte_carlo" else "Block bootstrap of factor history"
        if key == "bootstrap":
            ax.fill_between(fan.index, fan["p5"], fan["p95"], color=col, alpha=0.10, lw=0)
        ax.plot(fan.index, fan["p50"], color=col, lw=2, label=label + ", median")
        ax.plot(fan.index, fan["p5"], color=col, lw=1, ls="--")
        ax.plot(fan.index, fan["p95"], color=col, lw=1, ls="--")
    ax.axhline(1, color="black", lw=0.8)
    ax.set_yscale("log")
    ticks = [0.6, 0.8, 1, 1.5, 2, 3, 4, 6]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Years")
    ax.set_ylabel("Wealth relative to %s" % bname)
    ax.set_title("Growth optimum (%s) against %s, 5th to 95th percentile" % (mix(growth_sol.weights), bname))
    ax.legend(loc="upper left")
    fig.savefig(out / "relative_wealth.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. probability of trailing
    t = R["trailing_by_horizon"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(t.index, 100 * t["prob_trail"], color=BLUE, lw=2, label="with parameter uncertainty")
    ax.plot(t.index, 100 * t["prob_trail_known"], color=GREY, lw=1.5, ls="--", label="parameters known")
    ax.set_xlabel("Horizon, years")
    ax.set_ylabel("Probability, %")
    ax.set_ylim(0, None)
    ax.set_title("Probability that the growth optimum trails %s" % bname)
    ax.legend()
    fig.savefig(out / "trailing_probability.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


__all__ = ["run", "run_diagnostics", "summary_text", "mix", "OBJECTIVES"]
