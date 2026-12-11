"""Command line:  python -m factorgrowth <command> [options]

funds      list the funds, their tickers and how much history each has
optimize   optimal weights for an objective: growth, sharpe, min-variance or factor-parity
evaluate   any mix of funds, e.g.  python -m factorgrowth evaluate AVWS=0.6 IWMO=0.4
simulate   final wealth against the benchmark: Monte Carlo, block bootstrap or both
loadings   factor regression of one fund (or all), optionally on a window of your choice
diagnose   tables on what the samples can and cannot identify
report     everything at once: tables, figures and a text summary
init       copy the default assumptions to a file you can edit
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_data
from .model import DEFAULT_CONFIG, build_model, load_config
from .optimize import OBJECTIVES, growth, solve

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


def _load(args):
    cfg = load_config(args.config)
    data = load_data(cfg.get("data", {}).get("dir") or None)
    return cfg, data, build_model(data, cfg)


def _universe(args):
    return args.funds if getattr(args, "funds", None) else getattr(args, "universe", None)


def _parse_weights(model, items):
    mapping = {}
    for item in items:
        if "=" not in item:
            raise ValueError("%r is not FUND=WEIGHT" % item)
        k, v = item.split("=", 1)
        v = v.strip().rstrip("%")
        mapping[k.strip().upper()] = float(v) / (100 if float(v) > 1 else 1)
    return model.weights(mapping)


def _show_solution(model, sol):
    w = sol.weights
    held = w[w > 0.0005].sort_values(ascending=False)
    print("Objective: %s" % sol.objective)
    for k, v in held.items():
        print("  %-6s %5.1f%%  %s" % (k, 100 * v, model.fits[k].label))
    s = sol.stats
    print("Expected return over cash %.2f%%, volatility %.1f%%, expected growth %.2f%%, Sharpe %.2f, beta %.2f, tracking error %.1f%%"
          % (100 * s["expected_excess_return"], 100 * s["volatility"], 100 * s["growth"], s["sharpe"], s["beta"], 100 * s["tracking_error"]))
    if s["cash"] > 0.0005:
        print("Cash: %.1f%%" % (100 * s["cash"]))
    if sol.objective == "factor-parity":
        print("Risk shares of %s: %s (target %s)%s" % (", ".join(sol.info["factors"]), np.round(sol.info["achieved"], 3),
                                                     np.round(sol.info["target"], 3), "" if sol.info["feasible"] else "  NOT REACHED"))
        print("Exposures: %s" % np.round(sol.info["exposures"], 2))
    if "entry_gaps" in sol.info:
        g = sol.info["entry_gaps"].dropna()
        g = g[g > 0].sort_values().head(8)
        if len(g):
            print("Extra expected return needed to enter (points a year): " + ", ".join("%s %.2f" % (k, 100 * v) for k, v in g.items()))


def cmd_funds(args) -> int:
    cfg, data, model = _load(args)
    inv = set(cfg.get("universe", {}).get("investable", []))
    rows = []
    for f in model.funds:
        spec = cfg["funds"][f]
        a, b = data.first_last(f)
        rows.append({"fund": f, "name": spec.get("label", f), "yahoo": spec.get("yahoo", ""), "block": spec["block"],
                     "series": spec["series"], "cost_%": 100 * spec["cost"], "from": a, "to": b, "investable": f in inv})
    print(pd.DataFrame(rows).set_index("fund").to_string())
    return 0


def cmd_optimize(args) -> int:
    cfg, data, model = _load(args)
    objectives = OBJECTIVES if args.objective == "all" else [args.objective]
    for obj in objectives:
        try:
            sol = solve(model, obj, _universe(args), max_weight=args.max_weight, cash=args.cash, vol_cap=args.vol_cap,
                        beta_cap=args.beta_cap, parity_factors=args.parity_factors, min_exposure=args.min_exposure)
        except (RuntimeError, ValueError, KeyError) as err:
            print("%s: %s" % (obj, err))
            if len(objectives) == 1:
                return 2
            continue
        _show_solution(model, sol)
        print()
    return 0


def cmd_evaluate(args) -> int:
    from .uncertainty import draw_parameters, horizon_outcomes

    cfg, data, model = _load(args)
    try:
        w = _parse_weights(model, args.weights)
    except (ValueError, KeyError) as err:
        print("could not read the weights (%s). Example: AVWS=0.6 IWMO=0.4" % err)
        return 2
    draws = draw_parameters(model)
    bname = args.benchmark or cfg["spec"]["benchmark"]
    bench = model.weights({bname: 1.0})
    w_opt = solve(model, "growth", _universe(args)).weights.to_numpy()
    g = growth(w, model.mu, model.Sigma)
    print("Expected return over cash %.2f%%, volatility %.2f%%, expected growth over cash %.2f%% a year" % (
        100 * w @ model.mu, 100 * np.sqrt(w @ model.Sigma @ w), 100 * g))
    print("Growth given up against the growth optimum: %.2f points a year" % (100 * (growth(w_opt, model.mu, model.Sigma) - g)))
    for years in args.years:
        h = horizon_outcomes(w, model, draws, years, benchmark=bench)
        line = "%2d years: realised growth, 10th to 90th percentile, %.1f%% to %.1f%% a year" % (years, 100 * h["p10"], 100 * h["p90"])
        if h["tracking_error"] > 0:
            line += "; probability of trailing %s %.0f%%" % (bname, 100 * h["prob_trail"])
        print(line)
    h = horizon_outcomes(w, model, draws, 10, benchmark=bench)
    if h["tracking_error"] > 0:
        print("Expected growth advantage over %s %.2f points (s.d. across parameter draws %.2f), tracking error %.1f%%" % (
            bname, 100 * h["edge_mean"], 100 * h["edge_sd"], 100 * h["tracking_error"]))
    return 0


def cmd_simulate(args) -> int:
    from .simulation import simulate

    cfg, data, model = _load(args)
    try:
        if args.weights:
            w, name = _parse_weights(model, args.weights), " ".join(args.weights)
        else:
            sol = solve(model, args.objective, _universe(args))
            w, name = sol.weights.to_numpy(), sol.describe()
    except (ValueError, KeyError, RuntimeError) as err:
        print(err)
        return 2
    sim = simulate(model, data, w, args.benchmark, args.years, args.method, not args.known_parameters,
                   n_paths=args.paths, mean_block=args.block, name=name)
    print("Portfolio: %s\nBenchmark: %s\nWealth is measured over cash (1 = what bills would have earned).\n" % (name, sim.benchmark))
    cols = ["method", "years", "wealth_p5", "wealth_p50", "wealth_p95", "relative_p5", "relative_p50", "relative_p95", "prob_ahead"]
    print(sim.table[cols].round(3).to_string(index=False))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        sim.table.to_csv(out / "wealth.csv", index=False, float_format="%.6g")
        for k, fan in sim.fans.items():
            fan.to_csv(out / ("relative_wealth_fan_%s.csv" % k.lower().replace(" ", "_")), float_format="%.6g")
        print("Tables written to %s" % out.resolve())
    return 0


def cmd_loadings(args) -> int:
    from .diagnostics import _xy
    from .regress import bootstrap_coefs, ols

    cfg, data, model = _load(args)
    for fund in ([args.fund.upper()] if args.fund else model.funds):
        if fund not in cfg["funds"]:
            print("unknown fund %s; choose from %s" % (fund, ", ".join(model.funds)))
            return 2
        y, X = _xy(data, cfg, fund, args.start, args.end)
        fit = ols(y, X)
        tab = fit.table()
        if args.bootstrap:
            boot = bootstrap_coefs(y, X, n_boot=args.bootstrap)
            tab["boot_lo95"], tab["boot_hi95"] = boot.quantile(0.025).to_numpy(), boot.quantile(0.975).to_numpy()
        print("\n%s  %s to %s  (%d months)  R2 %.2f%%  residual volatility %.2f%% a year" % (
            fund, fit.resid.index[0], fit.resid.index[-1], fit.nobs, 100 * fit.r2, 100 * fit.sigma * np.sqrt(12)))
        print("alpha %.2f%% a year (Newey-West s.e. %.2f)" % (100 * fit.alpha_annual, 100 * fit.alpha_se_annual()))
        print(tab.drop(index="alpha").round(3).to_string())
    return 0


def cmd_diagnose(args) -> int:
    from .report import run_diagnostics

    cfg, data, model = _load(args)
    T = run_diagnostics(data, cfg, model, Path(args.out))
    for name in ("loadings_se", "alpha_power", "backtest_vs_live", "factor_moments"):
        print("\n" + name)
        print(T[name].round(4).to_string())
    print("\nAll diagnostic tables written to %s" % Path(args.out).resolve())
    return 0


def cmd_report(args) -> int:
    from .report import run

    res = run(args.config, args.out, args.universe, fast=args.fast, figures=not args.no_figures)
    print()
    print(res["summary"])
    return 0


def cmd_init(args) -> int:
    target = Path(args.path)
    if target.exists():
        print("%s already exists; nothing written" % target)
        return 1
    shutil.copyfile(DEFAULT_CONFIG, target)
    print("Default assumptions copied to %s. Edit it and pass it with --config." % target)
    return 0


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="factorgrowth", description="Factor loadings, expected returns and optimal mixes of UCITS factor ETFs.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, fn, help_text, universe=False):
        sp = sub.add_parser(name, help=help_text)
        sp.add_argument("--config", default=None, help="assumptions file (TOML); default: the packaged base case")
        if universe:
            sp.add_argument("--universe", default=None, help="base, investable or all (default: [universe].default)")
            sp.add_argument("--funds", nargs="+", default=None, metavar="FUND", help="explicit list of funds instead of a universe")
        sp.set_defaults(fn=fn)
        return sp

    add("funds", cmd_funds, "list the funds")
    sp = add("optimize", cmd_optimize, "optimal weights", universe=True)
    sp.add_argument("--objective", default="growth", choices=list(OBJECTIVES) + ["all"])
    sp.add_argument("--max-weight", type=float, default=None, help="cap per fund, e.g. 0.4")
    sp.add_argument("--cash", action="store_true", help="growth only: allow part of the money in cash")
    sp.add_argument("--vol-cap", type=float, default=None, help="growth only: volatility ceiling, e.g. 0.14")
    sp.add_argument("--beta-cap", type=float, default=None, help="growth only: beta ceiling against the benchmark")
    sp.add_argument("--parity-factors", nargs="+", default=None, help="factor-parity only: factors to balance (default HMLD RMW WML)")
    sp.add_argument("--min-exposure", type=float, default=None, help="factor-parity only: smallest loading on each parity factor")
    sp = add("evaluate", cmd_evaluate, "evaluate a mix, e.g. AVWS=0.6 IWMO=0.4", universe=True)
    sp.add_argument("weights", nargs="+", metavar="FUND=WEIGHT")
    sp.add_argument("--years", type=int, nargs="+", default=[5, 10, 30], help="horizons in years")
    sp.add_argument("--benchmark", default=None)
    sp = add("simulate", cmd_simulate, "final wealth: Monte Carlo and block bootstrap", universe=True)
    sp.add_argument("weights", nargs="*", metavar="FUND=WEIGHT", help="the mix to simulate (default: the optimum of --objective)")
    sp.add_argument("--objective", default="growth", choices=OBJECTIVES)
    sp.add_argument("--method", default="both", choices=["mc", "bootstrap", "both"])
    sp.add_argument("--years", type=int, nargs="+", default=[10, 20, 30], help="horizons in years")
    sp.add_argument("--benchmark", default=None, help="fund to compare with (default: [spec].benchmark)")
    sp.add_argument("--known-parameters", action="store_true", help="treat premia, loadings and alphas as known")
    sp.add_argument("--paths", type=int, default=None, help="bootstrap paths (default 10000)")
    sp.add_argument("--block", type=float, default=None, help="mean block length in months (default 24)")
    sp.add_argument("--out", default=None, help="folder for CSV output")
    sp = add("loadings", cmd_loadings, "factor regression of a fund")
    sp.add_argument("--fund", default=None, help="fund code (default: all funds)")
    sp.add_argument("--start", default=None, help="first month, YYYY-MM")
    sp.add_argument("--end", default=None, help="last month, YYYY-MM")
    sp.add_argument("--bootstrap", type=int, default=0, metavar="N", help="add 95%% intervals from N stationary-bootstrap draws")
    sp = add("diagnose", cmd_diagnose, "what the samples can and cannot identify")
    sp.add_argument("--out", default="outputs/diagnostics")
    sp = add("report", cmd_report, "full analysis with tables, figures and a summary")
    sp.add_argument("--out", default="outputs")
    sp.add_argument("--universe", default=None)
    sp.add_argument("--fast", action="store_true", help="fewer simulation draws: quicker, noisier")
    sp.add_argument("--no-figures", action="store_true")
    sp = sub.add_parser("init", help="copy the default assumptions to a file you can edit")
    sp.add_argument("path", nargs="?", default="my_assumptions.toml")
    sp.set_defaults(fn=cmd_init)
    args = parser.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:          # output piped into a command that stopped reading, e.g. "| head"
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
