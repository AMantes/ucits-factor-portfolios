"""A short tour of the Python interface. Run from the repository root:  python examples/quickstart.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the example run without installing the package

import factorgrowth as fg  # noqa: E402
from factorgrowth.model import deep_merge  # noqa: E402
from factorgrowth.regress import bootstrap_coefs, ols  # noqa: E402

data = fg.load_data()
cfg = fg.load_config()

# 1. A regression on a window of your choice, with Newey-West standard errors and a bootstrap interval.
window = slice("2019-10", "2026-10")
y = data.excess("AVWS").loc[window]
X = data.factors[["MKT", "SMB", "HMLD", "RMW", "WML"]].loc[window]
fit = ols(y, X)
print(fit.table().round(3))
boot = bootstrap_coefs(y, X, n_boot=1000)
print("95% interval for the value loading:", boot["HMLD"].quantile([0.025, 0.975]).round(2).tolist())

# 2. The model, and the optimum of each objective on the investable universe.
model = fg.build_model(data, cfg)
for objective in fg.OBJECTIVES:
    print(fg.solve(model, objective, "investable").describe())

# 3. Your own shortlist, a 50% cap per fund, and a different assumption.
print(fg.solve(model, "growth", ["AVWS", "IWMO", "JPGL", "WORLD"], max_weight=0.5).describe())
alt = fg.build_model(data, deep_merge(cfg, {"premia": {"SMB": 0.0, "EM_SMB": 0.0}}))
print("Without a size premium:", fg.solve(alt, "growth", "investable").describe())

# 4. How sure? Redraw the parameters and look at a 50/50 mix over ten years.
draws = fg.draw_parameters(model, n_draws=2000, seed=1)
mine = model.weights({"AVWS": 0.5, "IWMO": 0.5})
world = model.weights({"WORLD": 1.0})
h = fg.horizon_outcomes(mine, model, draws, years=10, benchmark=world)
print("50/50 over ten years: realised growth between %.1f%% and %.1f%% a year in four cases out of five;"
      " probability of trailing MSCI World %.0f%%" % (100 * h["p10"], 100 * h["p90"], 100 * h["prob_trail"]))

# 5. Final wealth against MSCI World, Monte Carlo and block bootstrap.
sim = fg.simulate(model, data, mine, horizons=(10, 30), n_paths=4000)
print(sim.table[["method", "years", "relative_p5", "relative_p50", "relative_p95", "prob_ahead"]].round(2).to_string(index=False))
