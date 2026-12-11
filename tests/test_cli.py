"""Command line and the full report, on the shipped data."""
from factorgrowth.__main__ import main as cli


def test_cli_commands(tmp_path, capsys):
    assert cli(["funds"]) == 0
    assert "IWDA.L" in capsys.readouterr().out
    assert cli(["optimize"]) == 0
    assert "AVWS" in capsys.readouterr().out
    assert cli(["optimize", "--objective", "all", "--universe", "base"]) == 0
    assert cli(["optimize", "--funds", "AVWS", "IWMO", "--max-weight", "0.4"]) == 2
    assert cli(["evaluate", "AVWS=0.6", "IWMO=0.4", "--years", "10"]) == 0
    assert cli(["evaluate", "AVWS=60", "IWMO=40", "--years", "10"]) == 0
    assert cli(["evaluate", "AVWS=0.6"]) == 2
    assert cli(["simulate", "AVWS=0.6", "IWMO=0.4", "--years", "10", "--paths", "500", "--out", str(tmp_path / "sim")]) == 0
    assert (tmp_path / "sim" / "wealth.csv").exists()
    assert cli(["loadings", "--fund", "AVWC", "--bootstrap", "50"]) == 0
    target = tmp_path / "mine.toml"
    assert cli(["init", str(target)]) == 0 and target.exists()
    assert cli(["init", str(target)]) == 1
    assert cli(["optimize", "--config", str(target), "--objective", "sharpe"]) == 0


def test_report_fast(tmp_path):
    from factorgrowth.report import run

    res = run(out=tmp_path, fast=True, verbose=False)
    for name in ("summary.txt", "tables/objectives_weights.csv", "tables/scenarios.csv", "tables/wealth.csv",
                 "diagnostics/backtest_vs_live.csv", "figures/relative_wealth.png", "figures/flat_optimum.png"):
        assert (tmp_path / name).stat().st_size > 0
    T = res["tables"]
    assert T["objectives_weights"].loc["growth", "AVWS"] > 0.5
    sc = T["scenarios"]
    assert (sc["growth_optimum"] >= sc["growth_reference"] - 1e-9).all()


def test_findings_hold(data, cfg, model):
    """The main empirical points the README makes."""
    from factorgrowth.report import run_diagnostics

    T = run_diagnostics(data, cfg, model)
    assert T["alpha_power"].loc["AVWS", "years_to_detect_1pct"] > 50
    bt = T["backtest_vs_live"]
    assert bt.loc[("JPGL", "backtest"), "alpha"] > 0 > bt.loc[("JPGL", "live"), "alpha"]
    assert bt.loc[("IWMO", "backtest"), "alpha"] < bt.loc[("IWMO", "live"), "alpha"]
    assert T["residual_correlation"].loc["AVWS", "AVWC"] > 0.7
    assert T["correlation_stability"].loc["HMLD-WML", ["full", "first_half", "second_half"]].max() < -0.6
    assert T["growth_formula_check"]["error"].abs().max() < 0.003
    span = T["spanning_AVWC"]
    assert span["r2"].iloc[0] > 0.99 and 0.6 < span.loc["WORLD", "weight"] < 0.8
