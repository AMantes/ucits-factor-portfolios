"""Parsers and merge rules of the data update scripts, on small inline samples (no network)."""
import numpy as np
import pandas as pd

from factorgrowth.updates import append_returns, merge_new, monthly_usd_returns, overlap_check, parse_aqr_devil, parse_french_csv, record_source

FRENCH = """This file was created using the 202610 Bloomberg database.

Missing data are indicated by -99.99.



,Mkt-RF,SMB,HML,RMW,CMA,RF
202608    ,1.00    ,0.50   ,-0.25    ,-99.99    ,0.10    ,0.30
202609    ,-2.00   ,0.20   ,0.40    ,0.10    ,0.00    ,0.31

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
2025   ,17.85    ,2.41   ,14.91   ,-7.69   ,-3.04    ,4.25
"""


def test_parse_french_monthly_section_only():
    df = parse_french_csv(FRENCH)
    assert list(df.index.astype(str)) == ["2026-08", "2026-09"]
    assert df.loc["2026-08", "Mkt-RF"] == 0.01 and np.isnan(df.loc["2026-08", "RMW"])
    assert df.loc["2026-09", "RF"] == 0.0031


def test_parse_aqr_devil():
    rows = [["AQR title", None, None], [None, None, None], ["DATE", "USA", "Global"],
            ["08/31/2026", 0.01, -0.02], ["09/30/2026", 0.02, 0.03], ["note", None, None]]
    s = parse_aqr_devil(pd.DataFrame(rows))
    assert list(s.index.astype(str)) == ["2026-08", "2026-09"] and s.iloc[0] == -0.02 and s.name == "HMLD"


def test_merge_new_appends_per_column_and_reports_revisions():
    idx = pd.period_range("2026-07", periods=3, freq="M")
    old = pd.DataFrame({"A": [0.01, 0.02, 0.03], "B": [0.01, 0.02, np.nan]}, index=idx)
    new = pd.DataFrame({"A": [0.025, 0.03, 0.04], "B": [0.02, 0.05, 0.06]}, index=pd.period_range("2026-08", periods=3, freq="M"))
    out, rep = merge_new(old, new)
    assert out.loc["2026-08", "A"] == 0.02                       # history is kept
    assert out.loc["2026-10", "A"] == 0.04 and out.loc["2026-09", "B"] == 0.05
    assert rep.loc["A", "months_added"] == 1 and rep.loc["B", "months_added"] == 2
    assert abs(rep.loc["A", "largest_revision"] - 0.005) < 1e-12
    out2, _ = merge_new(old, new, refresh=True)
    assert out2.loc["2026-08", "A"] == 0.025


def test_monthly_usd_returns_converts_and_drops_incomplete_month():
    days = pd.bdate_range("2026-08-03", "2026-11-13")
    price = pd.Series(100.0, index=days)
    price[days >= "2026-09-01"] = 110.0
    price[days >= "2026-10-01"] = 121.0
    price[days >= "2026-11-01"] = 130.0
    fx = pd.Series(1.0, index=days)
    fx[days >= "2026-10-01"] = 1.1
    r = monthly_usd_returns(price, "EUR", fx, today=pd.Timestamp("2026-11-20"))
    assert list(r.index.astype(str)) == ["2026-09", "2026-10"]           # November is incomplete
    assert abs(r["2026-09"] - 0.10) < 1e-12 and abs(r["2026-10"] - (121 * 1.1 / 110 - 1)) < 1e-12
    gbp = monthly_usd_returns(price * 100, "GBp", fx, today=pd.Timestamp("2026-11-20"))
    assert np.allclose(gbp.to_numpy(), r.to_numpy())


def test_append_returns_and_sources():
    idx = pd.period_range("2026-08", periods=2, freq="M")
    funds = pd.DataFrame({"X": [0.01, 0.02]}, index=idx)
    new = pd.Series([0.019, 0.03], index=pd.period_range("2026-09", periods=2, freq="M"))
    out, added = append_returns(funds, "X", new)
    assert list(added.index.astype(str)) == ["2026-10"] and out.loc["2026-09", "X"] == 0.02
    assert overlap_check(funds["X"], new)["overlap_months"] == 1
    src = pd.DataFrame([{"fund": "X", "start": "2026-08", "end": "2026-09", "source": "index"}])
    src = record_source(src, "X", added, "Yahoo X")
    src = record_source(src, "X", pd.Series([0.0], index=pd.PeriodIndex(["2026-11"], freq="M")), "Yahoo X")
    assert len(src) == 2 and src.iloc[-1]["end"] == "2026-11"
