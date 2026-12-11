"""Monthly return data shipped with the package.

factors.csv   Fama-French developed-market factors (MKT is market minus bills, SMB, HML, RMW, CMA, WML),
              AQR's HML Devil (HMLD), the one-month bill rate RF, and the Fama-French emerging-market
              factors EM_MKT, EM_SMB, EM_HML, EM_RMW, EM_CMA and EM_WML.
funds.csv     Total returns of every fund or index in the universe, in US dollars.
sources.csv   Where each stretch of each return series comes from.

All returns are monthly and in decimals (0.01 = 1%). The update scripts in scripts/ append new months.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"


def read_monthly(path: Path) -> pd.DataFrame:
    """Read a CSV with a ``month`` column (YYYY-MM) into a frame indexed by monthly periods."""
    df = pd.read_csv(path, dtype={"month": str})
    df["month"] = pd.PeriodIndex(df["month"], freq="M")
    return df.set_index("month").sort_index()


def write_monthly(df: pd.DataFrame, path: Path, decimals: int) -> None:
    out = df.copy()
    out.index = out.index.astype(str)
    out.index.name = "month"
    out.to_csv(path, float_format="%%.%df" % decimals)


@dataclass
class Dataset:
    factors: pd.DataFrame   # factor returns and RF
    funds: pd.DataFrame     # fund total returns
    sources: pd.DataFrame | None = None

    def excess(self, fund: str) -> pd.Series:
        """Fund return over the bill rate, over the months where both exist."""
        if fund not in self.funds:
            raise KeyError("no return series for %s" % fund)
        r = self.funds[fund].dropna()
        return (r - self.factors["RF"].reindex(r.index)).dropna().rename(fund)

    def first_last(self, fund: str) -> tuple:
        s = self.funds[fund].dropna()
        return str(s.index[0]), str(s.index[-1])


def load_data(data_dir: str | Path | None = None) -> Dataset:
    """Read factors.csv, funds.csv and (if present) sources.csv from ``data_dir`` (default: the packaged data)."""
    d = Path(data_dir) if data_dir else DATA_DIR
    src = pd.read_csv(d / "sources.csv") if (d / "sources.csv").exists() else None
    return Dataset(factors=read_monthly(d / "factors.csv"), funds=read_monthly(d / "funds.csv").astype(float), sources=src)
