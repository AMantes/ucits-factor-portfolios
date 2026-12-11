"""Download and append new months of factor and ETF data.

Factors come from Kenneth French's data library (developed and emerging five factors and momentum) and
from AQR (HML Devil, global). ETF returns come from Yahoo Finance adjusted closes, converted to US dollars.
Only months after the last month already in the files are added, unless a full refresh is asked for.
The parsing functions take text or frames so that they can be tested without a network connection.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile

import numpy as np
import pandas as pd

FRENCH_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/%s_CSV.zip"
FRENCH_FILES = {
    "Developed_5_Factors": {"Mkt-RF": "MKT", "SMB": "SMB", "HML": "HML", "RMW": "RMW", "CMA": "CMA", "RF": "RF"},
    "Developed_Mom_Factor": {"WML": "WML"},
    "Emerging_5_Factors": {"Mkt-RF": "EM_MKT", "SMB": "EM_SMB", "HML": "EM_HML", "RMW": "EM_RMW", "CMA": "EM_CMA"},
    "Emerging_MOM_Factor": {"WML": "EM_WML"},
}
AQR_URL = "https://www.aqr.com/-/media/AQR/Documents/Insights/Data-Sets/The-Devil-in-HMLs-Details-Factors-Monthly.xlsx"
AQR_SHEET, AQR_COLUMN = "HML Devil", "Global"
USER_AGENT = "Mozilla/5.0 (compatible; factorgrowth data update)"


def _get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# ------------------------------------------------------------------------------------------------
# Factors
# ------------------------------------------------------------------------------------------------

def parse_french_csv(text: str) -> pd.DataFrame:
    """Monthly section of a Ken French CSV file, in decimals and indexed by month.

    The files start with a few lines of notes, then a header line that begins with a comma, then rows
    YYYYMM,... until a blank line, after which the annual figures follow. Missing values are -99.99.
    """
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip().startswith(","))
    header = [c.strip() for c in lines[start].split(",")]
    rows = []
    for ln in lines[start + 1:]:
        cells = [c.strip() for c in ln.split(",")]
        if len(cells) < 2 or not (cells[0].isdigit() and len(cells[0]) == 6):
            break
        rows.append(cells)
    df = pd.DataFrame(rows, columns=["month"] + header[1:])
    df["month"] = pd.PeriodIndex([m[:4] + "-" + m[4:] for m in df["month"]], freq="M")
    df = df.set_index("month").astype(float)
    return df.where(df > -99.98) / 100.0


def parse_aqr_devil(frame: pd.DataFrame, column: str = AQR_COLUMN) -> pd.Series:
    """HML Devil from the AQR sheet read with header=None: finds the DATE row, returns the chosen column."""
    hdr = next(i for i in range(len(frame)) if str(frame.iloc[i, 0]).strip().upper() == "DATE")
    cols = [str(c).strip() for c in frame.iloc[hdr]]
    body = frame.iloc[hdr + 1:].copy()
    body.columns = cols
    dates = pd.to_datetime(body["DATE"], format="%m/%d/%Y", errors="coerce")
    body = body[dates.notna()]
    s = pd.to_numeric(body[column], errors="coerce")
    s.index = pd.PeriodIndex(dates[dates.notna()], freq="M")
    s.index.name = "month"
    return s.dropna().rename("HMLD")


def fetch_factors() -> pd.DataFrame:
    """Download every factor the package uses and return them in one monthly frame (decimals)."""
    parts = []
    for name, cols in FRENCH_FILES.items():
        raw = zipfile.ZipFile(io.BytesIO(_get(FRENCH_URL % name)))
        text = raw.read(raw.namelist()[0]).decode("latin-1")
        df = parse_french_csv(text)
        parts.append(df[list(cols)].rename(columns=cols))
    aqr = pd.read_excel(io.BytesIO(_get(AQR_URL)), sheet_name=AQR_SHEET, header=None)
    parts.append(parse_aqr_devil(aqr).to_frame())
    return pd.concat(parts, axis=1).sort_index()


def merge_new(existing: pd.DataFrame, new: pd.DataFrame, refresh: bool = False) -> tuple:
    """Add the months of ``new`` that come after each column's last month in ``existing``.

    With ``refresh`` the overlapping months are overwritten too (the providers revise their history).
    Returns the merged frame and a report per column: months added and the largest revision seen on
    the months both have.
    """
    out = existing.copy()
    idx = out.index.union(new.index)
    out = out.reindex(idx)
    rows = []
    for c in new.columns:
        if c not in out:
            out[c] = np.nan
        old = existing[c].dropna() if c in existing else pd.Series(dtype=float)
        n = new[c].dropna()
        common = old.index.intersection(n.index)
        rev = float((n[common] - old[common]).abs().max()) if len(common) else float("nan")
        last = old.index[-1] if len(old) else None
        add = n if refresh or last is None else n[n.index > last]
        out.loc[add.index, c] = add
        new_months = int((n.index > last).sum()) if last is not None else len(n)
        rows.append({"series": c, "last_month_before": str(last) if last is not None else "", "months_added": new_months,
                     "last_month_now": str(out[c].dropna().index[-1]), "largest_revision": rev})
    out = out.loc[out.notna().any(axis=1)]
    return out, pd.DataFrame(rows).set_index("series")


# ------------------------------------------------------------------------------------------------
# ETF returns
# ------------------------------------------------------------------------------------------------

def monthly_usd_returns(prices: pd.Series, currency: str, fx: pd.Series | None = None,
                        today: pd.Timestamp | None = None) -> pd.Series:
    """Monthly total returns in USD from daily adjusted closes, complete months only.

    ``fx`` is the daily price of one unit of the listing currency in USD (EURUSD, GBPUSD); prices quoted in
    pence (GBp) are divided by 100 first. The month that contains ``today`` is dropped as incomplete.
    """
    p = prices.dropna().copy()
    p.index = pd.DatetimeIndex(p.index).tz_localize(None) if getattr(p.index, "tz", None) else pd.DatetimeIndex(p.index)
    cur = currency or "USD"
    if cur in ("GBp", "GBX"):
        p, cur = p / 100.0, "GBP"
    if cur != "USD":
        if fx is None:
            raise ValueError("prices are in %s and no exchange rate was given" % cur)
        f = fx.dropna().copy()
        f.index = pd.DatetimeIndex(f.index).tz_localize(None) if getattr(f.index, "tz", None) else pd.DatetimeIndex(f.index)
        f = f[~f.index.duplicated()].reindex(p.index.union(f.index)).sort_index().ffill().reindex(p.index)
        p = (p * f).dropna()
    month_end = p.groupby(p.index.to_period("M")).last()
    r = month_end.pct_change().dropna()
    today = pd.Timestamp.today() if today is None else pd.Timestamp(today)
    r = r[r.index < today.to_period("M")]
    r.index.name = "month"
    return r


def fetch_yahoo(ticker: str):
    """Daily adjusted closes and the listing currency of a Yahoo Finance ticker."""
    import yfinance as yf

    tk = yf.Ticker(ticker)
    h = tk.history(period="max", interval="1d", auto_adjust=True)
    if h.empty:
        raise ValueError("no prices for %s" % ticker)
    currency = (getattr(tk, "history_metadata", None) or {}).get("currency") or tk.fast_info.get("currency", "USD")
    return h["Close"], currency


def overlap_check(existing: pd.Series, new: pd.Series, months: int = 36) -> dict:
    """How well the downloaded returns match the stored series on their last common months."""
    common = existing.dropna().index.intersection(new.dropna().index)[-months:]
    if len(common) < 6:
        return {"overlap_months": len(common), "correlation": float("nan"), "annual_difference": float("nan")}
    a, b = existing[common], new[common]
    return {"overlap_months": len(common), "correlation": float(np.corrcoef(a, b)[0, 1]),
            "annual_difference": float(12 * (b - a).mean())}


def append_returns(funds: pd.DataFrame, fund: str, new: pd.Series) -> tuple:
    """Add the months of ``new`` after the last month of ``fund``. Returns the frame and the months added."""
    old = funds[fund].dropna() if fund in funds else pd.Series(dtype=float)
    add = new[new.index > old.index[-1]] if len(old) else new
    out = funds.reindex(funds.index.union(add.index))
    out.loc[add.index, fund] = add
    return out, add


def record_source(sources: pd.DataFrame, fund: str, added: pd.Series, text: str) -> pd.DataFrame:
    """Extend the last row of ``fund`` when it has the same source and the months join up, else add a row."""
    if added.empty:
        return sources
    first, last = str(added.index[0]), str(added.index[-1])
    rows = sources.index[sources["fund"] == fund]
    if len(rows):
        j = rows[-1]
        if sources.at[j, "source"] == text and pd.Period(sources.at[j, "end"], "M") + 1 == added.index[0]:
            sources.at[j, "end"] = last
            return sources
    return pd.concat([sources, pd.DataFrame([{"fund": fund, "start": first, "end": last, "source": text}])], ignore_index=True)
