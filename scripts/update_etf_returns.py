"""Append new months of ETF returns to factorgrowth/data/funds.csv from Yahoo Finance.

For every fund with a `yahoo` ticker in the assumptions file, the script downloads daily adjusted
closes, takes the last close of each complete month, converts to US dollars where the listing is in
another currency, and appends the months after the last month already stored.

The stored series for funds of type "net_index" are indices without fund costs, while an ETF's own
returns are after costs. To keep the joined series consistent with the model, the fund's all-in cost
(cost / 12 a month) is added back to those appended months. --no-gross-up turns this off.

Before appending, the download is compared with the stored series on the months both have. A
correlation well below 0.95 or a large annual difference usually means a wrong ticker or currency.

    python scripts/update_etf_returns.py                  # all funds with a ticker
    python scripts/update_etf_returns.py --funds AVWS IWMO
    python scripts/update_etf_returns.py --dry-run

Needs yfinance (pip install -e ".[update]").
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run without installing the package

import pandas as pd  # noqa: E402

from factorgrowth.data import DATA_DIR, read_monthly, write_monthly  # noqa: E402
from factorgrowth.model import load_config  # noqa: E402
from factorgrowth.updates import append_returns, fetch_yahoo, monthly_usd_returns, overlap_check, record_source  # noqa: E402

FX = {"EUR": "EURUSD=X", "GBP": "GBPUSD=X", "GBp": "GBPUSD=X", "GBX": "GBPUSD=X", "CHF": "CHFUSD=X"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=None, help="assumptions file with the tickers (default: the packaged one)")
    ap.add_argument("--data-dir", default=str(DATA_DIR), help="folder that holds funds.csv and sources.csv")
    ap.add_argument("--funds", nargs="+", default=None, help="only these funds")
    ap.add_argument("--no-gross-up", action="store_true", help="do not add back the cost of index-based series")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    d = Path(args.data_dir)
    funds = read_monthly(d / "funds.csv")
    sources = pd.read_csv(d / "sources.csv", dtype=str)
    todo = [f for f, s in cfg["funds"].items() if s.get("yahoo") and (args.funds is None or f in args.funds)]
    fx_cache, rows = {}, []
    for fund in todo:
        spec = cfg["funds"][fund]
        ticker = spec["yahoo"]
        try:
            prices, currency = fetch_yahoo(ticker)
            fx = None
            if currency != "USD":
                pair = FX.get(currency)
                if pair is None:
                    raise ValueError("no exchange rate for %s" % currency)
                if pair not in fx_cache:
                    fx_cache[pair] = fetch_yahoo(pair)[0]
                fx = fx_cache[pair]
            r = monthly_usd_returns(prices, currency, fx)
        except Exception as err:                     # one failing ticker should not stop the others
            rows.append({"fund": fund, "ticker": ticker, "status": "failed: %s" % str(err)[:60]})
            continue
        gross = spec["series"] == "net_index" and not args.no_gross_up
        if gross:
            r = r + spec["cost"] / 12
        check = overlap_check(funds[fund], r) if fund in funds else {}
        funds, added = append_returns(funds, fund, r)
        text = "Yahoo Finance %s adjusted close in USD%s" % (ticker, ", fund cost added back" if gross else "")
        sources = record_source(sources, fund, added, text)
        rows.append({"fund": fund, "ticker": ticker, "currency": currency, "months_added": len(added),
                     "through": str(funds[fund].dropna().index[-1]), **check, "status": "ok"})
    report = pd.DataFrame(rows).set_index("fund")
    with pd.option_context("display.width", 160, "display.float_format", "{:.3f}".format):
        print(report.to_string())
    if args.dry_run:
        print("Dry run: nothing written.")
        return 0
    write_monthly(funds, d / "funds.csv", 5)
    sources.to_csv(d / "sources.csv", index=False)
    print("Saved %s and %s" % (d / "funds.csv", d / "sources.csv"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
