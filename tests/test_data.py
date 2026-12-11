"""The shipped data: checksums computed in the source spreadsheet, and its regression output.

The checks cover the months up to each series' last month in the original snapshot, so they keep
passing when the update scripts append new months. A full refresh of the factor history (update_factors.py
--refresh) changes revised months and will make some of these checks fail, which is the point.
"""
import numpy as np
import pandas as pd
import pytest

from factorgrowth.regress import ols

# (sum, position-weighted sum, count) of each series in integer units. Positions count rows from the first
# month of the range given; a series that starts later keeps the row numbers of the range.
DM_FACTORS = {"MKT": (24171, 6476928, 436), "SMB": (302, -496326, 436), "HML": (11538, 1871390, 436), "RMW": (13285, 2368452, 436),
              "CMA": (9135, 1638306, 436), "RF": (9579, 1656887, 436), "WML": (23062, 4070777, 432)}
HMLD = (12917, 2096108, 435)                     # ends in 2026-09 in the snapshot
FUNDS_LONG = {"WORLD": (327923, 79360030, 436), "IWMO": (388884, 95622483, 388),
              "IUSN": (268751, 76627913, 310), "IS3S": (320716, 86594528, 347), "PSWD": (115463, 37862176, 185),
              "WVAL": (293278, 81061294, 335), "IS3Q": (386714, 92823221, 388), "IQQ0": (290969, 64513546, 436),
              "QDVW": (189837, 65212687, 197), "IFSW": (303756, 85128882, 335), "ZPRXV": (314723, 79172253, 388),
              "GTV": (168877, 58973842, 224), "WEF": (167636, 58354405, 181), "GCE": (212179, 69929895, 216),
              "ZPRX": (307921, 83112486, 307), "ZPRV": (342079, 97251978, 307)}
FUNDS_EM = {"IS3N": (286418, 72304533, 307), "EMMV": (276016, 65399477, 307), "5MVL": (363788, 93401050, 307),
            "FLXE": (309626, 73343660, 287), "DGSE": (112688, 32043092, 174), "EMV": (197551, 58822263, 252),
            "EMTV": (147044, 48016466, 234), "AVEM": (86703, 34230904, 85), "AVES": (42823, 17793328, 61)}
EM_FACTORS = {"EM_MKT": (28452, 5821135, 430), "EM_SMB": (441, -805872, 430), "EM_HML": (29760, 5767083, 430),
              "EM_RMW": (9632, 2393422, 424), "EM_CMA": (10063, 2050397, 412), "EM_WML": (37706, 8222914, 430)}
FUND_WINDOW = {"AVWS": (116583, 5293465, 85), "AVWC": (104369, 4727217, 85)}


def checksum(series: pd.Series, scale: float) -> tuple:
    v = np.rint(series.to_numpy(float) * scale)
    ok = ~np.isnan(v)
    pos = np.arange(1, len(v) + 1)
    return int(v[ok].sum()), int((v[ok] * pos[ok]).sum()), int(ok.sum())


@pytest.mark.parametrize("name,expected", DM_FACTORS.items())
def test_developed_factors(data, name, expected):
    assert checksum(data.factors[name].loc["1990-07":"2026-10"], 1e4) == expected


def test_hml_devil(data):
    assert checksum(data.factors["HMLD"].loc["1990-07":"2026-09"], 1e4) == HMLD


@pytest.mark.parametrize("name,expected", EM_FACTORS.items())
def test_emerging_factors(data, name, expected):
    assert checksum(data.factors[name].loc["1990-12":"2026-10"], 1e4) == expected


@pytest.mark.parametrize("name,expected", FUNDS_LONG.items())
def test_developed_funds(data, name, expected):
    assert checksum(data.funds[name].loc["1990-07":"2026-10"], 1e5) == expected


@pytest.mark.parametrize("name,expected", FUNDS_EM.items())
def test_emerging_funds(data, name, expected):
    assert checksum(data.funds[name].loc["1991-01":"2026-10"], 1e5) == expected


@pytest.mark.parametrize("name,expected", FUND_WINDOW.items())
def test_avantis_window(data, name, expected):
    assert checksum(data.funds[name].loc["2019-10":"2026-10"], 1e5) == expected


def test_jpgl_index_part(data):
    src = data.sources[data.sources["fund"] == "JPGL"].iloc[0]
    assert (src["start"], src["end"]) == ("2001-04", "2023-07")
    assert checksum(data.funds["JPGL"].loc["1990-07":"2023-07"], 1e5) == (230922, 59637068, 268)


def test_6psk_splice_break_removed(data):
    assert data.funds["6PSK"].min() > -0.5


def test_every_fund_has_a_source(data, cfg):
    assert set(cfg["funds"]) <= set(data.sources["fund"])


# Regression output of the source spreadsheet as displayed (two decimals; alpha in % a month).
SHEET = {  # fund: (window, value factor, loadings MKT SMB VALUE RMW WML, alpha % a month, R2 %)
    "AVWS": (("2019-10", "2026-09"), "HMLD", (1.11, 0.73, 0.59, -0.08, 0.17), -0.032, 96.07),
    "IWMO recent": (("2019-11", "2026-09"), "HMLD", (1.07, -0.26, -0.03, -0.27, 0.57), None, None),
    "AVWC": (("2019-10", "2026-09"), "HMLD", (1.03, 0.06, 0.19, -0.02, 0.10), -0.051, 99.09),
    "IWMO": (("1994-07", "2026-09"), "HMLD", (1.03, -0.14, -0.02, 0.15, 0.44), -0.090, 90.56),
    "JPGL": (("2001-04", "2023-07"), "HMLD", (0.90, 0.00, 0.21, 0.28, 0.14), -0.013, 96.93),
    "WORLD": (("1990-11", "2026-09"), "HMLD", (0.99, -0.18, 0.03, 0.05, 0.01), -0.042, None),
    "AVWS hml": (("2019-10", "2026-10"), "HML", (1.20, 0.80, 0.53, 0.11, -0.02), None, None),
    "AVWC hml": (("2019-10", "2026-10"), "HML", (1.06, 0.08, 0.19, 0.06, 0.04), None, None),
    "IWMO hml": (("1994-07", "2026-10"), "HML", (1.04, -0.15, 0.01, 0.13, 0.46), None, None),
    "JPGL hml": (("2001-04", "2023-07"), "HML", (0.92, 0.02, 0.20, 0.32, 0.04), None, None),
    "WORLD hml": (("2019-10", "2026-10"), "HML", (1.01, -0.13, 0.00, 0.05, 0.01), None, None),
}


@pytest.mark.parametrize("case", SHEET)
def test_replicates_spreadsheet_regressions(data, case):
    (a, b), value, loadings, alpha, r2 = SHEET[case]
    X = data.factors[["MKT", "SMB", value, "RMW", "WML"]].loc[a:b]
    fit = ols(data.excess(case.split()[0]).loc[a:b], X)
    assert np.allclose(fit.loadings.to_numpy(), loadings, atol=0.0051)
    if alpha is not None:
        assert abs(100 * fit.coef[0] - alpha) < 0.001
    if r2 is not None:
        assert abs(100 * fit.r2 - r2) < 0.0051


def test_replicates_spreadsheet_emerging_markets(data):
    w = slice("2019-10", "2026-10")
    fit = ols(data.excess("AVEM").loc[w], data.factors[["EM_MKT", "EM_SMB", "EM_HML", "EM_RMW", "EM_WML"]].loc[w])
    assert np.allclose(fit.loadings.to_numpy(), (1.07, 0.02, 0.03, 0.11, -0.05), atol=0.0051)
    assert abs(100 * fit.coef[0] - 0.10) < 0.0051 and abs(100 * fit.r2 - 98.29) < 0.0051
