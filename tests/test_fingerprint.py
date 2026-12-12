import pandas as pd

from stocktracker import fingerprint


def test_fingerprint_sees_changes_and_ignores_float_noise_when_asked():
    a = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=pd.Index([0, 1, 2], name="i"))
    same = a.copy()
    noisy = a + 1e-12
    changed = a.copy()
    changed.iloc[1, 0] = 2.5
    assert fingerprint.frame(a) == fingerprint.frame(same)
    assert fingerprint.frame(a) != fingerprint.frame(noisy)               # exact: any change shows
    assert fingerprint.frame(a, 6) == fingerprint.frame(noisy, 6)         # rounded: noise ignored
    assert fingerprint.frame(a, 6) != fingerprint.frame(changed, 6)       # a real change still shows
    assert fingerprint.env()["python"]


def test_per_stock_fingerprints_separate_rounding_from_real_price_changes():
    idx = pd.date_range("2024-01-01", periods=6, freq="B", name="Date")
    base = pd.DataFrame({"Open": [10.0, 10.1, 10.2, 10.1, 10.3, 10.4], "High": 10.5, "Low": 9.5,
                         "Close": [10.0, 10.1, 10.2, 10.1, 10.3, 10.4], "Volume": 1000}, index=idx)
    noisy = base.copy()
    noisy["Close"] = base["Close"] + 1e-9                 # arithmetic noise
    moved = base.copy()
    moved.loc[idx[2], "Close"] = 10.25                    # a real price change
    cut = pd.Timestamp("2024-01-09")
    a = fingerprint.tickers({"A.TO": base}, base, cut)["A.TO"]
    n = fingerprint.tickers({"A.TO": noisy}, base, cut)["A.TO"]
    m = fingerprint.tickers({"A.TO": moved}, base, cut)["A.TO"]
    assert a["rows"] == n["rows"] == 6
    assert a["close6"] == n["close6"] and a["close2"] == n["close2"]
    assert a["close2"] != m["close2"] and a["vol"] == m["vol"]
