"""ECHO experiment: peer features, return/rank models, the two tracks, the
pre-declared statistics."""

import numpy as np
import pandas as pd
import pytest

from stocktracker import backtest, config as cfg, echo, features, model, models, synthetic
from stocktracker.features import TARGET, TARGET_RET


def _groups(bars, size):
    return {t: f"g{i // size}" for i, t in enumerate(bars)}


# ---------- peer features ----------

def test_peer_mean_excludes_the_stock_itself_and_ignores_loners():
    idx = pd.date_range("2024-01-01", periods=2)
    wide = pd.DataFrame({"A": [1.0, 4.0], "B": [3.0, 8.0], "C": [5.0, np.nan],
                         "LONE": [9.0, 9.0], "NOGROUP": [7.0, 7.0]}, index=idx)
    groups = {"A": "g", "B": "g", "C": "g", "LONE": "solo"}
    out = features._peer_mean(wide, groups)
    assert out.loc[idx[0], "A"] == 4.0          # mean of B and C
    assert out.loc[idx[0], "C"] == 2.0          # mean of A and B
    assert out.loc[idx[1], "A"] == 8.0          # C is missing that day: only B
    assert out["LONE"].isna().all() and out["NOGROUP"].isna().all()


def test_peer_features_have_the_right_lags():
    idx = pd.date_range("2024-01-01", periods=8)
    rows = []
    for t, base in (("A", 0.0), ("B", 1.0), ("C", 2.0)):
        for i, d in enumerate(idx):
            rows.append({"Date": d, "ticker": t, "ret_1d": base + i * 10, "ret_5d": base,
                         "vol_ratio_20": 1.0})
    data = pd.DataFrame(rows).set_index(["Date", "ticker"]).sort_index()
    f = features.peer_features(data, {"A": "g", "B": "g", "C": "g"})
    a = f.xs("A", level="ticker")
    # peers of A are B and C: their ret_1d on day i averages 1.5 + 10 i
    assert a["peer_ret_1d"].iloc[6] == pytest.approx(1.5 + 60)
    assert a["peer_ret_lag1"].iloc[6] == pytest.approx(1.5 + 50)
    assert a["peer_ret_lag2_3"].iloc[6] == pytest.approx(((1.5 + 40) + (1.5 + 30)) / 2)
    assert a["peer_ret_lag4_5"].iloc[6] == pytest.approx(((1.5 + 20) + (1.5 + 10)) / 2)
    assert a["peer_gap_1d"].iloc[6] == pytest.approx(60 - (1.5 + 60))
    assert a["peer_agree"].iloc[6] == 1.0


def test_peer_features_never_use_the_future():
    bars, mkt = synthetic.make_bars(n_tickers=6, n_days=200, seed=4)
    groups = _groups(bars, 3)
    base = features.build_dataset(bars, mkt, peers=groups)
    cut = bars["SYN00.TO"].index[120]
    rng = np.random.default_rng(0)
    altered = {}
    for t, df in bars.items():
        d = df.copy()
        later = d.index > cut
        d.loc[later, ["Open", "High", "Low", "Close"]] *= rng.uniform(0.5, 1.5, (later.sum(), 1))
        d.loc[later, "Volume"] *= 7
        altered[t] = d
    new = features.build_dataset(altered, mkt, peers=groups)
    upto = base.index.get_level_values("Date") <= cut
    cols = features.PEER_FEATURES
    pd.testing.assert_frame_equal(base.loc[upto, cols], new.loc[upto, cols])


def test_sector_file_covers_the_universe():
    peers = features.load_peers()
    from stocktracker import data
    universe = data.load_universe()
    assert set(universe) == set(peers)
    assert all(list(peers.values()).count(g) >= 3 for g in set(peers.values()))


# ---------- return and rank models ----------

def test_return_model_clips_and_rank_model_ranks_within_each_day(monkeypatch):
    seen = {}

    class Spy:
        def __init__(self, **kw): pass
        def fit(self, X, y): seen["y"] = y; return self
        def predict(self, X): return np.zeros(len(X))

    monkeypatch.setattr(models, "HistGradientBoostingRegressor", Spy)
    dates = pd.date_range("2024-01-01", periods=2).repeat(3)
    idx = pd.MultiIndex.from_arrays([dates, ["A", "B", "C"] * 2], names=["Date", "ticker"])
    X = pd.DataFrame({c: 0.0 for c in features.FEATURES}, index=idx)
    y = pd.Series([0.30, 0.01, -0.02, 0.0, 5.0, -5.0], index=idx)
    models.make("gbm_rank").fit(X, y)
    assert list(seen["y"]) == [1.0, 2 / 3, 1 / 3, 2 / 3, 1.0, 1 / 3]
    models.make("gbm_r").fit(X, y)
    assert seen["y"].max() < 5.0 and seen["y"].min() > -5.0   # extremes pulled in


def test_peer_variants_ask_for_peer_columns_and_the_others_do_not():
    assert models.make("gbm_r").features == features.FEATURES
    assert models.make("gbm_rank_peer").features == features.FEATURES + features.PEER_FEATURES
    assert models.make("gbm_r_peer").target == "return"


def _lead_lag_world(n_days=700, groups=4, size=6, beta=0.7, seed=0):
    """Each group has a shared shock; members follow the PREVIOUS day's shock
    one day later. Only a model that looks at peers can see it cleanly."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    bars = {}
    shocks = rng.normal(0, 0.01, (groups, n_days))
    for g in range(groups):
        for k in range(size):
            oc = np.empty(n_days)
            for t in range(n_days):
                prev = shocks[g, t - 1] if t else 0.0
                oc[t] = shocks[g, t] * 0.5 + beta * prev + rng.normal(0, 0.012)
            close, open_ = np.empty(n_days), np.empty(n_days)
            p = 50.0
            for t in range(n_days):
                open_[t] = p
                close[t] = p * (1 + oc[t])
                p = close[t]
            bars[f"G{g}S{k}.TO"] = pd.DataFrame(
                {"Open": open_, "High": np.maximum(open_, close), "Low": np.minimum(open_, close),
                 "Close": close, "Volume": rng.lognormal(13, 0.3, n_days).round()},
                index=pd.Index(dates, name="Date"))
    mkt = pd.DataFrame({"Open": 30.0, "High": 30.0, "Low": 30.0, "Close": 30.0, "Volume": 1.0},
                       index=pd.Index(dates, name="Date"))
    return bars, mkt


def test_peer_features_find_a_planted_lead_lag_that_the_plain_model_misses():
    bars, mkt = _lead_lag_world()
    groups = _groups(bars, 6)
    ds = features.build_dataset(bars, mkt, peers=groups)
    plain = model.walk_forward(ds, min_train_days=300, step_days=100, model_name="gbm_r")
    peer = model.walk_forward(ds, min_train_days=300, step_days=100, model_name="gbm_r_peer")
    top = lambda p: backtest.run(p, top_n=3, min_prob=None, cost=0.001)[2]["model"].mean()
    assert top(peer) > top(plain) + 0.0004       # peers add a clear daily edge in this planted world


# ---------- tracks ----------

def _preds(probs, rets):
    idx = pd.MultiIndex.from_product([[pd.Timestamp("2024-01-05")], [f"T{i}" for i in range(len(probs))]],
                                     names=["Date", "ticker"])
    return pd.DataFrame({"prob": probs, TARGET_RET: rets, TARGET: 1.0}, index=idx)


def test_no_bar_means_always_pick_top_n_and_the_cap_keeps_the_rest_in_cash():
    p = _preds([0.9, 0.8, 0.2, 0.1, 0.05, 0.04], [0.02, 0.04, 0.10, 0.0, 0.0, 0.0])
    # old behaviour: only two clear the bar, so they share ALL the money
    _, _, t = backtest.run(p, top_n=5, min_prob=0.5, cost=0.001)
    assert t["model"].iloc[0] == pytest.approx(0.03 - 0.001)
    # capped: each position 20% at most, the unused 60% sits in cash
    _, _, t = backtest.run(p, top_n=5, min_prob=0.5, cost=0.001, cap=True)
    assert t["model"].iloc[0] == pytest.approx(((0.02 - 0.001) + (0.04 - 0.001)) / 5)
    # no bar: five picks, equal money
    _, _, t = backtest.run(p, top_n=5, min_prob=None, cost=0.001, cap=True)
    assert t["model"].iloc[0] == pytest.approx((0.02 + 0.04 + 0.10 + 0.0 + 0.0) / 5 - 0.001)


def test_the_bars_are_decided_in_advance():
    s = cfg.load()
    assert echo.gate("gbm", s) == s["min_prob"]
    assert echo.gate("gbm_r", s) == s["cost"] and echo.gate("gbm_r_peer", s) == s["cost"]
    assert echo.gate("gbm_rank", s) is None and echo.gate("gbm_rank_peer", s) is None


# ---------- statistics ----------

def test_bootstrap_interval_excludes_zero_for_a_clear_edge_and_covers_it_for_noise():
    rng = np.random.default_rng(1)
    edge = 0.2 + rng.normal(0, 0.3, 250)
    lo, hi = echo.block_bootstrap_ci(edge)
    assert lo > 0 and lo < 0.2 < hi
    noise = rng.normal(0, 0.3, 250)
    lo, hi = echo.block_bootstrap_ci(noise)
    assert lo < 0 < hi
    assert np.isnan(echo.block_bootstrap_ci([0.1] * 5)[0])      # too short to say anything


def test_verdict_needs_the_whole_interval_above_zero_and_both_halves_positive():
    rng = np.random.default_rng(2)
    assert echo.verdict(0.2 + rng.normal(0, 0.1, 200)) == "pass"
    assert echo.verdict(-0.2 + rng.normal(0, 0.1, 200)) == "worse"
    assert echo.verdict(rng.normal(0, 0.3, 200)) == "can't tell"
    lopsided = np.r_[np.full(100, 1.0), np.full(100, -0.02)] + rng.normal(0, 0.01, 200)
    assert echo.verdict(lopsided) == "can't tell"                # only one half worked


def test_four_comparisons_share_the_risk():
    assert len(echo.COMPARISONS) == 4
    assert echo.ALPHA == pytest.approx(0.05 / 4)


# ---------- whole experiment ----------

def test_the_experiment_runs_and_follows_its_own_rules():
    s = cfg.load()
    s["min_train_days"] = 250
    bars, mkt = synthetic.make_bars(n_tickers=10, n_days=650, seed=8)
    groups = _groups(bars, 5)
    cache = {}
    ds = lambda h: cache.setdefault(h, features.build_dataset(bars, mkt, hold_days=h, peers=groups))
    r = echo.run(ds, s, step_days=100, progress=False)
    assert set(r["styles"]) == set(s["styles"]) and r["primary_style"] == "weekly-swing"
    prim = r["styles"]["weekly-swing"]
    assert prim["primary"] and not r["styles"]["daily"]["primary"]
    assert set(prim["selection"]) == set(echo.EXPERIMENT)
    assert set(prim["trading"]) == {"gbm", "gbm_r", "gbm_r_peer"}      # rank models: no natural bar
    assert len(prim["comparisons"]) == 4
    assert {c["verdict"] for c in prim["comparisons"]} <= {"pass", "worse", "can't tell"}
    assert {c["verdict"] for c in r["styles"]["daily"]["comparisons"]} == {"exploratory"}
    for st in prim["selection"].values():                               # nobody skips on this track
        assert st["periods_traded"] == st["periods"]
        assert st["trades"] == st["periods"] * 5 and 0 < st["win_rate"] < 1       # five picks every week
        assert st["avg_net_pct"] == pytest.approx(st["mean_period_pct"], abs=1e-3)  # equal money, so the same average
    assert r["ci_level_pct"] == 98.75
    cv = prim["curves"]                                                 # drawn on the site's main chart
    assert set(cv["series"]) == set(echo.EXPERIMENT)
    assert len(cv["dates"]) == prim["selection"]["gbm"]["periods"]
    for n, v in cv["series"].items():
        assert len(v) == len(cv["dates"])
        assert v[-1] == pytest.approx(1 + prim["selection"][n]["total_pct"] / 100, abs=1e-3)


def test_the_site_shows_the_echo_experiment(tmp_path, monkeypatch):
    import json
    from stocktracker import paper, site
    s = cfg.load()
    s["min_train_days"] = 250
    bars, mkt = synthetic.make_bars(n_tickers=10, n_days=650, seed=9)
    groups = _groups(bars, 5)
    cache = {}
    ds = lambda h: cache.setdefault(h, features.build_dataset(bars, mkt, hold_days=h, peers=groups))
    result = echo.run(ds, s, step_days=100, progress=False)
    (tmp_path / "echo_experiment.json").write_text(json.dumps(result))
    monkeypatch.setattr(site, "REPORTS", tmp_path)
    site.build(s, {}, out_dir=tmp_path / "site")
    html = (tmp_path / "site" / "lab.html").read_text()
    assert "function renderEcho" in html and "can't tell" in html
    assert '"gbm_rank_peer"' in html and "ECHO experiment" in html
    assert "function echoSeries" in html and "function echoRows" in html and '"curves"' in html
    assert "function drawToggles" in html and 'id="tg-${id}"' in html     # a chip per chart line
