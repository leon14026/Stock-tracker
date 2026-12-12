"""Run with:  python -m pytest -q"""

import numpy as np

from stocktracker import backtest, features, model, synthetic


def test_no_lookahead():
    """Changing FUTURE prices must not change TODAY's features."""
    bars, mkt = synthetic.make_bars(n_tickers=3, n_days=300, seed=7)
    before = features.build_dataset(bars, mkt)
    cut = bars["SYN00.TO"].index[200]
    for df in bars.values():
        df.loc[df.index > cut, ["Open", "High", "Low", "Close"]] *= 3.0
        df.loc[df.index > cut, "Volume"] *= 5
    mkt.loc[mkt.index > cut, "Close"] *= 3.0
    after = features.build_dataset(bars, mkt)
    d = before.index.get_level_values("Date")
    cols = features.FEATURES
    np.testing.assert_allclose(before.loc[d <= cut, cols].to_numpy(dtype=float),
                               after.loc[d <= cut, cols].to_numpy(dtype=float),
                               equal_nan=True)


def _run(signal, seed):
    bars, mkt = synthetic.make_bars(signal=signal, seed=seed)
    ds = features.build_dataset(bars, mkt)
    preds = model.walk_forward(ds, step_days=63)
    ms, bs, _ = backtest.run(preds)
    return model.auc(preds), ms["avg_net_per_trade_%"] - bs["avg_net_per_trade_%"]


def test_noise_has_no_edge():
    auc, _ = _run(signal=0.0, seed=4)
    assert 0.46 < auc < 0.54


def test_finds_planted_pattern():
    auc, edge = _run(signal=0.3, seed=4)
    assert auc > 0.56
    assert edge > 0.2


def test_weekly_plan_trades_once_a_week_max_five():
    bars, mkt = synthetic.make_bars(signal=0.0, seed=5)
    ds = features.build_dataset(bars, mkt, hold_days=5)
    preds = model.walk_forward(ds, step_days=63, hold_days=5)
    ms, _, table = backtest.run(preds, top_n=5, weekly=True)
    weeks = table.index.to_period("W-FRI")
    assert weeks.is_unique                       # one decision per week
    assert ms["trades"] <= 5 * len(table)        # never more than 5 stocks
    assert 0.46 < model.auc(preds) < 0.54        # embargo: no leak on noise


def test_hold_days_target():
    bars, mkt = synthetic.make_bars(n_tickers=1, n_days=60, seed=2)
    ds = features.build_dataset(bars, mkt, hold_days=5)
    df = bars["SYN00.TO"]
    t = df.index[10]
    expected = df["Close"].iloc[15] / df["Open"].iloc[11] - 1
    assert abs(ds.loc[(t, "SYN00.TO"), features.TARGET_RET] - expected) < 1e-12


# ---- model zoo, holdout, paper trading, site ---------------------------------

import pandas as pd
import pytest

from stocktracker import models, paper


@pytest.mark.parametrize("name", list(models.DESCRIPTIONS))
def test_every_model_runs(name):
    bars, mkt = synthetic.make_bars(n_tickers=6, n_days=400, seed=3)
    peers = {t: "A" if i < 3 else "B" for i, t in enumerate(bars)}
    ds = features.build_dataset(bars, mkt, peers=peers)
    preds = model.walk_forward(ds, min_train_days=250, step_days=63, model_name=name)
    if name in models.ECHO_MODELS:        # scores are predicted returns or ranks, not probabilities
        assert np.isfinite(preds["prob"]).all() and preds["prob"].nunique() > 10
    else:
        assert preds["prob"].between(0, 1).all()


def test_holdout_is_cut_cleanly():
    bars, mkt = synthetic.make_bars(n_tickers=3, n_days=300, seed=3)
    ds = features.build_dataset(bars, mkt, hold_days=5)
    cut = bars["SYN00.TO"].index[250]
    dev = model.dev_only(ds, cut, hold_days=5)
    d = dev.index.get_level_values("Date")
    assert d.max() < cut
    labelled = dev.dropna(subset=[features.TARGET]).index.get_level_values("Date")
    days = d.unique().sort_values()
    assert labelled.max() == days[-6]          # last 5 days' trades end in the holdout


def test_paper_logs_only_before_next_open():
    fri = pd.Timestamp("2026-12-04")
    assert paper.can_still_enter(fri, pd.Timestamp("2026-12-04 18:00"))
    assert paper.can_still_enter(fri, pd.Timestamp("2026-12-07 09:00"))
    assert not paper.can_still_enter(fri, pd.Timestamp("2026-12-07 10:00"))
