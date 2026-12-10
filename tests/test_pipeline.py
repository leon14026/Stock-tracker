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
